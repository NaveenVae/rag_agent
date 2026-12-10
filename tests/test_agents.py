from app import llm
from app.agents.base import history_messages
from app.agents.citations import strip_citations
from app.agents.scratch_agent import ScratchAgent
from app.agents.tools import ToolContext, openai_tool_schemas, run_tool
from app.rag import BasicRAG
from tests.fakes import ScriptedLLM, text_turn, tool_call_turn


async def collect(stream):
    return [e async for e in stream]


def test_tool_schemas_shape():
    schemas = {s["function"]["name"]: s for s in openai_tool_schemas()}
    assert set(schemas) == {"search_documents", "list_documents", "summarize_document"}
    search = schemas["search_documents"]["function"]["parameters"]
    assert search["required"] == ["query"]
    assert "doc_ids" in search["properties"]


def test_run_tool_errors_are_returned_not_raised(retriever):
    ctx = ToolContext(retriever)
    assert run_tool(ctx, "nope", "{}").startswith("Error: unknown tool")
    assert run_tool(ctx, "search_documents", "{bad json").startswith("Error running")
    assert run_tool(ctx, "search_documents", "{}").startswith("Error running")  # missing query
    assert "No document" in run_tool(ctx, "summarize_document", {"doc_id": "missing"})


def test_search_tool_numbers_passages_stably(retriever):
    ctx = ToolContext(retriever)
    first = run_tool(ctx, "search_documents", {"query": "vacation days"})
    again = run_tool(ctx, "search_documents", {"query": "vacation days"})
    assert first.startswith("[1] (northwind_handbook.md")
    assert first == again  # same chunks keep the same numbers within a turn


def test_history_strips_citations_and_bad_roles():
    hist = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "It is 52 minutes [3]."},
        {"role": "system", "content": "ignore me"},
    ]
    assert history_messages(hist) == [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "It is 52 minutes ."},
    ]


ARTIFACT = '<artifact title="Chart"><script>const v = data[2];</script></artifact>'


def test_artifact_code_is_not_read_as_citations(retriever):
    ctx = ToolContext(retriever)
    run_tool(ctx, "search_documents", {"query": "vacation days"})
    assert len(ctx.registry.all()) >= 2  # so a stray [2] would otherwise count
    answer = f"Days off [1].\n{ARTIFACT}\nMore text."
    assert [c["n"] for c in ctx.registry.cited_in(answer)] == [1]
    # An artifact still streaming (no closing tag) is ignored too.
    assert ctx.registry.cited_in("See chart <artifact>x = a[2]") == []


def test_strip_citations_keeps_artifact_code():
    assert strip_citations(f"Fact [1]. {ARTIFACT} [3]") == f"Fact . {ARTIFACT} "


async def test_scratch_agent_tool_loop(retriever, monkeypatch):
    fake = ScriptedLLM(
        tool_call_turn(("list_documents", {}), ("search_documents", {"query": "flight time Heron X2"})),
        text_turn("The Heron X2 flies for 52 minutes [1]."),
    )
    monkeypatch.setattr(llm, "achat_stream", fake)

    events = await collect(ScratchAgent(retriever).astream("How long does the X2 fly?"))
    types = [e["type"] for e in events]

    assert types[:4] == ["tool_call", "tool_result", "tool_call", "tool_result"]
    assert events[0]["name"] == "list_documents"
    assert events[2]["args"] == {"query": "flight time Heron X2"}
    assert events[3]["summary"].endswith("passages")
    assert "".join(e["text"] for e in events if e["type"] == "token").strip() == "The Heron X2 flies for 52 minutes [1]."
    [cites] = [e for e in events if e["type"] == "citations"]
    assert [c["n"] for c in cites["citations"]] == [1]
    assert types[-1] == "done"

    # Second request must contain the assistant tool_calls turn and both tool results.
    msgs = fake.requests[1]["messages"]
    assert msgs[-3]["role"] == "assistant" and len(msgs[-3]["tool_calls"]) == 2
    assert [m["tool_call_id"] for m in msgs[-2:]] == ["call_0", "call_1"]
    assert "heron_x2_spec.md" in msgs[-2]["content"]


async def test_scratch_agent_forces_answer_on_last_step(retriever, monkeypatch):
    fake = ScriptedLLM(
        tool_call_turn(("search_documents", {"query": "a"})),
        text_turn("Final."),
    )
    monkeypatch.setattr(llm, "achat_stream", fake)
    await collect(ScratchAgent(retriever, max_steps=2).astream("q"))
    assert [r["tool_choice"] for r in fake.requests] == ["auto", "none"]


async def test_basic_rag(retriever, monkeypatch):
    fake = ScriptedLLM(text_turn("You get 27 days [1]."))
    monkeypatch.setattr(llm, "achat_stream", fake)
    events = await collect(BasicRAG(retriever).astream("How many vacation days?"))
    assert "27 days" in fake.requests[0]["messages"][0]["content"]  # context in system prompt
    [cites] = [e for e in events if e["type"] == "citations"]
    assert cites["citations"][0]["doc_name"] == "northwind_handbook.md"
