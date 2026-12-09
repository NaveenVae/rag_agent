from langchain_core.messages import AIMessage

from app.agents.langgraph_agent import LangGraphAgent
from tests.fakes import ScriptedChatModel


async def collect(stream):
    return [e async for e in stream]


def tool_msg(*calls):
    return AIMessage(
        content="",
        tool_calls=[{"name": n, "args": a, "id": f"call_{i}"} for i, (n, a) in enumerate(calls)],
    )


async def test_langgraph_agent_tool_loop(retriever):
    model = ScriptedChatModel(
        responses=[
            tool_msg(("search_documents", {"query": "Heron X2 flight time"})),
            AIMessage(content="The Heron X2 flies for 52 minutes [1]."),
        ]
    )
    events = await collect(LangGraphAgent(retriever, model=model).astream("How long does it fly?"))
    types = [e["type"] for e in events]

    assert types[:2] == ["tool_call", "tool_result"]
    assert events[0] == {"type": "tool_call", "name": "search_documents", "args": {"query": "Heron X2 flight time"}}
    assert events[1]["summary"].endswith("passages")
    answer = "".join(e["text"] for e in events if e["type"] == "token")
    assert answer.strip() == "The Heron X2 flies for 52 minutes [1]."
    [cites] = [e for e in events if e["type"] == "citations"]
    assert cites["citations"][0]["doc_name"] == "heron_x2_spec.md"
    assert types[-1] == "done"


async def test_langgraph_agent_forces_answer_on_last_step(retriever):
    model = ScriptedChatModel(
        responses=[tool_msg(("list_documents", {})), AIMessage(content="Done.")]
    )
    await collect(LangGraphAgent(retriever, model=model, max_steps=2).astream("q"))
    assert model.tool_choices == ["auto", "none"]
