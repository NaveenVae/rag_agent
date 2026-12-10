"""The same agent, built with LangGraph.

Graph:

        START
          │
          ▼
     ┌─────────┐  tool_calls?  ┌─────────┐
     │  agent  │ ────yes─────▶ │  tools  │
     └─────────┘ ◀──────────── └─────────┘
          │ no
          ▼
         END

- `agent` calls the chat model with the tools bound.
- `tools_condition` (prebuilt) routes to `tools` if the last message has tool calls.
- `ToolNode` (prebuilt) executes the calls and appends ToolMessages.
- We extend MessagesState with a `steps` counter. On the final allowed step the model
  is bound with tool_choice="none", which forces an answer. This mirrors the scratch agent.

Compare with scratch_agent.py: the loop, message bookkeeping, and tool-call
reassembly that we wrote by hand there are what LangGraph gives you here.
"""

from __future__ import annotations

from typing import AsyncIterator

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app.agents.base import Event, history_messages
from app.agents.prompts import AGENT_SYSTEM_PROMPT
from app.agents.tools import TOOLS, ToolContext, run_tool, summarize_result
from app.config import get_settings
from app.retrieval.hybrid import HybridRetriever


class AgentState(MessagesState):
    steps: int


def make_langchain_tools(ctx: ToolContext) -> list[BaseTool]:
    """Wrap the shared tool functions as LangChain tools bound to this turn's context."""

    def bind(name: str):
        return lambda **kwargs: run_tool(ctx, name, kwargs)

    return [
        StructuredTool.from_function(
            func=bind(spec.name),
            name=spec.name,
            description=spec.description,
            args_schema=spec.args_model,
        )
        for spec in TOOLS
    ]


def build_graph(model: BaseChatModel, tools: list[BaseTool], max_steps: int):
    with_tools = model.bind_tools(tools)
    answer_only = model.bind_tools(tools, tool_choice="none")

    async def agent(state: AgentState) -> dict:
        final_step = state.get("steps", 0) >= max_steps - 1
        llm = answer_only if final_step else with_tools
        response = await llm.ainvoke(
            [SystemMessage(AGENT_SYSTEM_PROMPT), *state["messages"]]
        )
        return {"messages": [response], "steps": state.get("steps", 0) + 1}

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()


def default_model() -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    s = get_settings()
    return ChatOpenAI(
        model=s.chat_model,
        api_key=s.openai_api_key or None,
        base_url=s.openai_base_url or None,
        temperature=1,
        reasoning_effort=s.chat_reasoning_effort,
    )


class LangGraphAgent:
    name = "langgraph"

    def __init__(
        self,
        retriever: HybridRetriever,
        model: BaseChatModel | None = None,
        max_steps: int | None = None,
    ):
        self.retriever = retriever
        self.model = model
        self.max_steps = max_steps or get_settings().agent_max_steps

    async def astream(
        self, question: str, history: list[dict] | None = None
    ) -> AsyncIterator[Event]:
        ctx = ToolContext(self.retriever)
        graph = build_graph(
            self.model or default_model(), make_langchain_tools(ctx), self.max_steps
        )
        inputs = {
            "messages": [
                *history_messages(history),
                {"role": "user", "content": question},
            ],
            "steps": 0,
        }
        answer = ""

        # "messages" mode streams LLM tokens; "updates" mode gives each node's output.
        async for mode, payload in graph.astream(
            inputs,
            stream_mode=["messages", "updates"],
            config={"recursion_limit": 2 * self.max_steps + 2},
        ):
            if mode == "messages":
                msg, meta = payload
                if meta.get("langgraph_node") == "agent" and isinstance(
                    msg, (AIMessageChunk, AIMessage)
                ):
                    text = msg.content if isinstance(msg.content, str) else ""
                    if text:
                        answer += text
                        yield {"type": "token", "text": text}
            elif mode == "updates":
                for node, update in payload.items():
                    for m in (update or {}).get("messages", []):
                        if node == "agent" and isinstance(m, AIMessage):
                            for tc in m.tool_calls:
                                yield {
                                    "type": "tool_call",
                                    "name": tc["name"],
                                    "args": tc["args"],
                                }
                        elif node == "tools" and isinstance(m, ToolMessage):
                            yield {
                                "type": "tool_result",
                                "name": m.name,
                                "summary": summarize_result(
                                    m.name or "", str(m.content)
                                ),
                            }

        yield {"type": "citations", "citations": ctx.registry.cited_in(answer)}
        yield {"type": "done"}
