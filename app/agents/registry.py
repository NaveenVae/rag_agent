"""Engine factory: name -> engine instance."""
from __future__ import annotations

from app.agents.base import AgentEngine
from app.retrieval.hybrid import HybridRetriever

ENGINES = {
    "scratch": "Agent (from scratch)",
    "langgraph": "Agent (LangGraph)",
    "rag": "Basic RAG (no agent)",
}


def get_engine(name: str, retriever: HybridRetriever) -> AgentEngine:
    if name == "scratch":
        from app.agents.scratch_agent import ScratchAgent

        return ScratchAgent(retriever)
    if name == "langgraph":
        from app.agents.langgraph_agent import LangGraphAgent

        return LangGraphAgent(retriever)
    if name == "rag":
        from app.rag import BasicRAG

        return BasicRAG(retriever)
    raise ValueError(f"Unknown engine '{name}'. Choose one of: {', '.join(ENGINES)}")
