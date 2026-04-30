"""
LangGraph pipeline for the memory-augmented agent.
Nodes: retrieve_memory → generate_response → store_memory
"""

from __future__ import annotations

import logging
from typing import Annotated, Any, Dict, List, TypedDict

from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from src.agents.chat_agent import MemoryAgent
from src.memory.zep_client import ZepMemoryClient

logger = logging.getLogger(__name__)


# ─── State Schema ─────────────────────────────────────────────────────────────


class AgentState(TypedDict):
    """Graph state."""
    session_id: str
    user_id: str
    user_message: str
    memory_context: str
    response: str
    facts: List[str]
    search_results: List[Dict]


# ─── Node Functions ───────────────────────────────────────────────────────────


def retrieve_memory(state: AgentState) -> Dict[str, Any]:
    """Retrieve relevant memory from Zep."""
    from src.graph.builder import _memory_client

    client = _memory_client()
    session_id = state["session_id"]
    user_message = state["user_message"]

    # Get facts
    memory_data = client.get_memory(session_id, last_n=5)
    facts = memory_data.get("facts", [])

    # Semantic search
    results = client.search_memory(session_id, user_message, limit=3)

    # Build context string
    parts = []
    if facts:
        parts.append("Facts: " + "; ".join(facts[:5]))
    if memory_data.get("summary"):
        parts.append(f"Summary: {memory_data['summary']}")
    if results:
        parts.append("Related: " + " | ".join(
            r["content"][:100] for r in results
        ))

    return {
        "memory_context": "\n".join(parts),
        "facts": facts,
        "search_results": results,
    }


def generate_response(state: AgentState) -> Dict[str, Any]:
    """Generate LLM response with memory context."""
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import SystemMessage, HumanMessage

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

    system = (
        "You are a helpful AI with long-term memory. "
        "Use the memory context to personalize your response.\n\n"
        f"[Memory Context]\n{state['memory_context']}"
    )

    response = llm.invoke([
        SystemMessage(content=system),
        HumanMessage(content=state["user_message"]),
    ])

    return {"response": response.content}


def store_memory(state: AgentState) -> Dict[str, Any]:
    """Store the conversation turn in Zep."""
    from src.graph.builder import _memory_client

    client = _memory_client()
    client.add_messages(state["session_id"], [
        {"role": "user", "content": state["user_message"]},
        {"role": "assistant", "content": state["response"]},
    ])

    return {}


# ─── Graph Builder ────────────────────────────────────────────────────────────

_client_instance = None


def _memory_client() -> ZepMemoryClient:
    global _client_instance
    if _client_instance is None:
        _client_instance = ZepMemoryClient()
    return _client_instance


def build_graph() -> StateGraph:
    """Build the memory-augmented agent graph."""
    graph = StateGraph(AgentState)

    graph.add_node("retrieve_memory", retrieve_memory)
    graph.add_node("generate_response", generate_response)
    graph.add_node("store_memory", store_memory)

    graph.set_entry_point("retrieve_memory")
    graph.add_edge("retrieve_memory", "generate_response")
    graph.add_edge("generate_response", "store_memory")
    graph.add_edge("store_memory", END)

    return graph.compile()
