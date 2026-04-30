"""
Memory-Augmented Conversational Agent.
Uses Zep to persist long-term memory and retrieve relevant context.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.memory.zep_client import ZepMemoryClient

logger = logging.getLogger(__name__)


class MemoryAgent:
    """
    Agent that leverages Zep memory for context-aware conversations.

    Features:
      - Automatic memory storage after each turn
      - Relevant fact injection into system prompt
      - Semantic recall of related past conversations
      - User-level persistent knowledge
    """

    def __init__(
        self,
        memory_client: ZepMemoryClient,
        model_name: str = "gpt-4o-mini",
        temperature: float = 0.7,
        system_prompt: Optional[str] = None,
    ):
        self.memory = memory_client
        self.llm = ChatOpenAI(model=model_name, temperature=temperature)
        self.system_prompt = system_prompt or (
            "You are a helpful AI assistant with long-term memory. "
            "You remember past conversations and user preferences. "
            "Use the provided memory context to give personalized responses."
        )

    def _build_context(self, session_id: str, user_message: str) -> str:
        """Build memory context to inject into the conversation."""
        parts = []

        # Get extracted facts
        memory_data = self.memory.get_memory(session_id, last_n=5)
        if memory_data["facts"]:
            parts.append("**Known facts about the user:**")
            for fact in memory_data["facts"][:10]:
                parts.append(f"  - {fact}")

        if memory_data["summary"]:
            parts.append(f"\n**Conversation summary:** {memory_data['summary']}")

        # Semantic search for relevant past messages
        related = self.memory.search_memory(session_id, user_message, limit=3)
        if related:
            parts.append("\n**Related past messages:**")
            for r in related:
                parts.append(f"  [{r['role']}]: {r['content'][:200]}")

        return "\n".join(parts) if parts else ""

    def chat(
        self,
        session_id: str,
        user_message: str,
        user_id: Optional[str] = None,
    ) -> str:
        """
        Process a user message with memory augmentation.

        Args:
            session_id: Zep session ID
            user_message: The user's message
            user_id: Optional user ID for cross-session memory

        Returns:
            Assistant's response text
        """
        # Build memory-augmented context
        context = self._build_context(session_id, user_message)

        # Compose messages
        messages = [SystemMessage(content=self.system_prompt)]

        if context:
            messages.append(SystemMessage(content=f"[Memory Context]\n{context}"))

        # Add recent conversation history
        memory_data = self.memory.get_memory(session_id, last_n=5)
        for msg in memory_data.get("messages", []):
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                messages.append(AIMessage(content=msg["content"]))

        # Add current message
        messages.append(HumanMessage(content=user_message))

        # Generate response
        response = self.llm.invoke(messages)
        assistant_reply = response.content

        # Store the exchange in memory
        self.memory.add_messages(session_id, [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": assistant_reply},
        ])

        logger.info(f"Chat turn completed | session={session_id}")
        return assistant_reply

    def start_session(self, user_id: Optional[str] = None) -> str:
        """Start a new memory session."""
        if user_id:
            self.memory.create_user(user_id)
        return self.memory.create_session(user_id=user_id)
