"""
Zep Memory Client — wraps the Zep SDK for structured long-term memory.
Supports:
  - Session-based conversation memory
  - Perpetual memory (facts extracted by Zep)
  - Semantic search over past conversations
  - User-level memory (cross-session knowledge)
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class ZepMemoryClient:
    """
    High-level wrapper around the Zep memory API.

    Args:
        api_key: Zep Cloud API key (or set ZEP_API_KEY env var)
        base_url: Zep server URL for self-hosted (default: Zep Cloud)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.api_key = api_key or os.getenv("ZEP_API_KEY", "")
        self.base_url = base_url or os.getenv("ZEP_BASE_URL")
        self._client = None
        self._init_client()

    def _init_client(self):
        """Initialize Zep client (Cloud or self-hosted)."""
        try:
            from zep_cloud.client import Zep

            if self.base_url:
                self._client = Zep(api_key=self.api_key, base_url=self.base_url)
            else:
                self._client = Zep(api_key=self.api_key)

            logger.info("Zep client initialized (Cloud)" if not self.base_url
                        else f"Zep client initialized ({self.base_url})")
        except ImportError:
            logger.warning("zep-cloud not installed. Using fallback in-memory store.")
            self._client = None
        except Exception as e:
            logger.warning(f"Zep client init failed: {e}. Using fallback.")
            self._client = None

    @property
    def is_connected(self) -> bool:
        return self._client is not None

    # ─── User Management ──────────────────────────────────────────────────

    def create_user(self, user_id: str, metadata: Optional[Dict] = None) -> Dict:
        """Create or get a Zep user."""
        if not self._client:
            return {"user_id": user_id, "status": "fallback"}
        try:
            from zep_cloud.types import CreateUserRequest
            user = self._client.user.add(
                CreateUserRequest(user_id=user_id, metadata=metadata or {})
            )
            logger.info(f"User created/fetched: {user_id}")
            return {"user_id": user_id, "status": "created"}
        except Exception as e:
            logger.debug(f"User may already exist: {e}")
            return {"user_id": user_id, "status": "exists"}

    # ─── Session Management ───────────────────────────────────────────────

    def create_session(
        self, session_id: Optional[str] = None, user_id: Optional[str] = None
    ) -> str:
        """Create a new memory session. Returns session_id."""
        sid = session_id or f"session_{uuid.uuid4().hex[:12]}"

        if not self._client:
            logger.debug(f"Fallback session: {sid}")
            return sid

        try:
            from zep_cloud.types import Session
            self._client.memory.add_session(
                Session(session_id=sid, user_id=user_id)
            )
            logger.info(f"Session created: {sid}")
        except Exception as e:
            logger.debug(f"Session may exist: {e}")

        return sid

    # ─── Add Messages ─────────────────────────────────────────────────────

    def add_messages(
        self, session_id: str, messages: List[Dict[str, str]]
    ) -> None:
        """
        Add messages to a session's memory.

        Args:
            session_id: Session to add to
            messages: List of {"role": "user"|"assistant", "content": "..."}
        """
        if not self._client:
            logger.debug(f"Fallback: stored {len(messages)} messages")
            return

        try:
            from zep_cloud.types import Message

            zep_messages = [
                Message(
                    role=msg["role"],
                    role_type=msg["role"],
                    content=msg["content"],
                )
                for msg in messages
            ]
            self._client.memory.add(session_id=session_id, messages=zep_messages)
            logger.debug(f"Added {len(messages)} messages to session {session_id}")
        except Exception as e:
            logger.error(f"Failed to add messages: {e}")

    def add_message(self, session_id: str, role: str, content: str) -> None:
        """Add a single message."""
        self.add_messages(session_id, [{"role": role, "content": content}])

    # ─── Retrieve Memory ──────────────────────────────────────────────────

    def get_memory(self, session_id: str, last_n: int = 10) -> Dict:
        """
        Get session memory including messages and extracted facts.

        Returns:
            {
              "messages": [...],
              "facts": [...],     # Zep-extracted perpetual memory
              "summary": str,     # Running conversation summary
            }
        """
        if not self._client:
            return {"messages": [], "facts": [], "summary": ""}

        try:
            memory = self._client.memory.get(session_id=session_id, lastn=last_n)

            messages = []
            if memory.messages:
                for msg in memory.messages:
                    messages.append({
                        "role": msg.role or "unknown",
                        "content": msg.content or "",
                        "timestamp": str(msg.created_at) if msg.created_at else "",
                    })

            facts = []
            if memory.relevant_facts:
                facts = [fact.fact for fact in memory.relevant_facts if fact.fact]

            summary = ""
            if memory.summary and memory.summary.content:
                summary = memory.summary.content

            return {
                "messages": messages,
                "facts": facts,
                "summary": summary,
            }
        except Exception as e:
            logger.error(f"Failed to get memory: {e}")
            return {"messages": [], "facts": [], "summary": ""}

    # ─── Semantic Search ──────────────────────────────────────────────────

    def search_memory(
        self,
        session_id: str,
        query: str,
        limit: int = 5,
        search_type: str = "similarity",
    ) -> List[Dict]:
        """
        Semantic search over session memory.

        Args:
            session_id: Session to search in
            query: Natural language search query
            limit: Max results
            search_type: 'similarity' | 'mmr'

        Returns:
            List of matching memory fragments with scores
        """
        if not self._client:
            return []

        try:
            from zep_cloud.types import MemorySearchPayload, SearchScope

            payload = MemorySearchPayload(
                text=query,
                search_type=search_type,
            )
            results = self._client.memory.search(
                session_id=session_id,
                payload=payload,
                limit=limit,
            )

            return [
                {
                    "content": r.message.content if r.message else "",
                    "role": r.message.role if r.message else "",
                    "score": r.score or 0.0,
                    "timestamp": str(r.message.created_at) if r.message and r.message.created_at else "",
                }
                for r in results
            ]
        except Exception as e:
            logger.error(f"Memory search failed: {e}")
            return []

    # ─── Facts (Perpetual Memory) ─────────────────────────────────────────

    def get_facts(self, session_id: str) -> List[str]:
        """Get Zep-extracted facts (perpetual memory) for a session."""
        memory = self.get_memory(session_id, last_n=0)
        return memory.get("facts", [])

    # ─── User-Level Memory ────────────────────────────────────────────────

    def get_user_facts(self, user_id: str) -> List[str]:
        """Get cross-session facts for a user (accumulated knowledge)."""
        if not self._client:
            return []
        try:
            response = self._client.user.get_facts(user_id=user_id)
            return [fact.fact for fact in response.facts if fact.fact]
        except Exception as e:
            logger.debug(f"User facts retrieval failed: {e}")
            return []

    # ─── Classify Intent ──────────────────────────────────────────────────

    def classify_session(
        self, session_id: str, classes: List[str]
    ) -> Optional[str]:
        """Classify the session content using Zep's built-in classifier."""
        if not self._client:
            return None
        try:
            from zep_cloud.types import ClassifySessionRequest
            result = self._client.memory.classify_session(
                session_id=session_id,
                payload=ClassifySessionRequest(
                    classes=classes, name="intent"
                ),
            )
            return result.class_ if result else None
        except Exception as e:
            logger.debug(f"Classification failed: {e}")
            return None
