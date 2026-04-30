"""
In-memory fallback store for when Zep is unavailable.
Provides basic conversation memory with simple keyword search.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections import defaultdict
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class InMemoryStore:
    """Simple in-memory message store as Zep fallback."""

    def __init__(self):
        self._sessions: Dict[str, List[Dict]] = defaultdict(list)
        self._users: Dict[str, Dict] = {}

    def create_session(self, session_id: Optional[str] = None, user_id: Optional[str] = None) -> str:
        sid = session_id or f"mem_{uuid.uuid4().hex[:8]}"
        if sid not in self._sessions:
            self._sessions[sid] = []
        return sid

    def add_messages(self, session_id: str, messages: List[Dict[str, str]]) -> None:
        for msg in messages:
            self._sessions[session_id].append({
                "role": msg["role"],
                "content": msg["content"],
                "timestamp": time.time(),
            })

    def get_messages(self, session_id: str, last_n: int = 10) -> List[Dict]:
        return self._sessions.get(session_id, [])[-last_n:]

    def search(self, session_id: str, query: str, limit: int = 5) -> List[Dict]:
        """Simple keyword-based search."""
        messages = self._sessions.get(session_id, [])
        query_lower = query.lower()
        scored = []
        for msg in messages:
            content = msg["content"].lower()
            # Simple word overlap score
            query_words = set(query_lower.split())
            content_words = set(content.split())
            overlap = len(query_words & content_words)
            if overlap > 0:
                scored.append((overlap / max(len(query_words), 1), msg))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {"content": msg["content"], "role": msg["role"], "score": score}
            for score, msg in scored[:limit]
        ]

    def get_session_ids(self) -> List[str]:
        return list(self._sessions.keys())

    def clear_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
