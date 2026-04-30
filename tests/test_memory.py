"""Tests for Zep memory client."""

import pytest
from unittest.mock import patch, MagicMock
from src.memory.zep_client import ZepMemoryClient
from src.memory.fallback_store import InMemoryStore


class TestInMemoryStore:
    """Test the fallback in-memory store."""

    def setup_method(self):
        self.store = InMemoryStore()

    def test_create_session(self):
        sid = self.store.create_session("test-session")
        assert sid == "test-session"

    def test_add_and_get_messages(self):
        sid = self.store.create_session("s1")
        self.store.add_messages(sid, [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ])
        msgs = self.store.get_messages(sid)
        assert len(msgs) == 2
        assert msgs[0]["role"] == "user"
        assert msgs[1]["content"] == "Hi there!"

    def test_search(self):
        sid = self.store.create_session("s2")
        self.store.add_messages(sid, [
            {"role": "user", "content": "I love Python programming"},
            {"role": "user", "content": "The weather is nice today"},
            {"role": "user", "content": "Python is great for AI"},
        ])
        results = self.store.search(sid, "Python AI")
        assert len(results) > 0
        assert "Python" in results[0]["content"]

    def test_clear_session(self):
        sid = self.store.create_session("s3")
        self.store.add_messages(sid, [{"role": "user", "content": "test"}])
        self.store.clear_session(sid)
        assert self.store.get_messages(sid) == []


class TestZepClientFallback:
    """Test ZepMemoryClient when Zep is unavailable (fallback mode)."""

    @patch.dict("os.environ", {"ZEP_API_KEY": ""})
    def test_client_without_zep(self):
        client = ZepMemoryClient(api_key="fake")
        # Should not crash, falls back gracefully
        assert client.get_memory("nonexistent") == {
            "messages": [], "facts": [], "summary": ""
        }

    @patch.dict("os.environ", {"ZEP_API_KEY": ""})
    def test_search_without_zep(self):
        client = ZepMemoryClient(api_key="fake")
        results = client.search_memory("sid", "query")
        assert results == []
