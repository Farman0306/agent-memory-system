"""
FastAPI application for the Agent Memory System.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional

from src.memory.zep_client import ZepMemoryClient
from src.agents.chat_agent import MemoryAgent

app = FastAPI(
    title="Agent Memory System",
    description="Memory-augmented conversational agent with Zep integration",
    version="1.0.0",
)

# ─── Global instances ─────────────────────────────────────────────────────────
memory_client = ZepMemoryClient()
agent = MemoryAgent(memory_client=memory_client)


# ─── Models ───────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Zep session ID")
    message: str = Field(..., min_length=1)
    user_id: Optional[str] = None


class ChatResponse(BaseModel):
    session_id: str
    response: str
    facts: List[str] = []


class SessionCreate(BaseModel):
    user_id: Optional[str] = None
    session_id: Optional[str] = None


class SessionResponse(BaseModel):
    session_id: str


class SearchRequest(BaseModel):
    session_id: str
    query: str
    limit: int = 5


class SearchResult(BaseModel):
    content: str
    role: str
    score: float


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.post("/session", response_model=SessionResponse)
def create_session(req: SessionCreate):
    """Create a new memory session."""
    sid = memory_client.create_session(
        session_id=req.session_id, user_id=req.user_id
    )
    return SessionResponse(session_id=sid)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Send a message and get a memory-augmented response."""
    try:
        response = agent.chat(
            session_id=req.session_id,
            user_message=req.message,
            user_id=req.user_id,
        )
        facts = memory_client.get_facts(req.session_id)
        return ChatResponse(
            session_id=req.session_id,
            response=response,
            facts=facts,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search", response_model=List[SearchResult])
def search_memory(req: SearchRequest):
    """Search session memory semantically."""
    results = memory_client.search_memory(
        session_id=req.session_id,
        query=req.query,
        limit=req.limit,
    )
    return [SearchResult(**r) for r in results]


@app.get("/memory/{session_id}")
def get_memory(session_id: str, last_n: int = 10):
    """Get session memory (messages, facts, summary)."""
    return memory_client.get_memory(session_id, last_n=last_n)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "zep_connected": memory_client.is_connected,
    }
