# 🧠 Agent Memory System

A memory-augmented conversational AI agent using **Zep** for persistent long-term memory. The agent remembers past conversations, extracts facts, and uses semantic search to provide personalized responses.

## Architecture

```
User Message → [Retrieve Memory] → [Generate Response] → [Store Memory] → Response
                     ↓                      ↑
               Zep Memory API         Memory Context
            (facts, search, history)   (injected into prompt)
```

## Features

- **Persistent Memory** — Conversations stored in Zep with automatic fact extraction
- **Semantic Search** — Find relevant past conversations by meaning
- **Perpetual Memory** — Zep automatically extracts and maintains user facts
- **Cross-Session Knowledge** — User-level memory persists across sessions
- **LangGraph Pipeline** — Structured retrieve → generate → store workflow
- **Fallback Mode** — Works without Zep using in-memory store
- **REST API** — FastAPI endpoints for chat, search, and memory retrieval

## Quick Start

```bash
# Clone
git clone https://github.com/Farman0306/agent-memory-system.git
cd agent-memory-system

# Install
pip install -r requirements.txt

# Configure
cp .env.example .env
# Add your OPENAI_API_KEY and ZEP_API_KEY

# Run API
uvicorn api.main:app --reload

# Or use Docker
docker compose up --build
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/session` | Create a new memory session |
| POST | `/chat` | Send message, get memory-augmented response |
| POST | `/search` | Semantic search over session memory |
| GET | `/memory/{session_id}` | Retrieve session memory |
| GET | `/health` | Health check |

## Usage Example

```python
from src.memory import ZepMemoryClient
from src.agents import MemoryAgent

# Initialize
client = ZepMemoryClient()
agent = MemoryAgent(memory_client=client)

# Start session
session_id = agent.start_session(user_id="user_123")

# Chat (memory is automatically stored and retrieved)
response = agent.chat(session_id, "I'm working on a Python ML project")
response = agent.chat(session_id, "What was I working on?")
# → Agent remembers: "You mentioned working on a Python ML project"
```

## Project Structure

```
agent-memory-system/
├── src/
│   ├── memory/          # Zep client wrapper & fallback store
│   ├── agents/          # Memory-augmented chat agent
│   └── graph/           # LangGraph pipeline (retrieve→generate→store)
├── api/                 # FastAPI REST endpoints
├── configs/             # YAML configuration
├── tests/               # Unit tests
├── notebooks/           # Demo notebook
├── Dockerfile
└── docker-compose.yml
```

## Tech Stack

- **Zep** — Long-term memory (facts, search, summaries)
- **LangGraph** — Agent orchestration pipeline
- **LangChain** — LLM abstraction layer
- **FastAPI** — REST API
- **OpenAI GPT-4o-mini** — Language model

## License

MIT
