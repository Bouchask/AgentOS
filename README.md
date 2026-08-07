# AI Agent Platform

An async, local-first AI agent platform that turns a user request into a planned action, discovers and executes safe MCP tools, and asks a language model to produce a grounded final answer.

The project is designed as a modular foundation for agent products: the orchestration layer is independent from HTTP, MCP tools are independent from the planner, and model providers are replaceable through typed contracts.

## What the platform does

```text
Dashboard / API request
        ↓
PromptEngineer       cleans, classifies, and prepares the prompt
        ↓
Planner              selects direct generation or a tool plan
        ↓
MCPClient            validates, times, retries, and routes the request
        ↓
ToolRegistry         resolves an enabled capability
        ↓
Tool server          search, filesystem, analysis, or MongoDB mock
        ↓
Orchestrator         grounds the model with the tool result
        ↓
LLMManager           generates the final response
        ↓
API / dashboard
```

The pipeline is asynchronous and dependency-injected. It can run without an external database or search service; the built-in tools are deterministic local implementations intended for safe development and testing.

## Repository map

| Area | Responsibility |
| --- | --- |
| `agents/` | Prompt preparation, planning, model management, and end-to-end orchestration |
| `mcp/` | Typed MCP client, registry, discovery, transports, health, and built-in tools |
| `llm/` | Provider contracts and reusable Ollama-backed Qwen/Fable policies |
| `services/` | Model routing, conversation memory, and response normalization |
| `schemas/` | Immutable Pydantic API contracts |
| `backend/` | FastAPI application factory, lifespan, middleware, routes, and agent composition |
| `frontend/` | React + TypeScript + Vite Agent OS dashboard |
| `tests/` | Unit, integration, MCP, agent-pipeline, and backend tests |

## Models and their roles

The platform does not claim a model is universally “more powerful.” The useful distinction is which task each model is configured to perform and how much local hardware is available.

### Qwen 2.5 3B — general and reasoning

Identifier: `qwen2.5:3b`

This is the default local model in `LLMManager` and the planner’s `general` and `reasoning` roles. It is a practical small model for:

- conversational answers;
- analysis and structured reasoning;
- tool-result interpretation;
- low-latency local development.

Its main advantage is a relatively small resource footprint. Larger Qwen variants can be selected by registering a different model identifier without changing the Orchestrator or MCP code.

### Qwen 2.5 Coder 3B — coding

Identifier: `qwen2.5-coder:3b`

The planner selects this role for coding prompts. It is intended for:

- Python and TypeScript generation;
- code explanation and refactoring;
- tests and implementation suggestions;
- repository-aware engineering conversations.

The model name is configuration data. It can be replaced by another coding model through `PlannerConfig` and the `LLMManager` model registry.

### Claude Fable 5Q — creative and prompt work

Identifier: `oroboroslabs/claude-fable-5Q`

This is the configured creative model role. The reusable `FableProvider` in `llm/fable.py` describes capabilities for:

- creative writing;
- prompt optimization;
- prompt rewriting;
- imaginative responses that preserve the user’s intent.

“Fable 5Q” is a local Ollama model identifier in this project, not a remote Anthropic API connection. Its actual quality and speed depend on the installed model, quantization, context size, and machine hardware.

### Provider layer

`llm/base.py` defines the provider contract for chat, generation, streaming, and health checks. `llm/ollama.py` contains the transport adapter. `llm/qwen.py` and `llm/fable.py` add model-specific defaults without duplicating HTTP or Ollama logic.

The production backend currently composes `agents.llm_manager.LLMManager`, which owns the active model registry and uses the official Ollama client. The provider classes in `llm/` are extension seams for routing policies and future hosted providers such as OpenAI, Anthropic, Gemini, Mistral, or OpenRouter.

## MCP tools

Built-in tools are discovered recursively from `mcp/tools/*/server.py`:

- `search`: deterministic placeholder results; no network call;
- `filesystem`: read, list, and find inside a configured root; no writes;
- `analysis`: summaries, keywords, and simple classification;
- `mongodb`: validated mock query and mutation shapes; no database connection or persistence.

Every tool request is validated as JSON, checked against registry enablement, executed behind a transport boundary, timed, and returned as a typed `ToolResult`. Unknown and disabled tools are rejected before a handler is called.

## API

Start the backend and inspect the generated OpenAPI documentation at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `POST` | `/chat` | Run a user turn through the Orchestrator |
| `GET` | `/health` | Report application, agent, MCP, transport, memory, and tool health |
| `GET` | `/tools` | List enabled MCP tools |
| `POST` | `/tools/{tool_name}` | Execute a tool through `MCPClient` |
| `GET` | `/memory/{session_id}` | Read conversation history |
| `POST` | `/memory/{session_id}` | Append a conversation turn |
| `DELETE` | `/memory/{session_id}` | Clear one session |

Chat request example:

```json
{
  "message": "Search for the latest Model Context Protocol information",
  "user_id": "dashboard-user",
  "session_id": "demo-session"
}
```

## Installation

Python 3.12+ is recommended. The repository already contains a virtual environment in the development workspace; create a new one for another machine if needed.

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

The frontend requires Node.js 18+:

```bash
cd frontend
npm install
```

## Running the project

### 1. Start Ollama

Install Ollama for your operating system, then start it:

```bash
ollama serve
```

Pull the models used by the default registry. The exact Fable identifier must exist in your local Ollama catalogue:

```bash
ollama pull qwen2.5:3b
ollama pull qwen2.5-coder:3b
ollama pull oroboroslabs/claude-fable-5Q
```

If a model is unavailable, the API still starts and `/health` reports the LLM component as unhealthy; chat generation will return a structured failure instead of an unhandled exception.

### 2. Start the backend

From the repository root:

```bash
source venv/bin/activate
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

The backend exposes Swagger at `http://127.0.0.1:8000/docs` and ReDoc at `http://127.0.0.1:8000/redoc`.

### 3. Start the dashboard

In another terminal:

```bash
cd frontend
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/chat`, `/health`, `/tools`, and `/memory` to the backend on port 8000.

### 4. Production frontend build

```bash
cd frontend
npm run build
npm run preview
```

## Configuration

Backend settings are defined in `config/settings.py` and can be supplied through environment variables:

```bash
export APP_NAME="AI Agent Platform"
export VERSION="0.1.0"
export HOST="127.0.0.1"
export PORT="8000"
export OLLAMA_URL="http://127.0.0.1:11434"
export DEFAULT_MODEL="qwen2.5:3b"
export LOG_LEVEL="INFO"
export REQUEST_TIMEOUT="30"
```

The frontend development proxy is configured in `frontend/vite.config.ts`. Set up a production reverse proxy or change the API base configuration when serving the dashboard from a different origin.

## Testing

Run the complete Python test suite:

```bash
source venv/bin/activate
python -m pytest -q
```

The tests do not require Ollama, internet access, a database, or a real MCP server. They use fake model boundaries and deterministic local tools. Frontend type checking and production bundling are verified with:

```bash
cd frontend
npm run build
```

## Design and engineering principles

- Clean boundaries: API, agents, MCP, providers, services, and schemas are independently testable.
- Dependency injection: collaborators are composed in `backend/agent_runtime.py` and `backend/lifespan.py`.
- Secure tool execution: names, arguments, enablement, JSON compatibility, and filesystem paths are validated.
- Structured failures: API and agent failures return typed envelopes rather than raw exceptions.
- Local-first operation: development works with deterministic tools and no external data source.
- Extension points: remote transports, persistent memory, authentication, authorization, rate limiting, tracing, and hosted model providers can be added behind existing interfaces.

## Attribution

Created by **Yahya Bouchak** — **Master SIIA**.
