# sellops-ai

Agentic chatbot for SellOps. FastAPI service; the agent is built with LangChain and LangGraph.

## Layout

- `core/`: settings and shared helpers
- `modules/agent/`: the LangGraph graph, its tools and prompts
- `api/v1/<feature>/`: routes and schemas

## Run

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r req.txt
cp .env.example .env
.venv/bin/python app.py      # http://localhost:8001/docs
.venv/bin/pytest
```
