# sellops-ai

An AI moderator for a Facebook page: it answers questions, takes orders, takes payment and shows order status. It is built with LangGraph and runs as separate services.

## Architecture

```
Facebook Messenger ─┐
                    ├─► gateway ──HTTP──► agent ──tools──► SellOps API (sellops-backend)
Bot playground ─────┘   :8001             :8002
```

| Folder | Service | Owns |
|---|---|---|
| `gateway/` | Gateway, port 8001 | the webhook; Messenger formats, signatures and the Send API |
| `agent/` | Agent, port 8002 | the LangGraph workflow: state, router, nodes, tools |
| `shared/` | none | the message contract both services speak (`InboundMessage`, `AgentReply`) |

- `gateway/webhook.py`: one `POST /webhook` for both channels. Facebook sends `"object": "page"`, which must be signed; the playground sends `"object": "playground"` and gets its replies back in the response.
- `gateway/messenger.py`: verifies the signature, parses events, and sends replies.
- `gateway/agent_client.py`: the only call from the gateway to the agent. If the agent is down, it sends a fallback reply.
- `agent/main.py`: `POST /invoke`; only callers with `INTERNAL_TOKEN` are accepted.
- `agent/graph/state.py`: the conversation state.
- `agent/graph/checkpointer.py`: persistence. LangGraph saves the state after every node in Postgres (`sellops_ai`), one thread per page and customer (`{page_id}:{sender_id}`), so a conversation survives restarts.
- `agent/llm.py`: the only place a chat model is created. OpenAI by default; set `LLM_BASE_URL` to use a local quantized model on any OpenAI-compatible server (Ollama, llama.cpp, vLLM).
- `agent/nodes/`: one file per graph branch.
  - `products.py`: the `product_query` branch, `find_products → answer_products`. It searches by photo, by name, then by description; replies only from what the shop has.
  - `order.py`: the `place_order` branch. `extract_slots` (LLM fills the form) → `validate_order` (products, stock, phone and district checked against the shop) → `ask_missing`, or `show_summary` (built in code, exact totals) → `wait_for_reply`, a LangGraph **interrupt**: the thread pauses in Postgres until the next message → `confirm_check` (LLM reads yes / change / no / other) → `place_now` (creates the order, plus the payment link for Pay Now).
  - `existing_orders.py`: the `order_status` and `payment` branches, `lookup_orders → answer_orders`. Orders are found only by a phone number or order number taken from the message by pattern (Bangla digits too), or by the phone the customer ordered with in this chat. Payment questions also get a payment link for each order with money due.
  - `handoff.py`: `check_handoff` runs first on every message; while staff have the chat (an open handoff in the backend) the agent stays silent. `hand_off` is the `handoff` branch: it opens a handoff and tells the customer a person will reply. Staff give the chat back by resolving the handoff (`POST /handoffs/{uuid}/resolve` in sellops-backend).
  - `reply.py`: a plain LLM reply for `small_talk`.
- `agent/graph/turn.py`: one message, one turn. A thread paused at the summary is resumed with the message; any other starts at the router.
- `agent/router/`: the intent router, the first node for every message. Tiers in order, cheapest first:
  - `rules.py`: Bangla, Banglish and English keywords; used only when exactly one intent matches. A photo is always `product_query`.
  - `embedding.py`: compares the message's meaning with `examples.py`; used when the best intent is close enough and clearly ahead.
  - `classifier.py`: one LLM call, only when both are unsure.
  - `node.py`: runs the tiers and records `intent`, `confidence` and `router_tier` in the state. If every tier fails, the message goes to `small_talk`. While an order is being taken, small talk and payment talk go to the order ("Mirpur 10", "bkash e pay korbo").
- `agent/embeddings.py`: the embedding model for the router. OpenAI `text-embedding-3-small` by default, or a local one through `EMBEDDING_BASE_URL`.
- `agent/tools/`: the functions the agent uses to act, each a LangChain tool calling the SellOps API as the page's bot user. `page_id` and the photo URL come from the state, never from the LLM.
  - `api.py`: gets and caches the bot token, retries once (reads always; writes only when the request never left), and turns API errors into messages the LLM can act on.
  - `products.py`: `search_products`, `find_products_by_description`, `find_products_by_photo`. Results never include cost prices or exact stock.
  - `orders.py`: `get_delivery_charge`, `create_order`, `find_orders`, `create_payment_link` (a dummy link for now).
- `agent/graph/builder.py`: wires the nodes together: `START → router → <intent> → END`. Each intent branch is a plain LLM reply until its subgraph is built.

The full workflow plan, with the router and the intent subgraphs, is in the plan artifact.

## Run

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r req.txt
cp .env.example .env          # set INTERNAL_TOKEN and POSTGRES_PASSWORD
# once: the agent's databases (tables are created on startup)
docker exec projects-postgres-1 psql -U postgres -c 'CREATE DATABASE sellops_ai'
docker exec projects-postgres-1 psql -U postgres -c 'CREATE DATABASE sellops_ai_test'

.venv/bin/uvicorn agent.main:app --port 8002 --reload
.venv/bin/uvicorn gateway.main:app --port 8001 --reload
.venv/bin/pytest
```

Try it without Facebook:

```bash
curl -s localhost:8001/webhook -H 'Content-Type: application/json' -d '{
  "object": "playground",
  "entry": [{"id": "page-1", "messaging": [{"sender": {"id": "me"}, "recipient": {"id": "page-1"}, "message": {"text": "hi"}}]}]
}'
```
