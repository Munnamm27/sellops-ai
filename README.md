# sellops-ai

An AI moderator for a Facebook page: it answers questions, takes orders, takes payment and shows order status. It is built with LangGraph and runs as one FastAPI app on port 8001.

## Architecture

```
Facebook Messenger ─┐
                    ├─► gateway/ ──► agent/ ──tools──► SellOps API (sellops-backend)
Bot playground ─────┘        main.py :8001
```

| Folder | Owns |
|---|---|
| `main.py` | the app: builds the graph at startup, CORS, mounts the webhook |
| `gateway/` | the channels: the webhook; Messenger formats, signatures and the Send API |
| `agent/` | the LangGraph workflow: state, router, nodes, tools; all settings in `agent/config.py` |
| `shared/` | the channel-neutral message (`InboundMessage`) and the agent's answer (`AgentReply`) |

- `gateway/webhook.py`: one `POST /webhook` for both channels. Facebook sends `"object": "page"`, which must be signed; the playground sends `"object": "playground"` and gets its replies back in the response.
- `gateway/messenger.py`: verifies the signature, parses events, and sends replies and the "typing…" signal.
- `gateway/voice.py`: voice notes (Messenger audio attachments, or the test chat's recordings) are downloaded from Messenger's hosts only and transcribed by OpenAI (`TRANSCRIBE_MODEL`, gpt-transcribe, in Bangla script), with the shop's product names as a spelling hint. The transcript replaces the voice note in the burst, so the agent sees text. One that cannot be heard is never guessed: alone, it gets a fixed "please type" reply. Conversations mark the message as voice, and the turn's cost includes the transcription (`VOICE_COST_PER_MINUTE`).
- `gateway/staff.py`: when a person replies from the Page, Facebook echoes their message to the webhook. The bot marks its own messages (`metadata`), so an unmarked echo is a person: the bot stays quiet in that chat until `STAFF_PAUSE_SECONDS` (300) after their last message. Customer messages meanwhile are saved in Conversations but not added to the bot's memory. Needs the `message_echoes` webhook field. Kept in memory: one server process only.
- `gateway/batcher.py`: customers often split one question over quick messages. Each chat's messages wait until it has been quiet for `MESSAGE_QUIET_SECONDS` (3), at most `MESSAGE_MAX_WAIT_SECONDS` (10) after the first, then go to the agent as one message, one line each. A chat never runs two turns at once; Facebook redeliveries are dropped. All messages in one playground request are one burst. Kept in memory: one server process only.
- `gateway/agent_client.py`: the only call from the gateway into the agent: runs one graph turn off the event loop. If it fails, the customer gets a fallback reply.
- `agent/graph/state.py`: the conversation state.
- `agent/graph/checkpointer.py`: persistence. LangGraph saves the state after every node in Postgres (`sellops_ai`), one thread per page and customer (`{page_id}:{sender_id}`), so a conversation survives restarts.
- `agent/llm.py`: the only place a chat model is created. OpenAI by default; set `LLM_BASE_URL` to use a local quantized model on any OpenAI-compatible server (Ollama, llama.cpp, vLLM).
- `agent/nodes/`: one file per graph branch.
  - `products.py`: the `product_query` branch, `find_products → answer_products`. It searches by photo, by name, then by description; replies only from what the shop has.
  - `order.py`: the `place_order` branch. `extract_slots` (LLM fills the form) → `validate_order` (products, stock, phone and district checked against the shop) → `ask_missing`, or `show_summary` (built in code, exact totals) → `wait_for_reply`, a LangGraph **interrupt**: the thread pauses in Postgres until the next message → `confirm_check` (LLM reads yes / change / no / other) → `place_now` (creates the order, plus the payment link for Pay Now).
  - `existing_orders.py`: the `order_status` and `payment` branches, `lookup_orders → answer_orders`. Orders are found only by a phone number or order number taken from the message by pattern (Bangla digits too), or by the phone the customer ordered with in this chat. Payment questions also get a payment link for each order with money due.
  - `reply.py`: a plain LLM reply for `small_talk`, which also takes "I want a person" and complaints: the team reads every chat in SellOps.
- `agent/graph/turn.py`: one message, one turn. A thread paused at the summary is resumed with the message; any other starts at the router. It counts the tokens of every LLM call in the turn.
- `agent/transcript.py`: saves each turn (customer message, replies, tokens and cost from `LLM_INPUT_COST_PER_1M` / `LLM_OUTPUT_COST_PER_1M`) in sellops-backend, where staff read it under Conversations. A failed save never blocks the reply.
- `agent/router/`: the intent router, the first node for every message. A photo is always `product_query`; every text message is classified by the LLM.
  - `classifier.py`: one LLM call with the shop's `router.classify` prompt. On a 105-question test set, the LLM alone scored 98% against 89% for the old keyword → embedding → LLM chain.
  - `node.py`: records `intent`, `confidence` and `router_tier` (`photo`, `llm` or `fallback`) in the state. If the LLM fails, the message goes to `small_talk`. While an order is being taken, small talk and payment talk go to the order ("Mirpur 10", "bkash e pay korbo").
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
cp .env.example .env          # set POSTGRES_PASSWORD, BOT_SERVICE_SECRET and LLM_API_KEY
# once: the agent's databases (tables are created on startup)
docker exec projects-postgres-1 psql -U postgres -c 'CREATE DATABASE sellops_ai'
docker exec projects-postgres-1 psql -U postgres -c 'CREATE DATABASE sellops_ai_test'

.venv/bin/uvicorn main:app --port 8001 --reload
.venv/bin/pytest
```

Or with Docker: `docker compose up -d --build`. Postgres and sellops-backend are reached on the host (`host.docker.internal`, backend on port 5000); the gateway is published on port 5001, and the `sellops_ai` database is created on start. Run a single worker: the message batcher lives in the process's memory.

Try it without Facebook:

```bash
curl -s localhost:8001/webhook -H 'Content-Type: application/json' -d '{
  "object": "playground",
  "entry": [{"id": "page-1", "messaging": [{"sender": {"id": "me"}, "recipient": {"id": "page-1"}, "message": {"text": "hi"}}]}]
}'
```
