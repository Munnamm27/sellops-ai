import hashlib
import hmac
import json
import uuid

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, ChatResult

from agent.config import settings
from gateway import agent_client, messenger, threads, webhook
from main import app
from tests.conftest import fake_model


def new_customer():
    # the test database is shared between runs, so every test talks as a new customer
    return f"cust-{uuid.uuid4().hex[:8]}"


def event(text=None, sender="cust-1", **message):
    if text:
        message["text"] = text
    return {"sender": {"id": sender}, "recipient": {"id": "page-1"}, "message": message}


def payload(*events, object="page"):
    return {"object": object, "entry": [{"id": "page-1", "messaging": list(events)}]}


def signed(body: dict):
    raw = json.dumps(body).encode()
    sig = "sha256=" + hmac.new(b"app-secret", raw, hashlib.sha256).hexdigest()
    return {"content": raw, "headers": {"X-Hub-Signature-256": sig, "Content-Type": "application/json"}}


@pytest.fixture
def gateway():
    # the context manager runs the lifespan, which builds the graph and opens the Postgres checkpointer
    with TestClient(app) as client:
        yield client


def answered(gateway):
    """Waits until the queued Messenger messages have been answered."""
    gateway.portal.call(gateway.app.state.batcher.drain)


def playground(gateway, text, sender):
    return {"replies": gateway.post("/webhook", json=payload(event(text, sender), object="playground")).json()["replies"]}


def test_facebook_webhook_verification(gateway):
    query = {"hub.mode": "subscribe", "hub.challenge": "12345"}
    assert gateway.get("/webhook", params={**query, "hub.verify_token": "verify-me"}).text == "12345"
    assert gateway.get("/webhook", params={**query, "hub.verify_token": "wrong"}).status_code == 403


def test_parse_keeps_text_and_photos_and_skips_the_rest():
    body = payload(
        event("hello"),
        event(attachments=[{"type": "image", "payload": {"url": "https://x/p.jpg"}}]),
        event("our own reply", is_echo=True),
        {"sender": {"id": "cust-1"}, "recipient": {"id": "page-1"}, "read": {"watermark": 1}},
        event(attachments=[{"type": "sticker", "payload": {}}]),
    )
    parsed = messenger.parse(body, "messenger")
    assert [(m.text, m.image_url) for m in parsed] == [("hello", None), (None, "https://x/p.jpg")]
    assert parsed[0].page_id == "page-1" and parsed[0].sender_id == "cust-1"


def test_messenger_message_is_answered_through_the_send_api(monkeypatch, gateway):
    sent = []

    async def fake_send(recipient, text=None, image_url=None):
        sent.append((recipient, text or image_url))

    monkeypatch.setattr(webhook.messenger, "send", fake_send)
    customer = new_customer()
    response = gateway.post("/webhook", **signed(payload(event("ami ekta watch chai", customer))))
    assert response.json() == {"status": "received"}
    answered(gateway)
    assert sent == [(customer, "You said: ami ekta watch chai (message 1 in this chat)")]


def test_the_customers_facebook_name_is_asked_once_and_a_refusal_is_not_an_error(monkeypatch):
    import asyncio

    import httpx

    asked = []

    def facebook(request):
        user = request.url.params["user_id"]
        asked.append(user)
        if user == "stranger":
            return httpx.Response(400, json={"error": {"message": "missing permission"}})
        people = [{"name": "Sellops Gadgets", "id": "page-1"}, {"name": "Rahim Uddin", "id": user}]
        return httpx.Response(200, json={"data": [{"participants": {"data": people}, "id": "t_1"}]})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(messenger.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(facebook), **kw))
    monkeypatch.setattr(settings, "fb_page_token", "page-token")

    async def run():
        return [await messenger.profile_name(s) for s in ("cust-1", "cust-1", "stranger", "stranger")]

    assert asyncio.run(run()) == ["Rahim Uddin", "Rahim Uddin", None, None]
    assert asked == ["cust-1", "stranger"]  # once each


def echo(customer, text="ami dekhchi", **message):
    """The Page's own message to the customer, as Facebook echoes it back."""
    return {"sender": {"id": "page-1"}, "recipient": {"id": customer}, "message": {"is_echo": True, "text": text, **message}}


def test_only_messages_a_person_sent_from_the_page_count_as_staff_replies():
    body = payload(echo("cust-1"), echo("cust-2", metadata=messenger.BOT_MARK), event("hi", "cust-3"))
    assert messenger.staff_replies(body) == [("page-1", "cust-1")]
    assert [m.sender_id for m in messenger.parse(body, "messenger")] == ["cust-3"]  # echoes are never customer messages


def test_the_bot_marks_what_it_sends_so_its_echo_is_not_a_staff_reply(monkeypatch):
    import asyncio

    import httpx

    sent = []
    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda request: sent.append(json.loads(request.content)) or httpx.Response(200, json={}))
    monkeypatch.setattr(messenger.httpx, "AsyncClient", lambda **kw: real_client(transport=transport, **kw))
    monkeypatch.setattr(settings, "fb_page_token", "page-token")
    asyncio.run(messenger.send("cust-1", "hello"))
    asyncio.run(messenger.send("cust-1", image_url="https://x/watch.png"))
    assert [m["message"]["metadata"] for m in sent] == [messenger.BOT_MARK, messenger.BOT_MARK]


def test_a_person_replying_from_the_page_pauses_the_bot_until_5_minutes_after_their_last_message(monkeypatch, gateway):
    from agent import transcript
    from gateway import staff

    sent, saved, clock = [], [], [1000.0]

    async def fake_send(recipient, text=None, image_url=None):
        sent.append(text or image_url)

    monkeypatch.setattr(webhook.messenger, "send", fake_send)
    monkeypatch.setattr(transcript.api, "request", lambda page_id, method, path, json: saved.append(json))
    monkeypatch.setattr(staff.time, "monotonic", lambda: clock[0])
    customer = new_customer()

    gateway.post("/webhook", **signed(payload(echo(customer))))  # staff answered from the Page inbox
    gateway.post("/webhook", **signed(payload(event("accha, kobe pabo?", customer))))
    answered(gateway)
    assert sent == []  # the bot stays quiet
    assert [(t["customer"]["text"], t["replies"]) for t in saved] == [("accha, kobe pabo?", [])]  # still in Conversations

    clock[0] += 200
    gateway.post("/webhook", **signed(payload(echo(customer, "kal pathabo"))))  # another staff message: 5 minutes from now
    clock[0] += 250
    gateway.post("/webhook", **signed(payload(event("ok", customer))))
    answered(gateway)
    assert sent == []

    clock[0] += 51  # 5 minutes and a second after the last staff message
    gateway.post("/webhook", **signed(payload(event("watch ache?", customer))))
    answered(gateway)
    assert sent == ["You said: watch ache? (message 1 in this chat)"]
    # the bot's own reply echoes back marked: it does not pause the chat
    gateway.post("/webhook", **signed(payload(echo(customer, sent[0], metadata=messenger.BOT_MARK))))
    assert not staff.paused("page-1", customer)


def test_product_photos_follow_the_reply_on_messenger_and_in_the_playground(monkeypatch, gateway):
    from shared.messages import AgentReply

    async def answer(graph, message):
        return AgentReply(replies=["Ache, ৳4,500"], photos=[{"image": "a.png", "url": "https://r2/a.png"}])

    sent = []

    async def fake_send(recipient, text=None, image_url=None):
        sent.append((text, image_url))

    monkeypatch.setattr(agent_client, "ask", answer)
    monkeypatch.setattr(webhook.messenger, "send", fake_send)
    gateway.post("/webhook", **signed(payload(event("watch ache?"))))
    answered(gateway)
    assert sent == [("Ache, ৳4,500", None), (None, "https://r2/a.png")]

    shown = gateway.post("/webhook", json=payload(event("watch ache?"), object="playground")).json()
    assert (shown["replies"], shown["photos"]) == (["Ache, ৳4,500"], ["https://r2/a.png"])


def test_unsigned_or_forged_facebook_posts_are_refused(gateway):
    body = payload(event("hi"))
    assert gateway.post("/webhook", json=body).status_code == 403
    forged = signed(body)
    forged["headers"]["X-Hub-Signature-256"] = "sha256=" + "0" * 64
    assert gateway.post("/webhook", **forged).status_code == 403
    assert gateway.post("/webhook", content=b"not json").status_code == 400


def test_playground_uses_the_same_webhook_and_gets_replies_back(monkeypatch, gateway):
    assert playground(gateway, "price koto?", new_customer()) == {"replies": ["You said: price koto? (message 1 in this chat)"]}

    debug = gateway.post("/webhook", json=payload(event("Hi", new_customer()), object="playground")).json()["debug"]
    assert debug == [{"route": "router", "intent": "small_talk", "router_tier": "llm", "confirmation": None,
                      "waiting_for_yes": False, "heard": None}]

    monkeypatch.setattr(settings, "playground_enabled", False)
    assert gateway.post("/webhook", json=payload(event("hi"), object="playground")).status_code == 404


def test_each_customer_has_their_own_thread_that_survives_a_restart(gateway):
    ali, rina = new_customer(), new_customer()
    playground(gateway, "hi", ali)
    assert playground(gateway, "watch ache?", ali) == {"replies": ["You said: watch ache? (message 2 in this chat)"]}
    assert playground(gateway, "hello", rina) == {"replies": ["You said: hello (message 1 in this chat)"]}

    # a new lifespan is a fresh process as far as the graph knows: state must come from Postgres
    with TestClient(app) as restarted:
        assert playground(restarted, "order korbo", ali) == {"replies": ["You said: order korbo (message 3 in this chat)"]}


def test_the_backend_can_make_the_agent_forget_a_chat_on_postgres(monkeypatch, gateway):
    monkeypatch.setattr(settings, "bot_service_secret", "s" * 32)
    ali = new_customer()
    playground(gateway, "hi", ali)
    thread = {"page_id": "page-1", "sender_id": ali}
    assert gateway.post("/threads/forget", json=thread).status_code == 401
    assert gateway.post("/threads/forget", json=thread, headers={"X-Bot-Secret": "wrong"}).status_code == 401
    assert gateway.post("/threads/forget", json=thread, headers={"X-Bot-Secret": "s" * 32}).json() == {"status": "forgotten"}
    assert playground(gateway, "hello again", ali) == {"replies": ["You said: hello again (message 1 in this chat)"]}


def test_customer_gets_a_fallback_when_the_agent_fails(monkeypatch, gateway):
    def broken(graph, message):
        raise RuntimeError("LLM down")

    monkeypatch.setattr(agent_client, "run_turn", broken)
    response = gateway.post("/webhook", json=payload(event("hi"), object="playground"))
    assert response.json() == {"replies": [agent_client.FALLBACK], "photos": [], "debug": [None]}


def test_llm_points_at_openai_or_a_local_server(monkeypatch):
    from agent.config import settings
    from agent.llm import get_llm

    monkeypatch.setattr(settings, "llm_base_url", "")
    monkeypatch.setattr(settings, "llm_api_key", "sk-test")
    assert get_llm().openai_api_base is None

    monkeypatch.setattr(settings, "llm_base_url", "http://localhost:11434/v1")
    monkeypatch.setattr(settings, "llm_api_key", None)
    monkeypatch.setattr(settings, "llm_model", "qwen2.5:7b-instruct-q4_K_M")
    local = get_llm()
    assert (local.openai_api_base, local.model_name) == ("http://localhost:11434/v1", "qwen2.5:7b-instruct-q4_K_M")


class PricedModel(BaseChatModel):
    """The fake model, but reporting token usage the way OpenAI models do."""

    @property
    def _llm_type(self):
        return "priced-fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        reply = fake_model(messages)
        reply.usage_metadata = {"input_tokens": 1000, "output_tokens": 50, "total_tokens": 1050}
        reply.response_metadata = {"model_name": "fake-model"}
        return ChatResult(generations=[ChatGeneration(message=reply)])


def test_every_turn_is_saved_with_what_its_llm_calls_cost(monkeypatch):
    import main
    from agent import transcript

    saved = []
    monkeypatch.setattr(main, "get_llm", PricedModel)
    monkeypatch.setattr(settings, "llm_input_cost_per_1m", 0.25)
    monkeypatch.setattr(settings, "llm_output_cost_per_1m", 2.0)
    monkeypatch.setattr(transcript.api, "request", lambda page_id, method, path, json: saved.append((path, json)))

    customer = new_customer()
    with TestClient(app) as gateway:
        assert playground(gateway, "Hi", customer)["replies"]  # two LLM calls: the router, then the reply

    ((path, first),) = saved
    assert path == "/conversations/turns"
    assert first["customer"] == {"text": "Hi", "image_url": None, "voice": False} and first["channel"] == "playground"
    assert first["replies"][0].startswith("You said: Hi") and first["intent"] == "small_talk"
    assert first["profile_name"] is None  # the test chat has no Facebook profile
    # both calls of the turn are counted
    assert first["usage"] == {"model": "fake-model", "input_tokens": 2000, "output_tokens": 100, "cost": 0.0007}


def test_cached_input_is_priced_at_the_cached_rate(monkeypatch):
    from agent.transcript import usage_of

    monkeypatch.setattr(settings, "llm_input_cost_per_1m", 0.10)
    monkeypatch.setattr(settings, "llm_output_cost_per_1m", 0.50)
    monkeypatch.setattr(settings, "llm_cached_input_cost_per_1m", None)
    call = {"input_tokens": 1000, "output_tokens": 100, "input_token_details": {"cache_read": 600}}
    assert usage_of({"m": call})["cost"] == 0.00015  #400 * 0.10 + 600 * 0.10 + 100 * 0.50, per million
    monkeypatch.setattr(settings, "llm_cached_input_cost_per_1m", 0.01)
    assert usage_of({"m": call})["cost"] == 0.000096  # 400 * 0.10 + 600 * 0.01 + 100 * 0.50, per million


def test_a_failed_save_never_costs_the_customer_their_reply(gateway):
    # the autouse fixture makes the SellOps API answer 503, so the save fails
    assert playground(gateway, "Hi", new_customer())["replies"][0].startswith("You said: Hi")


def test_quick_messages_get_one_reply_on_messenger_and_in_the_playground(monkeypatch, gateway):
    sent = []

    async def fake_send(recipient, text=None, image_url=None):
        sent.append(text)

    monkeypatch.setattr(webhook.messenger, "send", fake_send)
    customer = new_customer()
    gateway.post("/webhook", **signed(payload(event("watch ta", customer, mid="m.1"))))
    gateway.post("/webhook", **signed(payload(event("watch ta", customer, mid="m.1"))))  # Facebook redelivered it
    answered(gateway)
    assert sent == ["You said: watch ta (message 1 in this chat)"]

    other = new_customer()
    burst = payload(event("hi", other), event("dam koto?", other), object="playground")
    assert gateway.post("/webhook", json=burst).json()["replies"] == ["You said: hi\ndam koto? (message 1 in this chat)"]


def test_the_backend_can_tell_a_customer_their_payment_arrived(monkeypatch, gateway):
    sent = []

    async def fake_send(recipient, text=None, image_url=None):
        sent.append((recipient, text))

    monkeypatch.setattr(settings, "bot_service_secret", "s" * 32)
    monkeypatch.setattr(threads.messenger, "send", fake_send)
    notice = {"page_id": "page-1", "sender_id": "cust-9", "text": "Payment received"}
    assert gateway.post("/threads/notify", json=notice, headers={"X-Bot-Secret": "wrong"}).status_code == 401
    assert gateway.post("/threads/notify", json=notice, headers={"X-Bot-Secret": "s" * 32}).json() == {"status": "sent"}
    assert sent == [("cust-9", "Payment received")]
