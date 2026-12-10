import hashlib
import hmac
import json
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

from agent.main import app as agent_app
from gateway import agent_client, messenger, webhook
from gateway.config import settings as gateway_settings
from gateway.main import app as gateway_app

gateway = TestClient(gateway_app)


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
def agent():
    # the context manager runs the lifespan, which opens the Postgres checkpointer
    with TestClient(agent_app) as client:
        yield client


@pytest.fixture
def agent_over_asgi(monkeypatch, agent):
    """Route the gateway's agent calls into the agent app in-process, so both services run for real."""
    real = httpx.AsyncClient

    def client(**kwargs):
        return real(transport=httpx.ASGITransport(app=agent_app), base_url=gateway_settings.agent_url, **kwargs)

    monkeypatch.setattr(agent_client.httpx, "AsyncClient", client)


def playground(text, sender):
    return {"replies": gateway.post("/webhook", json=payload(event(text, sender), object="playground")).json()["replies"]}


def test_facebook_webhook_verification():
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


def test_messenger_message_is_answered_through_the_send_api(monkeypatch, agent_over_asgi):
    sent = []

    async def fake_send(recipient, text):
        sent.append((recipient, text))

    monkeypatch.setattr(webhook.messenger, "send", fake_send)
    customer = new_customer()
    response = gateway.post("/webhook", **signed(payload(event("ami ekta watch chai", customer))))
    assert response.json() == {"status": "received"}
    assert sent == [(customer, "You said: ami ekta watch chai (message 1 in this chat)")]


def test_unsigned_or_forged_facebook_posts_are_refused():
    body = payload(event("hi"))
    assert gateway.post("/webhook", json=body).status_code == 403
    forged = signed(body)
    forged["headers"]["X-Hub-Signature-256"] = "sha256=" + "0" * 64
    assert gateway.post("/webhook", **forged).status_code == 403
    assert gateway.post("/webhook", content=b"not json").status_code == 400


def test_playground_uses_the_same_webhook_and_gets_replies_back(monkeypatch, agent_over_asgi):
    assert playground("price koto?", new_customer()) == {"replies": ["You said: price koto? (message 1 in this chat)"]}

    debug = gateway.post("/webhook", json=payload(event("Hi", new_customer()), object="playground")).json()["debug"]
    assert debug == [{"route": "router", "intent": "small_talk", "router_tier": "rules", "confirmation": None,
                      "waiting_for_yes": False, "handed_off": False}]

    monkeypatch.setattr(gateway_settings, "playground_enabled", False)
    assert gateway.post("/webhook", json=payload(event("hi"), object="playground")).status_code == 404


def test_each_customer_has_their_own_thread_that_survives_a_restart(agent_over_asgi):
    ali, rina = new_customer(), new_customer()
    playground("hi", ali)
    assert playground("watch ache?", ali) == {"replies": ["You said: watch ache? (message 2 in this chat)"]}
    assert playground("hello", rina) == {"replies": ["You said: hello (message 1 in this chat)"]}

    # a new lifespan is a fresh process as far as the graph knows: state must come from Postgres
    with TestClient(agent_app):
        assert playground("order korbo", ali) == {"replies": ["You said: order korbo (message 3 in this chat)"]}


def test_customer_gets_a_fallback_when_the_agent_is_down(monkeypatch):
    monkeypatch.setattr(gateway_settings, "agent_url", "http://127.0.0.1:9")
    response = gateway.post("/webhook", json=payload(event("hi"), object="playground"))
    assert response.json() == {"replies": [agent_client.FALLBACK], "debug": [None]}


def test_agent_only_answers_the_gateway(agent):
    body = {"channel": "playground", "page_id": "p", "sender_id": "s", "text": "hi"}
    assert agent.post("/invoke", json=body).status_code == 401
    assert agent.post("/invoke", json=body, headers={"X-Internal-Token": "nope"}).status_code == 401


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
