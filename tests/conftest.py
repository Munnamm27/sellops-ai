import os

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda

# set before the app imports its settings; env vars win over .env
os.environ.update(
    FB_VERIFY_TOKEN="verify-me",
    FB_APP_SECRET="app-secret",
    FB_PAGE_TOKEN="",
    PLAYGROUND_ENABLED="true",
    BOT_SERVICE_SECRET="test-bot-secret",
    SELLOPS_API_URL="http://sellops.test/api/v1",
    # same Postgres server as dev (password from .env), separate database
    POSTGRES_DB="sellops_ai_test",
    DATABASE_URL="",
    # bursts are answered at once in tests; test_batcher covers the waiting
    MESSAGE_QUIET_SECONDS="0",
)


def fake_model(messages):
    # stands in for the LLM: echoes and counts the customer's messages it was given
    assert isinstance(messages[0], SystemMessage)
    if messages[0].content.startswith("Classify"):
        return AIMessage(content="small_talk")
    turns = sum(isinstance(m, HumanMessage) for m in messages)
    return AIMessage(content=f"You said: {messages[-1].content} (message {turns} in this chat)")


@pytest.fixture(autouse=True)
def no_real_models(monkeypatch):
    import httpx

    import main
    from agent import prompts
    from agent.tools import api
    from gateway import voice

    # no test reaches a real SellOps API; tests that need one use the fake in test_tools
    monkeypatch.setattr(api.api, "http", httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503))))
    # nor Facebook, even with a real FB_PAGE_TOKEN in .env
    from agent.config import settings
    from gateway import messenger

    monkeypatch.setattr(settings, "fb_page_token", None)
    messenger._profile_names.clear()
    from gateway import staff

    staff._until.clear()

    prompts._load.cache_clear()
    prompts._down_until.clear()
    voice._names.cache_clear()
    monkeypatch.setattr(main, "get_llm", lambda: RunnableLambda(fake_model))
