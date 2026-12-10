import os

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda

# set before the services import their settings; env vars win over .env
os.environ.update(
    INTERNAL_TOKEN="test-internal-token-0123456789",
    FB_VERIFY_TOKEN="verify-me",
    FB_APP_SECRET="app-secret",
    FB_PAGE_TOKEN="",
    PLAYGROUND_ENABLED="true",
    # same Postgres server as dev (password from .env), separate database
    POSTGRES_DB="sellops_ai_test",
    DATABASE_URL="",
)


def fake_model(messages):
    # stands in for the LLM: echoes and counts the customer's messages it was given
    assert isinstance(messages[0], SystemMessage)
    turns = sum(isinstance(m, HumanMessage) for m in messages)
    return AIMessage(content=f"You said: {messages[-1].content} (message {turns} in this chat)")


@pytest.fixture(autouse=True)
def no_real_llm(monkeypatch):
    import agent.main

    monkeypatch.setattr(agent.main, "get_llm", lambda: RunnableLambda(fake_model))
