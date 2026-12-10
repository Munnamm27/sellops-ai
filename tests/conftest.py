import os

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda

# set before the services import their settings; env vars win over .env
os.environ.update(
    INTERNAL_TOKEN="test-internal-token-0123456789",
    FB_VERIFY_TOKEN="verify-me",
    FB_APP_SECRET="app-secret",
    FB_PAGE_TOKEN="",
    PLAYGROUND_ENABLED="true",
    BOT_SERVICE_SECRET="test-bot-secret",
    SELLOPS_API_URL="http://sellops.test/api/v1",
    # same Postgres server as dev (password from .env), separate database
    POSTGRES_DB="sellops_ai_test",
    DATABASE_URL="",
)


def fake_model(messages):
    # stands in for the LLM: echoes and counts the customer's messages it was given
    assert isinstance(messages[0], SystemMessage)
    turns = sum(isinstance(m, HumanMessage) for m in messages)
    return AIMessage(content=f"You said: {messages[-1].content} (message {turns} in this chat)")


class NoMatchEmbeddings(Embeddings):
    # zero vectors: the embedding tier is never sure, so it never decides in service tests
    def embed_documents(self, texts):
        return [[0.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [0.0, 0.0]


@pytest.fixture(autouse=True)
def no_real_models(monkeypatch):
    import httpx

    import agent.main
    from agent.tools import api

    # no test reaches a real SellOps API; tests that need one use the fake in test_tools
    monkeypatch.setattr(api.api, "http", httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503))))

    monkeypatch.setattr(agent.main, "get_llm", lambda: RunnableLambda(fake_model))
    monkeypatch.setattr(agent.main, "get_embedder", NoMatchEmbeddings)
