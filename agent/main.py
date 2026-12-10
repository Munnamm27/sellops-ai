"""Agent service: runs one customer message through the LangGraph workflow. Only the gateway calls it."""

import hmac
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, Request

from agent.config import settings
from agent.embeddings import get_embedder
from agent.graph.builder import build_graph
from agent.graph.checkpointer import postgres_checkpointer
from agent.graph.turn import run_turn
from agent.llm import get_llm
from agent.router.embedding import EmbeddingMatcher
from shared.messages import INTERNAL_TOKEN_HEADER, AgentReply, InboundMessage


@asynccontextmanager
async def lifespan(app: FastAPI):
    with postgres_checkpointer() as checkpointer:
        matcher = EmbeddingMatcher(
            get_embedder(), settings.router_embedding_threshold, settings.router_embedding_margin
        )
        app.state.graph = build_graph(get_llm(), matcher, checkpointer)
        yield


# uvicorn only sets up its own loggers; this shows the router's decisions too
logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(name)s %(message)s")

app = FastAPI(lifespan=lifespan, title="SellOps AI agent", version="0.1.0")


@app.get("/health_check")
def health_check():
    return {"status": "ok"}


@app.post("/invoke", response_model=AgentReply)
def invoke(
    message: InboundMessage,
    request: Request,
    token: Optional[str] = Header(None, alias=INTERNAL_TOKEN_HEADER),
):
    if not token or not hmac.compare_digest(token, settings.internal_token):
        raise HTTPException(status_code=401, detail="Unknown caller")
    reply = run_turn(request.app.state.graph, message)
    return AgentReply(replies=[reply] if reply else [])
