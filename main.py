"""SellOps AI: one FastAPI app. gateway/ takes messages from each channel, agent/ answers them."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agent.config import settings
from agent.embeddings import get_embedder
from agent.graph.builder import build_graph
from agent.graph.checkpointer import postgres_checkpointer
from agent.llm import get_llm
from agent.router.embedding import EmbeddingMatcher
from gateway.webhook import webhook_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    with postgres_checkpointer() as checkpointer:
        matcher = EmbeddingMatcher(get_embedder(), settings.router_embedding_threshold, settings.router_embedding_margin)
        app.state.graph = build_graph(get_llm(), matcher, checkpointer)
        yield


# uvicorn only sets up its own loggers; this shows the router's decisions too
logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(name)s %(message)s")

app = FastAPI(lifespan=lifespan, title="SellOps AI", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health_check")
def health_check():
    return {"status": "ok"}


app.include_router(webhook_router)
