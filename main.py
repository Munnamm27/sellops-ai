"""SellOps AI: one FastAPI app. gateway/ takes messages from each channel, agent/ answers them."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agent.config import settings
from agent.graph.builder import build_graph
from agent.graph.checkpointer import postgres_checkpointer
from agent.llm import get_llm
from gateway.batcher import Batcher
from gateway.threads import threads_router
from gateway.webhook import reply_on_messenger, webhook_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    with postgres_checkpointer() as checkpointer:
        graph = app.state.graph = build_graph(get_llm(), checkpointer)
        app.state.batcher = Batcher(
            lambda burst: reply_on_messenger(graph, burst), settings.message_quiet_seconds, settings.message_max_wait_seconds
        )
        yield
        await app.state.batcher.drain()  # answer the bursts still waiting before the database closes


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
app.include_router(threads_router)
