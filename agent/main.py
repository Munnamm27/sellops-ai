"""Agent service: runs one customer message through the LangGraph workflow. Only the gateway calls it."""

import hmac
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, Request
from langchain_core.messages import HumanMessage

from agent.config import settings
from agent.graph.builder import build_graph
from agent.graph.checkpointer import postgres_checkpointer, thread_id
from agent.llm import get_llm
from shared.messages import INTERNAL_TOKEN_HEADER, AgentReply, InboundMessage


@asynccontextmanager
async def lifespan(app: FastAPI):
    with postgres_checkpointer() as checkpointer:
        app.state.graph = build_graph(get_llm(), checkpointer)
        yield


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
    result = request.app.state.graph.invoke(
        {
            "messages": [HumanMessage(content=message.text or "(sent a photo)")],
            "page_id": message.page_id,
            "sender_id": message.sender_id,
            "image_url": message.image_url,
        },
        {"configurable": {"thread_id": thread_id(message.page_id, message.sender_id)}},
    )
    return AgentReply(replies=[result["messages"][-1].text])
