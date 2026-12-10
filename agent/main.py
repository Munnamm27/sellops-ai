"""Agent service: runs one customer message through the LangGraph workflow. Only the gateway calls it."""

import hmac
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from langchain_core.messages import HumanMessage

from agent.config import settings
from agent.graph.builder import graph
from shared.messages import INTERNAL_TOKEN_HEADER, AgentReply, InboundMessage

app = FastAPI(title="SellOps AI agent", version="0.1.0")


@app.get("/health_check")
def health_check():
    return {"status": "ok"}


@app.post("/invoke", response_model=AgentReply)
def invoke(message: InboundMessage, token: Optional[str] = Header(None, alias=INTERNAL_TOKEN_HEADER)):
    if not token or not hmac.compare_digest(token, settings.internal_token):
        raise HTTPException(status_code=401, detail="Unknown caller")
    result = graph.invoke(
        {
            "messages": [HumanMessage(content=message.text or "(sent a photo)")],
            "page_id": message.page_id,
            "sender_id": message.sender_id,
            "image_url": message.image_url,
        }
    )
    return AgentReply(replies=[result["messages"][-1].content])
