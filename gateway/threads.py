"""Called by the SellOps backend, not customers: when staff delete a chat, the agent forgets it too."""

import hmac
from typing import Optional

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from agent.config import settings
from agent.graph.turn import forget

threads_router = APIRouter(prefix="/threads", tags=["threads"])


class Thread(BaseModel):
    page_id: str
    sender_id: str


@threads_router.post("/forget")
async def forget_thread(thread: Thread, request: Request, x_bot_secret: Optional[str] = Header(None)):
    if not settings.bot_service_secret or not x_bot_secret or not hmac.compare_digest(x_bot_secret, settings.bot_service_secret):
        raise HTTPException(status_code=401, detail="Unknown caller")
    # never in the middle of the customer's turn: that turn would write the old memory back
    async with request.app.state.batcher.turn((thread.page_id, thread.sender_id)):
        await run_in_threadpool(forget, request.app.state.graph, thread.page_id, thread.sender_id)
    return {"status": "forgotten"}
