import hmac
import json
from typing import List

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse

from agent import transcript
from agent.config import settings
from gateway import agent_client, messenger, staff, voice
from shared.messages import InboundMessage

webhook_router = APIRouter(prefix="/webhook", tags=["webhook"])


@webhook_router.get("", response_class=PlainTextResponse)
def verify(
    mode: str = Query(alias="hub.mode"),
    token: str = Query(alias="hub.verify_token"),
    challenge: str = Query(alias="hub.challenge"),
):
    """Facebook calls this once when the webhook is set up in the app dashboard."""
    if mode == "subscribe" and settings.fb_verify_token and hmac.compare_digest(token, settings.fb_verify_token):
        return challenge
    raise HTTPException(status_code=403, detail="Verification failed")


async def reply_on_messenger(graph, burst: List[InboundMessage]):
    message = await voice.prepare(burst)
    message = message.model_copy(update={"profile_name": await messenger.profile_name(message.sender_id)})
    if staff.paused(message.page_id, message.sender_id):
        # a person is talking to the customer: keep the messages in Conversations, but the bot stays quiet.
        # shortcut: the bot's own memory skips them; it picks the chat up from the next message after the pause
        await run_in_threadpool(transcript.record, message, [], {}, transcript.usage_of({}))
        return
    answer = await agent_client.ask(graph, message)
    for text in answer.replies:
        await messenger.send(message.sender_id, text)
    for photo in answer.photos:
        await messenger.send(message.sender_id, image_url=photo["url"])


@webhook_router.post("")
async def receive(request: Request, background_tasks: BackgroundTasks):
    """
    One webhook, two callers, same payload format:
    - Facebook ("object": "page"): signed; answered at once, replies go out through the Send API.
    - The playground ("object": "playground"): unsigned, dev only; replies and how the agent
      routed each message come back in the response.
    """
    body = await request.body()
    try:
        payload = json.loads(body)
    except ValueError:
        raise HTTPException(status_code=400, detail="Body is not JSON")
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Body must be a JSON object")

    if payload.get("object") == "playground":
        if not settings.playground_enabled:
            raise HTTPException(status_code=404, detail="Not found")
        replies, photos, debug = [], [], []
        # the messages of one request are one burst per customer, answered together like on Messenger
        bursts = {}
        for message in messenger.parse(payload, "playground"):
            bursts.setdefault((message.page_id, message.sender_id), []).append(message)
        for key, burst in bursts.items():
            async with request.app.state.batcher.turn(key):
                answer = await agent_client.ask(request.app.state.graph, await voice.prepare(burst))
            replies += answer.replies
            photos += [p["url"] for p in answer.photos]
            debug.append(answer.debug)
        return {"replies": replies, "photos": photos, "debug": debug}

    if not messenger.valid_signature(body, request.headers.get("X-Hub-Signature-256")):
        raise HTTPException(status_code=403, detail="Invalid signature")
    if payload.get("object") == "page":
        for page_id, customer_id in messenger.staff_replies(payload):
            staff.replied(page_id, customer_id)
        # Facebook retries if we take more than a few seconds: queue the message and answer at once
        for message in messenger.parse(payload, "messenger"):
            if request.app.state.batcher.add(message) and not staff.paused(message.page_id, message.sender_id):
                background_tasks.add_task(messenger.show_typing, message.sender_id)
    return {"status": "received"}
