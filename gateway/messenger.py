"""Everything that knows Facebook Messenger's formats: signatures, events, Send API."""

import hashlib
import hmac
import logging
from typing import Dict, List, Optional, Tuple

import httpx

from agent.config import settings
from shared.messages import InboundMessage

logger = logging.getLogger(__name__)

SEND_API = "https://graph.facebook.com/v21.0/me/messages"


def valid_signature(body: bytes, header: Optional[str]) -> bool:
    """Facebook signs each POST with the app secret (X-Hub-Signature-256)."""
    if not settings.fb_app_secret or not header:
        return False
    expected = "sha256=" + hmac.new(settings.fb_app_secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header)


# set on every message the bot sends; Facebook echoes the Page's messages back, so an echo without it was sent by a person
BOT_MARK = "sellops-bot"


def staff_replies(payload: dict) -> List[Tuple[str, str]]:
    """(page_id, customer_id) for each message a person sent from the Page (Page inbox, Business Suite, Messenger app)."""
    replies = []
    for entry in payload.get("entry") or []:
        for event in entry.get("messaging") or []:
            message = event.get("message") or {}
            if not message.get("is_echo") or message.get("metadata") == BOT_MARK:
                continue
            page = (event.get("sender") or {}).get("id") or entry.get("id")
            customer = (event.get("recipient") or {}).get("id")
            if page and customer:
                replies.append((str(page), str(customer)))
    return replies


def parse(payload: dict, channel: str) -> List[InboundMessage]:
    """Turn a webhook payload into messages; skip echoes, receipts and other non-messages."""
    messages = []
    for entry in payload.get("entry") or []:
        for event in entry.get("messaging") or []:
            message = event.get("message") or {}
            sender = (event.get("sender") or {}).get("id")
            page = (event.get("recipient") or {}).get("id") or entry.get("id")
            # our own replies come back as echo events
            if message.get("is_echo") or not sender or not page:
                continue
            images = [
                a["payload"]["url"]
                for a in message.get("attachments") or []
                if a.get("type") == "image" and (a.get("payload") or {}).get("url")
            ]
            # voice notes arrive as audio attachments (Messenger records mp4)
            audio = [
                a["payload"]["url"]
                for a in message.get("attachments") or []
                if a.get("type") == "audio" and (a.get("payload") or {}).get("url")
            ]
            if not message.get("text") and not images and not audio:
                continue
            messages.append(
                InboundMessage(
                    channel=channel,
                    page_id=str(page),
                    sender_id=str(sender),
                    text=message.get("text"),
                    image_url=images[0] if images else None,
                    message_id=message.get("mid"),
                    audio_url=audio[0] if audio else None,
                )
            )
    return messages


GRAPH_API = "https://graph.facebook.com/v21.0"
# shortcut: in memory and never expires, one Graph call per customer per process; move to the backend if it grows large
_profile_names: Dict[str, Optional[str]] = {}


async def profile_name(sender_id: str) -> Optional[str]:
    """The customer's Facebook name, or None. Read from the Page's conversation with them: the profile
    endpoint needs a permission this token lacks, the conversation needs only pages_messaging."""
    if sender_id in _profile_names or not settings.fb_page_token:
        return _profile_names.get(sender_id)
    name = None
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(
                f"{GRAPH_API}/me/conversations",
                params={"user_id": sender_id, "platform": "messenger", "fields": "participants", "access_token": settings.fb_page_token},
            )
            response.raise_for_status()
            people = [p for c in response.json().get("data") or [] for p in (c.get("participants") or {}).get("data") or []]
            name = next((p.get("name") for p in people if p.get("id") == sender_id), None)
            name = name[:100] if name else None
    except (httpx.HTTPError, ValueError):
        logger.warning("Could not read the Facebook name of %s", sender_id)
    _profile_names[sender_id] = name  # a refusal is remembered too, so it is not asked on every message
    return name


async def show_typing(recipient_id: str) -> None:
    """Marks the customer's messages seen and shows "typing…" while the agent waits and thinks."""
    if not settings.fb_page_token:
        return
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            for action in ("mark_seen", "typing_on"):
                response = await client.post(
                    SEND_API, params={"access_token": settings.fb_page_token}, json={"recipient": {"id": recipient_id}, "sender_action": action}
                )
                response.raise_for_status()
    except httpx.HTTPError:
        logger.warning("Could not show typing to %s", recipient_id)


async def send(recipient_id: str, text: Optional[str] = None, image_url: Optional[str] = None) -> None:
    """A text, or a photo Facebook downloads from image_url."""
    if image_url:
        message = {"attachment": {"type": "image", "payload": {"url": image_url, "is_reusable": False}}}
    else:
        message = {"text": text}
    message["metadata"] = BOT_MARK  # comes back on the echo: not a person's reply
    if not settings.fb_page_token:
        logger.warning("FB_PAGE_TOKEN is not set; reply to %s dropped", recipient_id)
        return
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.post(
                SEND_API,
                params={"access_token": settings.fb_page_token},
                json={"recipient": {"id": recipient_id}, "messaging_type": "RESPONSE", "message": message},
            )
            response.raise_for_status()
    except httpx.HTTPError:
        logger.exception("Messenger Send API failed for %s", recipient_id)
