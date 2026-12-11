"""Saves every turn in the SellOps backend, so staff can read the chat and what the AI cost."""

import logging

from agent.config import settings
from agent.tools.api import api
from shared.messages import InboundMessage

logger = logging.getLogger(__name__)


def usage_of(per_model: dict) -> dict:
    """Totals the turn's LLM calls (from UsageMetadataCallbackHandler) and prices them."""
    tokens_in = sum(u.get("input_tokens", 0) for u in per_model.values())
    tokens_out = sum(u.get("output_tokens", 0) for u in per_model.values())
    cached = sum((u.get("input_token_details") or {}).get("cache_read", 0) for u in per_model.values())  # part of input_tokens
    cached_rate = settings.llm_cached_input_cost_per_1m
    if cached_rate is None:
        cached_rate = settings.llm_input_cost_per_1m
    cost = (
        (tokens_in - cached) * settings.llm_input_cost_per_1m + cached * cached_rate + tokens_out * settings.llm_output_cost_per_1m
    ) / 1_000_000
    return {
        "model": ", ".join(per_model)[:100] or None,
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "cost": round(cost, 6),
    }


def with_voice(usage: dict, message: InboundMessage) -> dict:
    """Adds the turn's transcription to its usage: billed per minute of audio."""
    if not message.voice:
        return usage
    model = ", ".join(m for m in (usage["model"], settings.transcribe_model) if m)[:100]
    cost = round(usage["cost"] + message.voice_seconds / 60 * settings.voice_cost_per_minute, 6)
    return {**usage, "model": model, "cost": cost}


def record(message: InboundMessage, replies: list, state: dict, usage: dict, order_uuid=None, photos=()):
    """Never blocks the reply: a failed save is logged and the customer still gets their answer."""
    draft = state.get("draft") or {}
    body = {
        "page_id": message.page_id,
        "sender_id": message.sender_id,
        "channel": message.channel,
        "customer": {"text": message.text, "image_url": message.image_url, "voice": message.voice},
        "replies": replies,
        "reply_images": [p["image"] for p in photos],
        "intent": state.get("intent"),
        "customer_name": draft.get("customer_name"),
        "customer_phone": state.get("known_phone") or draft.get("customer_phone"),
        "profile_name": message.profile_name,
        "usage": with_voice(usage, message),
        "order_uuid": order_uuid,  # set when this turn placed an order
    }
    try:
        api.request(message.page_id, "POST", "/conversations/turns", json=body)
    except Exception:
        logger.exception("Could not save the turn for %s", message.sender_id)
