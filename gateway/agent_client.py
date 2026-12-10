"""The gateway's only link to the agent service: one HTTP call per message."""

import logging
from typing import List

import httpx

from gateway.config import settings
from shared.messages import INTERNAL_TOKEN_HEADER, AgentReply, InboundMessage

logger = logging.getLogger(__name__)

FALLBACK = "Sorry, I couldn't process that right now. Please try again in a moment."


async def ask(message: InboundMessage) -> List[str]:
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                f"{settings.agent_url}/invoke",
                json=message.model_dump(),
                headers={INTERNAL_TOKEN_HEADER: settings.internal_token},
            )
            response.raise_for_status()
            return AgentReply.model_validate(response.json()).replies
    except (httpx.HTTPError, ValueError):
        # the customer still gets an answer when the agent is down
        logger.exception("Agent call failed for %s", message.sender_id)
        return [FALLBACK]
