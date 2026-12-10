"""The gateway's only link to the agent: one graph run per message."""

import logging

from fastapi.concurrency import run_in_threadpool

from agent.graph.turn import run_turn
from shared.messages import AgentReply, InboundMessage

logger = logging.getLogger(__name__)

FALLBACK = "Sorry, I couldn't process that right now. Please try again in a moment."


async def ask(graph, message: InboundMessage) -> AgentReply:
    try:
        # the graph is synchronous (LLM and API calls block); keep it off the event loop
        return await run_in_threadpool(run_turn, graph, message)
    except Exception:
        # the customer still gets an answer when the LLM, database or API fails
        logger.exception("Agent failed for %s", message.sender_id)
        return AgentReply(replies=[FALLBACK])
