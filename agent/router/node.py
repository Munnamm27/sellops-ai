"""The router node: tries each tier in order and records which one decided."""

import logging

from langchain_core.language_models import BaseChatModel

from agent.graph.state import ChatState
from agent.prompts import prompt
from agent.router import classifier, rules
from agent.router.embedding import EmbeddingMatcher

logger = logging.getLogger(__name__)


def make_router(llm: BaseChatModel, matcher: EmbeddingMatcher):
    def router(state: ChatState):
        if state.get("image_url"):
            return decided(state, "product_query", 1.0, "rules")
        text = state["messages"][-1].text

        intent = rules.match(text)
        if intent:
            return decided(state, intent, 1.0, "rules")

        try:
            found = matcher.match(text)
            if found:
                return decided(state, found[0], found[1], "embedding")
        except Exception:
            logger.exception("Embedding tier failed; asking the LLM")

        try:
            intent = classifier.classify(llm, state["messages"], prompt(state["page_id"], "router.classify", classifier.SYSTEM))
            if intent:
                return decided(state, intent, None, "llm")
        except Exception:
            logger.exception("LLM tier failed")
        # nothing worked: small talk is the safe branch, it only talks
        return decided(state, "small_talk", None, "fallback")

    return router


def decided(state: ChatState, intent, confidence, tier):
    # an order is being taken: "Mirpur 10", "01711..." or "bkash e pay korbo" are its details.
    # Not when the customer just answered the summary with something else: that gets a real answer.
    if state.get("draft") and state.get("confirmation") != "OTHER" and intent in ("small_talk", "payment"):
        intent, tier = "place_order", f"{tier}, order in progress"
    logger.info("route %s:%s → %s (%s)", state["page_id"], state["sender_id"], intent, tier)
    return {"intent": intent, "confidence": confidence, "router_tier": tier, "confirmation": None}
