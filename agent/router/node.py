"""The router node: a photo is always a product question, an unheard voice note gets "please type";
everything else goes to the LLM classifier."""

import logging

from langchain_core.language_models import BaseChatModel

from agent.graph.state import ChatState
from agent.prompts import prompt
from agent.router import classifier
from shared.messages import UNHEARD

logger = logging.getLogger(__name__)


def make_router(llm: BaseChatModel):
    def router(state: ChatState):
        if state.get("image_url"):
            return decided(state, "product_query", 1.0, "photo")
        if state["messages"][-1].text == UNHEARD:
            return decided(state, "unheard", 1.0, "voice")
        try:
            intent = classifier.classify(llm, state["messages"], prompt(state["page_id"], "router.classify", classifier.SYSTEM))
            if intent:
                return decided(state, intent, None, "llm")
        except Exception:
            logger.exception("LLM classifier failed")
        # the LLM failed or gave no intent: small talk is the safe branch, it only talks
        return decided(state, "small_talk", None, "fallback")

    return router


def decided(state: ChatState, intent, confidence, tier):
    # an order is being taken: "Mirpur 10", "01711..." or "bkash e pay korbo" are its details.
    # Not when the customer just answered the summary with something else: that gets a real answer.
    if state.get("draft") and state.get("confirmation") != "OTHER" and intent in ("small_talk", "payment"):
        intent, tier = "place_order", f"{tier}, order in progress"
    # an order starts from a product the shop showed: "condom nibo" first gets a search, not the details form
    if intent == "place_order" and not state.get("products"):
        intent, tier = "product_query", f"{tier}, no product yet"
    logger.info("route %s:%s → %s (%s)", state["page_id"], state["sender_id"], intent, tier)
    return {"intent": intent, "confidence": confidence, "router_tier": tier, "confirmation": None}
