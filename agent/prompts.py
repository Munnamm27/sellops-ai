"""Each shop's system prompts, from the bot_prompts table through the SellOps API.
Kept in an LRU cache, so a chat turn does not fetch them again for every LLM call."""

import logging
import time
from functools import lru_cache
from typing import Dict

from agent.tools.api import api

logger = logging.getLogger(__name__)

# a prompt changed in SellOps reaches the agent within this many seconds
PROMPT_SECONDS = 300
# after a failed fetch, the built-in prompts are used this long before SellOps is asked again
RETRY_SECONDS = 30
_down_until: Dict[str, float] = {}


def prompt(page_id: str, key: str, default: str) -> str:
    """The shop's text for this step, or the built-in default when SellOps cannot be reached."""
    now = time.time()
    if now < _down_until.get(page_id, 0):
        return default
    try:
        return _load(page_id, int(now // PROMPT_SECONDS)).get(key) or default
    except Exception as error:
        # not in the LRU: the next window retries. Until then every step of the turn skips the slow failing call
        _down_until[page_id] = now + RETRY_SECONDS
        logger.warning("Prompts for page %s not loaded (%s); using the built-in ones for %ss", page_id, error, RETRY_SECONDS)
        return default


@lru_cache(maxsize=512)
def _load(page_id: str, window: int) -> Dict[str, str]:
    # window changes every PROMPT_SECONDS, so each page's entry expires on its own
    return {p["key"]: p["text"] for p in api.request(page_id, "GET", "/bot-prompts")}
