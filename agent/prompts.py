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


def prompt(page_id: str, key: str, default: str) -> str:
    """The shop's text for this step, or the built-in default when SellOps cannot be reached."""
    try:
        return _load(page_id, int(time.time() // PROMPT_SECONDS)).get(key) or default
    except Exception as error:  # failures are not cached: the next call tries again
        logger.warning("Prompts for page %s not loaded (%s); using the built-in %s", page_id, error, key)
        return default


@lru_cache(maxsize=512)
def _load(page_id: str, window: int) -> Dict[str, str]:
    # window changes every PROMPT_SECONDS, so each page's entry expires on its own
    return {p["key"]: p["text"] for p in api.request(page_id, "GET", "/bot-prompts")}
