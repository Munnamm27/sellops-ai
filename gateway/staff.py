"""A person replying from the Page pauses the bot in that chat, until STAFF_PAUSE_SECONDS after their last message."""

import time
from typing import Dict, Tuple

from agent.config import settings

# shortcut: in memory, for one server process; a restart lifts every pause, which is fine for minutes-long pauses
_until: Dict[Tuple[str, str], float] = {}


def replied(page_id: str, customer_id: str) -> None:
    _until[(page_id, customer_id)] = time.monotonic() + settings.staff_pause_seconds


def paused(page_id: str, customer_id: str) -> bool:
    until = _until.get((page_id, customer_id))
    if until is not None and until <= time.monotonic():
        del _until[(page_id, customer_id)]
        return False
    return until is not None
