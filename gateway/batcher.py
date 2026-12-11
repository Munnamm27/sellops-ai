"""Customers often send one thought as several quick messages ("hi" / "watch ta" / "dam koto?").

The batcher waits until a chat goes quiet, then hands the burst over to be answered as one message, and never
runs two turns of the same chat at once (they would overwrite each other's saved state).

shortcut: the waiting messages live in this process's memory; with more than one server process or
machine, move them to Redis or Postgres. A restart loses only the last few seconds of waiting messages.
"""

import asyncio
import logging
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Awaitable, Callable, Dict, List, Tuple

from shared.messages import InboundMessage

logger = logging.getLogger(__name__)

Key = Tuple[str, str]  # (page_id, sender_id)
SEEN_MAX = 5000  # remembered Facebook message ids, to drop the redeliveries Facebook sometimes makes


def merge(messages: List[InboundMessage]) -> InboundMessage:
    """One message from a burst: the texts in order, one per line, and the newest photo."""
    texts = [m.text for m in messages if m.text]
    photos = [m.image_url for m in messages if m.image_url]
    # shortcut: the agent looks at one photo per turn; the newest wins if a burst has several
    return messages[-1].model_copy(
        update={
            "text": "\n".join(texts) or None,
            "image_url": photos[-1] if photos else None,
            "voice": any(m.voice for m in messages),
            "voice_seconds": sum(m.voice_seconds for m in messages),
        }
    )


class Batcher:
    def __init__(self, handle: Callable[[List[InboundMessage]], Awaitable[None]], quiet: float, max_wait: float):
        self.handle, self.quiet, self.max_wait = handle, quiet, max_wait
        self.waiting: Dict[Key, List[InboundMessage]] = {}
        self.first_at: Dict[Key, float] = {}
        self.timers: Dict[Key, asyncio.Task] = {}
        self.locks: Dict[Key, Tuple[asyncio.Lock, int]] = {}  # lock and how many turns hold or await it
        self.tasks: set = set()  # asyncio keeps only weak references to tasks
        self.seen: OrderedDict = OrderedDict()

    def add(self, message: InboundMessage) -> bool:
        """Queues the message; True when it starts a new burst (time to show "typing…")."""
        if message.message_id:
            if message.message_id in self.seen:
                return False
            self.seen[message.message_id] = None
            if len(self.seen) > SEEN_MAX:
                self.seen.popitem(last=False)
        key = (message.page_id, message.sender_id)
        loop = asyncio.get_running_loop()
        new = key not in self.waiting
        self.waiting.setdefault(key, []).append(message)
        first = self.first_at.setdefault(key, loop.time())
        # wait for quiet, but never longer than max_wait after the burst's first message
        delay = max(0.0, min(self.quiet, first + self.max_wait - loop.time()))
        if key in self.timers:
            self.timers[key].cancel()
        self.timers[key] = self._spawn(self._flush_after(key, delay))
        return new

    @asynccontextmanager
    async def turn(self, key: Key):
        """One turn of a chat at a time; the next waits. The lock is dropped once nobody holds or awaits it."""
        lock, users = self.locks.get(key) or (asyncio.Lock(), 0)
        self.locks[key] = (lock, users + 1)
        try:
            async with lock:
                yield
        finally:
            lock, users = self.locks[key]
            if users == 1:
                del self.locks[key]
            else:
                self.locks[key] = (lock, users - 1)

    async def drain(self):
        """Waits for every queued burst to be answered (tests, shutdown)."""
        while self.tasks:
            await asyncio.gather(*list(self.tasks), return_exceptions=True)

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def _flush_after(self, key: Key, delay: float):
        await asyncio.sleep(delay)
        # no await between here and the lock: a message arriving now starts the next burst, not this one
        del self.timers[key]
        self.first_at.pop(key)
        burst = self.waiting.pop(key)
        async with self.turn(key):
            try:
                await self.handle(burst)
            except Exception:
                logger.exception("Could not answer %s", key)
