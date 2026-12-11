"""Quick messages are answered together, one turn per chat at a time."""

import asyncio

from gateway.batcher import Batcher, merge
from shared.messages import InboundMessage


def msg(text=None, sender="cust", image_url=None, mid=None):
    return InboundMessage(channel="messenger", page_id="page", sender_id=sender, text=text, image_url=image_url, message_id=mid)


class Agent:
    """Records each turn it is given, and whether two turns of a chat ever overlapped."""

    def __init__(self, seconds=0.0):
        self.seconds, self.turns, self.running, self.overlapped = seconds, [], set(), False

    async def __call__(self, burst):
        message = merge(burst)
        key = message.sender_id
        self.overlapped |= key in self.running
        self.running.add(key)
        await asyncio.sleep(self.seconds)
        self.turns.append((key, message.text, message.image_url))
        self.running.discard(key)


def run(scenario):
    asyncio.run(scenario())


def test_a_burst_is_one_turn_with_its_texts_in_order():
    async def scenario():
        agent = Agent()
        batcher = Batcher(agent, quiet=0.05, max_wait=1)
        assert batcher.add(msg("hi")) is True  # a new burst: show "typing…"
        await asyncio.sleep(0.02)
        assert batcher.add(msg("watch ta")) is False
        await asyncio.sleep(0.02)
        batcher.add(msg("dam koto?"))
        await batcher.drain()
        assert agent.turns == [("cust", "hi\nwatch ta\ndam koto?", None)]
        assert not batcher.locks and not batcher.waiting

    run(scenario)


def test_a_customer_who_keeps_typing_is_answered_after_max_wait():
    async def scenario():
        agent = Agent()
        batcher = Batcher(agent, quiet=0.05, max_wait=0.12)
        for i in range(8):  # never quiet for 0.05 s
            batcher.add(msg(f"m{i}"))
            await asyncio.sleep(0.03)
        await batcher.drain()
        assert len(agent.turns) == 2 and agent.turns[0][1].startswith("m0\nm1")
        assert "\n".join(t[1] for t in agent.turns) == "\n".join(f"m{i}" for i in range(8))  # nothing lost

    run(scenario)


def test_messages_during_a_turn_wait_for_it_and_are_not_lost():
    async def scenario():
        agent = Agent(seconds=0.1)
        batcher = Batcher(agent, quiet=0.01, max_wait=1)
        batcher.add(msg("ekta watch nibo"))
        await asyncio.sleep(0.05)  # the first turn is running now
        batcher.add(msg("na thak"))
        await batcher.drain()
        assert [t[1] for t in agent.turns] == ["ekta watch nibo", "na thak"]
        assert not agent.overlapped

    run(scenario)


def test_two_customers_do_not_wait_for_each_other():
    async def scenario():
        agent = Agent(seconds=0.05)
        batcher = Batcher(agent, quiet=0.01, max_wait=1)
        batcher.add(msg("hi", sender="a"))
        batcher.add(msg("hello", sender="b"))
        await asyncio.sleep(0.03)
        assert agent.running == {"a", "b"}  # both turns at once
        await batcher.drain()
        assert sorted(agent.turns) == [("a", "hi", None), ("b", "hello", None)]

    run(scenario)


def test_facebook_redeliveries_are_dropped():
    async def scenario():
        agent = Agent()
        batcher = Batcher(agent, quiet=0.01, max_wait=1)
        batcher.add(msg("watch ache?", mid="m.1"))
        assert batcher.add(msg("watch ache?", mid="m.1")) is False
        await batcher.drain()
        assert agent.turns == [("cust", "watch ache?", None)]

    run(scenario)


def test_merge_keeps_the_texts_and_the_newest_photo():
    burst = [msg(image_url="https://x/1.jpg"), msg("eta ache?"), msg(image_url="https://x/2.jpg")]
    assert (merge(burst).text, merge(burst).image_url) == ("eta ache?", "https://x/2.jpg")
    assert merge([msg(image_url="https://x/1.jpg")]).text is None
