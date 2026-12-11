"""One customer message → one turn of the graph.

A thread paused at an interrupt (the order summary waiting for a yes) is resumed with the message;
any other thread starts a new turn from check_handoff.
"""

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from agent import transcript
from agent.graph.checkpointer import thread_id
from shared.messages import AgentReply, InboundMessage


def run_turn(graph, message: InboundMessage) -> AgentReply:
    """The reply (none when a person has the chat), and how the graph got there, for the test chat."""
    thread = {"configurable": {"thread_id": thread_id(message.page_id, message.sender_id)}}
    usage = UsageMetadataCallbackHandler()  # counts the tokens of every LLM call in this turn
    config = {**thread, "callbacks": [usage]}
    text = message.text or "(sent a photo)"
    before = graph.get_state(thread)
    paused = bool(before.interrupts)
    if paused:
        result = graph.invoke(Command(resume={"text": text, "image_url": message.image_url}, update={"reply_photos": []}), config)
    else:
        result = graph.invoke(
            {
                "messages": [HumanMessage(content=text)],
                "page_id": message.page_id,
                "sender_id": message.sender_id,
                "image_url": message.image_url,
                "reply_photos": [],  # only a product search this turn sends photos
            },
            config,
        )

    last = result["messages"][-1]
    reply = last.text if isinstance(last, AIMessage) else None
    after = graph.get_state(thread)
    state = after.values
    replies = [reply] if reply else []
    photos = (state.get("reply_photos") or []) if reply else []
    placed = state.get("last_order_uuid") if state.get("last_order_uuid") != before.values.get("last_order_uuid") else None
    transcript.record(message, replies, state, transcript.usage_of(usage.usage_metadata), placed, photos)
    return AgentReply(
        replies=replies,
        photos=photos,
        debug={
            # router: a new turn; confirmation: the reply to an order summary; silent: a person has the chat
            "route": "silent" if reply is None else "confirmation" if paused else "router",
            "intent": state.get("intent"),
            "router_tier": state.get("router_tier"),
            "confirmation": state.get("confirmation") if paused else None,
            "waiting_for_yes": bool(after.interrupts),
            "handed_off": bool(state.get("handoff")),
            "heard": message.text if message.voice else None,  # what the voice notes were transcribed as
        },
    )
