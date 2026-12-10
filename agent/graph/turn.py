"""One customer message → one turn of the graph.

A thread paused at an interrupt (the order summary waiting for a yes) is resumed with the message;
any other thread starts a new turn from the router.
"""

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from agent.graph.checkpointer import thread_id
from shared.messages import InboundMessage


def run_turn(graph, message: InboundMessage) -> str:
    config = {"configurable": {"thread_id": thread_id(message.page_id, message.sender_id)}}
    text = message.text or "(sent a photo)"
    if graph.get_state(config).interrupts:
        result = graph.invoke(Command(resume={"text": text, "image_url": message.image_url}), config)
    else:
        result = graph.invoke(
            {
                "messages": [HumanMessage(content=text)],
                "page_id": message.page_id,
                "sender_id": message.sender_id,
                "image_url": message.image_url,
            },
            config,
        )
    return result["messages"][-1].text
