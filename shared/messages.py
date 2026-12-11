"""What the gateway hands the agent, and what it gets back. Channel-neutral."""

from typing import List, Literal, Optional

from pydantic import BaseModel


class InboundMessage(BaseModel):
    """One customer message, in the same shape whichever channel it came from."""

    channel: Literal["messenger", "playground"]
    page_id: str
    sender_id: str
    text: Optional[str] = None
    image_url: Optional[str] = None
    message_id: Optional[str] = None  # Facebook's "mid": the same id twice is a redelivery


class AgentReply(BaseModel):
    replies: List[str]  # empty when the agent stays silent
    photos: List[dict] = []  # product photos sent after the replies: {"image": stored name, "url": link}
    # how the graph handled the message (intent, router tier, waiting for a yes...): shown in the test chat only
    debug: Optional[dict] = None

