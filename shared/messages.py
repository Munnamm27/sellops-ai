"""The contract between the gateway and the agent. Both services import it."""

from typing import List, Literal, Optional

from pydantic import BaseModel


class InboundMessage(BaseModel):
    """One customer message, in the same shape whichever channel it came from."""

    channel: Literal["messenger", "playground"]
    page_id: str
    sender_id: str
    text: Optional[str] = None
    image_url: Optional[str] = None


class AgentReply(BaseModel):
    replies: List[str]


# header the gateway sends so only it can call the agent
INTERNAL_TOKEN_HEADER = "X-Internal-Token"
