"""What the gateway hands the agent, and what it gets back. Channel-neutral."""

from typing import List, Literal, Optional

from pydantic import BaseModel


# the text of a voice note that could not be transcribed; a turn with nothing else gets a fixed "please type" reply
UNHEARD = "(a voice message that could not be heard)"


class InboundMessage(BaseModel):
    """One customer message, in the same shape whichever channel it came from."""

    channel: Literal["messenger", "playground"]
    page_id: str
    sender_id: str
    text: Optional[str] = None
    image_url: Optional[str] = None
    message_id: Optional[str] = None  # Facebook's "mid": the same id twice is a redelivery
    audio_url: Optional[str] = None  # a voice note, until gateway.voice turns it into text
    voice: bool = False  # text is (partly) the transcript of voice notes
    voice_seconds: float = 0.0  # how much audio was transcribed, for the turn's cost
    profile_name: Optional[str] = None  # the name on the customer's Facebook profile (Messenger only)


class AgentReply(BaseModel):
    replies: List[str]  # empty when the agent stays silent
    photos: List[dict] = []  # product photos sent after the replies: {"image": stored name, "url": link}
    # how the graph handled the message (intent, router tier, waiting for a yes...): shown in the test chat only
    debug: Optional[dict] = None

