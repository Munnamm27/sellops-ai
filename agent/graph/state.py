from typing import Annotated, Optional, TypedDict

from langgraph.graph.message import add_messages


class ChatState(TypedDict):
    """Everything the graph knows about one conversation. Fields are added as the nodes need them."""

    messages: Annotated[list, add_messages]
    page_id: str
    sender_id: str
    image_url: Optional[str]

    # set by the router for the latest message
    intent: Optional[str]
    confidence: Optional[float]
    router_tier: Optional[str]  # rules, embedding, llm or fallback

    # set by find_products; kept for follow-up questions and for the order
    products: Optional[list]
    product_search: Optional[str]  # how it searched, or why it failed
