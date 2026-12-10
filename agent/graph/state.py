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
    reply_photos: Optional[list]  # photos of the products just found, sent after this turn's reply

    # the order being taken (place_order branch); cleared once placed or dropped
    draft: Optional[dict]  # the form the conversation fills in: items, customer details, payment mode
    cart: Optional[list]  # draft items checked against the shop: variant, option, price
    delivery_charge: Optional[str]
    missing: Optional[list]  # what to ask the customer next
    confirmation: Optional[str]  # YES, CHANGE, NO or OTHER, read from the reply to the summary
    last_order: Optional[str]  # order number of the last order placed in this chat
    last_order_uuid: Optional[str]  # the same order's uuid; a new one means this turn placed it

    # order_status and payment branches
    known_phone: Optional[str]  # the customer's own number, from their order or a lookup that found orders
    orders: Optional[list]
    payment_links: Optional[list]
    order_lookup: Optional[str]  # how the orders were found, or what is needed / what failed

    # true while a staff member has the chat; the agent stays silent
    handoff: Optional[bool]
