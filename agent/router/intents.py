"""The intents the router can choose. Each one is a branch in the graph."""

from typing import Literal, get_args

Intent = Literal["product_query", "place_order", "order_status", "payment", "handoff", "faq", "small_talk"]
INTENTS = get_args(Intent)

DESCRIPTIONS = {
    "product_query": "asks about products: price, stock, size, colour, or sends a product photo",
    "place_order": "wants to buy or order something, or gives order details",
    "order_status": "asks where an existing order is or when it will arrive",
    "payment": "asks how to pay, how much to pay, or says they paid",
    "handoff": "wants a human, complains, or asks for a refund",
    "faq": "asks about the shop itself: delivery time or areas, return or warranty policy, shop location, opening hours",
    "small_talk": "greetings, thanks, or anything else",
}
