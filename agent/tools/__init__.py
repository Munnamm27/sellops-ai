"""Tools the agent's nodes call. Each one calls the SellOps API as the page's bot user.

page_id (and image_url) come from the conversation state, never from the LLM,
so a customer cannot point a tool at another shop.
"""

from agent.tools.faqs import get_faqs
from agent.tools.handoff import handoff_is_open, request_human
from agent.tools.orders import create_order, create_payment_link, find_orders, get_delivery_charge
from agent.tools.products import find_products_by_description, find_products_by_photo, search_products

TOOLS = [
    search_products,
    find_products_by_description,
    find_products_by_photo,
    get_delivery_charge,
    create_order,
    find_orders,
    create_payment_link,
    request_human,
    handoff_is_open,
    get_faqs,
]

for _tool in TOOLS:
    # a failure goes back to the LLM as a message it can act on, instead of crashing the turn
    _tool.handle_tool_error = True
