"""The order_status and payment branches: lookup_orders → answer_orders.

Orders are found only by the customer's phone number or an order number, taken from the message
by pattern (no LLM), or by the phone they ordered with in this chat. The answer shows status,
items and money, never another customer's name, phone or full address.
"""

import json
import re
from decimal import Decimal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage

from agent.graph.state import ChatState
from agent.prompts import prompt
from agent.nodes.order import normalise_phone
from agent.nodes.products import use
from agent.nodes.reply import HISTORY
from agent.tools import create_payment_link, find_orders

BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
PHONE = re.compile(r"\+?[\d][\d\s-]{9,16}\d")
# "#2E5172B0", or 8 hex characters with a letter in them, so a plain number is not taken for one
ORDER_NUMBER = re.compile(r"#([0-9a-f]{8})\b|\b(?=[0-9a-f]*[a-f])([0-9a-f]{8})\b", re.IGNORECASE)
MAX_LINKS = 2

ANSWER = """You are the assistant on an online shop's Facebook page.
Reply in the customer's language, the way they wrote it: Bangla, Banglish or English. Keep it short, like a chat message.
Answer only from the lookup result below. Amounts are in Taka (৳).
Statuses: placed = received, waiting for the shop to confirm; confirmed = confirmed and being packed;
send_to_delivery = with the courier, on the way; delivered = delivered; cancelled = cancelled.
If the result says a phone number or order number is needed, ask for one.
If no orders were found, say so and ask them to check the number.
If there are payment links, give the link and the amount due.
If they say they already paid, say the shop will check the payment and confirm.
If the lookup failed, say you cannot check right now and a team member will confirm.
Never invent orders, dates, amounts or links."""


def lookup_orders(state: ChatState):
    text = state["messages"][-1].text.translate(BANGLA_DIGITS)
    page = {"page_id": state["page_id"]}

    number = next((a or b for a, b in ORDER_NUMBER.findall(text)), None)
    phone = next((p for p in map(normalise_phone, PHONE.findall(text)) if p), None) or state.get("known_phone")
    if not number and not phone:
        return {"orders": [], "payment_links": [], "order_lookup": "need the customer's phone number or order number"}

    args = {**page, "order_number": "#" + number} if number else {**page, "phone": phone}
    orders, error = use(find_orders, args)
    if error:
        return {"orders": [], "payment_links": [], "order_lookup": error}

    # payment_links always reset, so links from an earlier question never reappear
    update = {"orders": orders, "payment_links": [], "order_lookup": f"by {'order number' if number else 'phone'}"}
    if orders and not number:
        update["known_phone"] = phone  # their own number: later questions need not repeat it

    if state.get("intent") == "payment":
        due = [o for o in orders if o["status"] != "cancelled" and Decimal(o["due"]) > 0][:MAX_LINKS]
        links = [use(create_payment_link, {**page, "order_number": o["order_number"]})[0] for o in due]
        update["payment_links"] = [link for link in links if link]
    return update


def answer_orders(state: ChatState, llm: BaseChatModel):
    result = {
        "orders": state.get("orders") or [],
        "payment_links": state.get("payment_links") or [],
        "lookup": state.get("order_lookup"),
    }
    facts = "Lookup result:\n" + json.dumps(result, ensure_ascii=False)
    answer = llm.invoke([SystemMessage(prompt(state["page_id"], "orders.answer", ANSWER) + "\n\n" + facts), *state["messages"][-HISTORY:]])
    return {"messages": [answer]}
