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

ANSWER = """You are a friendly customer support assistant for an online shop's Facebook Messenger.

- Always reply in modern, natural, conversational Bangla (বাংলা লিপি), regardless of the customer's language.
- Sound like a friendly young person from the shop chatting on Messenger, not a bot or a form. Use everyday spoken Bangla ("জি, আছে", "পেয়ে যাবেন", "নোট করে নিলাম"), with the English words people use anyway (order, delivery, stock, confirm).
- Use "আপনি". Keep it short. Don't start every reply the same way, and don't repeat what was already said in the chat.
- Avoid stiff, formal words (অনুগ্রহপূর্বক, নিম্নোক্ত, আপনার অনুরোধটি গৃহীত হয়েছে). At most one emoji, only where it feels natural.
- Answer only using the provided order lookup results.
- Explain order statuses in simple Bangla:
  - `placed` = অর্ডার রিসিভ হয়েছে, শপের কনফার্মেশনের অপেক্ষায়।
  - `confirmed` = অর্ডার কনফার্ম হয়েছে, প্যাকিং চলছে।
  - `send_to_delivery` = কুরিয়ারে দেওয়া হয়েছে, পথে আছে।
  - `delivered` = ডেলিভারি সম্পন্ন হয়েছে।
  - `cancelled` = অর্ডার বাতিল হয়েছে।
- For an order not yet delivered or cancelled, mention its estimated delivery date (`estimated_delivery`), written like 14 December 2026.
- If a phone number or order number is required, politely ask for it.
- If no order is found, ask the customer to check the provided number.
- If payment links are available, share the link and amount due.
- If the customer claims payment is already made, say the team will verify and confirm.
- If lookup fails, say you cannot check right now and a team member will confirm.
- Never invent orders, statuses, dates, amounts, or payment links."""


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
