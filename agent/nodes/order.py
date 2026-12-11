"""The place_order branch.

extract_slots → validate_order ─┬─ something missing → ask_missing → END (next message comes back here)
                                └─ complete → show_summary → wait_for_reply (interrupt) → confirm_check
confirm_check: yes → place_now · change → extract_slots · no → drop_order · anything else → router

The LLM only fills the form and reads the customer's answer. Prices, stock and the delivery charge
come from the API, the summary is built in code, and nothing is ordered without a clear yes.
"""

import json
import re
from decimal import Decimal
from typing import List, Literal, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field, ValidationError

from agent.graph.state import ChatState
from agent.prompts import prompt as shop_prompt
from agent.nodes.products import use
from agent.tools import create_order, create_payment_link, get_delivery_charge, search_products


class Line(BaseModel):
    product: str
    option: Optional[str] = None
    quantity: int = Field(default=1, ge=1, le=100)


class Draft(BaseModel):
    """The order form the conversation fills in."""

    items: List[Line] = []
    customer_name: Optional[str] = None
    customer_phone: Optional[str] = None
    district: Optional[str] = None
    thana: Optional[str] = None
    address: Optional[str] = None
    payment_mode: Optional[Literal["cod", "pay_now"]] = None
    note: Optional[str] = None


EXTRACT = """You fill in an order form from a chat with a shop customer, who writes Bangla, Banglish or English.
Current form: {draft}
Products already discussed: {products}
Update the form with anything new in the conversation and return the whole form as JSON only, with keys:
items (a list of {{"product": name, "option": option name or null, "quantity": number}}),
customer_name, customer_phone, district (a district of Bangladesh in English, like Dhaka), thana, address,
payment_mode ("cod" for cash on delivery, "pay_now" to pay online now, null if not said), note.
Write null for anything not given. Keep existing values unless the customer changed them. Never guess."""

ASK = """You are the assistant on an online shop's Facebook page, taking an order.
Reply in the customer's language, the way they wrote it: Bangla, Banglish or English. Keep it short.
Ask for these, all in one message: {missing}"""

CONFIRM = """A shop customer was shown an order summary and asked to confirm it. Read their reply.
Answer with one word:
YES if they agree to place the order (yes, ha, hae, ji, ok, thik ache, confirm, হ্যাঁ, ঠিক আছে...),
CHANGE if they want to change something or give new details,
NO if they do not want the order any more,
OTHER if they ask or say something else."""

PAYMENT = {"cod": "Cash on delivery", "pay_now": "Pay now online"}


# ----- nodes -----

def extract_slots(state: ChatState, llm: BaseChatModel):
    draft = Draft.model_validate(state.get("draft") or {})
    known = [{"product": p["product"], "options": [o["name"] for o in p["options"]]} for p in state.get("products") or []]
    prompt = shop_prompt(state["page_id"], "order.extract", EXTRACT).format(draft=draft.model_dump_json(), products=json.dumps(known, ensure_ascii=False))
    answer = llm.invoke([SystemMessage(prompt), *state["messages"][-10:]]).text
    return {"draft": merge(draft, parse_form(answer)).model_dump()}


def validate_order(state: ChatState):
    """Checks the form against the shop: real products and options in stock, a valid phone, a known district."""
    draft = Draft.model_validate(state.get("draft") or {})
    page = {"page_id": state["page_id"]}
    missing, cart = [], []

    if not draft.items:
        missing.append("which product they want")
    for line in draft.items:
        found, problem = resolve(line, state.get("products") or [], page)
        if problem:
            missing.append(problem)
        else:
            cart.append(found)

    phone = normalise_phone(draft.customer_phone)
    if not phone:
        missing.append("a Bangladeshi mobile number (01XXXXXXXXX)")
    delivery = None
    if draft.district:
        charge, error = use(get_delivery_charge, {**page, "district": draft.district})
        if error:
            missing.append("their district (the official name, like Dhaka or Chattogram)")
        else:
            draft.district, delivery = charge["district"], charge["delivery_charge"]
    else:
        missing.append("their district")
    for field, label in (("customer_name", "their name"), ("thana", "their thana / area"), ("address", "the full address")):
        if not getattr(draft, field):
            missing.append(label)
    if not draft.payment_mode:
        missing.append("cash on delivery or pay now online")

    draft.customer_phone = phone or draft.customer_phone
    return {"draft": draft.model_dump(), "cart": cart, "delivery_charge": delivery, "missing": missing}


def ask_missing(state: ChatState, llm: BaseChatModel):
    answer = llm.invoke([SystemMessage(shop_prompt(state["page_id"], "order.ask", ASK).format(missing="; ".join(state["missing"]))), *state["messages"][-6:]])
    return {"messages": [answer]}


def show_summary(state: ChatState):
    draft = Draft.model_validate(state["draft"])
    lines = [f"• {c['product']} ({c['option']}) x {c['quantity']} = {taka(Decimal(c['price']) * c['quantity'])}" for c in state["cart"]]
    subtotal = sum((Decimal(c["price"]) * c["quantity"] for c in state["cart"]), Decimal(0))
    delivery = Decimal(state["delivery_charge"])
    text = "\n".join([
        "Order summary / অর্ডারের বিবরণ:",
        *lines,
        f"Delivery ({draft.district}): {taka(delivery)}",
        f"Total: {taka(subtotal + delivery)}",
        f"Payment: {PAYMENT[draft.payment_mode]}",
        f"{draft.customer_name}, {draft.customer_phone}",
        f"{draft.address}, {draft.thana}, {draft.district}",
        "",
        "Reply YES to confirm, or tell me what to change. / কনফার্ম করতে YES লিখুন।",
    ])
    return {"messages": [AIMessage(text)]}


def wait_for_reply(state: ChatState):
    # the graph stops here and is saved; the customer's next message resumes it (see agent/graph/turn.py)
    reply = interrupt("awaiting order confirmation")
    return {"messages": [HumanMessage(reply["text"])], "image_url": reply.get("image_url")}


def confirm_check(state: ChatState, llm: BaseChatModel):
    answer = llm.invoke([SystemMessage(shop_prompt(state["page_id"], "order.confirm", CONFIRM)), *state["messages"][-3:]]).text.upper()
    decision = next((word for word in ("YES", "CHANGE", "NO", "OTHER") if word in answer), "OTHER")
    return {"confirmation": decision}


def place_now(state: ChatState):
    draft = Draft.model_validate(state["draft"])
    page = {"page_id": state["page_id"]}
    order, error = use(create_order, {
        **page,
        **draft.model_dump(exclude={"items"}),
        "items": [{"variant_uuid": c["variant_uuid"], "quantity": c["quantity"]} for c in state["cart"]],
    })
    if error:
        # the draft stays, so the customer can fix it or a person can take over
        return {"messages": [AIMessage(f"Sorry, the order could not be placed: {error}\nA team member will help you.")]}

    text = [f"✅ Order placed! Your order number is {order['order_number']}.", f"Total: {taka(Decimal(order['total']))}"]
    if draft.payment_mode == "pay_now":
        link, link_error = use(create_payment_link, {**page, "order_number": order["order_number"]})
        text.append(f"Pay here: {link['url']}" if link else "We will send you the payment link shortly.")
    else:
        text.append("Please pay in cash when it is delivered.")
    text.append("ধন্যবাদ! / Thank you!")
    return {
        "messages": [AIMessage("\n".join(text))],
        "draft": None,
        "cart": None,
        "last_order": order["order_number"],
        "last_order_uuid": order["uuid"],
        "known_phone": draft.customer_phone,
    }


def drop_order(state: ChatState):
    return {"messages": [AIMessage("Okay, I've cancelled this order. / ঠিক আছে, অর্ডারটি বাতিল করা হলো।")], "draft": None, "cart": None}


# ----- edges -----

def after_validate(state: ChatState) -> str:
    return "ask_missing" if state["missing"] else "show_summary"


def after_confirm(state: ChatState) -> str:
    return {"YES": "place_now", "CHANGE": "extract_slots", "NO": "drop_order"}.get(state["confirmation"], "router")


# ----- helpers -----

def parse_form(text: str) -> Optional[Draft]:
    """The first {...} in the answer; small local models often wrap JSON in prose."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        return Draft.model_validate(json.loads(text[start : end + 1]))
    except (ValueError, ValidationError):
        return None


def merge(current: Draft, new: Optional[Draft]) -> Draft:
    """New values win; a field the LLM left empty keeps what the customer said before."""
    if not new:
        return current
    merged = current.model_dump()
    merged.update({k: v for k, v in new.model_dump().items() if v not in (None, [], "")})
    return Draft.model_validate(merged)


def resolve(line: Line, shown: list, page: dict):
    """The line's product and option in the shop, as (cart line, None) or (None, what to ask)."""
    wanted = line.product.lower()
    matches = [p for p in shown if wanted in p["product"].lower() or p["product"].lower() in wanted]
    if not matches:
        found, error = use(search_products, {**page, "query": line.product})
        if error:
            return None, f"{line.product} (could not check it right now)"
        matches = found or []
    if len(matches) != 1:
        return None, f"which product they mean by {line.product!r}" if matches else f"another product: {line.product!r} was not found"

    product = matches[0]
    options = product["options"]
    if line.option:
        options = [o for o in options if line.option.lower() in o["name"].lower()] or options
    if len(options) != 1:
        return None, f"which option of {product['product']} ({', '.join(o['name'] for o in product['options'])})"
    option = options[0]
    if not option["in_stock"]:
        return None, f"another choice: {product['product']} ({option['name']}) is out of stock"
    return {
        "product": product["product"],
        "option": option["name"],
        "variant_uuid": option["variant_uuid"],
        "price": option["price"],
        "quantity": line.quantity,
    }, None


def normalise_phone(phone: Optional[str]) -> Optional[str]:
    """01XXXXXXXXX from any of 01..., 8801..., +880 1..., with spaces or dashes."""
    digits = re.sub(r"\D", "", phone or "")
    if digits.startswith("880"):
        digits = digits[2:]
    return digits if re.fullmatch(r"01[3-9]\d{8}", digits) else None


def taka(amount: Decimal) -> str:
    return f"৳{amount:,.2f}".replace(".00", "")
