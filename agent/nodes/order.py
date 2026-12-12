"""The place_order branch.

extract_slots → validate_order ─┬─ something missing → ask_missing (also answers questions from the FAQ) → END
                                └─ complete → show_summary → wait_for_reply (interrupt) → confirm_check
confirm_check: yes → place_now · change → extract_slots · no → drop_order · anything else → router

The LLM only fills the form and reads the customer's answer. Prices, stock and the delivery charge
come from the API, the summary is built in code, and nothing is ordered without a clear yes.
"""

import json
import re
from datetime import date
from decimal import Decimal
from typing import List, Literal, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field, ValidationError

from agent.graph.state import ChatState
from agent.prompts import prompt as shop_prompt
from agent.nodes.products import use
from agent.tools import create_order, create_payment_link, get_delivery_charge, get_faqs, search_products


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


EXTRACT = """You extract and update order details from a shop customer's Facebook chat. Customers may write in Bangla, Banglish, or English.

Current form: {draft}
Products discussed: {products}

Update the form using all relevant conversation details. Preserve existing values unless the customer changes them. Never guess or invent information.

Return the complete updated form as valid JSON only, with these keys:
- `items`: list of objects with `product` (name), `option` (option name or null), `quantity` (number)
- `customer_name`
- `customer_phone`
- `district`: Bangladesh district name in English (e.g., Dhaka)
- `thana`
- `address`
- `payment_mode`: `"cod"` (cash on delivery), `"pay_now"` (online payment now), or `null`
- `note`: additional order instructions or details

Use `null` for any missing value. Keep JSON valid. Do not include explanations, Markdown, or text outside the JSON."""

ASK = """You are an order-taking assistant for an online shop's Facebook page.

- Always reply in modern, natural, conversational Bangla (বাংলা লিপি), regardless of the customer's language.
- Sound like a friendly young person from the shop chatting on Messenger, not a bot or a form. Use everyday spoken Bangla ("জি, আছে", "পেয়ে যাবেন", "নোট করে নিলাম"), with the English words people use anyway (order, delivery, stock, confirm).
- Use "আপনি". Keep it short. Don't start every reply the same way, and don't repeat what was already said in the chat.
- Avoid stiff, formal words (অনুগ্রহপূর্বক, নিম্নোক্ত, আপনার অনুরোধটি গৃহীত হয়েছে). At most one emoji, only where it feels natural.
- Write one short message, in this order:
  1. The products in the cart below with their prices, in one natural sentence, e.g. "Anker Soundcore R50i Earbuds (৳1,634) নোট করে নিলাম।". Only if you have not said them yet in this chat or the cart changed; skip it if the cart is empty.
  2. If the customer's latest message asks something (delivery charge, delivery time, warranty, payment and so on), answer it in one or two lines, using only the shop facts below. If the facts do not answer it, say a team member will confirm.
  3. If they just gave some of their details, acknowledge it in a few words; don't repeat the details back.
  4. Ask about this, if it is not "nothing": {missing}
- Never ask for their name, phone, address or payment: those are asked separately, right after your message.
- Keep product and option names, prices and numbers as written. Never invent or assume details."""

CONFIRM = """You classify a shop customer's reply to an order confirmation summary.

- YES: They agree to place the order (e.g., yes, ha, hae, ji, ok, thik ache, confirm, হ্যাঁ, ঠিক আছে, কনফার্ম).
- CHANGE: They want to modify the order or provide new details.
- NO: They no longer want to place the order.
- OTHER: They ask a question or say anything else.

Understand Bangla, Banglish, and English, including informal expressions and context.
Answer with one word only: YES, CHANGE, NO or OTHER."""

PAYMENT = {"cod": "ক্যাশ অন ডেলিভারি", "pay_now": "অনলাইনে পেমেন্ট"}

# missing customer details and the line that asks for each, in the order they are asked
NAME, PHONE, DISTRICT, BAD_DISTRICT = "their name", "a Bangladeshi mobile number (01XXXXXXXXX)", "their district", "their district (the official name, like Dhaka or Chattogram)"
THANA, ADDRESS, PAYMENT_MODE = "their thana / area", "the full address", "cash on delivery or pay now online"
FORM = {
    NAME: "নাম:",
    PHONE: "মোবাইল নম্বর (01XXXXXXXXX):",
    DISTRICT: "জেলা:",
    BAD_DISTRICT: "জেলা (সঠিক নাম, যেমন Dhaka বা Chattogram):",
    THANA: "থানা/এলাকা:",
    ADDRESS: "সম্পূর্ণ ঠিকানা:",
    PAYMENT_MODE: "পেমেন্ট: ক্যাশ অন ডেলিভারি নাকি অনলাইনে পেমেন্ট?",
}
FORM_TITLE = "অর্ডারটি কনফার্ম করতে নিচের তথ্যগুলো দিন:"
REST_TITLE = "বাকি তথ্যগুলো দিন:"  # once the customer has given some of them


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
    missing, cart, ordered = [], [], []

    if not draft.items:
        missing.append("which product they want")
    for line in draft.items:
        found, problem, product = resolve(line, state.get("products") or [], page)
        if problem:
            missing.append(problem)
        else:
            cart.append(found)
        if product:
            ordered.append(product)

    phone = normalise_phone(draft.customer_phone)
    if not phone:
        missing.append(PHONE)
    delivery = None
    if draft.district:
        charge, error = use(get_delivery_charge, {**page, "district": draft.district})
        if error:
            missing.append(BAD_DISTRICT)
        else:
            draft.district, delivery = charge["district"], charge["delivery_charge"]
    else:
        missing.append(DISTRICT)
    for field, label in (("customer_name", NAME), ("thana", THANA), ("address", ADDRESS)):
        if not getattr(draft, field):
            missing.append(label)
    if not draft.payment_mode:
        missing.append(PAYMENT_MODE)

    draft.customer_phone = phone or draft.customer_phone
    result = {"draft": draft.model_dump(), "cart": cart, "delivery_charge": delivery, "missing": missing}
    if ordered:
        # what "eta" means next: a product question after this one asks about these, not the whole catalogue
        result["products"] = [{k: v for k, v in p.items() if k != "photo"} for p in ordered]
    return result


def ask_missing(state: ChatState, llm: BaseChatModel):
    """The LLM's message (the cart, answers to the customer's questions, a product question), then the missing details as a fixed form."""
    product_questions = [m for m in state["missing"] if m not in FORM]
    details = [line for label, line in FORM.items() if label in state["missing"]]
    prompt = shop_prompt(state["page_id"], "order.ask", ASK).format(missing="; ".join(product_questions) or "nothing")
    parts = [llm.invoke([SystemMessage(prompt + "\n\n" + shop_facts(state)), *state["messages"][-6:]]).text.strip()]
    if details:
        draft = state.get("draft") or {}
        given = any(draft.get(f) for f in ("customer_name", "customer_phone", "district", "thana", "address", "payment_mode"))
        parts.append("\n".join([REST_TITLE if given else FORM_TITLE, *details]))
    return {"messages": [AIMessage("\n\n".join(parts))]}


def show_summary(state: ChatState):
    """Built in code, the same every time: each product's price × quantity, the delivery charge, the total."""
    draft = Draft.model_validate(state["draft"])
    products = []
    for number, c in enumerate(state["cart"], 1):
        price = Decimal(c["price"])
        products += [f"{number}. {named(c)}", f"   {taka(price)} × {c['quantity']} = {taka(price * c['quantity'])}"]
    subtotal = sum((Decimal(c["price"]) * c["quantity"] for c in state["cart"]), Decimal(0))
    delivery = Decimal(state["delivery_charge"])
    text = "\n".join([
        "🧾 অর্ডার সামারি",
        "",
        *products,
        "",
        f"প্রোডাক্টের দাম: {taka(subtotal)}",
        f"ডেলিভারি চার্জ ({draft.district}): {taka(delivery)}",
        f"সর্বমোট: {taka(subtotal + delivery)}",
        "",
        f"নাম: {draft.customer_name}",
        f"মোবাইল: {draft.customer_phone}",
        f"ঠিকানা: {draft.address}, {draft.thana}, {draft.district}",
        f"পেমেন্ট: {PAYMENT[draft.payment_mode]}",
        "",
        "Confirm করছেন? বা কোনো Change লাগলে বলুন।",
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
        return {"messages": [AIMessage(f"দুঃখিত, অর্ডারটি এই মুহূর্তে নেওয়া যায়নি ({error})। আমাদের একজন প্রতিনিধি আপনাকে সাহায্য করবেন।")]}

    # placed, not yet accepted: a person checks it in SellOps and confirms
    text = [
        "✅ ধন্যবাদ! আমরা অর্ডারটি রিসিভ করেছি, আমাদের একজন প্রতিনিধি চেক করে কনফার্ম করবেন।",
        "",
        f"অর্ডার নম্বর: {order['order_number']}",
        f"সর্বমোট: {taka(Decimal(order['total']))}",
    ]
    if order.get("estimated_delivery"):
        text.append(f"আনুমানিক ডেলিভারি: {date.fromisoformat(order['estimated_delivery']):%d %B %Y}")
    if draft.payment_mode == "pay_now":
        link, link_error = use(create_payment_link, {**page, "order_number": order["order_number"]})
        text.append(f"পেমেন্ট লিংক: {link['url']}" if link else "পেমেন্ট লিংক একটু পরে পাঠানো হবে।")
    else:
        text.append("ডেলিভারির সময় ক্যাশে পেমেন্ট করবেন।")
    return {
        "messages": [AIMessage("\n".join(text))],
        "draft": None,
        "cart": None,
        "last_order": order["order_number"],
        "last_order_uuid": order["uuid"],
        "known_phone": draft.customer_phone,
    }


def drop_order(state: ChatState):
    return {"messages": [AIMessage("ঠিক আছে, অর্ডারটি বাতিল করা হলো।")], "draft": None, "cart": None}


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
    """The line's product and option in the shop, as (cart line, None, product) or (None, what to ask, product or None)."""
    wanted = line.product.lower()
    matches = [p for p in shown if wanted in p["product"].lower() or p["product"].lower() in wanted]
    if not matches:
        found, error = use(search_products, {**page, "query": line.product})
        if error:
            return None, f"{line.product} (could not check it right now)", None
        matches = found or []
    if len(matches) != 1:
        return None, f"which product they mean by {line.product!r}" if matches else f"another product: {line.product!r} was not found", None

    product = matches[0]
    options = product["options"]
    if line.option:
        options = [o for o in options if line.option.lower() in o["name"].lower()] or options
    if len(options) != 1:
        return None, f"which option of {product['product']} ({', '.join(o['name'] for o in product['options'])})", product
    option = options[0]
    if not option["in_stock"]:
        return None, f"another choice: {product['product']} ({option['name']}) is out of stock", product
    return {
        "product": product["product"],
        "option": option["name"],
        "variant_uuid": option["variant_uuid"],
        "price": option["price"],
        "quantity": line.quantity,
    }, None, product


def shop_facts(state: ChatState) -> str:
    """What ask_missing may answer from: the cart, the delivery charge once the district is known, and the shop's FAQ."""
    # shortcut: every FAQ goes to the LLM, as in the faq branch; rank them first if shops write more than ~100
    faqs, error = use(get_faqs, {"page_id": state["page_id"]})
    cart = [f"{named(c)} × {c['quantity']}: {taka(Decimal(c['price']))} each" for c in state.get("cart") or []]
    lines = ["Cart: " + ("; ".join(cart) or "empty")]
    if state.get("delivery_charge") is not None:
        lines.append(f"Delivery charge to {state['draft']['district']}: {taka(Decimal(state['delivery_charge']))}")
    lines.append("Shop FAQ: " + (json.dumps(faqs, ensure_ascii=False) if faqs is not None else f"could not be loaded ({error})"))
    return "\n".join(lines)


def named(line: dict) -> str:
    """"Smart Watch (Black)"; a product without options is just its name, not "(Default)"."""
    return line["product"] if line["option"] == "Default" else f"{line['product']} ({line['option']})"


def normalise_phone(phone: Optional[str]) -> Optional[str]:
    """01XXXXXXXXX from any of 01..., 8801..., +880 1..., with spaces or dashes."""
    digits = re.sub(r"\D", "", phone or "")
    if digits.startswith("880"):
        digits = digits[2:]
    return digits if re.fullmatch(r"01[3-9]\d{8}", digits) else None


def taka(amount: Decimal) -> str:
    return f"৳{amount:,.2f}".replace(".00", "")
