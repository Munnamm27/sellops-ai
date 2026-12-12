"""Order tools: delivery charges, placing orders, finding them, and the payment link."""

from typing import Annotated, List, Literal, Optional

from langchain_core.tools import ToolException, tool
from langgraph.prebuilt import InjectedState
from pydantic import BaseModel, Field

from agent.config import settings
from agent.tools.api import api


class OrderLine(BaseModel):
    variant_uuid: str = Field(description="variant_uuid from a product search")
    quantity: int = Field(ge=1, le=100)


def display_number(order: dict) -> str:
    return "#" + order["uuid"][:8].upper()


def brief(order: dict) -> dict:
    return {
        "order_number": display_number(order),
        "status": order["status"],
        "placed_on": order["created_at"][:10],
        "estimated_delivery": order.get("estimated_delivery_date"),  # absent from a SellOps that predates it
        "items": [f"{i['product_name']} ({i['variant_name']}) x {i['quantity']}" for i in order["items"]],
        "delivery_to": f"{order['thana']}, {order['district']}",
        "delivery_charge": order["delivery_charge"],
        "total": order["total"],
        "payment_mode": order["payment_mode"],
        "paid": order["paid"],
        "due": order["due"],
    }


@tool
def get_delivery_charge(district: str, page_id: Annotated[str, InjectedState("page_id")]) -> dict:
    """Delivery charge for a district of Bangladesh, e.g. "Dhaka" or "Chattogram"."""
    charges = api.request(page_id, "GET", "/delivery-charges")
    match = next((d for d in charges["districts"] if d["district"].lower() == district.strip().lower()), None)
    if not match:
        raise ToolException(f"Unknown district {district!r}. Use the official district name.")
    charge = match["charge"] if match["charge"] is not None else charges["default_charge"]
    if charge is None:
        raise ToolException("The shop has not set a delivery charge for this district.")
    return {"district": match["district"], "delivery_charge": charge}


@tool
def create_order(
    customer_name: str,
    customer_phone: str,
    district: str,
    thana: str,
    address: str,
    items: List[OrderLine],
    payment_mode: Literal["cod", "pay_now"],
    page_id: Annotated[str, InjectedState("page_id")],
    note: Optional[str] = None,
) -> dict:
    """Place the order. Only after the customer has confirmed the summary.
    payment_mode: cod = cash on delivery, pay_now = pay online with a link."""
    body = {
        "customer_name": customer_name,
        "customer_phone": customer_phone,
        "district": district,
        "thana": thana,
        "address": address,
        "note": note,
        "payment_mode": payment_mode,
        "items": [line.model_dump() if isinstance(line, OrderLine) else line for line in items],
    }
    placed = api.request(page_id, "POST", "/orders", json=body)
    # the uuid links the chat to the order in Conversations
    return {**brief(placed), "uuid": placed["uuid"]}


@tool
def find_orders(
    page_id: Annotated[str, InjectedState("page_id")],
    phone: Optional[str] = None,
    order_number: Optional[str] = None,
) -> List[dict]:
    """The customer's orders, newest first, by their phone number or an order number like #2E5172B0."""
    if not phone and not order_number:
        raise ToolException("Ask the customer for their phone number or order number.")
    params = {"phone": phone} if phone else {"number": order_number}
    return [brief(o) for o in api.request(page_id, "GET", "/orders", params={**params, "limit": 5})["items"]]


@tool
def create_payment_link(order_number: str, page_id: Annotated[str, InjectedState("page_id")]) -> dict:
    """A link where the customer pays what is due on an order."""
    found = api.request(page_id, "GET", "/orders", params={"number": order_number, "limit": 1})["items"]
    if not found:
        raise ToolException(f"No order {order_number}.")
    order = found[0]
    if float(order["due"]) <= 0:
        raise ToolException(f"Order {display_number(order)} is already paid.")
    # shortcut: dummy link, no gateway yet; replace with the gateway's checkout URL when there is one
    return {
        "order_number": display_number(order),
        "amount": order["due"],
        "url": f"{settings.payment_link_base}/{order['uuid']}",
    }

