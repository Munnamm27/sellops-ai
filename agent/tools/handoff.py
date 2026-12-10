"""Handoff tools: pass a chat to a person, and check whether a person still has it."""

from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from agent.tools.api import api


@tool
def request_human(
    reason: str,
    page_id: Annotated[str, InjectedState("page_id")],
    sender_id: Annotated[str, InjectedState("sender_id")],
    messages: Annotated[list, InjectedState("messages")],
) -> dict:
    """Hand this chat to a shop staff member, e.g. a complaint, a refund, or the customer asks for a person.
    The agent stays silent in the chat until staff give it back."""
    body = {"page_id": page_id, "sender_id": sender_id, "reason": reason, "last_message": messages[-1].text[:2000]}
    handoff = api.request(page_id, "POST", "/handoffs", json=body)
    return {"handed_off": True, "since": handoff["created_at"]}


@tool
def handoff_is_open(
    page_id: Annotated[str, InjectedState("page_id")],
    sender_id: Annotated[str, InjectedState("sender_id")],
) -> bool:
    """Whether a staff member is still handling this chat."""
    params = {"page_id": page_id, "sender_id": sender_id, "status": "open", "limit": 1}
    return bool(api.request(page_id, "GET", "/handoffs", params=params)["items"])
