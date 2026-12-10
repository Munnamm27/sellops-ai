"""Handing a chat to a person.

check_handoff runs first on every message: while staff have the chat, the agent stays silent
(the message is still kept in the history). hand_off is the handoff intent's branch.
"""

from langchain_core.messages import AIMessage
from langgraph.graph import END

from agent.graph.state import ChatState
from agent.nodes.products import use
from agent.tools.handoff import handoff_is_open, request_human

HANDED_OFF = (
    "I've asked a team member to help you. They will reply here soon.\n"
    "একজন প্রতিনিধি শীঘ্রই এখানে আপনাকে উত্তর দেবেন।"
)
NOT_REACHED = "Sorry, I couldn't reach the team right now. Please try again in a few minutes."


def check_handoff(state: ChatState):
    if not state.get("handoff"):
        return {}
    still_open, error = use(handoff_is_open, {"page_id": state["page_id"], "sender_id": state["sender_id"]})
    # if the shop cannot be asked, stay silent: talking over a person is worse than a late reply
    if error or still_open:
        return {}
    return {"handoff": False}  # staff gave the chat back


def after_check(state: ChatState) -> str:
    return END if state.get("handoff") else "router"


def hand_off(state: ChatState):
    reason = f"Customer asked for a person (router: {state.get('router_tier')})"
    _, error = use(request_human, {**{k: state[k] for k in ("page_id", "sender_id", "messages")}, "reason": reason})
    if error:
        return {"messages": [AIMessage(NOT_REACHED)]}
    return {"messages": [AIMessage(HANDED_OFF)], "handoff": True}
