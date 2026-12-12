"""Wires the nodes into the LangGraph workflow:

START → router ─┬─ product_query → find_products → answer_products → END
                ├─ place_order → extract_slots → validate_order ─┬─ ask_missing → END
                │                                                 └─ show_summary → wait_for_reply (pause)
                │      confirm_check ←────────────────────────────────────────────────┘
                │        ├─ YES → place_now → END     ├─ NO → drop_order → END
                │        ├─ CHANGE → extract_slots    └─ OTHER → router
                ├─ order_status, payment → lookup_orders → answer_orders → END
                ├─ faq → answer_faq → END
                ├─ unheard (voice note not transcribed) → ask_to_type → END
                ├─ off_topic (unrelated question or prompt injection) → refuse → END
                └─ small_talk → reply → END
"""

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from agent.graph.state import ChatState
from agent.nodes import existing_orders, faq, order
from agent.nodes.products import answer_products, find_products
from agent.nodes.reply import ask_to_type, refuse, reply
from agent.router.intents import INTENTS
from agent.router.node import make_router


def build_graph(llm: BaseChatModel, checkpointer=None):
    graph = StateGraph(ChatState)
    graph.add_node("router", make_router(llm))
    graph.add_node("find_products", lambda state: find_products(state, llm))
    graph.add_node("answer_products", lambda state: answer_products(state, llm))
    graph.add_edge("find_products", "answer_products")
    graph.add_edge("answer_products", END)

    graph.add_node("extract_slots", lambda state: order.extract_slots(state, llm))
    graph.add_node("validate_order", order.validate_order)
    graph.add_node("ask_missing", lambda state: order.ask_missing(state, llm))
    graph.add_node("show_summary", order.show_summary)
    graph.add_node("wait_for_reply", order.wait_for_reply)
    graph.add_node("confirm_check", lambda state: order.confirm_check(state, llm))
    graph.add_node("place_now", order.place_now)
    graph.add_node("drop_order", order.drop_order)
    graph.add_edge("extract_slots", "validate_order")
    graph.add_conditional_edges("validate_order", order.after_validate, ["ask_missing", "show_summary"])
    graph.add_edge("show_summary", "wait_for_reply")
    graph.add_edge("wait_for_reply", "confirm_check")
    graph.add_conditional_edges(
        "confirm_check", order.after_confirm, ["place_now", "extract_slots", "drop_order", "router"]
    )
    for end in ("ask_missing", "place_now", "drop_order"):
        graph.add_edge(end, END)

    graph.add_node("lookup_orders", existing_orders.lookup_orders)
    graph.add_node("answer_orders", lambda state: existing_orders.answer_orders(state, llm))
    graph.add_edge("lookup_orders", "answer_orders")
    graph.add_edge("answer_orders", END)

    graph.add_node("answer_faq", lambda state: faq.answer_faq(state, llm))
    graph.add_edge("answer_faq", END)

    branches = {
        "product_query": "find_products",
        "place_order": "extract_slots",
        "order_status": "lookup_orders",
        "payment": "lookup_orders",
        "faq": "answer_faq",
        "unheard": "ask_to_type",  # not an LLM intent: the router picks it for a voice note it could not transcribe
        "off_topic": "refuse",
    }
    graph.add_node("ask_to_type", ask_to_type)
    graph.add_edge("ask_to_type", END)
    graph.add_node("refuse", refuse)
    graph.add_edge("refuse", END)

    for intent in INTENTS:
        if intent not in branches:
            # a plain LLM reply until this intent's branch is built
            graph.add_node(intent, lambda state: reply(state, llm))
            graph.add_edge(intent, END)
            branches[intent] = intent

    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", lambda state: state["intent"], branches)
    return graph.compile(checkpointer=checkpointer)
