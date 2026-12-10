"""Wires the nodes into the LangGraph workflow:

START → router ─┬─ product_query → find_products → answer_products ─┐
                └─ every other intent → reply (until its branch is built) ┴→ END
"""

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from agent.graph.state import ChatState
from agent.nodes.products import answer_products, find_products
from agent.nodes.reply import reply
from agent.router.embedding import EmbeddingMatcher
from agent.router.intents import INTENTS
from agent.router.node import make_router


def build_graph(llm: BaseChatModel, matcher: EmbeddingMatcher, checkpointer=None):
    graph = StateGraph(ChatState)
    graph.add_node("router", make_router(llm, matcher))
    graph.add_node("find_products", lambda state: find_products(state, llm))
    graph.add_node("answer_products", lambda state: answer_products(state, llm))
    graph.add_edge("find_products", "answer_products")
    graph.add_edge("answer_products", END)
    branches = {"product_query": "find_products"}

    for intent in INTENTS:
        if intent not in branches:
            # a plain LLM reply until this intent's branch is built
            graph.add_node(intent, lambda state: reply(state, llm))
            graph.add_edge(intent, END)
            branches[intent] = intent

    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", lambda state: state["intent"], branches)
    return graph.compile(checkpointer=checkpointer)
