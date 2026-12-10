"""Wires the nodes into the LangGraph workflow: START → router → one branch per intent → END."""

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from agent.graph.state import ChatState
from agent.nodes.reply import reply
from agent.router.embedding import EmbeddingMatcher
from agent.router.intents import INTENTS
from agent.router.node import make_router


def build_graph(llm: BaseChatModel, matcher: EmbeddingMatcher, checkpointer=None):
    graph = StateGraph(ChatState)
    graph.add_node("router", make_router(llm, matcher))
    for intent in INTENTS:
        # every branch is a plain LLM reply until its subgraph is built
        graph.add_node(intent, lambda state: reply(state, llm))
        graph.add_edge(intent, END)
    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", lambda state: state["intent"], list(INTENTS))
    return graph.compile(checkpointer=checkpointer)
