"""Wires the nodes into the LangGraph workflow. Today: START → reply → END."""

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from agent.graph.state import ChatState
from agent.nodes.reply import reply


def build_graph(llm: BaseChatModel, checkpointer=None):
    graph = StateGraph(ChatState)
    graph.add_node("reply", lambda state: reply(state, llm))
    graph.add_edge(START, "reply")
    graph.add_edge("reply", END)
    return graph.compile(checkpointer=checkpointer)
