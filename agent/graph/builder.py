"""Wires the nodes into the LangGraph workflow. Today: START → echo → END."""

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from agent.graph.state import ChatState


def echo(state: ChatState):
    # placeholder until the router and intent nodes land; the count shows the thread is remembered
    turns = sum(isinstance(m, HumanMessage) for m in state["messages"])
    text = state["messages"][-1].content
    return {"messages": [AIMessage(content=f"You said: {text} (message {turns} in this chat)")]}


def build_graph(checkpointer=None):
    graph = StateGraph(ChatState)
    graph.add_node("echo", echo)
    graph.add_edge(START, "echo")
    graph.add_edge("echo", END)
    return graph.compile(checkpointer=checkpointer)
