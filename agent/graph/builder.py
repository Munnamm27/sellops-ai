"""Wires the nodes into the LangGraph workflow. Today: START → echo → END."""

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph

from agent.graph.state import ChatState


def echo(state: ChatState):
    # placeholder until the router and intent nodes land
    return {"messages": [AIMessage(content=f"You said: {state['messages'][-1].content}")]}


def build_graph():
    graph = StateGraph(ChatState)
    graph.add_node("echo", echo)
    graph.add_edge(START, "echo")
    graph.add_edge("echo", END)
    return graph.compile()


graph = build_graph()
