"""FAQ tool: the shop's own questions and answers, written by its staff in SellOps."""

from langchain_core.tools import tool

from agent.tools.api import api


@tool
def get_faqs(page_id: str) -> list:
    """The shop's frequently asked questions with their answers: delivery, returns, warranty, location and so on."""
    return [{"question": f["question"], "answer": f["answer"]} for f in api.request(page_id, "GET", "/faqs")]
