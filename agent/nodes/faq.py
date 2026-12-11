"""The faq branch: answer_faq. Answers only from the FAQs the shop wrote in SellOps."""

import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage

from agent.graph.state import ChatState
from agent.nodes.products import use
from agent.nodes.reply import HISTORY
from agent.prompts import prompt
from agent.tools import get_faqs

ANSWER = """You are the assistant on an online shop's Facebook page.
Reply in the customer's language, the way they wrote it: Bangla, Banglish (Bangla in English letters) or English.
Keep it short and friendly, like a chat message.
Answer only from the shop's FAQ below. Use the answer that fits the question; you may shorten or translate it, never add to it.
If no FAQ answers the question, say you will check with the team and a team member will confirm.
If the FAQ could not be loaded, say you cannot check right now and a team member will confirm.
Never invent policies, prices, times, places or phone numbers."""


def answer_faq(state: ChatState, llm: BaseChatModel):
    # shortcut: every FAQ goes to the LLM; rank them by embedding first if shops write more than ~100
    faqs, error = use(get_faqs, {"page_id": state["page_id"]})
    facts = "Shop FAQ:\n" + (json.dumps(faqs, ensure_ascii=False) if faqs is not None else f"could not be loaded ({error})")
    answer = llm.invoke([SystemMessage(prompt(state["page_id"], "faq.answer", ANSWER) + "\n\n" + facts), *state["messages"][-HISTORY:]])
    return {"messages": [answer]}
