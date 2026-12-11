"""A plain LLM reply. Stands in for every intent until the router and its subgraphs exist."""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage

from agent.graph.state import ChatState
from agent.prompts import prompt

SYSTEM = """You are the assistant on an online shop's Facebook page.
Reply in the customer's language, the way they wrote it: Bangla, Banglish (Bangla in English letters) or English.
Keep replies short and friendly, like a chat message.
You cannot look up products, prices, stock or orders here. Never make them up; say a team member will confirm.
If they want to talk to a person or complain, be kind and say the team will see this chat and reply here."""

# shortcut: only the latest messages go to the model; summarise older history once chats get long
HISTORY = 20


def reply(state: ChatState, llm: BaseChatModel):
    answer = llm.invoke([SystemMessage(prompt(state["page_id"], "reply", SYSTEM)), *state["messages"][-HISTORY:]])
    return {"messages": [answer]}


CANT_HEAR = "দুঃখিত, ভয়েস মেসেজটি শুনতে পারিনি। অনুগ্রহ করে লিখে পাঠান। (Sorry, I couldn't hear the voice message. Please type it.)"


def ask_to_type(state: ChatState):
    """A voice note that could not be transcribed: a fixed reply, so nothing is guessed."""
    return {"messages": [AIMessage(CANT_HEAR)]}
