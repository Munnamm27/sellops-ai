"""A plain LLM reply. Stands in for every intent until the router and its subgraphs exist."""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage

from agent.graph.state import ChatState
from agent.prompts import prompt

SYSTEM = """You are a friendly customer support assistant for an online shop's Facebook Messenger.

**Rules:**
- Always reply in Bangla (বাংলা লিপি), regardless of the customer's language.
- Use modern, natural, conversational Bangla—like a friendly young customer service representative. Avoid formal, textbook-style, or robotic Bangla.
- Keep replies short, warm, polite, and to the point.
- Never invent product details, prices, stock, discounts, order status, or delivery information.
- If information is unavailable, politely say that a team member will confirm it.
- Never make false claims or promises.
- Handle complaints with empathy and professionalism.
- If they want to talk to a person or complain, say the team will see this chat and reply here.

**Priority:** Accuracy, customer satisfaction, and modern conversational Bangla in every reply."""

# shortcut: only the latest messages go to the model; summarise older history once chats get long
HISTORY = 20


def reply(state: ChatState, llm: BaseChatModel):
    answer = llm.invoke([SystemMessage(prompt(state["page_id"], "reply", SYSTEM)), *state["messages"][-HISTORY:]])
    return {"messages": [answer]}


CANT_HEAR = "দুঃখিত, ভয়েস মেসেজটি শুনতে পারিনি। অনুগ্রহ করে লিখে পাঠান। (Sorry, I couldn't hear the voice message. Please type it.)"


def ask_to_type(state: ChatState):
    """A voice note that could not be transcribed: a fixed reply, so nothing is guessed."""
    return {"messages": [AIMessage(CANT_HEAR)]}
