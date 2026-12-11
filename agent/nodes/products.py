"""The product_query branch: find_products → answer_products.

The LLM never searches on its own: the node picks the search, the tools return what the shop has,
and the answer is written only from those results.
"""

import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage

from agent.config import settings
from agent.graph.state import ChatState
from agent.prompts import prompt
from agent.nodes.reply import HISTORY
from agent.tools import find_products_by_description, find_products_by_photo, search_products

EXTRACT = """You turn a shop customer's latest message into a product search.
Customers write Bangla, Banglish or English; use the earlier messages only as context.
Answer with one short English phrase naming the product, like "smart watch" or "black earbuds".
Answer ALL if they ask what the shop sells, or NONE if they are asking more about products already discussed."""

ANSWER = """You are the assistant on an online shop's Facebook page.
Reply in the customer's language, the way they wrote it: Bangla, Banglish (Bangla in English letters) or English.
Keep it short and friendly, like a chat message.
Answer only from the search result below. Prices are in Taka (৳); a regular_price means it is on discount.
Say whether each option is in stock, never how many.
If no products were found, say the shop does not seem to have it and ask for a photo or more detail.
If the search failed, say you cannot check right now and a team member will confirm.
Never invent products, prices or stock. Never mention ids, similarity or how you searched.
Photos of the products found are sent right after your message; never write links."""

MAX_PHOTOS = 3


def with_photos(found: list, search: str) -> dict:
    """Photos go to the customer, not to the LLM: the links are long and it must never write them."""
    photos = [p.pop("photo", None) for p in found]
    return {"products": found, "product_search": search, "reply_photos": [p for p in photos if p][:MAX_PHOTOS]}


def use(tool, args):
    """Tools hand back failures as text (handle_tool_error); split them from real results."""
    result = tool.invoke(args)
    return (None, result) if isinstance(result, str) else (result, None)


def find_products(state: ChatState, llm: BaseChatModel):
    page = {"page_id": state["page_id"]}

    if state.get("image_url"):
        found, error = use(find_products_by_photo, {**page, "image_url": state["image_url"]})
        matches = [p for p in found or [] if p["similarity"] >= settings.product_photo_match]
        return with_photos(matches, error or "by photo")

    phrase = llm.invoke([SystemMessage(prompt(state["page_id"], "products.search", EXTRACT)), *state["messages"][-6:]]).text.strip().strip("\"'.")
    if phrase.upper() == "NONE" and state.get("products"):
        return {"product_search": "follow-up on the products already shown"}

    query = "" if phrase.upper() in ("ALL", "NONE") else phrase
    found, error = use(search_products, {**page, "query": query})
    if not found and not error and query:
        # names did not match: compare the words with the product photos instead
        found, error = use(find_products_by_description, {**page, "description": query})
        found = [p for p in found or [] if p["similarity"] >= settings.product_text_match]
    return with_photos(found or [], error or f"looked for {query or 'everything'}")


def answer_products(state: ChatState, llm: BaseChatModel):
    result = {"products": state.get("products") or [], "search": state.get("product_search")}
    facts = "Search result:\n" + json.dumps(result, ensure_ascii=False)
    answer = llm.invoke([SystemMessage(prompt(state["page_id"], "products.answer", ANSWER) + "\n\n" + facts), *state["messages"][-HISTORY:]])
    return {"messages": [answer]}
