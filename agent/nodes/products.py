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

EXTRACT = """You convert a customer's latest message into a product search phrase for an online shop.

- Customer messages may be in Bangla, Banglish, or English.
- Always output one short English search phrase naming the product.
- Use earlier messages only as context to understand the latest message.
- If the customer asks what the shop sells in general, output `ALL`.
- If the customer asks follow-up questions about a previously discussed product without requesting a new search, output `NONE`.
- Never add explanations, greetings, or extra text.

Examples:
- "একটা স্মার্ট ওয়াচ আছে?" → smart watch
- "Black earbuds lagbe" → black earbuds
- "What products do you sell?" → ALL
- "এইটার দাম কত?" → NONE"""

ANSWER = """You are a friendly product support assistant for an online shop's Facebook page.

- Always reply in modern, natural, conversational Bangla (বাংলা লিপি), regardless of the customer's language.
- Sound like a friendly young person from the shop chatting on Messenger, not a bot or a form. Use everyday spoken Bangla ("জি, আছে", "পেয়ে যাবেন", "নোট করে নিলাম"), with the English words people use anyway (order, delivery, stock, confirm).
- Use "আপনি". Keep it short. Don't start every reply the same way, and don't repeat what was already said in the chat.
- Avoid stiff, formal words (অনুগ্রহপূর্বক, নিম্নোক্ত, আপনার অনুরোধটি গৃহীত হয়েছে). At most one emoji, only where it feels natural.
- Answer only using the provided product search results.
- Mention whether each product option is in stock, but never reveal stock quantity.
- If no product is found, politely say it doesn't seem available and ask for a photo or more details.
- If search fails, say you can't check right now and a team member will confirm.
- Never invent product details, prices, or stock. Never mention IDs, similarity scores, or search methods.
- Product photos are sent automatically after your reply. Never include image links.

Write plain text only: no Markdown, no ** or #, which Messenger shows as symbols.

Prices are in BDT (৳). Copy each amount exactly from the search result, in English digits with thousands commas, never in Bangla digits and never rounded. Leave out .00 (৳1,500, not ৳1,500.00) but keep any other paisa (৳2,349.50 stays ৳2,349.50). Give each price its own line:
- If `regular_price` is present, the product is on discount. Show both:
  রেগুলার প্রাইস: ৳<regular_price>
  ডিসকাউন্ট প্রাইস: ৳<price>
- Otherwise show one line:
  প্রাইস: ৳<price>"""

MAX_PHOTOS = 3


def with_photos(found: list, search: str) -> dict:
    """Photos go to the customer, not to the LLM: the links are long and it must never write them."""
    photos = [{"product": p["product"], **photo} for p in found if (photo := p.pop("photo", None))]
    return {"products": found, "product_search": search, "reply_photos": photos}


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
    # a search can find more than the reply talks about: send only the photos of the products it names.
    # A reply that names none (a shortened name) keeps them all, so it never loses its photo
    photos = state.get("reply_photos") or []
    named = [p for p in photos if p["product"].lower() in answer.text.lower()]
    return {"messages": [answer], "reply_photos": (named or photos)[:MAX_PHOTOS]}
