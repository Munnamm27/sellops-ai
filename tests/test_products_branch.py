"""The product_query branch: how it searches, and that the answer sees only what the shop has."""

import httpx
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from agent.config import settings
from agent.nodes import products as branch
from agent.tools import products as product_tools
from tests.test_tools import PAGE, sellops  # noqa: F401  (fixture)


def llm(phrase="smart watch"):
    """Answers the search-phrase prompt with `phrase`; records what the answer prompt was shown."""
    seen = []

    def model(messages):
        prompt = messages[0].content
        if prompt.startswith(branch.EXTRACT[:30]):
            return AIMessage(phrase)
        seen.append(prompt)
        return AIMessage("answer")

    return RunnableLambda(model), seen


def state(text="watch ache?", **extra):
    return {"messages": [HumanMessage(text)], **PAGE, "image_url": None, **extra}


def names(update):
    return [p["product"] for p in update["products"]]


def test_a_named_product_is_found_by_name(sellops):
    model, _ = llm("smart watch")
    update = branch.find_products(state(), model)
    assert names(update) == ["Smart Watch"] and update["product_search"] == "looked for smart watch"


def test_words_that_match_no_name_are_compared_with_product_photos(sellops):
    model, _ = llm("black wireless earbuds")
    update = branch.find_products(state("kalo earphone ache?"), model)
    # name search finds nothing; the description search keeps only close matches (0.27, not 0.15)
    assert names(update) == ["Smart Watch"]
    assert sellops.calls.count(("GET", "/products/search/text")) == 1


def test_asking_what_the_shop_sells_lists_everything(sellops):
    model, _ = llm("ALL")
    assert names(branch.find_products(state("ki ki product ache?"), model)) == ["Smart Watch"]


def test_a_follow_up_keeps_the_products_already_shown(sellops):
    model, _ = llm("NONE")
    shown = [{"product": "Smart Watch"}]
    update = branch.find_products(state("black ta ache?", products=shown), model)
    assert "products" not in update and sellops.calls == []


def test_a_customer_photo_keeps_only_close_matches(sellops, monkeypatch):
    monkeypatch.setattr(product_tools, "photos", httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"jpg"))))
    model, _ = llm()
    photo = state("eta ache?", image_url="https://scontent.xx.fbcdn.net/p.jpg")
    assert names(branch.find_products(photo, model)) == ["Smart Watch"]  # 0.93

    monkeypatch.setattr(settings, "product_photo_match", 0.95)
    update = branch.find_products(photo, model)
    assert update["products"] == [] and update["product_search"] == "by photo"


def test_when_the_shop_is_unreachable_the_answer_is_told_so(sellops):
    sellops.fail[("POST", "/auth/bot-token")] = [503, 503]
    model, seen = llm()
    update = branch.find_products(state(), model)
    assert update["products"] == [] and "not responding" in update["product_search"]

    branch.answer_products({**state(), **update}, model)
    assert "not responding" in seen[0] and "can't check right now" in seen[0]


def test_the_answer_is_written_only_from_the_search_result(sellops):
    model, seen = llm()
    found = branch.find_products(state(), model)
    reply = branch.answer_products({**state(), **found}, model)
    assert reply["messages"][0].content == "answer"
    assert '"price": "4500.00"' in seen[0] and "Never invent product details" in seen[0]
    assert "cost_price" not in seen[0] and "3000" not in seen[0]


def test_photos_of_the_products_found_go_to_the_customer_not_the_llm(sellops):
    from tests.test_tools import WATCH

    WATCH.update(image="w.png", image_url="https://r2.example/w.png?signed")
    try:
        model, seen = llm("smart watch")
        update = branch.find_products(state(), model)
        assert update["reply_photos"] == [{"product": "Smart Watch", "image": "w.png", "url": "https://r2.example/w.png?signed"}]
        branch.answer_products({**state(), **update}, model)
        assert "r2.example" not in seen[0]  # the LLM never sees, so never writes, the link
    finally:
        del WATCH["image"], WATCH["image_url"]

    # a product without a photo sends none
    assert branch.find_products(state(), model)["reply_photos"] == []


def test_only_the_photos_of_products_the_reply_names_are_sent():
    found = {"products": [], "reply_photos": [
        {"product": "Anker Soundcore R50i Earbuds", "image": "e.png", "url": "https://r2.example/e.png"},
        {"product": "Anker Zolo Power Bank", "image": "p.png", "url": "https://r2.example/p.png"},
    ]}
    names_one = RunnableLambda(lambda m: AIMessage("জি, Anker Soundcore R50i Earbuds আছে।"))
    assert [p["image"] for p in branch.answer_products({**state(), **found}, names_one)["reply_photos"]] == ["e.png"]
    names_none = RunnableLambda(lambda m: AIMessage("জি, Anker earbuds আছে।"))
    assert [p["image"] for p in branch.answer_products({**state(), **found}, names_none)["reply_photos"]] == ["e.png", "p.png"]
