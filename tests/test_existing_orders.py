"""The order_status and payment branches: how orders are found, and what the answer is shown."""

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from agent.nodes import existing_orders as branch
from tests.test_order_branch import DETAILS, chat  # noqa: F401  (fixture)
from tests.test_tools import PAGE, sellops  # noqa: F401  (fixture)


def state(text, intent="order_status", **extra):
    return {"messages": [HumanMessage(text)], **PAGE, "intent": intent, **extra}


def shown(update, text="?"):
    """The prompt answer_orders gives the LLM."""
    seen = []
    branch.answer_orders({**state(text), **update}, RunnableLambda(lambda m: seen.append(m[0].content) or AIMessage("ok")))
    return seen[0]


def order_lookups(sellops):
    return [p for (method, path), p in zip(sellops.calls, sellops.params) if path == "/orders"]


def test_a_phone_in_bangla_digits_finds_the_orders_and_is_remembered(sellops):
    update = branch.lookup_orders(state("আমার অর্ডার কোথায়? ০১৭১১-১১১১১১"))
    assert order_lookups(sellops)[0]["phone"] == "01711111111"
    assert update["orders"][0]["order_number"] == "#2E5172B0" and update["known_phone"] == "01711111111"
    assert '"status": "placed"' in shown(update) and '"estimated_delivery": "2026-12-13"' in shown(update)
    assert "estimated delivery date" in shown(update)  # the prompt asks for it

    # next time, no number needed
    branch.lookup_orders(state("order kothay?", known_phone="01711111111"))
    assert order_lookups(sellops)[1]["phone"] == "01711111111"


def test_an_order_number_finds_that_order(sellops):
    update = branch.lookup_orders(state("#2e5172b0 er status ki?"))
    assert order_lookups(sellops)[0]["number"] == "#2e5172b0"
    assert update["orders"] and "known_phone" not in update


def test_without_a_phone_or_order_number_it_asks_and_looks_nothing_up(sellops):
    for text in ("amar order kothay?", "order 12345678 kothay"):  # a plain number is not an order number
        update = branch.lookup_orders(state(text))
        assert update["order_lookup"] == "need the customer's phone number or order number"
    assert sellops.calls == []
    assert "politely ask for it" in shown(update)


def test_payment_questions_get_a_link_for_what_is_due(sellops):
    update = branch.lookup_orders(state("koto taka dite hobe? 01711111111", intent="payment"))
    assert update["payment_links"] == [{
        "order_number": "#2E5172B0", "amount": "4560.00",
        "url": "https://pay.example.com/sellops/2e5172b0-1013-4d11-b316-37dbb4c909d2",
    }]
    assert "https://pay.example.com/sellops/2e5172b0" in shown(update)
    # a status question does not make links, and clears old ones
    assert branch.lookup_orders(state("order kothay? 01711111111"))["payment_links"] == []


def test_the_answer_is_told_when_the_shop_is_unreachable(sellops):
    sellops.fail[("POST", "/auth/bot-token")] = [503, 503]
    update = branch.lookup_orders(state("01711111111"))
    assert "not responding" in update["order_lookup"] and "cannot check right now" in shown(update)


def test_after_ordering_in_the_chat_status_needs_no_number(chat, sellops):
    chat("ekta watch nibo")
    chat(DETAILS)
    chat("ha thik ache")
    assert chat.state()["known_phone"] == "01711111111"
    chat("amar order kothay?")
    assert chat.state()["intent"] == "order_status"
    assert order_lookups(sellops)[-1]["phone"] == "01711111111"
