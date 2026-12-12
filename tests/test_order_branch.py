"""The place_order branch end to end: the graph, the pause for confirmation, and the fake SellOps API."""

import json

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from agent.graph.builder import build_graph
from agent.graph.turn import run_turn
from agent.nodes import order as branch, products
from shared.messages import InboundMessage
from tests.test_tools import ORDER, PAGE, sellops  # noqa: F401  (fixture)

DETAILS = "Rahim, 01711-111111, House 1 Road 2, Dhanmondi, Dhaka. bkash e pay korbo"
FORMS = {
    "ekta watch nibo": {"items": [{"product": "Smart Watch", "option": None, "quantity": 1}]},
    DETAILS: {
        "customer_name": "Rahim", "customer_phone": "01711-111111", "address": "House 1 Road 2",
        "thana": "Dhanmondi", "district": "dhaka", "payment_mode": "pay_now",
    },
    "address ta House 9 Road 4 hobe": {"address": "House 9 Road 4"},
    "phone 12345, district Gotham": {"customer_phone": "12345", "district": "Gotham"},
}
# what the router's LLM says for each message; the details mention paying, so on their own they read as payment
INTENTS = {"watch ache?": "product_query", "ekta watch nibo": "place_order", "condom nibo": "place_order", DETAILS: "payment",
           "amar order kothay?": "order_status"}
CONFIRMS = {"ha thik ache": "YES", "yes": "Yes.", "na thak": "NO",
            "address ta House 9 Road 4 hobe": "CHANGE", "delivery kobe hobe?": "OTHER", "accha": "OTHER"}


def scripted_llm(messages):
    """Plays each of the LLM's jobs by looking at which prompt it was given."""
    prompt, last = messages[0].content, messages[-1].content
    if prompt.startswith(branch.EXTRACT[:40]):
        # wrapped in prose, as small local models do
        return AIMessage("Here is the form: " + json.dumps(FORMS.get(last, {})))
    if prompt.startswith(branch.CONFIRM[:40]):
        return AIMessage(CONFIRMS[last])
    if prompt.startswith(branch.ASK[:40]):
        return AIMessage("ASK: " + prompt.split('if it is not "nothing": ')[1].split("\n")[0])
    if prompt.startswith(products.EXTRACT[:40]):
        return AIMessage("condom" if last == "condom nibo" else "smart watch")
    if prompt.startswith("Classify"):
        return AIMessage(INTENTS.get(last, "small_talk"))
    return AIMessage("plain reply")


@pytest.fixture
def chat(sellops):
    graph = build_graph(RunnableLambda(scripted_llm), InMemorySaver())

    def say(text):
        answer = run_turn(graph, InboundMessage(channel="playground", sender_id="cust", text=text, **PAGE))
        say.debug = answer.debug
        return answer.replies[0] if answer.replies else None

    say.graph = graph
    say.state = lambda: graph.get_state({"configurable": {"thread_id": f"{PAGE['page_id']}:cust"}}).values
    return say


def orders_sent(sellops):
    return sellops.calls.count(("POST", "/orders"))


def test_forgetting_a_chat_drops_its_memory_and_the_waiting_summary_but_keeps_old_checkpoints(chat, sellops):
    from agent.graph.turn import forget

    chat("watch ache?")
    chat("ekta watch nibo")
    chat(DETAILS)
    assert chat.debug["waiting_for_yes"] is True
    thread = {"configurable": {"thread_id": f"{PAGE['page_id']}:cust"}}
    kept = len(list(chat.graph.get_state_history(thread)))

    forget(chat.graph, PAGE["page_id"], "cust")
    state = chat.graph.get_state(thread)
    assert state.values["messages"] == [] and state.values["draft"] is None and not state.interrupts
    assert len(list(chat.graph.get_state_history(thread))) == kept + 1  # nothing deleted, a blank one on top

    # "yes" is no longer an answer to the old summary: no order is placed
    assert chat("ha thik ache") == "plain reply"
    assert chat.debug["route"] == "router" and orders_sent(sellops) == 0
    assert [type(m).__name__ for m in chat.state()["messages"]] == ["HumanMessage", "AIMessage"]
    forget(chat.graph, PAGE["page_id"], "nobody")  # a customer the bot never met: nothing to do


def test_an_order_is_collected_summarised_and_placed_only_after_yes(chat, sellops):
    chat("watch ache?")
    asked = chat("ekta watch nibo")
    # only customer details are missing: the LLM has no product question, then the fixed form
    assert asked == "\n".join(["ASK: nothing", "", branch.FORM_TITLE, *branch.FORM.values()]).replace("\n" + branch.FORM[branch.BAD_DISTRICT], "")

    # an order in progress claims the details
    summary = chat(DETAILS)
    assert "1. Smart Watch (Black)\n   ৳4,500 × 1 = ৳4,500" in summary
    assert "প্রোডাক্টের দাম: ৳4,500\nডেলিভারি চার্জ (Dhaka): ৳60\nসর্বমোট: ৳4,560" in summary
    assert "নাম: Rahim\nমোবাইল: 01711111111" in summary and "পেমেন্ট: অনলাইনে পেমেন্ট" in summary
    assert summary.endswith("Confirm করছেন? বা কোনো Change লাগলে বলুন।")
    assert chat.state()["router_tier"] == "llm, order in progress"  # on their own they would be payment
    assert orders_sent(sellops) == 0  # paused, waiting for the customer
    assert chat.debug["waiting_for_yes"] is True

    placed = chat("ha thik ache")
    assert chat.debug["route"] == "confirmation" and chat.debug["confirmation"] == "YES"
    assert "অর্ডারটি রিসিভ করেছি" in placed and "প্রতিনিধি চেক করে কনফার্ম" in placed
    assert "আনুমানিক ডেলিভারি: 13 December 2026" in placed
    assert "অর্ডার নম্বর: #2E5172B0" in placed and "পেমেন্ট লিংক: https://pay.example.com/sellops/2e5172b0" in placed
    assert orders_sent(sellops) == 1
    assert chat.state()["draft"] is None and chat.state()["last_order"] == "#2E5172B0"
    # only the turn that placed the order is linked to it, for the Conversations scorecard
    assert [t["order_uuid"] for t in sellops.turns] == [None, None, None, ORDER["uuid"]]

    chat("yes")  # a second yes is just a message now: nothing is waiting for it
    assert orders_sent(sellops) == 1
    assert sellops.turns[-1]["order_uuid"] is None


def test_a_change_at_the_summary_updates_the_form_and_asks_again(chat, sellops):
    chat("watch ache?")
    chat("ekta watch nibo")
    chat(DETAILS)
    summary = chat("address ta House 9 Road 4 hobe")
    assert "ঠিকানা: House 9 Road 4, Dhanmondi, Dhaka" in summary and orders_sent(sellops) == 0
    assert "#2E5172B0" in chat("yes")


def test_no_drops_the_order(chat, sellops):
    chat("watch ache?")
    chat("ekta watch nibo")
    chat(DETAILS)
    assert "বাতিল" in chat("na thak")
    assert chat.state()["draft"] is None and orders_sent(sellops) == 0


def test_a_question_at_the_summary_is_answered_and_orders_nothing(chat, sellops):
    chat("watch ache?")
    chat("ekta watch nibo")
    chat(DETAILS)
    assert chat("delivery kobe hobe?") == "plain reply"
    assert orders_sent(sellops) == 0 and chat.state()["draft"]["customer_name"] == "Rahim"
    # the order is still there: the next unclear message brings the summary back
    assert "সর্বমোট: ৳4,560" in chat("accha")


def test_bad_details_are_asked_for_again(chat, sellops):
    chat("watch ache?")
    chat("ekta watch nibo")
    chat(DETAILS)
    chat("na thak")
    chat("ekta watch nibo")
    asked = chat("phone 12345, district Gotham")
    assert "মোবাইল নম্বর (01XXXXXXXXX):" in asked and "জেলা (সঠিক নাম, যেমন Dhaka বা Chattogram):" in asked


def test_a_failed_order_keeps_the_form(chat, sellops):
    chat("watch ache?")
    chat("ekta watch nibo")
    chat(DETAILS)
    sellops.fail[("POST", "/orders")] = [400]
    assert "অর্ডারটি এই মুহূর্তে নেওয়া যায়নি" in chat("ha thik ache")
    assert chat.state()["draft"]["customer_name"] == "Rahim"


@pytest.mark.parametrize("raw, phone", [
    ("01711111111", "01711111111"), ("+880 1711-111111", "01711111111"), ("8801711111111", "01711111111"),
    ("01211111111", None), ("12345", None), (None, None),
])
def test_phone_numbers(raw, phone):
    assert branch.normalise_phone(raw) == phone


def test_form_merge_keeps_earlier_answers():
    current = branch.Draft(customer_name="Rahim", district="Dhaka")
    new = branch.parse_form('Sure! {"customer_name": null, "district": "Sylhet", "items": []} hope that helps')
    assert branch.merge(current, new).model_dump(include={"customer_name", "district"}) == {
        "customer_name": "Rahim", "district": "Sylhet"}
    assert branch.merge(current, branch.parse_form("no json here")) == current


def test_a_product_question_comes_first_then_the_missing_details_in_a_fixed_order():
    state = {"page_id": "p", "messages": [], "missing": [
        "which option of Smart Watch (Black, Grey)", branch.PAYMENT_MODE, branch.PHONE, branch.NAME,
    ]}
    asked = branch.ask_missing(state, RunnableLambda(scripted_llm))["messages"][0].content
    assert asked == "\n".join([
        "ASK: which option of Smart Watch (Black, Grey)",
        "",
        branch.FORM_TITLE,
        "নাম:",
        "মোবাইল নম্বর (01XXXXXXXXX):",
        "পেমেন্ট: ক্যাশ অন ডেলিভারি নাকি অনলাইনে পেমেন্ট?",
    ])
    only_product = {**state, "missing": ["another product: 'Gadget' was not found"]}
    assert branch.ask_missing(only_product, RunnableLambda(scripted_llm))["messages"][0].content == "ASK: another product: 'Gadget' was not found"


def test_a_question_while_ordering_is_answered_from_the_cart_and_the_faq(sellops):
    seen = []
    llm = RunnableLambda(lambda messages: seen.append(messages[0].content) or AIMessage("Smart Watch ৳4,500, delivery 1-2 din"))
    state = {
        "page_id": PAGE["page_id"], "messages": [AIMessage("watch nibo, delivery charge koto r kobe pabo?")],
        "missing": [branch.NAME, branch.PHONE], "draft": {"district": "Dhaka"}, "delivery_charge": "60.00",
        "cart": [{"product": "Smart Watch", "option": "Black", "price": "4500.00", "quantity": 1},
                 {"product": "Earbuds", "option": "Default", "price": "1634.00", "quantity": 2}],
    }
    asked = branch.ask_missing(state, llm)["messages"][0].content
    # the district is already given: the rest of the details, not the whole form
    assert asked == "Smart Watch ৳4,500, delivery 1-2 din\n\n" + "\n".join([branch.REST_TITLE, "নাম:", "মোবাইল নম্বর (01XXXXXXXXX):"])
    facts = seen[0]
    assert "Cart: Smart Watch (Black) × 1: ৳4,500 each; Earbuds × 2: ৳1,634 each" in facts and "Delivery charge to Dhaka: ৳60" in facts
    assert ("GET", "/faqs") in sellops.calls and "Shop FAQ: [" in facts


def test_a_product_question_after_ordering_asks_about_the_ordered_product(chat, sellops):
    chat("watch ache?")
    chat("ekta watch nibo")
    shown = chat.state()["products"]
    assert [p["product"] for p in shown] == ["Smart Watch"] and all("photo" not in p for p in shown)


def test_ordering_before_any_product_was_found_searches_first(chat, sellops):
    reply = chat("condom nibo")
    assert chat.state()["router_tier"] == "llm, no product yet" and chat.state()["intent"] == "product_query"
    assert branch.FORM_TITLE not in reply and chat.state().get("draft") is None
    assert ("GET", "/products") in sellops.calls
