"""Handing a chat to a person: the agent goes quiet until staff give it back."""

from tests.test_order_branch import chat  # noqa: F401  (fixture)
from tests.test_tools import sellops  # noqa: F401  (fixture)


def test_the_agent_is_silent_while_a_person_has_the_chat(chat, sellops):
    reply = chat("manush er sathe kotha bolte chai")
    assert "team member" in reply and "cust" in sellops.open_handoffs
    assert sellops.calls.count(("POST", "/handoffs")) == 1

    assert chat("hello? keu achen?") is None  # silent
    assert chat.state()["messages"][-1].content == "hello? keu achen?"  # but kept for later

    sellops.open_handoffs.clear()  # staff resolved it in SellOps
    assert chat("thanks") == "plain reply"
    assert chat.state()["handoff"] is False


def test_the_agent_stays_silent_if_it_cannot_ask_the_shop(chat, sellops):
    chat("manush er sathe kotha bolte chai")
    sellops.fail[("GET", "/handoffs")] = [503, 503]
    assert chat("hello?") is None


def test_when_the_team_cannot_be_reached_the_agent_keeps_answering(chat, sellops):
    sellops.fail[("POST", "/handoffs")] = [503]
    assert "couldn't reach the team" in chat("manush er sathe kotha bolte chai")
    assert not chat.state().get("handoff")
    assert chat("thanks") == "plain reply"
