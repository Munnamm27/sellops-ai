"""The faq branch: answers come only from the shop's own FAQ."""

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import ToolException

from agent.nodes import faq as branch
from tests.test_tools import PAGE, sellops  # noqa: F401  (fixture)


def prompt_for(text="delivery koto din lage?"):
    seen = []
    state = {"messages": [HumanMessage(text)], **PAGE, "intent": "faq"}
    reply = branch.answer_faq(state, RunnableLambda(lambda m: seen.append(m[0].content) or AIMessage("1-2 din")))
    return seen[0], reply


def test_the_shops_faq_reaches_the_llm_with_the_faq_prompt(sellops):
    system, reply = prompt_for()
    assert system.startswith(branch.ANSWER) and "Answer only from the shop's FAQ" in system
    assert '"question": "Delivery koto din lage?"' in system and "Dhaka-y 1-2 din" in system
    assert '"uuid"' not in system  # only question and answer
    assert ("GET", "/faqs") in sellops.calls and reply["messages"][0].content == "1-2 din"


def test_when_the_faq_cannot_be_loaded_the_llm_is_told(sellops, monkeypatch):
    from agent.tools import faqs

    def down(*args, **kwargs):
        raise ToolException("The shop system is not responding right now.")

    monkeypatch.setattr(faqs.api, "request", down)
    system, _ = prompt_for()
    assert "could not be loaded (The shop system is not responding right now.)" in system
