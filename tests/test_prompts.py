from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from agent import prompts
from agent.nodes import reply


def test_each_shop_gets_its_own_prompt_cached_and_the_default_when_sellops_is_down(monkeypatch):
    calls = []

    def fake_request(page_id, method, path):
        calls.append((page_id, method, path))
        if page_id == "down":
            raise RuntimeError("unreachable")
        return [{"key": "reply", "text": f"You are the helper of shop {page_id}."}]

    monkeypatch.setattr(prompts.api, "request", fake_request)
    seen = []
    llm = RunnableLambda(lambda messages: seen.append(messages[0].content) or AIMessage("ok"))
    state = lambda page: {"page_id": page, "messages": [HumanMessage("hi")]}  # noqa: E731

    for page in ("p1", "p1", "p2", "down"):
        reply.reply(state(page), llm)
    assert seen == ["You are the helper of shop p1.", "You are the helper of shop p1.", "You are the helper of shop p2.", reply.SYSTEM]
    assert calls == [("p1", "GET", "/bot-prompts"), ("p2", "GET", "/bot-prompts"), ("down", "GET", "/bot-prompts")]  # p1 once

    assert prompts.prompt("p1", "order.ask", "built-in") == "built-in"  # a key the shop does not have
    # a shop whose fetch failed: the rest of the turn uses the built-in prompts without asking again
    assert prompts.prompt("down", "faq.answer", "built-in") == "built-in" and len(calls) == 3
    monkeypatch.setattr(prompts.time, "time", lambda: 10**10)  # next cache window: fetched again, "down" retried
    prompts.prompt("p1", "reply", "")
    prompts.prompt("down", "reply", "")
    assert calls[3:] == [("p1", "GET", "/bot-prompts"), ("down", "GET", "/bot-prompts")]
