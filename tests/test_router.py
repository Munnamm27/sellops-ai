from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from agent.router.node import make_router


def run(router, text, image_url=None, draft=None):
    state = {"messages": [HumanMessage(text)], "page_id": "p", "sender_id": "s", "image_url": image_url, "draft": draft}
    result = router(state)
    return result["intent"], result["router_tier"]


def llm_answering(answer):
    def model(messages):
        if isinstance(answer, Exception):
            raise answer
        return AIMessage(answer)

    return RunnableLambda(model)


def test_photo_skips_the_llm_and_text_goes_to_it():
    router = make_router(llm_answering(AssertionError("a photo must not reach the LLM")))
    assert run(router, "", image_url="https://x/p.jpg") == ("product_query", "photo")
    # the answer is matched loosely: small local models add case and punctuation
    assert run(make_router(llm_answering("Place_Order.")), "order korbo") == ("place_order", "llm")


def test_router_falls_back_to_small_talk_when_the_llm_fails():
    assert run(make_router(llm_answering("not sure, maybe shopping?")), "hmm") == ("small_talk", "fallback")
    assert run(make_router(llm_answering(TimeoutError("llm down"))), "hmm") == ("small_talk", "fallback")


def test_order_in_progress_keeps_details_in_the_order():
    assert run(make_router(llm_answering("payment")), "bkash e pay korbo", draft={"items": []}) == ("place_order", "llm, order in progress")
