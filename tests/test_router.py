import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from agent.router import rules
from agent.router.embedding import EmbeddingMatcher
from agent.router.examples import EXAMPLES
from agent.router.intents import INTENTS
from agent.router.node import make_router


@pytest.mark.parametrize(
    "text, intent",
    [
        ("price koto?", "product_query"),
        ("এটার দাম কত", "product_query"),
        ("watch ache?", "product_query"),
        ("order korbo", "place_order"),
        ("আমি অর্ডার করব", "place_order"),
        ("amar order kothay?", "order_status"),
        ("kobe pabo?", "order_status"),
        ("bkash e pay korbo", "payment"),
        ("বিকাশে টাকা পাঠাবো", "payment"),
        ("manush er sathe kotha bolte chai", "handoff"),
        ("Hi!", "small_talk"),
        ("ধন্যবাদ", "small_talk"),
        ("return policy ta ki?", "faq"),
        ("warranty dey?", "faq"),
        ("apnader shop kothay?", "faq"),
        # "koto" is also a product word: the next tier decides
        ("delivery koto din lage?", None),
        ("delivery charge koto?", None),
        ("delivery charge?", "faq"),
        # two intents match: the rules step aside
        ("koto taka dite hobe?", None),
        # nothing matches
        ("ghori ta kemon dekhte", None),
        # "hi" inside a longer message is not a greeting rule
        ("hi, eta ki original?", None),
    ],
)
def test_rules(text, intent):
    assert rules.match(text) == intent


class OneHotEmbeddings(Embeddings):
    """Each example points along its intent's axis; queries point wherever the test says."""

    def __init__(self, queries):
        self.queries = queries

    def axis(self, intent, weight=1.0):
        return [weight if i == intent else 0.0 for i in INTENTS]

    def embed_documents(self, texts):
        owner = {text: intent for intent, examples in EXAMPLES.items() for text in examples}
        return [self.axis(owner[text]) for text in texts]

    def embed_query(self, text):
        return self.queries[text]


def run(router, text, image_url=None):
    state = {"messages": [HumanMessage(text)], "page_id": "p", "sender_id": "s", "image_url": image_url}
    result = router(state)
    return result["intent"], result["router_tier"]


def llm_answering(answer):
    def model(messages):
        if isinstance(answer, Exception):
            raise answer
        return AIMessage(answer)

    return RunnableLambda(model)


def test_each_tier_decides_only_when_sure():
    product = [1.0, 0, 0, 0, 0, 0]
    between_two = [0.7, 0.7, 0, 0, 0, 0]
    embedder = OneHotEmbeddings({"ghori ta kemon dekhte": product, "2 ta dile hobe?": between_two})
    router = make_router(llm_answering("Place_Order."), EmbeddingMatcher(embedder, threshold=0.55, margin=0.05))

    assert run(router, "order korbo") == ("place_order", "rules")
    assert run(router, "", image_url="https://x/p.jpg") == ("product_query", "rules")
    assert run(router, "ghori ta kemon dekhte") == ("product_query", "embedding")
    # equally close to two intents: the LLM decides
    assert run(router, "2 ta dile hobe?") == ("place_order", "llm")


def test_router_falls_back_to_small_talk_when_every_tier_fails():
    class Down(Embeddings):
        def embed_documents(self, texts):
            raise ConnectionError("embeddings down")

        embed_query = embed_documents

    matcher = EmbeddingMatcher(Down(), threshold=0.55, margin=0.05)
    assert run(make_router(llm_answering("not sure, maybe shopping?"), matcher), "hmm") == ("small_talk", "fallback")
    assert run(make_router(llm_answering(TimeoutError("llm down")), matcher), "hmm") == ("small_talk", "fallback")
    # the embedding outage does not stop the LLM tier
    assert run(make_router(llm_answering("handoff"), matcher), "hmm") == ("handoff", "llm")
