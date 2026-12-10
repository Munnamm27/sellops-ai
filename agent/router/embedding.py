"""Tier 1b: compare the message's meaning with the example messages. One embedding call, no LLM."""

import math
from typing import List, Optional, Tuple

from langchain_core.embeddings import Embeddings

from agent.router.examples import EXAMPLES
from agent.router.intents import Intent


def cosine(a: List[float], b: List[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


class EmbeddingMatcher:
    def __init__(self, embedder: Embeddings, threshold: float, margin: float):
        self.embedder = embedder
        self.threshold = threshold
        self.margin = margin
        self._examples: Optional[List[Tuple[Intent, List[float]]]] = None

    def examples(self):
        # embedded once, on the first message, then reused
        if self._examples is None:
            pairs = [(intent, text) for intent, texts in EXAMPLES.items() for text in texts]
            vectors = self.embedder.embed_documents([text for _, text in pairs])
            self._examples = [(intent, vector) for (intent, _), vector in zip(pairs, vectors)]
        return self._examples

    def match(self, text: str) -> Optional[Tuple[Intent, float]]:
        query = self.embedder.embed_query(text)
        best = {}
        for intent, vector in self.examples():
            best[intent] = max(best.get(intent, -1.0), cosine(query, vector))
        (top, score), (_, runner_up) = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:2]
        # close enough to one intent, and clearly closer to it than to any other
        if score >= self.threshold and score - runner_up >= self.margin:
            return top, score
        return None
