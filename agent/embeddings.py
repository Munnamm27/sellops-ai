"""The one place the agent gets its embedding model, for the router's embedding tier.

OpenAI by default. Set EMBEDDING_BASE_URL for a local server, e.g. Ollama with bge-m3.
"""

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from agent.config import settings


def get_embedder() -> Embeddings:
    base_url = settings.embedding_base_url or None
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        base_url=base_url,
        api_key=settings.embedding_api_key or settings.llm_api_key or ("local" if base_url else None),
        # OpenAI-side token counting sends token ids, which other servers don't accept
        check_embedding_ctx_length=not base_url,
        timeout=10,
        max_retries=1,
    )
