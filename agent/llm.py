"""The one place the agent gets its chat model.

OpenAI by default. Any server that speaks the OpenAI API works by setting LLM_BASE_URL:
Ollama (http://localhost:11434/v1), llama.cpp server, vLLM, LM Studio.
"""

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from agent.config import settings


def get_llm() -> BaseChatModel:
    return ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url or None,
        # local servers ignore the key, but the client refuses to start without one
        api_key=settings.llm_api_key or ("local" if settings.llm_base_url else None),
        timeout=30,
        max_retries=2,
    )
