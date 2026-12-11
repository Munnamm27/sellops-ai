"""Tier 2: ask the LLM. Only reached when the rules and the embeddings are unsure."""

from typing import List, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, SystemMessage

from agent.router.intents import DESCRIPTIONS, INTENTS, Intent

SYSTEM = (
    "Classify the customer's latest message on an online shop's Facebook page. "
    "Messages may be in Bangla, Banglish or English. Use the earlier messages only as context.\n"
    + "\n".join(f"- {intent}: {description}" for intent, description in DESCRIPTIONS.items())
    + "\nAnswer with the intent name only."
)


def classify(llm: BaseChatModel, messages: List[BaseMessage], system: str = SYSTEM) -> Optional[Intent]:
    # plain text instead of structured output: small local models follow this more reliably
    answer = llm.invoke([SystemMessage(system), *messages[-6:]]).text.strip().lower()
    return next((intent for intent in INTENTS if intent in answer), None)
