"""Voice notes become text before the agent sees them: downloaded from Messenger (or the test chat's
storage) and transcribed by OpenAI (TRANSCRIBE_MODEL, gpt-transcribe by default)."""

import logging
import re
import time
from functools import lru_cache
from typing import List, Tuple

from fastapi.concurrency import run_in_threadpool
from openai import OpenAI

from agent.config import settings
from agent.prompts import PROMPT_SECONDS
from agent.tools.api import api
from agent.tools.products import download
from gateway.batcher import merge
from shared.messages import UNHEARD, InboundMessage

logger = logging.getLogger(__name__)

HINT_CHARS = 800  # Whisper reads only the last ~224 tokens of a prompt
# Whisper's own guess that a stretch is silence; silent audio comes back as the hint's words instead of nothing
NO_SPEECH = 0.6


@lru_cache
def client() -> OpenAI:
    return OpenAI(api_key=settings.transcribe_api_key or settings.llm_api_key, timeout=30, max_retries=1)


def extension(data: bytes) -> str:
    """OpenAI needs a file name whose extension matches the format; Messenger sends mp4, browsers webm or mp4."""
    if data[:4] == b"\x1aE\xdf\xa3":
        return "webm"
    if data[:4] == b"OggS":
        return "ogg"
    if data[:4] == b"RIFF":
        return "wav"
    if data[:3] == b"ID3" or data[:1] == b"\xff":
        return "mp3"
    # ftyp: Messenger's voice clips and Safari's recordings; OpenAI refuses an M4A-branded file named .mp4
    return "m4a" if data[8:12] == b"M4A " else "mp4"


def hint(page_id: str) -> str:
    """The shop's product names, so brands like Anker or Amazfit are spelled right."""
    try:
        names = _names(page_id, int(time.time() // PROMPT_SECONDS))
    except Exception:  # not cached: the next voice note tries again
        names = []
    # in Bangla script: an English hint pulls the transcript towards English or romanised Bangla
    return ("অনলাইন শপের কাস্টমার, বাংলা বা ইংরেজিতে কথা বলছেন। বিকাশ, নগদ, টাকা। " + ", ".join(names))[:HINT_CHARS]


@lru_cache(maxsize=512)
def _names(page_id: str, window: int) -> List[str]:
    # cached like the prompts: a new product reaches the hint within PROMPT_SECONDS
    return [p["name"] for p in api.request(page_id, "GET", "/products", params={"limit": 50})["items"]]


def words(text: str) -> str:
    # \w alone splits Bangla words at their vowel signs (হ্যালো -> হ য ল)
    return " ".join(re.findall(r"[\w\u0980-\u09ff]+", text.lower()))


def transcribe(page_id: str, url: str) -> Tuple[str, float]:
    """The text ("" when nothing was said) and the length in seconds (0 when the model does not report it)."""
    data = download(url, settings.voice_max_bytes, "voice message")
    whisper = settings.transcribe_model == "whisper-1"
    spelling = hint(page_id)
    result = client().audio.transcriptions.create(
        model=settings.transcribe_model,
        file=(f"voice.{extension(data)}", data),
        prompt=spelling,
        **({"language": settings.transcribe_language} if settings.transcribe_language and not whisper else {}),
        # only whisper-1 reports the length (what it is billed by) and how likely each stretch is silence
        **({"response_format": "verbose_json"} if whisper else {}),
    )
    segments = getattr(result, "segments", None)
    if segments:
        text = " ".join(s.text.strip() for s in segments if s.no_speech_prob <= NO_SPEECH)
    else:
        text = result.text.strip()
    if words(text) and words(text) in words(spelling):
        text = ""  # the hint read back, not the customer
    # whisper-1 reports duration; gpt-transcribe reports usage.seconds
    seconds = getattr(result, "duration", 0) or getattr(getattr(result, "usage", None), "seconds", 0)
    return text, float(seconds or 0)


async def prepare(burst: List[InboundMessage]) -> InboundMessage:
    """Replaces each voice note in the burst with its transcript, then merges the burst into one message."""
    heard = []
    for message in burst:
        if not message.audio_url:
            heard.append(message)
            continue
        try:
            text, seconds = await run_in_threadpool(transcribe, message.page_id, message.audio_url)
        except Exception:
            logger.exception("Could not transcribe a voice message from %s", message.sender_id)
            text, seconds = "", 0.0
        heard.append(message.model_copy(update={"text": text or UNHEARD, "voice": True, "voice_seconds": seconds, "audio_url": None}))
    # a burst of only unheard voice notes is just UNHEARD (repeated lines collapse), which the router answers with "please type"
    merged = merge(heard)
    if merged.text and not merged.image_url and set(merged.text.split("\n")) == {UNHEARD}:
        return merged.model_copy(update={"text": UNHEARD})
    return merged
