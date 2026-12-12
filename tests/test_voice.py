"""Voice notes: read from the webhook, transcribed, answered like text; unheard ones get "please type"."""

import asyncio
from types import SimpleNamespace

import pytest

from agent import transcript
from agent.config import settings
from agent.nodes.reply import CANT_HEAR
from gateway import messenger, voice
from shared.messages import UNHEARD, InboundMessage
from tests.test_order_branch import chat  # noqa: F401  (fixture)
from tests.test_services import event, gateway, new_customer, payload  # noqa: F401  (fixture)
from tests.test_tools import sellops  # noqa: F401  (fixture)

AUDIO = {"type": "audio", "payload": {"url": "https://cdn.fbsbx.com/v/audioclip-1.mp4"}}


def msg(text=None, audio_url=None):
    return InboundMessage(channel="messenger", page_id="page-1", sender_id="cust", text=text, audio_url=audio_url)


@pytest.fixture
def heard(monkeypatch):
    """Transcribes each voice note as whatever the test put in heard[url]; a missing url fails."""
    said = {}

    def fake(page_id, url):
        if url not in said:
            raise RuntimeError("OpenAI is down")
        return said[url], 12.0

    monkeypatch.setattr(voice, "transcribe", fake)
    return said


def test_messenger_voice_notes_are_read_from_the_webhook():
    parsed = messenger.parse(payload(event(attachments=[AUDIO])), "messenger")
    assert [(m.text, m.audio_url) for m in parsed] == [(None, "https://cdn.fbsbx.com/v/audioclip-1.mp4")]


def test_a_burst_with_voice_notes_becomes_one_text_message(heard):
    heard["a.mp4"], heard["b.mp4"] = "power bank ta", "ache?"
    message = asyncio.run(voice.prepare([msg("assalamu alaikum"), msg(audio_url="a.mp4"), msg(audio_url="b.mp4")]))
    assert message.text == "assalamu alaikum\npower bank ta\nache?"
    assert (message.voice, message.voice_seconds, message.audio_url) == (True, 24.0, None)
    assert asyncio.run(voice.prepare([msg("hi")])).voice is False


def test_unheard_voice_notes_are_never_guessed(heard):
    # beside other messages: the agent is told a voice note could not be heard
    assert asyncio.run(voice.prepare([msg("dam koto?"), msg(audio_url="lost.mp4")])).text == f"dam koto?\n{UNHEARD}"
    # nothing else: the router's fixed "please type" branch
    assert asyncio.run(voice.prepare([msg(audio_url="lost.mp4"), msg(audio_url="lost2.mp4")])).text == UNHEARD


def test_an_unheard_voice_note_gets_please_type(chat, sellops):
    assert chat(UNHEARD) == CANT_HEAR and chat.state()["intent"] == "unheard"


def test_transcribe_sends_the_right_format_and_the_shops_product_names(monkeypatch):
    sent = {}

    def create(**request):
        sent.update(request)
        return SimpleNamespace(text=" পাওয়ার ব্যাংক আছে? ", usage=SimpleNamespace(type="duration", seconds=4.5))

    monkeypatch.setattr(voice, "download", lambda url, max_bytes, what: b"\x1aE\xdf\xa3" + b"\0" * 10)
    monkeypatch.setattr(voice, "client", lambda: SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create))))
    monkeypatch.setattr(voice.api, "request", lambda page_id, method, path, params: {"items": [{"name": "Anker Zolo Power Bank"}]})
    assert voice.transcribe("page-1", "https://x.r2.cloudflarestorage.com/v.webm") == ("পাওয়ার ব্যাংক আছে?", 4.5)
    assert sent["file"][0] == "voice.webm" and sent["model"] == "gpt-transcribe" and "response_format" not in sent
    assert "Anker Zolo Power Bank" in sent["prompt"] and "বিকাশ" in sent["prompt"]
    assert sent["language"] == "bn"  # never left to guess Hindi or Urdu

    # whisper-1 rejects "bn" (every voice note would fail), so it gets no language and reports its own length
    sent.clear()
    monkeypatch.setattr(settings, "transcribe_model", "whisper-1")
    monkeypatch.setattr(voice, "client", lambda: SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(
        create=lambda **request: sent.update(request) or SimpleNamespace(text="power bank ache?", duration=3.0)))))
    assert voice.transcribe("page-1", "u") == ("power bank ache?", 3.0)
    assert "language" not in sent and sent["response_format"] == "verbose_json"


def test_silence_is_not_mistaken_for_the_hint(monkeypatch):
    def answer(text, segments=None):
        return lambda **request: SimpleNamespace(text=text, duration=3.0, segments=segments)

    def fake(create):
        monkeypatch.setattr(voice, "client", lambda: SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create))))

    monkeypatch.setattr(voice, "download", lambda url, max_bytes, what: b"OggS")
    monkeypatch.setattr(voice.api, "request", lambda page_id, method, path, params: {"items": [{"name": "Anker Zolo Power Bank"}]})
    # silent audio: Whisper reads the hint back, and says it is probably not speech
    fake(answer("Anker Zolo Power Bank", [SimpleNamespace(text="Anker Zolo Power Bank", no_speech_prob=0.85)]))
    assert voice.transcribe("page-1", "u")[0] == ""
    # a model without silence scores: an echo of the hint is caught by its words
    fake(answer("anker zolo power bank."))
    assert voice.transcribe("page-1", "u")[0] == ""
    # real speech that mentions a product is kept, and only its silent stretches are dropped
    spoken = [SimpleNamespace(text=" Anker Zolo Power Bank ache?", no_speech_prob=0.01), SimpleNamespace(text=" bKash", no_speech_prob=0.9)]
    fake(answer("Anker Zolo Power Bank ache? bKash", spoken))
    assert voice.transcribe("page-1", "u")[0] == "Anker Zolo Power Bank ache?"
    # Bangla is compared word by word, not letter by letter: a short reply is not mistaken for the hint
    fake(answer("হ্যাঁ"))
    assert voice.transcribe("page-1", "u")[0] == "হ্যাঁ"
    fake(answer("বিকাশ, নগদ, টাকা।"))
    assert voice.transcribe("page-1", "u")[0] == ""


@pytest.mark.parametrize("head, name", [
    (b"\x1aE\xdf\xa3", "webm"), (b"OggS", "ogg"), (b"\0\0\0\x1cftypM4A ", "m4a"), (b"\0\0\0\x1cftypisom", "mp4"), (b"ID3", "mp3"),
])
def test_the_file_name_matches_the_recordings_format(head, name):
    assert voice.extension(head + b"\0" * 8) == name


def test_the_turn_cost_includes_the_transcription(monkeypatch):
    monkeypatch.setattr(settings, "voice_cost_per_minute", 0.006)
    usage = {"model": "gpt-test", "input_tokens": 100, "output_tokens": 10, "cost": 0.001}
    spoken = msg("ache?").model_copy(update={"voice": True, "voice_seconds": 30.0})
    assert transcript.with_voice(usage, spoken) == {**usage, "model": "gpt-test, gpt-transcribe", "cost": 0.004}
    assert transcript.with_voice(usage, msg("ache?")) == usage


def test_a_voice_note_in_the_playground_is_answered_as_text(gateway, heard):
    heard["https://cdn.fbsbx.com/v/audioclip-1.mp4"] = "earbuds ache?"
    answer = gateway.post("/webhook", json=payload(event(attachments=[AUDIO], sender=new_customer()), object="playground")).json()
    assert answer["replies"] == ["You said: earbuds ache? (message 1 in this chat)"]
    assert answer["debug"][0]["heard"] == "earbuds ache?"


def test_hint_is_cached_per_shop(monkeypatch):
    calls = []
    monkeypatch.setattr(voice.api, "request", lambda page_id, method, path, params: calls.append(page_id) or {"items": [{"name": "Havit SK801BT"}]})
    assert "Havit SK801BT" in voice.hint("p1") and "Havit SK801BT" in voice.hint("p1")
    voice.hint("p2")
    assert calls == ["p1", "p2"]
