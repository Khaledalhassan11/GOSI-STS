"""Hearing: nabeh first, Wittify and Groq standing by. Stand-ins answer as each one's docs describe."""

import asyncio
import logging

import httpx
import pytest

from gosi import config, providers

PCM = b"\0\0" * 16_000
KEYS = {"nabeh": "nabeh-key", "wittify": "asr-key", "groq": "groq-key"}
CLOUDFLARE = httpx.Response(403, html="<title>Attention Required! | Cloudflare</title>")


@pytest.fixture
def services(monkeypatch):
    """What each service was sent, and what it will reply."""
    seen = {}
    reply = {
        "nabeh": httpx.Response(200, json={"text": "من نبيه"}),
        "wittify": httpx.Response(200, json={"text": "كم مده ساند", "enhanced_text": "كم مدة ساند؟", "segments": []}),
        "groq": httpx.Response(200, json={"text": "من قروق"}),
    }

    def handle(request: httpx.Request) -> httpx.Response:
        name = request.url.host.removesuffix(".test")
        assert name not in seen, f"{name} was asked twice"
        seen[name] = request
        if isinstance(reply[name], Exception):
            raise reply[name]
        return reply[name]

    monkeypatch.setattr(providers, "_client", httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    for name, value in {"STT_PROVIDER": "nabeh", "NABEH_API_KEY": KEYS["nabeh"], "NABEH_STT_URL": "https://nabeh.test/v1/audio/transcriptions",
                        "WITTIFY_ASR_API_KEY": KEYS["wittify"], "WITTIFY_ASR_URL": "https://wittify.test/asr",
                        "GROQ_API_KEY": KEYS["groq"], "GROQ_BASE_URL": "https://groq.test/v1"}.items():
        monkeypatch.setattr(config, name, value)
    return seen, reply


async def test_nabeh_is_asked_first_and_alone(services):
    seen, _ = services
    assert await providers.transcribe(PCM) == "من نبيه"
    assert list(seen) == ["nabeh"] and seen["nabeh"].headers["Authorization"] == "Bearer nabeh-key"
    body = seen["nabeh"].content
    assert b"RIFF" in body and config.NABEH_STT_MODEL.encode() in body and b'name="language"\r\n\r\nar' in body


async def test_wittify_gets_what_its_docs_ask_for_and_its_corrected_text_is_read(services, monkeypatch):
    seen, _ = services
    monkeypatch.setattr(config, "STT_PROVIDER", "wittify")
    assert await providers.transcribe(PCM) == "كم مدة ساند؟"
    assert list(seen) == ["wittify"] and seen["wittify"].headers["Faheem-API-Key"] == "asr-key" and "Authorization" not in seen["wittify"].headers
    body = seen["wittify"].content
    assert b'name="file"; filename="audio.wav"' in body and b"RIFF" in body and b'name="language"\r\n\r\nar' in body


FAILURES = [httpx.Response(503), httpx.Response(429), httpx.Response(402), httpx.Response(401), httpx.Response(200, text="not json"),
            httpx.ReadTimeout("slow"), httpx.ConnectError("down")]


@pytest.mark.parametrize("failure", FAILURES)
async def test_when_nabeh_fails_wittify_hears(services, failure):
    seen, reply = services
    reply["nabeh"] = failure
    assert await providers.transcribe(PCM) == "كم مدة ساند؟"
    assert list(seen) == ["nabeh", "wittify"]


@pytest.mark.parametrize("failure", [*FAILURES, CLOUDFLARE])
async def test_when_both_fail_groq_hears_and_no_key_goes_astray(services, failure):
    seen, reply = services
    reply["nabeh"] = httpx.Response(500)
    reply["wittify"] = failure
    assert await providers.transcribe(PCM) == "من قروق"
    assert list(seen) == ["nabeh", "wittify", "groq"]
    for name, request in seen.items():
        sent = " ".join(request.headers.values()) + request.content.decode("latin-1")  # str(headers) hides keys
        assert [owner for owner, key in KEYS.items() if key in sent] == [name]


async def test_a_rejected_key_is_named_in_the_log_even_when_the_call_goes_on(services, caplog):
    _, reply = services
    reply["nabeh"] = httpx.Response(401)
    await providers.transcribe(PCM)
    assert any(r.levelno == logging.ERROR and "NABEH_API_KEY" in r.getMessage() for r in caplog.records)
    assert "nabeh-key" not in caplog.text


async def test_when_all_fail_the_error_says_what_to_put_right(services):
    seen, reply = services
    reply |= {"nabeh": httpx.Response(503), "wittify": httpx.Response(403, json={"detail": "bad key"}), "groq": httpx.Response(500)}
    with pytest.raises(RuntimeError, match="WITTIFY_ASR_API_KEY"):
        await providers.transcribe(PCM)
    assert len(seen) == 3


async def test_a_service_without_a_key_is_never_asked(services, monkeypatch):
    seen, reply = services
    monkeypatch.setattr(config, "WITTIFY_ASR_API_KEY", "")
    reply["nabeh"] = httpx.Response(503)
    assert await providers.transcribe(PCM) == "من قروق"
    assert list(seen) == ["nabeh", "groq"]


async def test_silence_is_an_answer_not_a_failure(services):
    seen, reply = services
    reply["nabeh"] = httpx.Response(200, json={"text": ""})
    assert await providers.transcribe(PCM) == ""
    assert list(seen) == ["nabeh"]


@pytest.mark.parametrize("nabeh_s,wittify_s,groq_s,heard,asked", [
    (0.01, 0, 0, "نبيه", 1),      # quick enough: nobody else is bothered
    (0.15, 0.3, 0, "نبيه", 2),    # late, but still the first to answer
    (5, 0.02, 0, "وتيفاي", 2),    # stalled
    (5, 5, 0.02, "قروق", 3),      # both stalled
])
async def test_a_stall_is_raced_not_waited_out(monkeypatch, nabeh_s, wittify_s, groq_s, heard, asked):
    started, stopped = [], []

    async def answer(name, seconds):
        started.append(name)
        try:
            await asyncio.sleep(seconds)
        except asyncio.CancelledError:
            stopped.append(name)
            raise
        return name

    monkeypatch.setattr(config, "STT_PROVIDER", "nabeh")
    monkeypatch.setattr(config, "STT_PATIENCE_S", 0.1)
    for name in ("NABEH_API_KEY", "WITTIFY_ASR_API_KEY", "GROQ_API_KEY"):
        monkeypatch.setattr(config, name, "key")
    monkeypatch.setattr(providers, "_transcribe_wittify", lambda _wav: answer("وتيفاي", wittify_s))
    monkeypatch.setattr(providers, "_transcribe_openai", lambda _wav, p: answer("نبيه" if p == "nabeh" else "قروق", nabeh_s if p == "nabeh" else groq_s))
    assert await asyncio.wait_for(providers.transcribe(PCM), 1) == heard
    await asyncio.sleep(0)
    assert len(started) == asked and sorted(stopped) == sorted(set(started) - {heard})  # nothing left running


@pytest.mark.parametrize("written,said", [
    ("وصلوني من الشغل هل لي تعويض من ساند", "فصلوني من الشغل هل لي تعويض من ساند"),
    ("حصلوني من الوظيفة", "فصلوني من الوظيفة"),
    ("بيت قاعد بدري، كم سنة خدمة لازم يكون عندي؟", "أبي أتقاعد بدري، كم سنة خدمة لازم يكون عندي؟"),
    ("لو بقيت قاعد بدري، كم سنة خدمة؟", "أبي أتقاعد بدري، كم سنة خدمة؟"),
    ("قدمتي 20 سنة في شركة، متى أقدر أتقاعد مبكر؟", "خدمتي 20 سنة في شركة، متى أقدر أتقاعد مبكر؟"),
    ("واشتراكي 7 سنين فقط، كماخذ.", "واشتراكي 7 سنين فقط، كم آخذ."),
    # Left alone: these mean what they say.
    ("متى قدمتي الطلب؟", "متى قدمتي الطلب؟"),
    ("وصلوني من المطار", "وصلوني من المطار"),
    ("أنا قاعد في البيت", "أنا قاعد في البيت"),
    ("حصلوني على وظيفة", "حصلوني على وظيفة"),
])
def test_known_mishearings_are_put_right(written, said):
    assert providers.repair(written) == said


@pytest.mark.parametrize("written,said", [
    ("@@@فراغ", ""), ("@@@ضوضاء", ""), ("@@@ضوضاء كم مدة ساند؟", "كم مدة ساند؟"), ('"ما هي الخدمات التي تقدمونها؟"', "ما هي الخدمات التي تقدمونها؟"),
])
def test_what_is_not_speech_is_left_out(written, said):
    assert providers.repair(written) == said


def test_what_nabeh_writes_for_silence_is_dropped():
    assert providers.looks_hallucinated("نهاية الدرس", 1.0) and providers.looks_hallucinated(providers.repair("@@@فراغ"), 1.0)
    assert not providers.looks_hallucinated("متى نهاية الدوام عندكم؟", 2.0)


def test_the_channel_phrase_is_dropped_however_it_is_spelt():
    for heard in ("أشترك في القناة", "اشترك في القناة.", "اشتركوا في القناة"):
        assert providers.looks_hallucinated(heard, 2.0)
    for said in ("كيف أشترك في التأمينات؟", "أشترك في ساند كيف؟", "أبي أعرف قنوات التواصل"):
        assert not providers.looks_hallucinated(said, 2.0)
