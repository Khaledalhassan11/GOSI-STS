"""Network-backed speech and language providers.

    STT  -> nabeh `cohere-asr-arabic`; Wittify, then Groq `whisper-large-v3-turbo`, stand by
    LLM  -> Groq `qwen3.8-27b` answers (streamed); it and `gpt-oss-120b` find the pages together; each stands in for the other
    TTS  -> Wittify, over its own WebSocket (see gosi/tts.py)

The first two share one `httpx.AsyncClient` with keep-alive, which removes a TLS
handshake from every turn.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import wave
from collections.abc import AsyncIterator
from itertools import zip_longest
from typing import Any

import httpx

from gosi import config

logger = logging.getLogger(__name__)

# The ASR gateway sits behind Cloudflare, which 403s the default client UA.
_HEADERS = {"User-Agent": config.USER_AGENT}

# How many times to try a chat completion before giving up.
LLM_ATTEMPTS = 4

_client: httpx.AsyncClient | None = None


def client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(60.0, connect=10.0),
            headers=_HEADERS,
            # The default drops a connection after 5 idle seconds, which is less
            # than one turn of a call: every turn then paid 0.8 s to reconnect.
            limits=httpx.Limits(max_keepalive_connections=8, max_connections=16, keepalive_expiry=90),
        )
    return _client


async def warm() -> None:
    """Open the connections a turn needs while the greeting plays."""
    hearing = {"nabeh": config.NABEH_STT_URL, "wittify": config.WITTIFY_ASR_URL}
    # The first to be asked and the one behind it: both may be needed at once.
    urls = [f"{config.GROQ_BASE_URL}/models", *(hearing[name] for name in stt_order()[:2] if name in hearing)]
    # Whatever they answer, even a refusal, leaves the connection open.
    await asyncio.gather(*(client().get(url, timeout=10) for url in urls), return_exceptions=True)


async def aclose() -> None:
    global _client
    if _client is not None and not _client.is_closed:
        await _client.aclose()
    _client = None


# ── Audio helpers ────────────────────────────────────────────────────────


def pcm16_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


# ── Speech to text ───────────────────────────────────────────────────────


# Whisper emits stock phrases when handed near-silence — subtitle credits and
# sign-off lines from its training data. They arrive as confident transcripts,
# so a short utterance matching one is dropped rather than treated as speech.
_HALLUCINATIONS = (
    "ترجمة نانسي قنقر",
    "ترجمة",
    "اشترك في القناة",
    "اشتركوا في القناة",
    "شكرا للمشاهدة",
    "شكرا لكم على المشاهدة",
    "شكرا على المشاهدة",
    "الحمد لله رب العالمين",
    "نهاية الدرس",  # nabeh, given a second of silence
    "أشكركم على حسن الاستماع",
    "انتهى الفيديو",
    "subtitles by",
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "amara.org",
)

# Below this, a transcript is too short to carry a real question and is the
# length at which the stock phrases show up.
_MIN_MEANINGFUL_CHARS = 3
# ... except for these, which are whole answers or questions ("بس؟").
_SHORT_ANSWERS = {"لا", "اي", "أي", "إي", "لأ", "بس"}


# Things callers say constantly that the transcribers write as other words
# (seen in test calls, 2026-12-29 and 30). What was written makes no sense where it
# stands, so putting it right cannot change what somebody meant.
_REPAIRS = (
    (re.compile(r"\b[وح]صلوني(?=\s+من\s+(?:ال)?(?:شغل|عمل|وظيف|دوام))"), "فصلوني"),
    (re.compile(r"\b(?:لو\s+)?(?:بيت|بقيت|تابية|تابي|أبي|ابي|ابغى|أبغى)\s+[قك]اعد(?=\s+(?:بدري|مبكر))"), "أبي أتقاعد"),
    (re.compile(r"\bقدمتي(?=\s+(?:\S+\s+){1,3}?(?:سن[ةه]|سنين|سنوات|عام)(?!\w))"), "خدمتي"),
    (re.compile(r"\bكم[أآا]{1,2}خذ(?!\w)"), "كم آخذ"),
    (re.compile(r"\bيحق اللي يساند\b"), "يحق لي ساند"),
    (re.compile(r"(?<=\bكم )سنة(?= التقاعد(?!\w| (?:ال)?مبكر))"), "سن"),
    (re.compile(r"(?<!اسمي )(?<!اسمه )\bسند\b(?! (?:قبض|صرف|ملكي|لأمر|لامر|تنفيذي|عقاري|نظامي))"), "ساند"),
)


# nabeh labels what is not speech: "@@@فراغ" for a blank, "@@@ضوضاء" for noise.
_LABELS = re.compile(r"@@@\S*")


def repair(text: str) -> str:
    """The words the caller said: labels and quote marks off, known mishearings put right."""
    text = _LABELS.sub(" ", text).strip(" \"'«»“”")
    for wrong, right in _REPAIRS:
        text = wrong.sub(right, text)
    return text


_HAMZA = str.maketrans("أإآ", "ااا")


def looks_hallucinated(text: str, audio_seconds: float) -> bool:
    """True if `text` is probably Whisper filling in silence."""
    stripped = text.strip().strip(".،,!?؟").casefold()
    if not stripped:
        return True
    if len(stripped) < _MIN_MEANINGFUL_CHARS:
        return stripped not in _SHORT_ANSWERS

    stripped = stripped.translate(_HAMZA)
    for phrase in _HALLUCINATIONS:
        folded = phrase.casefold().translate(_HAMZA)
        # An exact-ish match on a short utterance is the signature. A long
        # answer that merely contains "ترجمة" is left alone.
        if stripped == folded or (folded in stripped and len(stripped) < len(folded) + 12):
            return True

    # Speech runs at roughly 8-20 characters per second. Far more text than the
    # audio could contain means the model invented it.
    if audio_seconds > 0 and len(stripped) / audio_seconds > 40:
        return True
    return False


class KeyRejected(RuntimeError):
    """A service refused our key, which only a person can put right."""


async def _transcribe_wittify(wav: bytes) -> str:
    key = config.require("WITTIFY_ASR_API_KEY", config.WITTIFY_ASR_API_KEY)
    response = await client().post(
        config.WITTIFY_ASR_URL,
        headers={"Faheem-API-Key": key},
        files={"file": ("audio.wav", wav, "audio/wav")},
        data={"language": config.STT_LANGUAGE},
        timeout=config.STT_TIMEOUT_S,
    )
    if config.WITTIFY_ELSEWHERE in response.text:
        raise RuntimeError("Wittify does not serve the country this server is in")
    if response.status_code == 403 and "html" in response.headers.get("content-type", ""):
        # Cloudflare, not Wittify: now and then it takes a recording's bytes for an attack.
        raise RuntimeError("Wittify's firewall blocked this recording")
    if response.status_code in (401, 403):
        raise KeyRejected("Wittify rejected WITTIFY_ASR_API_KEY (check the key).")
    response.raise_for_status()
    body = response.json()
    # The corrected transcript: same words and dialect, without repeats and misspellings.
    return (body.get("enhanced_text") or body.get("text") or "").strip()


async def _transcribe_openai(wav: bytes, provider: str) -> str:
    """Groq and nabeh, which share OpenAI's request shape."""
    if provider == "groq":
        url = f"{config.GROQ_BASE_URL}/audio/transcriptions"
        name, key, model = "GROQ_API_KEY", config.GROQ_API_KEY, config.GROQ_STT_MODEL
    else:
        url = config.NABEH_STT_URL
        name, key, model = "NABEH_API_KEY", config.NABEH_API_KEY, config.NABEH_STT_MODEL

    response = await client().post(
        url,
        headers={"Authorization": f"Bearer {config.require(name, key)}"},
        files={"file": ("audio.wav", wav, "audio/wav")},
        data={
            "model": model,
            "language": config.STT_LANGUAGE,
            "temperature": "0",
            "response_format": "json",
        },
        timeout=config.STT_TIMEOUT_S,
    )
    if response.status_code in (401, 403):
        raise KeyRejected(f"{provider.title()} rejected {name} (check the key).")
    response.raise_for_status()
    return (response.json().get("text") or "").strip()


def stt_order() -> list[str]:
    """The service to ask first, then the ones standing by."""
    keys = {"nabeh": config.NABEH_API_KEY, "wittify": config.WITTIFY_ASR_API_KEY, "groq": config.GROQ_API_KEY}
    return [config.STT_PROVIDER, *(name for name, key in keys.items() if key and name != config.STT_PROVIDER)]


async def _first_to_hear(wav: bytes) -> str:
    """Ask the services in order, moving on when one fails or keeps the caller waiting.

    A slow one is not given up on: whichever answers first is used, and the
    earlier in the order wins a tie.
    """
    standing_by = stt_order()
    asked: dict[str, asyncio.Task[str]] = {}
    failures: dict[str, BaseException] = {}
    try:
        while standing_by or len(failures) < len(asked):
            if standing_by:
                name = standing_by.pop(0)
                call = _transcribe_wittify(wav) if name == "wittify" else _transcribe_openai(wav, name)
                asked[name] = asyncio.create_task(call)
            await asyncio.wait(
                [task for task in asked.values() if not task.done()],
                timeout=config.STT_PATIENCE_S if standing_by else None,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for name, task in asked.items():
                if not task.done() or name in failures:
                    continue
                if (exc := task.exception()) is None:
                    if len(asked) > 1:
                        logger.info("Heard by %s", name)
                    return task.result()
                failures[name] = exc
                # A bad key does not cost the caller their call, but it must be seen.
                level = logging.ERROR if isinstance(exc, KeyRejected) else logging.WARNING
                logger.log(level, "Transcription by %s failed: %s", name, exc or type(exc).__name__)
            if standing_by:
                logger.warning("No transcript yet from %s; asking %s", ", ".join(asked), standing_by[0])
        # Nobody answered: say what somebody can act on, if there is such a thing.
        raise next((exc for exc in failures.values() if isinstance(exc, KeyRejected)), next(iter(failures.values())))
    finally:
        for task in asked.values():
            if not task.done():
                task.cancel()
            elif not task.cancelled():
                task.exception()  # seen, so asyncio does not report it as forgotten


async def transcribe(pcm16: bytes, sample_rate: int = config.INPUT_SAMPLE_RATE) -> str:
    """Transcribe one utterance of PCM16 mono audio into Arabic text."""
    return repair(await _first_to_hear(pcm16_to_wav(pcm16, sample_rate)))


# ── Language model ───────────────────────────────────────────────────────


# Models Groq has refused outright since the server started: not asked again.
_gone: set[str] = set()
# When both are asked, how much longer the slower one gets once the other has answered.
_SECOND_READER_S = 0.4


def effort(model: str, *, quick: bool = False) -> str:
    """How much a model should think: the two families name their settings differently."""
    if "gpt-oss" in model:
        return "low" if quick else "medium"
    return "none" if "qwen" in model else ""


def _models(*names: str) -> list[str]:
    known = [m for m in dict.fromkeys(names) if m]
    return [m for m in known if m not in _gone] or known


def _refused(model: str, status: int) -> bool:
    """True if it is the model that Groq will not serve; remembered, and logged for somebody to see."""
    if status not in (403, 404) or model in _gone:
        return False
    logger.error("Groq no longer serves %s (%d); the other model does its work", model, status)
    _gone.add(model)
    return True


async def _ask(model: str, prompt: str, text: str, max_tokens: int) -> str:
    thinking = effort(model, quick=True)
    response = await client().post(
        f"{config.GROQ_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"},
        json={
            "model": model, "temperature": 0, "max_tokens": max_tokens, **({"reasoning_effort": thinking} if thinking else {}),
            "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": text}],
        },
    )
    _refused(model, response.status_code)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"] or ""


async def _both(prompt: str, text: str, *, patience: float, max_tokens: int = 500) -> list[str]:
    """The same short question to both models at once: what each said, the answering model's first.

    Once one has answered the other gets `_SECOND_READER_S` more, and both only as long as `patience`.
    """
    if not patience or not config.GROQ_API_KEY:
        return []
    asked = [asyncio.create_task(_ask(m, prompt, text, max_tokens)) for m in _models(config.GROQ_LLM_MODEL, config.GROQ_HELPER_MODEL)]
    try:
        clock = asyncio.get_running_loop().time
        until, waiting = clock() + patience, set(asked)
        while waiting and (left := until - clock()) > 0:
            done, waiting = await asyncio.wait(waiting, timeout=left, return_when=asyncio.FIRST_COMPLETED)
            if any(t.exception() is None and t.result().strip() for t in done):
                until = min(until, clock() + _SECOND_READER_S)
        said = [t.result() for t in asked if t.done() and t.exception() is None and t.result().strip()]
        if not said:
            logger.warning("Neither model answered a short question in time; going on without")
        return said
    finally:
        for task in asked:
            if not task.done():
                task.cancel()
            elif not task.cancelled():
                task.exception()  # seen, so asyncio does not report it as forgotten


def _as_said(talk: list[dict[str, Any]]) -> str:
    said = [f"{'المتصل' if m['role'] == 'user' else 'الموظف'}: {m['content']}" for m in talk]
    if said:
        said[-1] = said[-1].replace("المتصل:", "المتصل (كلامه الأخير):", 1)
    return "\n".join(said)


async def rewrite_question(talk: list[dict[str, Any]], prompt: str) -> list[str]:
    """The caller's last question as GOSI would write it, in up to three ways by each model; [] if that did not come in time.

    `talk` ends with that question. The two models misread different questions:
    with both, the right entry came in the first five 81% of the time against
    76% with one (270 questions, 2026-12-30).
    """
    if not talk:
        return []
    said = await _both(prompt, _as_said(talk), patience=config.REWRITE_PATIENCE_S)
    ways = [[line.strip(" -•\t") for line in text.splitlines() if line.strip()][:3] for text in said]
    return list(dict.fromkeys(way for turn in zip_longest(*ways) for way in turn if way))


async def stream_chat(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Stream a Groq chat completion.

    Yields `{"text": str}` for content deltas and one `{"tool_calls": [...]}`
    at the end if the model asked for tools.
    """
    key = config.require("GROQ_API_KEY", config.GROQ_API_KEY)
    payload: dict[str, Any] = {
        "messages": messages,
        "stream": True,
        "temperature": config.LLM_TEMPERATURE if temperature is None else temperature,
        "max_tokens": config.LLM_MAX_TOKENS if max_tokens is None else max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    # Accumulated by index, because tool-call arguments arrive in fragments.
    pending_tools: dict[int, dict[str, Any]] = {}
    # Retrying is only safe before the first token reaches the caller; after
    # that a second attempt would speak the beginning of the answer twice.
    yielded = False
    tried: list[str] = []

    for attempt in range(1, LLM_ATTEMPTS + 1):
        models = _models(config.GROQ_LLM_MODEL, config.GROQ_STANDIN_MODEL, config.GROQ_HELPER_MODEL)
        model = min(models, key=tried.count)  # each once, in this order, before any is asked again
        tried.append(model)
        thinking = (config.LLM_REASONING_EFFORT if model == config.GROQ_LLM_MODEL else "") or effort(model)
        request = {**payload, "model": model, **({"reasoning_effort": thinking} if thinking else {})}
        # Only while there is somebody else to ask.
        patience = config.LLM_PATIENCE_S if attempt == 1 and len(models) > 1 else None
        stream = without_thinking(_stream_once(key, request, pending_tools))
        try:
            try:
                event = await asyncio.wait_for(anext(stream, None), patience or None)
            except TimeoutError as exc:
                raise _Transient(f"{model} had not begun after {patience:g} s") from exc
            while event is not None:
                yielded = True
                yield event
                event = await anext(stream, None)
            if yielded or pending_tools or attempt == LLM_ATTEMPTS:
                break
            # Now and then the model thinks and then says nothing at all.
            # The same request tends to end the same way, so loosen it a little.
            logger.warning("%s came back empty; asking again (attempt %d)", model, attempt)
            payload["temperature"] = 0.6
        except (_Transient, httpx.TransportError) as exc:
            if yielded or attempt == LLM_ATTEMPTS:
                raise RuntimeError(f"Groq chat failed: {exc}") from exc
            pending_tools.clear()
            # Another model can be asked at once; the same one needs a moment.
            untried = set(_models(config.GROQ_LLM_MODEL, config.GROQ_STANDIN_MODEL, config.GROQ_HELPER_MODEL)) - set(tried)
            delay = 0.0 if untried else min(2.0, max(0.3 * attempt, getattr(exc, "wait", 0.0)))
            logger.warning("Groq chat %s — trying again in %.1fs (attempt %d)", str(exc) or type(exc).__name__, delay, attempt)
            await asyncio.sleep(delay)
        finally:
            await stream.aclose()

    if pending_tools:
        yield {"tool_calls": [pending_tools[i] for i in sorted(pending_tools)]}


_THINKING, _THOUGHT = "<think", re.compile(r"</think\s*>\s*")


async def without_thinking(stream: AsyncIterator[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
    """The stream without anything between <think> and </think>, which a model told not to think still writes now and then."""
    held, inside = "", False
    try:
        async for event in stream:
            if "text" not in event:
                yield event
                continue
            held += event["text"]
            while held:
                if inside:
                    if not (end := _THOUGHT.search(held)):
                        break
                    held, inside = held[end.end():], False
                elif (at := held.find(_THINKING)) >= 0:
                    if at:
                        yield {"text": held[:at]}
                    held, inside = held[at:], True
                else:
                    # The end may be the beginning of the tag: keep that back until it is known.
                    tail = next((n for n in range(len(_THINKING) - 1, 0, -1) if held.endswith(_THINKING[:n])), 0)
                    if ready := held[: len(held) - tail]:
                        yield {"text": ready}
                    held = held[len(held) - tail :]
                    break
        if held and not inside:
            yield {"text": held}
    finally:
        await stream.aclose()


class _Transient(Exception):
    """An upstream hiccup worth retrying (5xx, gateway errors). `wait` is how long it asked for, in seconds."""

    def __init__(self, message: str, wait: float = 0.0) -> None:
        super().__init__(message)
        self.wait = wait


async def _stream_once(
    key: str, payload: dict[str, Any], pending_tools: dict[int, dict[str, Any]]
) -> AsyncIterator[dict[str, Any]]:
    async with client().stream(
        "POST",
        f"{config.GROQ_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json=payload,
        timeout=httpx.Timeout(config.LLM_STALL_S, connect=5.0),
    ) as response:
        if response.status_code >= 400:
            body = (await response.aread()).decode(errors="replace")
            message = f"Groq chat failed ({response.status_code}): {body[:300]}"
            # 5xx and 429 are the upstream's problem, not the request's.
            if response.status_code == 429:
                asked = re.search(r"try again in ([\d.]+)(ms|s)", body)
                wait = float(asked[1]) / (1000 if asked[2] == "ms" else 1) + 0.1 if asked else 0.0
                # Groq's own text names the account, and errors reach the browser.
                raise _Transient("the per-minute limit of the Groq account was reached (429)", wait)
            if response.status_code >= 500 or _refused(payload["model"], response.status_code):
                raise _Transient(message)
            raise RuntimeError(message)

        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            chunk = line[6:]
            if chunk == "[DONE]":
                break
            try:
                event = json.loads(chunk)
            except json.JSONDecodeError:
                continue
            choices = event.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}

            content = delta.get("content")
            if content:
                yield {"text": content}

            for call in delta.get("tool_calls") or []:
                index = call.get("index", 0)
                slot = pending_tools.setdefault(
                    index, {"id": "", "name": "", "arguments": ""}
                )
                if call.get("id"):
                    slot["id"] = call["id"]
                function = call.get("function") or {}
                if function.get("name"):
                    slot["name"] = function["name"]
                if function.get("arguments"):
                    slot["arguments"] += function["arguments"]
