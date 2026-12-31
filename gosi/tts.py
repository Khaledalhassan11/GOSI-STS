"""Wittify "Faseeh" streaming text-to-speech.

One WebSocket per call, kept open for every line of it. Audio arrives as
48 kHz PCM while the sentence is still being generated and is handed on at
16 kHz, which is what the browser's playback worklet runs at.

Protocol: https://docs.wittify.ai/en/Systems/API-Management/Text-to-Speech-API
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from urllib.parse import urlsplit

import httpx
import numpy as np
import websockets
from scipy.signal import firwin, lfilter
from websockets.exceptions import ConnectionClosed, InvalidStatus

from gosi import config
from gosi.speechnorm import normalize

logger = logging.getLogger(__name__)

MAX_CHARS = 2000
CONNECT_ATTEMPTS = 3
OPEN_TIMEOUT_S = 6.0
DOWN_FOR_S = 10.0  # after no answer at all, how long lines fail at once instead of each waiting again
_RATIO = config.TTS_NATIVE_SAMPLE_RATE // config.OUTPUT_SAMPLE_RATE  # 48k -> 16k
_TAPS = firwin(63, 7200, fs=config.TTS_NATIVE_SAMPLE_RATE).astype(np.float64)


class TTSError(RuntimeError):
    """Speech could not be produced. The message is safe to log and show."""


class Downsampler:
    """48 kHz s16le bytes in, 16 kHz int16 out, continuous across frames.

    Filter state, the decimation phase and a half-received sample all carry
    over, so frame boundaries (which fall anywhere) are inaudible.
    """

    def __init__(self) -> None:
        self._state = np.zeros(len(_TAPS) - 1)
        self._phase = 0
        self._odd = b""

    def push(self, data: bytes) -> np.ndarray:
        data = self._odd + data
        cut = len(data) - (len(data) % 2)
        self._odd, data = data[cut:], data[:cut]
        if not data:
            return np.zeros(0, dtype=np.int16)
        samples = np.frombuffer(data, dtype="<i2").astype(np.float64)
        filtered, self._state = lfilter(_TAPS, 1.0, samples, zi=self._state)
        out = filtered[self._phase :: _RATIO]
        self._phase = (self._phase - samples.size) % _RATIO
        return np.clip(np.rint(out), -32768, 32767).astype(np.int16)


def _through_gateway() -> bool:
    return not (urlsplit(config.WITTIFY_TTS_URL).hostname or "").endswith("wittify.ai")


class WittifyTTS:
    """One call's connection to the synthesiser."""

    def __init__(self) -> None:
        self._ws: websockets.ClientConnection | None = None
        self._lock = asyncio.Lock()
        self._abandoned: set[str] = set()
        self._offered: tuple[str, ...] = ()
        self._unanswered_at: float | None = None

    async def connect(self) -> None:
        """Open the socket ahead of the first line, so the caller does not wait for it."""
        async with self._lock:
            await self._ensure()

    async def close(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()

    async def _ensure(self) -> websockets.ClientConnection:
        if self._ws is not None and self._ws.close_code is None:
            return self._ws
        self._ws = None
        self._abandoned.clear()
        silent = f"{'The Wittify gateway' if _through_gateway() else 'Wittify'} does not answer (timed out)."
        if self._unanswered_at is not None and time.monotonic() - self._unanswered_at < DOWN_FOR_S:
            raise TTSError(silent)
        key = config.require("WITTIFY_TTS_API_KEY", config.WITTIFY_TTS_API_KEY)
        headers = {"X-API-Key": key}
        if config.WITTIFY_GATEWAY_TOKEN and _through_gateway():
            headers["X-Gateway-Token"] = config.WITTIFY_GATEWAY_TOKEN
        failure = ""
        for attempt in range(1, CONNECT_ATTEMPTS + 1):
            ws = None
            try:
                ws = await websockets.connect(
                    config.WITTIFY_TTS_URL,
                    additional_headers=headers,
                    user_agent_header=config.USER_AGENT,
                    max_size=None,
                    open_timeout=OPEN_TIMEOUT_S,
                    ping_interval=20,
                )
                hello = json.loads(await asyncio.wait_for(ws.recv(), config.TTS_TIMEOUT_S))
                if hello.get("type") == "ready":
                    self._ws = ws
                    self._offered = tuple(hello.get("voices") or ())
                    return ws
                if hello.get("code") == "unauthorized":
                    raise TTSError("Wittify rejected WITTIFY_TTS_API_KEY: check the key, and that WITTIFY_TTS_URL is the address it was issued for.")
                failure = str(hello.get("message") or hello)[:200]
            except InvalidStatus as exc:
                if config.WITTIFY_ELSEWHERE.encode() in (exc.response.body or b""):
                    raise TTSError("Wittify does not serve the country this server is in. The key is not the problem: connect through the gateway (WITTIFY_TTS_URL and WITTIFY_GATEWAY_TOKEN).") from exc
                if exc.response.status_code == 401 and _through_gateway():
                    raise TTSError("The Wittify gateway refused the connection (HTTP 401): check WITTIFY_GATEWAY_TOKEN.") from exc
                if exc.response.status_code in (401, 403):
                    raise TTSError(f"Wittify refused the connection (HTTP {exc.response.status_code}): check WITTIFY_TTS_API_KEY.") from exc
                failure = f"HTTP {exc.response.status_code}"
            except TimeoutError as exc:  # nobody there: trying again only keeps the caller waiting
                self._unanswered_at = time.monotonic()
                raise TTSError(silent) from exc
            except (ConnectionClosed, OSError, ValueError) as exc:
                failure = repr(exc)  # 1013 while the model warms up lands here
            finally:
                if ws is not None and self._ws is not ws:
                    with contextlib.suppress(Exception):
                        await ws.close()
            if attempt < CONNECT_ATTEMPTS:
                await asyncio.sleep(1.5 * attempt)
        raise TTSError(f"Could not reach the Wittify synthesiser: {failure}")

    async def stream(self, text: str, voice: str) -> AsyncIterator[np.ndarray]:
        """Speak `text`, yielding 16 kHz PCM as it is generated.

        Closing or cancelling the iterator (a barge-in) cancels the synthesis.
        """
        text = normalize(text)[:MAX_CHARS]
        if not text:
            return
        voice = voice if voice in config.TTS_VOICES else config.TTS_VOICE
        async with self._lock:
            for attempt in (1, 2):
                heard = False
                try:
                    async for pcm in self._request(text, voice):
                        heard = True
                        yield pcm
                    return
                except ConnectionClosed as exc:
                    self._ws = None
                    # Repeating a line the caller has half heard is worse than losing its end.
                    if heard or attempt == 2:
                        raise TTSError(f"The Wittify connection dropped: {exc}") from exc
                    logger.warning("Wittify connection dropped before audio; reconnecting")

    def _available(self, voice: str) -> str:
        """`voice`, or one of the same gender when this account does not have it."""
        if not self._offered or voice in self._offered:
            return voice
        gender = config.persona(voice)[1]
        other = next((v for v in self._offered if v in config.PERSONAS and config.PERSONAS[v][1] == gender), self._offered[0])
        logger.warning("Wittify does not offer the voice %r on this account; speaking with %r", voice, other)
        return other

    async def _request(self, text: str, voice: str) -> AsyncIterator[np.ndarray]:
        ws = await self._ensure()
        voice = self._available(voice)
        rid = uuid.uuid4().hex[:16]
        down = Downsampler()
        started = finished = False
        try:
            await ws.send(json.dumps({
                "type": "synthesize", "request_id": rid, "text": text, "voice": voice,
                "normalize": True, "dialect": config.WITTIFY_DIALECT,
            }, ensure_ascii=False))
            while True:
                try:
                    message = await asyncio.wait_for(ws.recv(), config.TTS_TIMEOUT_S)
                except asyncio.TimeoutError as exc:
                    finished = True
                    await self.close()
                    raise TTSError("The Wittify synthesiser stopped responding.") from exc
                if isinstance(message, bytes):
                    # Frames carry no id. Before our `start` they belong to a line that was cut off.
                    if started and (pcm := down.push(message)).size:
                        yield pcm
                    continue
                event = json.loads(message)
                kind, about = event.get("type"), event.get("request_id")
                if about in self._abandoned:
                    if kind == "start":  # our cancel overtook its start and was ignored
                        await ws.send(json.dumps({"type": "cancel", "request_id": about}))
                    elif kind == "end":
                        self._abandoned.discard(about)
                elif kind == "start" and about == rid:
                    started = True
                elif kind == "end" and about == rid:
                    finished = True
                    return
                elif kind == "error":
                    finished = not started  # after `start`, an `end` still follows
                    raise TTSError(f"Wittify {event.get('code')}: {str(event.get('message'))[:200]}")
        finally:
            if not finished:
                self._abandoned.add(rid)
                with contextlib.suppress(Exception):
                    await ws.send(json.dumps({"type": "cancel", "request_id": rid}))


async def check() -> dict:
    """Whether Wittify lets this server in, for /health: a silent agent should say why before anyone calls."""
    voice, found = WittifyTTS(), {}
    try:
        await voice.connect()
        found["status"] = "ready"
    except Exception as exc:  # noqa: BLE001 - whatever it is, it is the answer
        found["status"] = str(exc) or repr(exc)
    finally:
        await voice.close()
    if _through_gateway():
        return found | {"through": "gateway"}
    with contextlib.suppress(Exception):  # the country Wittify's firewall takes this server to be in
        host = config.WITTIFY_TTS_URL.split("/")[2]
        async with httpx.AsyncClient(timeout=10, headers={"User-Agent": config.USER_AGENT}) as client:
            seen = dict(line.partition("=")[::2] for line in (await client.get(f"https://{host}/cdn-cgi/trace")).text.splitlines())
        found["seen_from"] = seen.get("loc", "")
    return found


async def synthesize(text: str, voice: str | None = None) -> np.ndarray:
    """A whole line at once, on its own connection. For checks and scripts."""
    tts = WittifyTTS()
    try:
        parts = [pcm async for pcm in tts.stream(text, voice or config.TTS_VOICE)]
    finally:
        await tts.close()
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)
