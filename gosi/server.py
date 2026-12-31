"""ASGI entrypoint for the GOSI customer-service realtime backend.

    python -m gosi.server            # ws://127.0.0.1:8765/v1/realtime
"""

from __future__ import annotations

import asyncio
import ctypes
import gc
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket

from gosi import config, knowledge, live, providers, resummarise, tts, update
from gosi.realtime import RealtimeSession
from gosi.vad import ensure_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s")
logger = logging.getLogger("gosi.server")


VOICE_CHECK: dict = {}


async def _check_voice() -> None:
    VOICE_CHECK.update(await tts.check())
    logger.log(logging.INFO if (VOICE_CHECK["status"] == "ready" or config.WITTIFY_VIA == "browser") else logging.ERROR, "Wittify's voice, asked at startup: %s", VOICE_CHECK)


async def _refresh_summaries() -> None:
    """Bring recordings read by an older extractor up to the current one.

    Each costs one model call and is re-read once, in the background, so a
    disk that is already current costs nothing and the line is never held up.
    """
    if not (config.RECORDING_ENABLED and config.RECORDING_SUMMARY and config.GROQ_API_KEY):
        return
    try:
        counts = await resummarise.refresh(
            config.RECORDINGS_DIR, limit=resummarise.STARTUP_LIMIT, report=logger.info
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - an old summary is not a failure
        logger.warning("Could not refresh older call summaries: %r", exc)
        return
    if counts["updated"] or counts["failed"]:
        logger.info(
            "Re-read %d older call summaries (%d could not be read)",
            counts["updated"], counts["failed"],
        )


def missing_keys() -> list[str]:
    """The credentials a call cannot do without, so the UI can name them."""
    wanted = {"GROQ_API_KEY": config.GROQ_API_KEY, "WITTIFY_TTS_API_KEY": config.WITTIFY_TTS_API_KEY}
    if config.STT_PROVIDER == "nabeh":
        wanted["NABEH_API_KEY"] = config.NABEH_API_KEY
    elif config.STT_PROVIDER == "wittify":
        wanted["WITTIFY_ASR_API_KEY"] = config.WITTIFY_ASR_API_KEY
    return [name for name, value in wanted.items() if not value]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    held_up = asyncio.create_task(_watch_for_holdups())
    # Pay the model-loading cost at boot, not on the first thing a caller says.
    ensure_model()
    if not knowledge.load().chunks:
        logger.warning("No knowledge at %s: run `python -m gosi.scrape`, then `python -m gosi.build_kb`.", config.KNOWLEDGE_FILE)
    agent_name, _ = config.persona(config.TTS_VOICE)
    logger.info(
        "STT=%s  LLM=%s  TTS=Wittify (%s, agent %s)",
        " > ".join(providers.stt_order()),
        config.GROQ_LLM_MODEL,
        config.TTS_VOICE,
        agent_name,
    )
    for name in missing_keys():
        logger.warning("%s is not set: calls will not work until it is.", name)
    fresh = asyncio.create_task(live.keep_fresh())
    voice = asyncio.create_task(_check_voice())
    catching_up = asyncio.create_task(_refresh_summaries())
    try:
        yield
    finally:
        held_up.cancel()
        fresh.cancel()
        voice.cancel()
        catching_up.cancel()
        await providers.aclose()


app = FastAPI(title="GOSI Customer Service Voice Agent", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    agent_name, _ = config.persona(config.TTS_VOICE)
    return {
        "status": "ok",
        "knowledge": len(knowledge.load().chunks),
        "knowledge_updates": {k: v for k, v in update.state().items() if k in {"checked_at", "full_at", "changed_at", "held", "review"}},
        "stt": providers.stt_order(),
        "llm": config.GROQ_LLM_MODEL,
        "tts": "wittify",
        "voice": config.TTS_VOICE,
        "voice_check": VOICE_CHECK,
        "agent": agent_name,
        "missing_keys": missing_keys(),
    }


@app.get("/service")
async def service() -> dict:
    """What the call page needs: example questions, and what the agent knows."""
    try:
        scenarios = json.loads(config.SCENARIOS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        scenarios = []
    index = knowledge.load()
    counts: dict[str, int] = {}
    for chunk in index.chunks:
        counts[chunk["kind"]] = counts.get(chunk["kind"], 0) + 1
    return {
        "scenarios": scenarios,
        "knowledge": {"total": len(index.chunks), "counts": counts, "built_at": index.built_at},
        "company": config.COMPANY_NAME,
        "support": config.SUPPORT_NUMBER,
        "default_voice": config.TTS_VOICE,
        "voices": [{"id": v, "name": name, "gender": gender} for v, (name, gender) in config.PERSONAS.items()],
        "missing_keys": missing_keys(),
    }


_calls = 0
_tidying: asyncio.TimerHandle | None = None


async def _watch_for_holdups(every: float = 0.5, notice: float = 0.7) -> None:
    """Say in the log when the whole server stood still: otherwise a slow answer looks like a slow line."""
    clock = asyncio.get_running_loop().time
    while True:
        due = clock() + every
        await asyncio.sleep(every)
        if (late := clock() - due) > notice:
            logger.warning("The server stood still for %.1f s, with %d calls", late, _calls)


def _tidy() -> None:
    """Give a finished call's memory back to the system.

    A call's parts refer to each other, so Python frees them only when it next
    looks, and the C library then keeps the space: after twenty calls a server
    that idles at 200 MB held 500 (Render, 2026-12-31).
    """
    global _tidying
    _tidying = None
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # not Linux
        pass


@app.websocket("/v1/realtime")
async def realtime(websocket: WebSocket) -> None:
    global _calls, _tidying
    await websocket.accept()
    _calls += 1
    try:
        if busy := _calls > config.MAX_CALLS:
            logger.warning("%d calls at once, more than MAX_CALLS: telling this caller to try later", _calls)
        await RealtimeSession(websocket, busy=busy).run()
    finally:
        _calls -= 1
        if _tidying is None:  # once for calls that end together
            _tidying = asyncio.get_running_loop().call_later(1, _tidy)


def main() -> None:
    import uvicorn

    uvicorn.run(
        "gosi.server:app",
        host=config.REALTIME_HOST,
        port=config.REALTIME_PORT,
        log_level="info",
        ws_per_message_deflate=False,  # speech hardly shrinks, and compressing it was a third of the work
    )


if __name__ == "__main__":
    main()
