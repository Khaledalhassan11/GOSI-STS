"""OpenAI Realtime (GA) WebSocket server for the GOSI customer-service agent.

Implements the subset of the protocol that `demo/ws/s2s-ws-client.js` speaks:

  in   session.update · input_audio_buffer.append · conversation.item.create ·
       response.create
  out  session.created · session.updated · input_audio_buffer.speech_started ·
       input_audio_buffer.speech_stopped ·
       conversation.item.input_audio_transcription.completed ·
       response.created · response.output_audio_transcript.delta/.done ·
       response.output_audio.delta · response.done · error
       gosi.sources      (extension: the published pages behind the answer)
       gosi.call.ended   (extension: the agent said goodbye)
  both wittify.*         (extension: the caller's browser holds the speech socket,
                          see demo/ws/wittify-relay.js; only when WITTIFY_VIA=browser)

An inbound call: the agent greets, the caller asks, and each answer is written
from the passages found for that question, with GOSI's public pension
calculator as a tool. The call ends when the agent speaks its farewell.

A turn runs as its own task so a barge-in can cancel it mid-sentence.
Audio leaves as PCM16 mono at 16 kHz, streamed on as the synthesiser makes it.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import re
import time
import uuid
from datetime import datetime
from functools import partial
from typing import Any

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from gosi import agent, config, followup, knowledge, live, providers, recording, script
from gosi.tts import BrowserLink, WittifyTTS
from gosi.vad import TurnDetector

logger = logging.getLogger(__name__)

# One audio delta per ~200 ms of speech: small enough that cancelling a turn
# stops the stream promptly, large enough to keep frame overhead negligible.
AUDIO_DELTA_SAMPLES = config.OUTPUT_SAMPLE_RATE // 5

# The model sees the whole of a typical call.
MAX_HISTORY_MESSAGES = 60
# What it takes to tell what "وكم مدتها؟" is about.
REWRITE_TURNS = 9
# Model -> tools -> model. Two rounds cover "search, then calculate".
MAX_TOOL_ROUNDS = 2


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:20]}"


class RealtimeSession:
    def __init__(self, websocket: WebSocket, *, busy: bool = False) -> None:
        self.ws = websocket
        self._busy = busy  # one call too many: say so and close
        self.id = _id("sess")
        self.detector = TurnDetector()

        self.voice = config.TTS_VOICE
        by_browser = config.WITTIFY_VIA == "browser" and getattr(websocket, "channel", "web") == "web"
        self._browser = BrowserLink(self.send) if by_browser else None
        self.tts = WittifyTTS(self._browser)
        self._warm: asyncio.Task | None = None
        # What the call is about: the last question that named a subject, the
        # pages found for it, and the question before this one. "وكم مدتها؟" is
        # looked up, and answered, with these.
        self._topic = ""
        self._topic_hits: list[knowledge.Hit] = []
        self._last_question = ""
        # How much of the list of services the last answers have given.
        self._services_told = 0
        # When the browser will have finished playing what it was sent.
        self._playing_until = 0.0
        self.history: list[dict[str, Any]] = []

        self._turn: asyncio.Task | None = None
        self._previous_turn: asyncio.Task | None = None
        self._active_response_id = ""
        self._send_lock = asyncio.Lock()
        self._closed = False
        # True between speech_started and the moment we know what was said.
        # While set, generated audio is withheld rather than talked over the
        # caller; the turn itself keeps running in case the noise was not speech.
        self._user_speaking = False
        # Speech fragments awaiting the continuation window: (stt_task, seconds).
        self._fragments: list[tuple[asyncio.Task, float]] = []
        self._pending_item_id = ""
        self._grace: asyncio.Task | None = None
        # The question so far, being put in GOSI's words while the caller may still go on: (the call it was asked for, its task).
        self._early: tuple[list[dict[str, Any]], asyncio.Task] | None = None
        # The previous line, kept so "عيد" can be served from it rather than
        # re-running the model.
        self._last_answer = ""
        self._last_answer_audio: np.ndarray | None = None
        self._last_interrupted = False
        self._last_context = ""
        self._recorded_question = ""
        # "phone" for a telephony bridge, "web" for a browser socket.
        self.channel = getattr(websocket, "channel", "web")
        self._greeted = False
        self._ended = False
        self.recorder = None if busy else recording.start(self.id, voice=self.voice, channel=self.channel)

    # ── transport ────────────────────────────────────────────────────────

    async def send(self, event: dict[str, Any]) -> None:
        if self._closed:
            return
        event.setdefault("event_id", _id("event"))
        async with self._send_lock:
            try:
                await self.ws.send_text(json.dumps(event, ensure_ascii=False))
            except (WebSocketDisconnect, RuntimeError):
                self._closed = True

    async def send_error(self, message: str, code: str = "server_error") -> None:
        logger.warning("session %s error: %s", self.id, message)
        await self.send({"type": "error", "error": {"type": code, "code": code, "message": message}})

    # ── lifecycle ────────────────────────────────────────────────────────

    async def run(self) -> None:
        # Connect to the synthesiser while the browser is still setting up.
        self._warm = asyncio.create_task(self._warm_tts())
        await self.send(
            {
                "type": "session.created",
                "session": {
                    "id": self.id,
                    "type": "realtime",
                    "model": config.GROQ_LLM_MODEL,
                    "output_modalities": ["audio"],
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcm", "rate": config.INPUT_SAMPLE_RATE},
                            "turn_detection": {"type": "server_vad"},
                        },
                        "output": {
                            "format": {"type": "audio/pcm", "rate": config.OUTPUT_SAMPLE_RATE},
                            "voice": self.voice,
                        },
                    },
                    "agent": {"name": config.persona(self.voice)[0], "company": config.COMPANY_NAME},
                },
            }
        )

        try:
            while True:
                raw = await self.ws.receive_text()
                try:
                    event = json.loads(raw)
                except json.JSONDecodeError:
                    await self.send_error("Malformed JSON", "invalid_request_error")
                    continue
                await self._dispatch(event)
        except WebSocketDisconnect:
            logger.info("session %s disconnected", self.id)
        finally:
            self._closed = True
            await self._cancel_turn()
            if self._warm is not None:
                self._warm.cancel()
            await self.tts.close()
            if self.recorder is not None:
                await self.recorder.close()

    async def _warm_tts(self) -> None:
        try:
            await asyncio.gather(self.tts.connect(), providers.warm())
        except Exception as exc:  # noqa: BLE001 - reported when a line needs it
            logger.warning("session %s: synthesiser not ready: %s", self.id, exc)

    async def _dispatch(self, event: dict[str, Any]) -> None:
        kind = event.get("type")

        if kind == "input_audio_buffer.append":
            await self._on_audio(event.get("audio") or "")
        elif isinstance(kind, str) and kind.startswith("wittify."):
            if self._browser is not None:
                self._browser.receive(event)
        elif kind == "session.update":
            await self._on_session_update(event.get("session") or {})
        elif kind == "conversation.item.create":
            await self._on_item_create(event.get("item") or {})
        elif kind == "response.create":
            await self._on_response_create(event.get("response") or {})
        elif kind in {"input_audio_buffer.commit", "input_audio_buffer.clear", "response.cancel"}:
            if kind == "response.cancel":
                await self._cancel_turn(status="cancelled")
        else:
            logger.debug("session %s ignoring %s", self.id, kind)

    # ── inbound handlers ─────────────────────────────────────────────────

    async def _on_session_update(self, session: dict[str, Any]) -> None:
        # `instructions` from the client are deliberately ignored: the prompt
        # is built here from published content, and a free-text override is exactly the
        # thing that would let the agent be talked out of its scope.
        voice = ((session.get("audio") or {}).get("output") or {}).get("voice")
        if isinstance(voice, str) and voice:
            if voice.lower() in config.TTS_VOICES:
                self.voice = voice.lower()
                if self.recorder is not None:
                    self.recorder.voice = self.voice
            else:
                logger.warning(
                    "Client asked for unsupported voice %r; staying on %r", voice, self.voice
                )
        agent_name, _ = config.persona(self.voice)
        logger.info("session %s configured: voice=%s agent=%s", self.id, self.voice, agent_name)
        await self.send(
            {
                "type": "session.updated",
                "session": {
                    "id": self.id,
                    "type": "realtime",
                    "agent": {"name": agent_name, "company": config.COMPANY_NAME},
                },
            }
        )

    async def _on_audio(self, b64: str) -> None:
        if not b64:
            return
        try:
            pcm = base64.b64decode(b64)
        except (ValueError, TypeError):
            await self.send_error("Invalid base64 audio", "invalid_request_error")
            return

        if self._busy:
            return
        if self.recorder is not None:
            self.recorder.add_caller(pcm)

        for event in self.detector.push(pcm):
            if event["type"] == "speech_started":
                await self._on_speech_started(event)
            else:
                await self._on_speech_stopped(event)

    async def _on_speech_started(self, event: dict) -> None:
        # Keep one item id for a whole thought, so fragments separated by a
        # breath group into a single message in the UI.
        if not self._pending_item_id:
            self._pending_item_id = _id("item")
        await self.send(
            {
                "type": "input_audio_buffer.speech_started",
                "item_id": self._pending_item_id,
                "audio_start_ms": event["audio_start_ms"],
            }
        )
        # Go quiet immediately so the agent is not talking over the caller,
        # but do NOT kill the turn yet. The VAD also fires on coughs and stray
        # noise, and the transcriber answers those with a confident-looking
        # hallucination; cancelling here would let that scrap discard a real
        # reply that is already being spoken. The turn is cancelled in
        # `_audio_turn`, once we know actual words were said.
        self._user_speaking = True
        # The browser empties its speaker queue on this event, so nothing sent
        # but not yet played will be heard: the recording must say the same.
        self._playing_until = time.monotonic()
        if self.recorder is not None:
            self.recorder.cut_agent()

        # More speech: the previous fragment was not the end of the thought.
        self._cancel_grace()

    async def _on_speech_stopped(self, event: dict) -> None:
        item_id = self._pending_item_id or _id("item")
        await self.send(
            {
                "type": "input_audio_buffer.speech_stopped",
                "item_id": item_id,
                "audio_end_ms": event["audio_end_ms"],
            }
        )
        audio = event.get("audio") or b""
        if len(audio) < int(config.INPUT_SAMPLE_RATE * 0.35) * 2:  # under ~350 ms
            self._user_speaking = False
            if self._fragments:
                self._arm_grace()  # a click after the question must not leave it unanswered
            else:
                self._pending_item_id = ""
            return

        # Transcribe this fragment now, in parallel with the grace window
        # below. Because transcription takes longer than the window, waiting
        # for a possible continuation costs no extra wall-clock time.
        seconds = len(audio) / 2 / config.INPUT_SAMPLE_RATE
        self._fragments.append((asyncio.create_task(providers.transcribe(audio)), seconds))
        self._arm_grace()

    def _arm_grace(self) -> None:
        """Wait a beat for the caller to continue before treating this as a turn."""
        self._cancel_grace()
        self._grace = asyncio.create_task(self._finalize_after_grace())

    def _cancel_grace(self) -> None:
        if self._grace and not self._grace.done():
            self._grace.cancel()
        self._grace = None

    @staticmethod
    def _stitch(texts: list[str], fragments: list[tuple[asyncio.Task, float]]) -> str:
        """The single thing the caller said, without the fragments that were noise."""
        return " ".join(
            text.strip() for text, (_, duration) in zip(texts, fragments)
            if text.strip() and not providers.looks_hallucinated(text, duration)
        )

    async def _begin_early(self, fragments: list[tuple[asyncio.Task, float]]) -> None:
        """Once the words are in, and while waiting to see whether more follow, start on the step that needs only them."""
        try:
            utterance = self._stitch(await asyncio.gather(*(asyncio.shield(task) for task, _ in fragments)), fragments)
        except Exception:  # noqa: BLE001 - the turn itself reports it
            return
        if not utterance or script.is_courtesy(utterance):
            return
        talk = [*self._chat_history(), {"role": "user", "content": utterance}][-REWRITE_TURNS:]
        self._forget_early()
        self._early = talk, asyncio.create_task(providers.rewrite_question(talk, agent.SEARCH_PROMPT))

    def _forget_early(self) -> None:
        early, self._early = self._early, None
        if early:
            early[1].cancel()

    async def _reword(self, talk: list[dict[str, Any]]) -> list[str]:
        """The caller's question in GOSI's words: already under way, unless what was heard since makes it another."""
        early, self._early = self._early, None
        if early and early[0] == talk:
            return await early[1]
        if early:
            early[1].cancel()
        return await providers.rewrite_question(talk, agent.SEARCH_PROMPT)

    async def _stops_short(self, fragments: list[tuple[asyncio.Task, float]]) -> bool:
        try:
            texts = await asyncio.gather(*(asyncio.shield(task) for task, _ in fragments))
        except Exception:  # noqa: BLE001 - the turn itself reports it
            return False
        return script.stops_short(self._stitch(texts, fragments))

    async def _finalize_after_grace(self) -> None:
        early = asyncio.create_task(self._begin_early(list(self._fragments)))
        try:
            await asyncio.sleep(config.TURN_GRACE_MS / 1000)
            if await self._stops_short(list(self._fragments)):
                await asyncio.sleep(config.UNFINISHED_GRACE_MS / 1000)
        except asyncio.CancelledError:
            early.cancel()
            self._forget_early()
            return
        early.cancel()  # still waiting for the words: the turn does it all from here
        fragments, self._fragments = self._fragments, []
        item_id, self._pending_item_id = self._pending_item_id or _id("item"), ""
        if fragments:
            self._start_turn(self._audio_turn(item_id, fragments))

    async def _on_item_create(self, item: dict[str, Any]) -> None:
        if item.get("type") != "message":
            return
        texts: list[str] = []
        for part in item.get("content") or []:
            if isinstance(part, dict) and part.get("type") in {"input_text", "text"}:
                texts.append(str(part.get("text") or ""))
        text = " ".join(t for t in texts if t).strip()
        if not text:
            return
        # The client's startup prompt ("begin the call") arrives this way. It
        # is bookkeeping, not something the caller said, so it is kept out
        # of what the model sees (see `_chat_history`).
        self.history.append({"role": item.get("role") or "user", "content": text, "_directive": True})

    async def _on_response_create(self, _response: dict[str, Any]) -> None:
        if self._active_response_id or (self._turn and not self._turn.done()):
            await self.send_error(
                "A response is already active.", "conversation_already_has_active_response"
            )
            return
        self._start_turn(self._text_turn())

    # ── turn execution ───────────────────────────────────────────────────

    def _start_turn(self, coro) -> None:
        # A new turn does not cancel its predecessor here. An audio turn first
        # transcribes and only supersedes the running turn once it has real
        # words (see `_audio_turn`), so a stray noise cannot discard a reply
        # in progress. Until then the predecessor is held here.
        previous = self._turn
        self._previous_turn = previous if (previous and not previous.done()) else None

        task = asyncio.create_task(coro)
        self._turn = task

        def _done(t: asyncio.Task) -> None:
            if t is self._turn:
                self._turn = None
            with contextlib.suppress(asyncio.CancelledError):
                exc = t.exception()
                if exc:
                    logger.exception("turn failed", exc_info=exc)

        task.add_done_callback(_done)

    async def _cancel_turn(self, status: str = "cancelled") -> None:
        self._cancel_grace()
        self._forget_early()
        for stt_task, _ in self._fragments:
            stt_task.cancel()
        self._fragments = []
        self._pending_item_id = ""

        task = self._turn
        if task and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        if self._active_response_id:
            await self._finish_response(self._active_response_id, status=status, transcript="")

    async def _supersede_previous(self) -> None:
        """Cancel the turn this one replaces, and close out its response."""
        previous = self._previous_turn
        self._previous_turn = None
        if previous and not previous.done():
            previous.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await previous
        if self._active_response_id:
            await self._finish_response(self._active_response_id, "cancelled", "")

    async def _audio_turn(
        self, item_id: str, fragments: list[tuple[asyncio.Task, float]]
    ) -> None:
        started = time.perf_counter()
        try:
            texts = await asyncio.gather(*(task for task, _ in fragments))
        except Exception as exc:
            self._user_speaking = False
            await self.send_error(f"Transcription failed: {exc}", "stt_error")
            return

        seconds = sum(duration for _, duration in fragments)
        utterance = self._stitch(texts, fragments)

        logger.info(
            "STT %.0f ms, %d fragment(s) -> %r",
            (time.perf_counter() - started) * 1000,
            len(fragments),
            utterance[:110],
        )

        if not utterance or providers.looks_hallucinated(utterance, seconds):
            # Noise, not speech. Let whatever is already speaking carry on.
            logger.info("Discarding %.2fs non-speech segment: %r", seconds, utterance[:60])
            self._user_speaking = False
            return

        # Real words: this turn now replaces any reply still in progress.
        await self._supersede_previous()
        self._user_speaking = False

        await self.send(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": item_id,
                "content_index": 0,
                "transcript": utterance,
            }
        )

        repair = None if script.wants_detail(utterance) else followup.classify(utterance)
        try:
            if repair and self._last_answer:
                await self._handle_repair(repair, utterance, t0=started)
            else:
                await self._respond(utterance, t0=started)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Anything unhandled below this point — a provider, a parse — must
            # still end the turn with a voice. Silence is indistinguishable
            # from a dropped call.
            logger.exception("Turn failed", exc_info=exc)
            await self.send_error(str(exc), "response_error")
            response_id = self._active_response_id or _id("resp")
            if not self._active_response_id:
                await self._open_response(response_id)
            await self._speak_failure(response_id)
            await self._finish_response(response_id, "failed", "")

    async def _text_turn(self) -> None:
        # A client-driven `response.create`. The only one this agent expects
        # is the startup prompt that asks it to speak first.
        if not self._greeted:
            await self._speak_opening()
            return
        logger.debug("session %s: response.create after the opening; nothing to do", self.id)

    # ── speaking ─────────────────────────────────────────────────────────

    async def _open_response(self, response_id: str) -> None:
        self._active_response_id = response_id
        await self.send(
            {
                "type": "response.created",
                "response": {"id": response_id, "status": "in_progress", "object": "realtime.response"},
            }
        )

    async def _show(self, response_id: str, text: str, *, done: bool = False) -> None:
        """Put text in the on-screen transcript; `done` closes the reply with its full text."""
        event = {"response_id": response_id, "item_id": response_id, "content_index": 0}
        if done:
            event |= {"type": "response.output_audio_transcript.done", "transcript": text}
        else:
            event |= {"type": "response.output_audio_transcript.delta", "delta": text}
        await self.send(event)

    async def _voice(self, response_id: str, text: str, rendered: list[np.ndarray]) -> None:
        """Synthesise one chunk and pass it on as it is generated."""
        async with contextlib.aclosing(self.tts.stream(text, self.voice)) as audio:
            async for pcm in audio:
                rendered.append(pcm)
                await self._send_audio(response_id, pcm)

    async def _speak_opening(self) -> None:
        self._greeted = True
        if self._busy:
            await self._speak_line(config.BUSY_REPLY)
            await self._end_call(max(0.0, self._playing_until - time.monotonic()), reason="busy")
            return
        await self._speak_line(agent.opening(self.voice))

    async def _speak_line(self, line: str) -> None:
        """A line of fixed wording: nothing is generated before the caller hears a voice."""
        response_id = _id("resp")
        await self._open_response(response_id)
        self.history.append({"role": "assistant", "content": line})
        self._last_answer, self._last_answer_audio = line, None
        await self._show(response_id, line)
        rendered: list[np.ndarray] = []
        status = "completed"
        try:
            await self._voice(response_id, line, rendered)
            self._last_answer_audio = np.concatenate(rendered) if rendered else None
        except Exception as exc:  # noqa: BLE001 - the greeting is on screen either way
            status = "failed"
            await self.send_error(f"Speech synthesis failed: {exc}", "tts_error")
        await self._show(response_id, line, done=True)
        await self._finish_response(response_id, status, line)

    async def _respond(self, utterance: str, *, t0: float) -> None:
        """Answer one thing the caller said, from what GOSI publishes about it."""
        self._recorded_question = utterance
        self.history.append({"role": "user", "content": utterance})
        if manners := script.courtesy(utterance, self._last_answer):
            await self._speak_line(config.FAREWELL if manners == "bye" else config.THANKS_REPLY)
            if manners == "bye":
                await self._end_call(max(0.0, self._playing_until - time.monotonic()))
            return
        if script.asks_to_wait(utterance):
            answered = self._last_answer, self._last_answer_audio
            await self._speak_line(config.WAIT_REPLY)
            self._last_answer, self._last_answer_audio = answered  # "أعد" after the pause means the answer before it
            return
        if script.asks_what_we_offer(utterance) or (self._services_told and script.asks_for_more(utterance)):
            told = self._services_told if script.asks_for_more(utterance) else 0
            self._services_told = told + 1
            self._topic, self._topic_hits, self._last_question = "", [], ""
            await self._emit_sources(_id("resp"), [agent.SERVICES_PAGE])
            await self._speak_line(agent.SERVICES_REPLIES[min(told, len(agent.SERVICES_REPLIES) - 1)])
            return
        self._services_told = 0
        told = script.recalled(utterance, self._chat_history()[:-1])
        if told:
            await self._speak_line(f"قلت لك: {told}")
            return
        if told is None and script.asks_own_retirement_age(utterance, self._topic) and await self._tell_own_retirement_age(utterance):
            return
        if told is None and await self._tell_own_early_retirement(utterance):
            return
        response_id = _id("resp")
        await self._open_response(response_id)

        offer = script.last_question(self._last_answer)
        accepts = bool(offer) and script.is_yes(utterance)
        # "أكمل لك الباقي؟" - "ايه" asks for the rest, all of it.
        detail = script.wants_detail(utterance) or (accepts and script.offers_the_rest(offer))
        hits, context = await self._look_up(utterance, detail=detail)
        await self._send_sources(response_id, hits)
        notes = [agent.RECALL_NOTE] if told is not None else []
        if self._ended:
            notes.append(agent.ENDED_NOTE)
        if script.asks_for_more(utterance):
            notes.append(agent.MORE_NOTE)
        elif accepts:
            notes.append(agent.ACCEPTED_NOTE.format(offer=offer))
            if not detail:
                notes.append(agent.ACCEPTED_LIST_NOTE)
        notes.append(agent.DETAIL_NOTE if detail else agent.SHORT_NOTE)
        self._last_context = context
        # Nothing to weigh where nothing was looked up.
        length = ("وافياً كما طُلب منك أعلاه" if detail else "جملتان إلى ثلاث") if context else ""
        ask = partial(agent.build_messages, self._chat_history(), voice=self.voice, context=context, note=" ".join(notes))
        await self._stream_response(response_id, ask(length=length), t0=t0, plain=ask() if length else None)

    async def _tell_own_retirement_age(self, utterance: str) -> bool:
        """When this caller retires, from GOSI's table and the age they gave; False if they gave none.

        Not left to the model: with the figure in front of it, it still worked
        out another one a third of the time.
        """
        said = [m["content"] for m in self._chat_history() if m["role"] == "user"]
        age = live.own_retirement_age(said, datetime.now(live.RIYADH).date())
        if not age or "military" in knowledge.whose(said):
            return False
        self._topic, self._last_question = "سن التقاعد ومتى أتقاعد", utterance
        self._topic_hits = [knowledge.Hit(c, 1.0) for c in knowledge.load().chunks if c["title"].startswith(live.AGE_TABLE)][:1]
        await self._send_sources(_id("resp"), self._topic_hits)
        await self._speak_line(agent.own_age_reply(age))
        return True

    async def _tell_own_early_retirement(self, utterance: str) -> bool:
        """How long this caller has to go for early retirement, from GOSI's table and the years they gave; False if they did not."""
        said = [m["content"] for m in self._chat_history() if m["role"] == "user"]
        if "military" in knowledge.whose(said) or not script.asks_how_long_to_early_retirement(utterance, f"{self._topic} {self._last_question} {self._last_answer}"):
            return False
        asked = script.asked_for_years(self._last_answer)
        named = live.years_named(utterance) if asked else None
        then = named if asked == "then" else live.service_at_the_reform(utterance)
        # The years must be in this very reply, or the question in it: neither is guessed from an older subject.
        served = None if then is not None else named or live.own_service([utterance]) or (live.own_service(said) if script.asks_how_long_to_early_retirement(utterance) else None)
        today = datetime.now(live.RIYADH).date()
        own = live.own_early_retirement(today, served=served, then=then, said=said)
        if own is None:
            return False
        age = live.own_age(said, today)
        if age is not None and (age >= 60 or age + own["need"] - own["served"] >= 65):
            return False  # the ordinary age comes first: early retirement is no answer to them
        self._topic, self._last_question = "التقاعد المبكر ومدة الاشتراك المطلوبة", utterance
        self._topic_hits = [knowledge.Hit(c, 1.0) for c in knowledge.load().chunks if c["title"].startswith(live.EARLY_TABLE)][:1]
        await self._send_sources(_id("resp"), self._topic_hits)
        await self._speak_line(agent.own_early_reply(own, answered=then is not None))
        return True

    async def _look_up(self, utterance: str, *, detail: bool) -> tuple[list[knowledge.Hit], str]:
        """The pages for this question, and the text of them the model answers from.

        A question that names no subject carries on with the one under
        discussion: it is searched for together with it, and the pages already
        found for that subject stay in front of the model.
        """
        if script.is_courtesy(utterance):
            return [], ""
        limit = config.CONTEXT_CHARS + (4000 if detail else 0)
        query = script.without_detail(utterance) if script.wants_detail(utterance) else utterance
        talk = self._chat_history()[-REWRITE_TURNS:]
        rewritten = await self._reword(talk)
        systems = knowledge.whose([m["content"] for m in self._chat_history() if m["role"] == "user"])
        find = partial(knowledge.load().find, systems=systems)
        as_context = partial(knowledge.as_context, systems=systems)
        if knowledge.names_a_topic(utterance) or not self._topic:
            found = find(query, rewritten, top=config.CANDIDATES)
            if found:
                self._topic, self._topic_hits, self._last_question = utterance, found[:config.CONTEXT_HITS], ""
            return found[:config.CONTEXT_HITS], as_context(found[:config.CONTEXT_HITS], limit, extras=found[config.CONTEXT_HITS:])

        recent = script.topic(utterance, f"{self._topic} {self._last_question}".strip(), self._last_answer)
        found = find(query, rewritten, top=config.CANDIDATES, recent=recent, follows=True)
        hits = found[:config.CONTEXT_HITS]
        if len(knowledge.tokens(query)) > 1:
            self._last_question = utterance
        seen = {h.chunk["id"] for h in hits}
        earlier = as_context([h for h in self._topic_hits if h.chunk["id"] not in seen][:3], limit // 2, start=50)
        context = as_context(hits, limit, extras=found[config.CONTEXT_HITS:])
        return hits, f"{context}\n\n{agent.EARLIER}\n{earlier}" if earlier else context

    async def _send_sources(self, response_id: str, hits: list[knowledge.Hit]) -> None:
        """The pages the answer draws on, for the screen beside the call."""
        seen: dict[str, dict[str, str]] = {}
        for hit in hits:
            c = hit.chunk
            if len(seen) < 3:
                seen.setdefault(c["title"], {"title": c["title"], "group": c["group"], "url": c["url"], "kind": c["kind"]})
        if seen:
            await self._emit_sources(response_id, list(seen.values()))

    async def _emit_sources(self, response_id: str, sources: list[dict[str, str]]) -> None:
        if self.recorder is not None:
            self.recorder.add_sources(sources)
        await self.send({"type": "gosi.sources", "response_id": response_id, "sources": sources})

    async def _run_tool(self, response_id: str, call: dict[str, Any]) -> str:
        """Run one tool the model asked for; whatever happens, it gets an answer to speak from."""
        try:
            args = json.loads(call.get("arguments") or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments are not an object")
        except ValueError:
            return json.dumps({"error": "arguments were not valid JSON"})
        name = call.get("name")
        logger.info("session %s tool %s", self.id, name)
        if name == "calculate_pension":
            result = await live.calculate_pension(args)
            if "amount_sar" in result:
                await self._emit_sources(response_id, [{
                    "title": "حاسبة المعاش التقاعدي", "group": "نتيجة مباشرة من المؤسسة",
                    "url": live.CALCULATOR_URL, "kind": "live",
                }])
            return json.dumps(result, ensure_ascii=False)
        if name == "search_gosi":
            query = str(args.get("query") or "").strip()
            systems = knowledge.whose([m["content"] for m in self._chat_history() if m["role"] == "user"])
            found = knowledge.load().search(query, top=config.CANDIDATES, systems=systems)
            hits = found[:config.CONTEXT_HITS]
            await self._send_sources(response_id, hits)
            # Numbered on from what it already has, so a number it quotes is one entry.
            more = knowledge.as_context(hits, config.CONTEXT_CHARS // 2, extras=found[config.CONTEXT_HITS:], systems=systems, start=100)
            self._last_context = f"{self._last_context}\n\n{more}".strip()
            return more or "لا توجد نتائج."
        return json.dumps({"error": f"unknown tool {name}"})

    async def _handle_repair(self, kind: str, utterance: str, *, t0: float) -> None:
        """Serve "say that again" without treating it as a question."""
        self._recorded_question = utterance
        self.history.append({"role": "user", "content": utterance})
        response_id = _id("resp")
        await self._open_response(response_id)

        if kind == "repeat" and self._last_answer_audio is not None and not self._last_interrupted:
            # Replay the rendered audio: identical wording, and instant.
            await self._show(response_id, self._last_answer)
            await self._send_audio(response_id, self._last_answer_audio)
            await self._show(response_id, self._last_answer, done=True)
            logger.info("repeat served in %.0f ms", (time.perf_counter() - t0) * 1000)
            await self._finish_response(response_id, "completed", self._last_answer)
            return

        # "I didn't follow", or a repeat of a line that was cut short: say it
        # again in plainer words, from the same passages as before.
        messages = agent.build_messages(
            self._chat_history(), voice=self.voice,
            context=self._last_context, note=agent.CLARIFY_NOTE,
        )
        await self._stream_response(response_id, messages, t0=t0)

    async def _speak_failure(self, response_id: str) -> None:
        """Voice a short apology when a turn could not be completed."""
        try:
            await self._show(response_id, agent.FAILURE_REPLY)
            await self._voice(response_id, agent.FAILURE_REPLY, [])
        except Exception as exc:  # noqa: BLE001 - nothing left to fall back on
            logger.warning("Could not speak the failure notice: %s", exc)

    # ── the model's turns ────────────────────────────────────────────────

    async def _stream_response(
        self,
        response_id: str,
        messages: list[dict[str, Any]],
        *,
        t0: float,
        plain: list[dict[str, Any]] | None = None,
    ) -> None:
        """Speak a streamed reply, running any tools the model asks for on the way.

        Now and then all of it is working and no reply: then `plain`, the same
        question without the working, is asked instead.
        """
        transcript_parts: list[str] = []
        rendered: list[np.ndarray] = []
        tts_failed = False
        # Saying the farewell hangs up. Clear goodbyes never get this far, so
        # here it counts only as the whole reply; tacked onto an answer or a
        # question it is dropped.
        asked = False

        async def speak(chunk: str) -> None:
            nonlocal tts_failed
            heard = [m["content"] for m in self.history if m["role"] == "user"]
            told = [m["content"] for m in self.history if m["role"] == "assistant"]
            chunk = agent.without_a_guessed_rank(agent.without_misplaced_condolence(chunk, heard, told), heard)
            if not re.search(r"\w", chunk):
                return  # the guess was all of it
            first = not rendered
            transcript_parts.append(chunk)
            await self._show(response_id, chunk)
            if tts_failed:
                return  # Reported once; the text still reaches the screen.
            written = time.perf_counter()
            try:
                await self._voice(response_id, chunk, rendered)
            except Exception as exc:  # noqa: BLE001 - CancelledError is not an Exception
                tts_failed = True
                await self.send_error(f"Speech synthesis failed: {exc}", "tts_error")
                return
            if first and rendered:
                logger.info("first sentence out in %.0f ms (written after %.0f)", (time.perf_counter() - t0) * 1000, (written - t0) * 1000)

        try:
            for round_no in range(MAX_TOOL_ROUNDS + 1):
                calls: list[dict[str, Any]] = []
                # On the last round no tools are offered, so it must answer.
                tools = agent.TOOLS if round_no < MAX_TOOL_ROUNDS else None
                async for event in agent.speakable_chunks(agent.reply_only(providers.stream_chat(messages, tools=tools))):
                    if "tool_calls" in event:
                        calls = event["tool_calls"]
                        continue
                    if "cited" in event:
                        await self._send_sources(response_id, knowledge.numbered(self._last_context, event["cited"]))
                        continue
                    if "done" in event:
                        continue
                    chunk = event["text"]
                    # The farewell itself comes in two pieces, cut at its comma.
                    alone = not script.without_farewell(" ".join([*transcript_parts, chunk]))
                    if asked or script.asks_question(chunk) or not alone:
                        chunk = script.without_farewell(chunk)
                        if not chunk:
                            continue
                    asked = asked or script.asks_question(chunk)
                    await speak(chunk)
                if not calls:
                    break
                if not transcript_parts and any(c["name"] == "calculate_pension" for c in calls):
                    await speak(agent.HOLDING_LINE)
                results = await asyncio.gather(*(self._run_tool(response_id, c) for c in calls))
                messages = [
                    *messages,
                    {"role": "assistant", "content": None, "tool_calls": [
                        {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                        for c in calls
                    ]},
                    *({"role": "tool", "tool_call_id": c["id"], "content": r} for c, r in zip(calls, results)),
                ]
            if not transcript_parts and plain:
                logger.warning("No reply after the working; asking again without it")
                async for event in agent.speakable_chunks(agent.reply_only(providers.stream_chat(plain))):
                    if chunk := script.without_farewell(event.get("text", "")):
                        await speak(chunk)
            if not transcript_parts:
                raise RuntimeError("The model returned an empty reply.")

        except asyncio.CancelledError:
            # Cut short by a barge-in. Keep what was actually said: it belongs
            # in the history so the model knows what the caller heard.
            partial = " ".join(transcript_parts).strip()
            if partial:
                self.history.append({"role": "assistant", "content": partial})
                self._last_answer = partial
                self._last_answer_audio = np.concatenate(rendered) if rendered else None
            self._last_interrupted = True
            logger.info("Reply interrupted after %d chunk(s)", len(transcript_parts))
            raise
        except Exception as exc:
            await self.send_error(str(exc), "response_error")
            if not transcript_parts:
                # Nothing was spoken, so the caller is sitting in silence
                # with no idea the turn died. Say so rather than leaving the
                # line dead.
                await self._speak_failure(response_id)
            await self._finish_response(response_id, "failed", " ".join(transcript_parts))
            return

        full = " ".join(transcript_parts).strip()
        if full:
            self.history.append({"role": "assistant", "content": full})
            self._last_answer = full
            self._last_answer_audio = np.concatenate(rendered) if rendered else None
        self._last_interrupted = False
        await self._show(response_id, full, done=True)
        await self._finish_response(response_id, "completed", full)

        if script.is_farewell(full):
            await self._end_call(max(0.0, self._playing_until - time.monotonic()))

    async def _end_call(self, drain_seconds: float, *, reason: str = "farewell") -> None:
        """The agent said goodbye. Tell the client, so it can hang up.

        Audio reaches the browser far faster than it plays, so the farewell
        is still in the caller's ear when this is sent; `drain_ms` is how
        long the client should let playback run before closing the line.
        """
        self._ended = True
        logger.info("session %s: call ended by the agent (%s)", self.id, reason)
        await self.send(
            {
                "type": "gosi.call.ended",
                "reason": reason,
                "drain_ms": int(drain_seconds * 1000),
            }
        )

    async def _send_audio(self, response_id: str, pcm: np.ndarray) -> None:
        for offset in range(0, pcm.size, AUDIO_DELTA_SAMPLES):
            if self._user_speaking:
                # Someone is talking; stop feeding the speaker. If it turns
                # out to be noise the reply carries on from what comes next.
                return
            block = pcm[offset : offset + AUDIO_DELTA_SAMPLES]
            await self.send(
                {
                    "type": "response.output_audio.delta",
                    "response_id": response_id,
                    "item_id": response_id,
                    "content_index": 0,
                    "delta": base64.b64encode(block.tobytes()).decode("ascii"),
                }
            )
            now = time.monotonic()
            self._playing_until = max(now, self._playing_until) + block.size / config.OUTPUT_SAMPLE_RATE
            if self.recorder is not None:
                self.recorder.add_agent(block)
            # Yield to the event loop so an incoming barge-in is seen promptly.
            await asyncio.sleep(0)

    async def _finish_response(self, response_id: str, status: str, transcript: str) -> None:
        if self._active_response_id != response_id:
            return
        self._active_response_id = ""
        if self.recorder is not None:
            self.recorder.add_turn(self._recorded_question, transcript)
            self._recorded_question = ""
        await self.send(
            {
                "type": "response.done",
                "response": {
                    "id": response_id,
                    "object": "realtime.response",
                    "status": status,
                    "output": (
                        [
                            {
                                "id": response_id,
                                "type": "message",
                                "role": "assistant",
                                "content": [{"type": "output_audio", "transcript": transcript}],
                            }
                        ]
                        if transcript
                        else []
                    ),
                },
            }
        )

    def _chat_history(self) -> list[dict[str, Any]]:
        """Recent turns in OpenAI chat shape, minus our bookkeeping.

        Directive items (the client's "begin the call" prompt) are dropped:
        to the model they would read as something the caller said.
        """
        spoken = [m for m in self.history if not m.get("_directive")]
        return [
            {k: v for k, v in message.items() if not k.startswith("_")}
            for message in spoken[-MAX_HISTORY_MESSAGES:]
        ]
