"""Silero VAD (ONNX) turn detection.

Energy thresholds are not good enough for a demo that will be run in a room
with other people in it. Silero is a 2 MB ONNX model and runs a 32 ms window
in well under a millisecond, so it costs nothing on the audio path and is far
more robust to background noise.

The model is fetched once into `gosi/models/` on first use.
"""

from __future__ import annotations

import logging
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np

from gosi import config

logger = logging.getLogger(__name__)

MODEL_URL = "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
MODEL_PATH = Path(__file__).resolve().parent / "models" / "silero_vad.onnx"

# Silero v5 is fixed at 512-sample windows for 16 kHz input (32 ms), and the
# ONNX graph expects the previous window's last 64 samples prepended as
# context. Feeding a bare 512 frame returns ~0 for everything, silently.
WINDOW = 512
CONTEXT = 64
# A window that never rises above this (of 32768) holds nobody's voice: a closed
# noise gate, a silent room. The network is not asked about it, which is most of
# a call and was half of what a caller cost the processor.
QUIET = 64


def ensure_model() -> Path:
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        return MODEL_PATH
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading Silero VAD to %s", MODEL_PATH)
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)  # noqa: S310 - pinned URL
    return MODEL_PATH


@lru_cache(maxsize=1)
def _network():
    """The model, loaded once for every call: what a call remembers is passed in and out of it.

    A copy for each took 11 MB, and a dozen callers at once ran a 512 MB server
    out of memory (seen live, 2026-12-31).
    """
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    options.log_severity_level = 3
    options.enable_cpu_mem_arena = False
    return ort.InferenceSession(str(ensure_model()), sess_options=options, providers=["CPUExecutionProvider"])


class SileroVad:
    """Frame-level speech probability with its own recurrent state."""

    def __init__(self) -> None:
        self._session = _network()
        self._sample_rate = np.array(config.INPUT_SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, CONTEXT), dtype=np.float32)

    def probability(self, frame: np.ndarray) -> float:
        """Speech probability for exactly one `WINDOW` frame of float32 audio."""
        window = frame.reshape(1, -1).astype(np.float32)
        padded = np.concatenate([self._context, window], axis=1)
        outputs = self._session.run(
            None,
            {"input": padded, "state": self._state, "sr": self._sample_rate},
        )
        self._state = outputs[1]
        self._context = padded[:, -CONTEXT:]
        return float(outputs[0][0][0])


class TurnDetector:
    """Turns a stream of PCM16 into speech-start / speech-end events.

    Feed `push()` arbitrary-length PCM16 chunks; it buffers into 32 ms windows
    and reports transitions. Audio is retained from `speech_pad_ms` *before*
    the trigger so the utterance handed to the ASR is not clipped.
    """

    def __init__(self) -> None:
        self._vad = SileroVad()
        self._tail = np.empty(0, dtype=np.int16)

        self._speech_frames = 0
        self._silence_frames = 0
        self._triggered = False

        # Whole-session sample counter, so event timestamps line up with the
        # browser's own recording of what it sent.
        self._samples_seen = 0
        self._speech_start_sample = 0

        rate = config.INPUT_SAMPLE_RATE
        self._min_speech_frames = max(1, int(config.VAD_MIN_SPEECH_MS * rate / 1000 / WINDOW))
        # Rolling pre-roll used to prepend context to a detected utterance. It
        # also holds the frames that trip the detector, so it must be longer
        # than those or the utterance would begin after its own first sound.
        self._pad_samples = int(config.VAD_SPEECH_PAD_MS * rate / 1000) + self._min_speech_frames * WINDOW
        self._preroll = np.empty(0, dtype=np.int16)
        self._utterance: list[np.ndarray] = []

        self._min_silence_frames = max(1, int(config.VAD_SILENCE_MS * rate / 1000 / WINDOW))
        self._max_utterance_samples = int(config.VAD_MAX_UTTERANCE_MS * rate / 1000)

    @property
    def triggered(self) -> bool:
        return self._triggered

    def reset(self) -> None:
        self._vad.reset()
        self._tail = np.empty(0, dtype=np.int16)
        self._speech_frames = 0
        self._silence_frames = 0
        self._triggered = False
        self._preroll = np.empty(0, dtype=np.int16)
        self._utterance = []

    def _ms(self, sample_index: int) -> int:
        return int(sample_index * 1000 / config.INPUT_SAMPLE_RATE)

    def push(self, pcm16: bytes) -> list[dict]:
        """Consume audio and return zero or more turn events.

        Events are `{"type": "speech_started", "audio_start_ms": int}` and
        `{"type": "speech_stopped", "audio_end_ms": int, "audio": bytes}`.
        """
        chunk = np.frombuffer(pcm16, dtype=np.int16)
        if chunk.size == 0:
            return []

        samples = np.concatenate([self._tail, chunk]) if self._tail.size else chunk
        usable = (samples.size // WINDOW) * WINDOW
        self._tail = samples[usable:].copy()

        events: list[dict] = []
        for offset in range(0, usable, WINDOW):
            frame = samples[offset : offset + WINDOW]
            events.extend(self._consume_frame(frame))
        return events

    def _consume_frame(self, frame: np.ndarray) -> list[dict]:
        events: list[dict] = []
        frame_start_sample = self._samples_seen
        self._samples_seen += WINDOW

        audible = max(int(frame.max()), -int(frame.min())) > QUIET
        is_speech = audible and self._vad.probability(frame.astype(np.float32) / 32768.0) >= config.VAD_THRESHOLD

        if self._triggered:
            self._utterance.append(frame)
        else:
            self._preroll = np.concatenate([self._preroll, frame])
            if self._preroll.size > self._pad_samples:
                self._preroll = self._preroll[-self._pad_samples :]

        if not self._triggered:
            if is_speech:
                self._speech_frames += 1
                if self._speech_frames >= self._min_speech_frames:
                    self._triggered = True
                    self._silence_frames = 0
                    # Seed the utterance with the pre-roll plus the frames that
                    # tripped the detector, which are already inside it.
                    self._utterance = [self._preroll.copy()]
                    self._speech_start_sample = max(
                        0, frame_start_sample - self._preroll.size + WINDOW
                    )
                    self._preroll = np.empty(0, dtype=np.int16)
                    events.append(
                        {
                            "type": "speech_started",
                            "audio_start_ms": self._ms(self._speech_start_sample),
                        }
                    )
            else:
                self._speech_frames = 0
            return events

        # Triggered: watch for the closing pause.
        if is_speech:
            self._silence_frames = 0
        else:
            self._silence_frames += 1

        utterance_samples = sum(part.size for part in self._utterance)
        ended = self._silence_frames >= self._min_silence_frames
        overlong = utterance_samples >= self._max_utterance_samples

        if ended or overlong:
            audio = np.concatenate(self._utterance) if self._utterance else np.empty(0, np.int16)
            events.append(
                {
                    "type": "speech_stopped",
                    "audio_end_ms": self._ms(frame_start_sample + WINDOW),
                    "audio": audio.tobytes(),
                    "reason": "max_duration" if overlong and not ended else "silence",
                }
            )
            self._triggered = False
            self._speech_frames = 0
            self._silence_frames = 0
            self._utterance = []
            self._preroll = np.empty(0, dtype=np.int16)
        return events
