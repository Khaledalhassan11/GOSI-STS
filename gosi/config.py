"""Central configuration for the GOSI customer-service voice agent.

Every secret comes from the environment (see `.env.example`); nothing is
hardcoded here. `load_dotenv()` is called once at import so the CLI
entrypoints and the server pick up the same values.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env loader (no dependency on python-dotenv).

    Existing environment variables win, so `FOO=x python -m ...` still
    overrides the file.
    """
    env_path = path or REPO_ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


load_dotenv()


def _env(name: str, default: str = "") -> str:
    """An environment value, or `default` when it is unset *or blank*.

    A `.env` copied from the example with a value left empty ("TTS_VOICE=")
    should mean "use the default", not "use the empty string".
    """
    return os.environ.get(name, "").strip() or default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name) or default)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name) or default)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name).lower()
    if not raw:
        return default
    return raw not in {"0", "false", "no", "off"}


# ── Credentials ──────────────────────────────────────────────────────────
GROQ_API_KEY = _env("GROQ_API_KEY")
NABEH_API_KEY = _env("NABEH_API_KEY")
# Wittify scopes a key to one service, so speaking and hearing need one each.
WITTIFY_TTS_API_KEY = _env("WITTIFY_TTS_API_KEY") or _env("WITTIFY_API_KEY")
WITTIFY_ASR_API_KEY = _env("WITTIFY_ASR_API_KEY")

# ── Speech-to-text ───────────────────────────────────────────────────────
# The same 12 Saudi questions, clean and noisy (2026-12-29):
#   "nabeh"   -> cohere-asr-arabic: 6% / 14% of words wrong, slowest answer 1.4 s
#   "wittify" -> Faheem: writes the same text, but now and then stalls for 7 s,
#                and its firewall refuses some recordings outright
#   "groq"    -> whisper-large-v3-turbo: 18% / 36% wrong, though fastest (0.2 s)
# Which to ask first. Unset: the first of these whose key is there.
STT_PROVIDER = _env("STT_PROVIDER").lower()
if STT_PROVIDER not in {"nabeh", "wittify", "groq"}:
    STT_PROVIDER = "nabeh" if NABEH_API_KEY else "wittify" if WITTIFY_ASR_API_KEY else "groq"
# The others stand by: the next is asked when one fails or takes this long.
STT_PATIENCE_S = _env_float("STT_PATIENCE_S", 1.5)
STT_TIMEOUT_S = _env_float("STT_TIMEOUT_S", 15.0)
# https://docs.wittify.ai/en/Systems/API-Management/Speech-to-Text-API
WITTIFY_ASR_URL = _env("WITTIFY_ASR_URL", "https://api.wittify.ai/asr")
NABEH_STT_URL = _env("NABEH_STT_URL", "https://brain-api.nabeh.app/v1/audio/transcriptions")
NABEH_STT_MODEL = _env("NABEH_STT_MODEL", "cohere-asr-arabic")
GROQ_STT_MODEL = _env("GROQ_STT_MODEL", "whisper-large-v3-turbo")
STT_LANGUAGE = _env("STT_LANGUAGE", "ar")

# ── Language model (Groq) ────────────────────────────────────────────────
GROQ_BASE_URL = _env("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
# On Groq every model has a token limit of its own, so another can answer when the
# first is at its limit, slow or withdrawn: the older Qwen, whose answers are nearly
# as good, and gpt-oss after it.
# Finding the page is done by Qwen and gpt-oss together, each catching what the other misses.
# Answering is left to Qwen: with the same pages in front of it, and 90 answers
# marked against GOSI's pages, it was right 87% of the time and gpt-oss 69%. As
# a checker of Qwen's answers gpt-oss spoiled more than it mended (2026-12-30).
GROQ_LLM_MODEL = _env("GROQ_LLM_MODEL", "qwen/qwen3.8-27b")
GROQ_STANDIN_MODEL = _env("GROQ_STANDIN_MODEL", "qwen/qwen3.6-27b")
GROQ_HELPER_MODEL = _env("GROQ_HELPER_MODEL", "openai/gpt-oss-120b")
# Low, so the same question gets the same answer.
LLM_TEMPERATURE = _env_float("LLM_TEMPERATURE", 0.1)
# A spoken answer is a few short sentences; a low cap also stops a runaway
# answer from talking over the caller. Reasoning tokens count towards it.
# Includes the hidden reasoning: at 1200 a hard question was cut off mid-word.
LLM_MAX_TOKENS = _env_int("LLM_MAX_TOKENS", 2500)
# How much the answering model thinks first. Unset: what suits the model (see
# providers.effort). With thinking, Qwen keeps a caller waiting for seconds.
LLM_REASONING_EFFORT = _env("LLM_REASONING_EFFORT")
# An answer that has not begun by now is asked of the other model as well.
LLM_PATIENCE_S = _env_float("LLM_PATIENCE_S", 2.5)
# The longest silence from the answering model before it is asked again. With the
# client's own 60 s for each attempt, a caller once waited close to four minutes.
LLM_STALL_S = _env_float("LLM_STALL_S", 10.0)
# Before the search, both models put the caller's question in GOSI's own words with
# what the call is about filled in ("كم شهر؟" -> "كم تبلغ مدة صرف تعويض الأمومة؟").
# About half a second, begun while waiting to see whether the caller goes on. Past
# this patience the caller's own words are searched alone; 0 turns the step off.
REWRITE_PATIENCE_S = _env_float("REWRITE_PATIENCE_S", 1.5)

# ── Text-to-speech (Wittify "Faseeh", Saudi Arabic) ──────────────────────
# A streaming WebSocket: one connection per call, audio arrives while the
# sentence is still being generated.
# https://docs.wittify.ai/en/Systems/API-Management/Text-to-Speech-API
# The docs name wss://api.wittify.ai/tts, which speaks the same protocol but
# answers our key with "Invalid API key". This address accepts it. A key made in the Wittify console may need the other.
WITTIFY_URL = "wss://faseeh.wittify.ai/wittify_tts/v1/tts/stream"
WITTIFY_TTS_URL = _env("WITTIFY_TTS_URL", WITTIFY_URL)
# How the app names itself to the services; Cloudflare refuses some default client names.
USER_AGENT = "gosi-voice-agent/1.0"
# Wittify only answers servers it has allowed. Anywhere else, WITTIFY_TTS_URL is
# the address of a gateway on an allowed server, and this is its X-Gateway-Token.
WITTIFY_GATEWAY_TOKEN = _env("WITTIFY_GATEWAY_TOKEN")
# "browser": the caller's browser holds the connection to Wittify and passes it
# on (demo/ws/wittify-relay.js), which works from any server as long as the
# caller is in Saudi Arabia. It needs the key, so it is only ever given one over
# a call that is behind the passcode. Give it a key of its own where possible:
# speech only, with an expiry date.
WITTIFY_VIA = _env("WITTIFY_VIA", "server").lower()
if WITTIFY_VIA == "browser" and not _env("APP_PASSCODE"):
    logging.getLogger(__name__).error("WITTIFY_VIA=browser needs APP_PASSCODE: without a login, anyone could take the key.")
    WITTIFY_VIA = "server"
WITTIFY_BROWSER_API_KEY = _env("WITTIFY_BROWSER_API_KEY") or WITTIFY_TTS_API_KEY
WITTIFY_DIALECT = _env("WITTIFY_DIALECT", "najdi")
# Wittify answers only from Saudi Arabia (tested 31 December 2026: Riyadh and Jeddah get
# through; Frankfurt, the US, Singapore, London and Dubai do not). Elsewhere every
# request, whatever its key, gets a page with these words.
WITTIFY_ELSEWHERE = "Unavailable in Your Region"
TTS_NATIVE_SAMPLE_RATE = 48_000
TTS_TIMEOUT_S = _env_float("TTS_TIMEOUT_S", 20.0)

# The agent introduces itself by its voice's name, so a male voice never says
# "معك ريم"; the prompt is told which grammatical gender to use.
PERSONAS: dict[str, tuple[str, str]] = {
    "reem": ("ريم", "f"), "raghad": ("رغد", "f"), "jawaher": ("جواهر", "f"),
    "aljawhara": ("الجوهرة", "f"), "danah": ("دانة", "f"), "maha": ("مها", "f"),
    "mohammed": ("محمد", "m"), "rakan": ("راكان", "m"), "abdulaziz": ("عبدالعزيز", "m"),
    "baraa": ("براء", "m"), "muhannad": ("مهند", "m"),
}
# Wittify also announces "yazeed", which sounds female (about 210 Hz), and
# "kadi", which nobody has listened to yet. Both are left out.
_SPELLINGS = {"muhammad": "mohammed", "mohammad": "mohammed", "mohamed": "mohammed", "dana": "danah"}
DEFAULT_VOICE = "muhannad"
TTS_VOICE = _env("TTS_VOICE", DEFAULT_VOICE).lower()
TTS_VOICE = _SPELLINGS.get(TTS_VOICE, TTS_VOICE)
if TTS_VOICE not in PERSONAS:
    TTS_VOICE = DEFAULT_VOICE
TTS_VOICES = tuple(PERSONAS)


def persona(voice: str) -> tuple[str, str]:
    """(agent name, grammatical gender) for a voice; the default voice's if unknown."""
    return PERSONAS.get((voice or "").lower()) or PERSONAS[TTS_VOICE]


# ── Audio plumbing ───────────────────────────────────────────────────────
# The browser client's playback worklet is pinned to 16 kHz
# (demo/ws/s2s-ws-client.js OUTPUT_SAMPLE_RATE), so everything we emit is
# resampled to this rate.
INPUT_SAMPLE_RATE = 16_000
OUTPUT_SAMPLE_RATE = 16_000

# ── Turn detection ───────────────────────────────────────────────────────
VAD_THRESHOLD = _env_float("VAD_THRESHOLD", 0.5)
VAD_MIN_SPEECH_MS = _env_int("VAD_MIN_SPEECH_MS", 200)
# How long a pause ends the caller's turn. Directly on the critical path,
# so it is the first knob for perceived latency; below ~500 ms it starts
# cutting people off mid-sentence, which costs far more than it saves.
VAD_SILENCE_MS = _env_int("VAD_SILENCE_MS", 550)
# Kept from before the speech began, besides the VAD_MIN_SPEECH_MS it takes to
# recognise it. With less the first word goes missing: it was heard right in 31
# of 44 questions with 120 ms in all, in 41 with 320 or 500 (2026-12-31).
VAD_SPEECH_PAD_MS = _env_int("VAD_SPEECH_PAD_MS", 300)
VAD_MAX_UTTERANCE_MS = _env_int("VAD_MAX_UTTERANCE_MS", 30_000)
# After the VAD calls the end of an utterance, wait this long for the
# caller to carry on before treating it as a finished turn. People pause
# mid-thought ("أبي أعرف…" … "عن ساند"), and answering each half
# separately is worse than a short wait. Nearly free: transcription of the
# first fragment runs during the window and takes longer than the window.
TURN_GRACE_MS = _env_int("TURN_GRACE_MS", 900)
# And this much longer when what was heard plainly stops short ("أبي أعرف عن").
UNFINISHED_GRACE_MS = _env_int("UNFINISHED_GRACE_MS", 1500)

# ── The organisation ─────────────────────────────────────────────────────
COMPANY_NAME = _env("COMPANY_NAME", "المؤسسة العامة للتأمينات الاجتماعية")
SUPPORT_NUMBER = _env("SUPPORT_NUMBER", "199044")
SUPPORT_NUMBER_ABROAD = _env("SUPPORT_NUMBER_ABROAD", "920014000")
WEBSITE = _env("WEBSITE", "gosi.gov.sa")
APP_NAME = _env("APP_NAME", "تطبيق GOSI")

# ── Knowledge ────────────────────────────────────────────────────────────
# Written by `python -m gosi.update`, which the server also runs by itself.
KNOWLEDGE_FILE = Path(_env("KNOWLEDGE_FILE", str(REPO_ROOT / "data" / "gosi" / "knowledge.json")))
# What changes a page's ruling and stands on another page; see `knowledge.digest`.
NOTES_FILE = Path(_env("NOTES_FILE", str(REPO_ROOT / "data" / "gosi" / "notes.json")))
SCENARIOS_FILE = REPO_ROOT / "data" / "gosi" / "scenarios.json"
# How much of what the search finds goes in front of the model. The page that
# answers is there for 97% of 270 questions with 12000 characters, 92% with 8000.
CONTEXT_CHARS = _env_int("CONTEXT_CHARS", 12000)
CANDIDATES = _env_int("CANDIDATES", 40)
# The first few with the parts before and after them; the rest as they are.
CONTEXT_HITS = _env_int("CONTEXT_HITS", 3)
# Read FAQs, contacts, branches and news again from GOSI's public content API at
# startup and on this interval. 0 turns all updating off (fully offline knowledge).
LIVE_REFRESH_MINUTES = _env_int("LIVE_REFRESH_MINUTES", 180)
# And everything else (laws, services, every other page) once in this many hours.
FULL_REFRESH_HOURS = _env_int("FULL_REFRESH_HOURS", 24)

# ── Fixed lines ──────────────────────────────────────────────────────────
# {agent} the persona's name, {role} مساعدة/مساعد, {company} COMPANY_NAME
OPENING = _env(
    "OPENING",
    "السلام عليكم ورحمة الله، حياك الله في التأمينات الاجتماعية. معك {agent}، {role}. تفضل، كيف أقدر أخدمك؟",
)
# The agent ends the call with this sentence, and the server recognises it
# (see gosi/script.py) to hang up.
FAREWELL = _env("FAREWELL", "شكراً لتواصلك مع التأمينات الاجتماعية، في أمان الله.")
# The reply to thanks that is not yet a goodbye.
THANKS_REPLY = _env("THANKS_REPLY", "العفو، حياك الله. تبي أساعدك بشي ثاني؟")
# The reply to "لحظة": the line stays open.
WAIT_REPLY = _env("WAIT_REPLY", "تفضل، خذ راحتك. أنا معك على الخط.")
# Calls held at once; the next caller hears BUSY_REPLY and the line closes. The
# hosted model answers about 15 people talking at the same time on this account.
MAX_CALLS = _env_int("MAX_CALLS", 15)
BUSY_REPLY = _env("BUSY_REPLY", "حياك الله في التأمينات الاجتماعية. جميع الخطوط مشغولة الآن، فضلاً أعد الاتصال بعد دقائق.")
# Spoken when a turn fails outright. Silence after the caller speaks is the
# worst outcome: they cannot tell a dropped line from an agent still thinking.
FAILURE_REPLY = _env("FAILURE_REPLY", "عذراً، صار خلل تقني مؤقت. ممكن تعيد كلامك؟")

# ── Call recording ───────────────────────────────────────────────────────
# One stereo WAV per call (caller left, agent right) plus a JSON sidecar
# with the outcome of the call, for the review dashboard. In a container
# deploy RECORDINGS_DIR must be on a persistent volume.
RECORDING_ENABLED = _env_bool("RECORDING_ENABLED", True)
RECORDINGS_DIR = _env("RECORDINGS_DIR", str(REPO_ROOT / "recordings"))
# A structured outcome (topic, resolved or not, what went unanswered), written
# by the same model that held the call. Off means the dashboard shows the
# verbatim transcript and nothing else.
RECORDING_SUMMARY = _env_bool("RECORDING_SUMMARY", True)
RECORDING_SUMMARY_CHARS = _env_int("RECORDING_SUMMARY_CHARS", 6000)

# ── Server ───────────────────────────────────────────────────────────────
REALTIME_HOST = _env("REALTIME_HOST", "127.0.0.1")
REALTIME_PORT = _env_int("REALTIME_PORT", 8765)


def require(name: str, value: str) -> str:
    if not value:
        raise RuntimeError(
            f"{name} is not set. Copy .env.example to .env and fill it in, "
            f"or export {name} before starting."
        )
    return value
