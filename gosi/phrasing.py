"""How callers ask for what GOSI publishes.

    python -m gosi.phrasing          # writes what is missing for the saved knowledge

The search matches words, and a caller's words are not GOSI's: nobody on the
phone says "منفعة التعطل عن العمل". So beside every entry stand a few questions
as people say them, written once by the language model and searched together
with the entry's own text. They are never shown to the model that answers, so a
clumsy one can misplace a page but not put a word in the agent's mouth.

Each is kept under a fingerprint of the entry it was written for: when GOSI
changes a page, `gosi.update` has only that page's questions written again.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from pathlib import Path

import httpx

from gosi import config
from gosi.build_kb import ROOT, save

logger = logging.getLogger(__name__)

FILE = ROOT / "asks.json"
PROMPT = """أمامك مادة من موقع المؤسسة العامة للتأمينات الاجتماعية السعودية. حدد أولاً ما الذي تقرره هذه المادة تحديداً، ثم اكتب كيف يسأل عنه شخص عادي بالهاتف لا يعرف مصطلحات الموقع.

اكتب ستة أسطر:
الأسطر 1 إلى 4: أسئلة بلهجة سعودية عامية، جواب كل منها منصوص في المادة نفسها. نوّع الكلمات والأفعال، واستبدل بكل مصطلح رسمي ما يقوله الناس عنه. إن قررت المادة عدة أحكام فاسأل عن أحكام مختلفة منها.
السطر 5: السؤال الرئيسي بعربية فصيحة بسيطة، بمرادفات لم ترد في العنوان.
السطر 6: من 6 إلى 12 كلمة أو عبارة قصيرة يقولها الناس عن هذا الموضوع بعينه، تفصلها فواصل.

إن كانت المادة تخص فئة (عسكري، موظف حكومي، صاحب منشأة، وريث، غير سعودي، مشترك اختياري، من بدأ العمل بعد يوليو 2024) فاذكرها كما يعرّف المتصل بنفسه.
لا تُدخل في سؤال حالة لا تذكرها المادة. ابدأ بالسؤال مباشرة بلا نداء ("يا أخي"). لا تكتب الجواب ولا كلمة "المادة". بلا ترقيم ولا عناوين."""
# What one request may take from the account's 250,000 tokens a minute.
_PER_MINUTE = 200
_TOGETHER = 12


def key(chunk: dict) -> str:
    return hashlib.md5(f"{chunk['group']}\n{chunk['title']}\n{chunk['text']}".encode()).hexdigest()[:16]


def saved(path: Path | None = None) -> dict[str, list[str]]:
    try:
        return json.loads((path or FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def attach(chunks: list[dict], asks: dict[str, list[str]]) -> int:
    """Put each entry's questions beside it; how many entries have none."""
    missing = 0
    for c in chunks:
        if found := asks.get(key(c)):
            c["asks"] = found
        else:
            c.pop("asks", None)
            missing += 1
    return missing


def _useful(lines: list[str]) -> list[str]:
    """The questions, and the line of keywords; a stray line in between is an answer, which belongs to no caller."""
    lines = [line for line in lines if len(line) > 5][:7]
    return [line for i, line in enumerate(lines) if line.endswith("؟") or i == len(lines) - 1 or line.count("،") > 2]


async def _write(client: httpx.AsyncClient, chunk: dict) -> list[str]:
    body = {
        "model": config.GROQ_HELPER_MODEL, "temperature": 0.4, "max_tokens": 900, "reasoning_effort": "low",
        "messages": [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": f"القسم: {chunk['group']}\nالعنوان: {chunk['title']}\n{chunk['text']}"},
        ],
    }
    for attempt in range(5):
        try:
            r = await client.post(f"{config.GROQ_BASE_URL}/chat/completions", headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"}, json=body)
            if r.status_code == 200:
                text = r.json()["choices"][0]["message"]["content"] or ""
                lines = [re.sub(r"^\s*(?:[-•–*]|\d+[.)\-])\s*", "", line).strip() for line in text.splitlines()]
                # Whatever follows a question is its answer, which is not what the caller says.
                lines = [re.sub(r"؟.*", "؟", line).removeprefix("كلمات مفتاحية:").strip()[:200] for line in lines]
                lines = _useful(lines)
                if len(lines) >= 3:
                    return lines
            elif r.status_code in (400, 401, 403, 404):
                return []
        except (httpx.HTTPError, ValueError, KeyError, IndexError):
            pass
        await asyncio.sleep(3 * (attempt + 1))
    return []


async def write(chunks: list[dict], *, seconds: float | None = None, path: Path | None = None, per_minute: int = _PER_MINUTE) -> dict[str, list[str]]:
    """Questions for every entry that has none yet, saved as they come in. Stops after `seconds`; the rest wait for the next run."""
    asks = saved(path)
    if not config.GROQ_API_KEY:
        return asks
    todo = list({key(c): c for c in chunks if key(c) not in asks}.items())
    if not todo:
        return asks
    until = time.monotonic() + seconds if seconds else float("inf")
    gate, beat, last = asyncio.Semaphore(_TOGETHER), asyncio.Lock(), [0.0]
    async with httpx.AsyncClient(timeout=60) as client:
        async def one(k: str, chunk: dict) -> None:
            async with gate:
                async with beat:  # a call in progress needs its share of the same limit
                    await asyncio.sleep(max(0.0, last[0] + 60 / per_minute - time.monotonic()))
                    last[0] = time.monotonic()
                if time.monotonic() < until and (lines := await _write(client, chunk)):
                    asks[k] = lines
                    if len(asks) % 200 == 0:
                        save(asks, path or FILE)
        await asyncio.gather(*(one(k, c) for k, c in todo))
    save(asks, path or FILE)
    logger.info("Callers' questions written for %d of %d new or changed entries", sum(k in asks for k, _ in todo), len(todo))
    return asks


def tidy_up(chunks: list[dict], path: Path | None = None) -> None:
    """Forget the questions of entries that are gone, once there are many."""
    asks, live = saved(path), {key(c) for c in chunks}
    if len(asks) > len(live) * 1.5 + 100:
        save({k: v for k, v in asks.items() if k in live}, path or FILE)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    data = json.loads(config.KNOWLEDGE_FILE.read_text(encoding="utf-8"))
    left = attach(data["chunks"], asyncio.run(write(data["chunks"])))
    save(data, config.KNOWLEDGE_FILE)
    print(len(data["chunks"]) - left, "entries have callers' questions;", left, "do not")


if __name__ == "__main__":
    main()
