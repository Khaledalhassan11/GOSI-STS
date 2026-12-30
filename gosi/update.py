"""Bring the knowledge up to date with gosi.gov.sa.

    python -m gosi.update            # everything: laws, services, pages, FAQs, contacts, news
    python -m gosi.update --quick    # FAQs, contacts, branches and news only
    python -m gosi.update --accept   # also take what was held back for looking cut short

The server runs this by itself (`gosi.live.keep_fresh`), as a separate process
so that a call in progress never waits for it.

Nothing half-read reaches a caller. A page that fails to load, or comes back
much shorter than it was, keeps its saved version and is tried again next time.
The new knowledge replaces the old one only when all of it has been built.

What changed is appended to data/gosi/changes.jsonl, old and new text side by
side; the outcome of the last run is in data/gosi/update.json.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures as cf
import json
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from gosi import agent, build_kb, cms, config, live, phrasing
from gosi.scrape import FROM_LIST, SEEDS, classify, fetch_page, is_fallback, slug, walk_links

logger = logging.getLogger("gosi.update")

STATE, CHANGES = build_kb.ROOT / "update.json", build_kb.ROOT / "changes.jsonl"
WORKERS = 6
SHRUNK = 0.6  # a payload with less than this share of its former text looks cut short
MISSING = 0.7  # and so does the knowledge with less than this share of a kind of entry
NEWEST = 20  # articles read again each day, in case they were corrected after publication
PHRASING_SECONDS = 240  # what is not written by then waits for the next run
PHRASING_PER_MINUTE = 60  # callers use the same model and its limit
QUICK = ("GetFaqsList", "GetContactUsContent", "GetAllNewsList")
# Pages behind a login or a form, and FAQ sections, which the lists already hold.
_NOT_PAGES = re.compile(r"ServiceDetails/|NewsDetails/|EventDetails/|/Faq/|^Search|^FAQ\d+$|^By(?:User|Subject)$|^ss/|^Login|Login$|^Appointments", re.I)


@dataclass
class Read:
    """What one pass over the site brought back."""

    fresh: dict[str, dict | None] = field(default_factory=dict)  # file under raw/ -> new content, None if taken down
    failed: list[str] = field(default_factory=list)
    held: list[str] = field(default_factory=list)
    pages_added: list[str] = field(default_factory=list)


def _length(node: Any) -> int:
    if isinstance(node, str):
        return len(node)
    if isinstance(node, dict):
        return sum(_length(v) for k, v in node.items() if k != "_source")
    return sum(map(_length, node)) if isinstance(node, list) else 0


def collect(*, quick: bool = False, accept: bool = False) -> Read:
    """Fetch, and keep the saved version of whatever does not come back whole."""
    out, saved = Read(), build_kb.Raw()

    def take(rel: str, endpoint: str, **params: str) -> dict | None:
        old = saved.get(rel)
        try:
            new = cms.get(endpoint, **params)
        except Exception as exc:  # noqa: BLE001 - one page must not cost the others
            logger.info("%s did not load: %r", rel, exc)
            out.failed.append(rel)
            return old
        if new.get("ReturnCode") and not (old or {}).get("ReturnCode"):
            out.failed.append(rel)
            return old
        if rel.startswith(("pages/", "news/")) and is_fallback(new, params):
            # The site answers a removed address with its home page.
            law = any(rel == f"pages/SystemsAndRegulations_{p}.json" for p in (*build_kb.LAWS, "RequiredDocuments", "Terminologies"))
            if law and not accept:
                out.held.append(rel)
                return old
            out.fresh[rel] = None
            return None
        if old and not accept and _length(new) < SHRUNK * _length(old):
            out.held.append(rel)
            return old
        if rel.startswith("pages/"):
            new["_source"] = {"endpoint": endpoint, **params}
        if new != old:
            out.fresh[rel] = new
        return new

    with cf.ThreadPoolExecutor(WORKERS) as pool:
        def every(jobs: list[tuple[str, str, dict]]) -> list[dict | None]:
            got = list(pool.map(lambda j: take(j[0], j[1], **j[2]), jobs))
            again = [i for i, j in enumerate(jobs) if j[0] in out.failed]
            if again and len(again) < max(4, len(jobs) / 4) and len(again) < len(jobs):
                # The site drops a few connections when asked for much at once: ask for those one by one.
                time.sleep(3)
                for i in again:
                    out.failed.remove(jobs[i][0])
                    got[i] = take(jobs[i][0], jobs[i][1], **jobs[i][2])
            return got

        payloads = every([(f"lists/{n}.json", n, {}) for n in (QUICK if quick else cms.LISTS)])
        now = build_kb.Raw(out.fresh)

        before = {n["PageName"]: n for n in saved.list("GetAllNewsList").get("NewsList") or [] if n.get("PageName")}
        recent = sorted(build_kb.recent_news(now), key=lambda n: n["ArticleDate"], reverse=True)
        articles = [
            n for i, n in enumerate(recent)
            if n != before.get(n["PageName"]) or not (build_kb.RAW / build_kb.news_file(n)).exists() or (not quick and i < NEWEST)
        ]
        payloads += every([(build_kb.news_file(n), "GetNewsContent", {"pageName": n["PageName"]}) for n in articles])
        if quick:
            return out

        payloads += every([
            (f"services/{kind}__{slug(sid)}.json", f"Get{kind}ServiceDetails", {"serviceUrlID": sid})
            for kind, sid in sorted(build_kb.listed_services(now))
        ])
        known = {f"pages/{s}.json": dict((saved.get(f"pages/{s}.json") or {}).get("_source") or {}) for s in saved.pages()}
        payloads += every([(rel, src.pop("endpoint"), src) for rel, src in known.items() if src])

        # Follow every link to a page not seen before, and the links on those in turn.
        seen = {rel.lower() for rel in known}
        links = [*SEEDS, *walk_links(payloads)]
        while links:
            routes = {}
            for kind, route in map(classify, links):
                rel = f"pages/{slug(route)}.json"
                if kind == "route" and route and route not in FROM_LIST and rel.lower() not in seen and not _NOT_PAGES.search(route):
                    seen.add(rel.lower())
                    routes[route] = rel
            links = []
            for found, rel in zip(pool.map(fetch_page, routes), routes.values()):
                if found:
                    out.fresh[rel] = found[1]
                    out.pages_added.append(rel)
                    links += walk_links(found[1])
    return out


# ── What changed ─────────────────────────────────────────────────────────


def _entries(chunks: list[dict]) -> dict[tuple[str, str, str], str]:
    """Whole entries: a long one is stored in parts."""
    whole: dict[tuple[str, str, str], str] = {}
    for c in chunks:
        key = (c["kind"], c["title"], c["url"])
        whole[key] = f"{whole[key]}\n{c['text']}" if key in whole else c["text"]
    return whole


def compare(old: list[dict], new: list[dict]) -> dict[str, list[dict]]:
    a, b = _entries(old), _entries(new)
    name = lambda key: dict(zip(("kind", "title", "url"), key))  # noqa: E731
    return {
        "added": [{**name(k), "after": b[k]} for k in b if k not in a],
        "changed": [{**name(k), "before": a[k], "after": b[k]} for k in b if k in a and a[k] != b[k]],
        "removed": [{**name(k), "before": a[k]} for k in a if k not in b],
    }


def check_whole(old: list[dict], new: list[dict]) -> None:
    had, has = Counter(c["kind"] for c in old), Counter(c["kind"] for c in new)
    for kind, n in had.items():
        if n >= 5 and has[kind] < MISSING * n:
            raise ValueError(f"{kind}: only {has[kind]} of {n} entries came back")


def to_review(chunks: list[dict]) -> list[str]:
    """What was written by hand from GOSI's pages and those pages no longer say."""
    published = {c["title"] for c in chunks if c["kind"] == "service"}
    gone = [t for _, _, titles in agent.SERVICES for t in titles if t not in published]
    return [f"fact: {name}" for name in live.unsupported(chunks)] + [f"service: {t}" for t in gone]


def add_questions(chunks: list[dict]) -> int:
    """Put the callers' questions beside the entries, written now for what is new or changed; how many have some."""
    try:
        asks = asyncio.run(phrasing.write(chunks, seconds=PHRASING_SECONDS, per_minute=PHRASING_PER_MINUTE))
    except Exception as exc:  # noqa: BLE001 - they help the search; the entry itself matters more
        logger.warning("Callers' questions were not written: %r", exc)
        asks = phrasing.saved()
    return len(chunks) - phrasing.attach(chunks, asks)


# ── One run ──────────────────────────────────────────────────────────────


def state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def full_due(now: datetime | None = None) -> bool:
    """An hour's grace, so that a daily read on a three-hour clock does not slip by three hours a day."""
    last = state().get("full_at")
    now = now or datetime.now(timezone.utc)
    return not last or now - datetime.fromisoformat(last) > timedelta(hours=config.FULL_REFRESH_HOURS - 1)


def run(*, quick: bool = False, accept: bool = False) -> dict:
    """Collect, check, build, then save. Raises, with nothing saved, if the result is not whole."""
    t0, stamp = time.perf_counter(), datetime.now(timezone.utc).isoformat(timespec="seconds")
    file = config.KNOWLEDGE_FILE
    old = json.loads(file.read_text(encoding="utf-8"))["chunks"] if file.exists() else []
    read = collect(quick=quick, accept=accept)
    lost = [n for n in QUICK if f"lists/{n}.json" in read.failed]
    if len(lost) == len(QUICK):
        raise ConnectionError("gosi.gov.sa is not answering")
    data = build_kb.build(read.fresh)
    if not accept:
        check_whole(old, data["chunks"])
    changes = compare(old, data["chunks"])
    counts = {k: len(v) for k, v in changes.items()}

    for rel, content in read.fresh.items():
        path = build_kb.RAW / rel
        if content is None:
            path.unlink(missing_ok=True)
        else:
            build_kb.save(content, path)
    review = to_review(data["chunks"])
    changed, asked = any(counts.values()), add_questions(data["chunks"])
    if changed or not file.exists() or asked > sum("asks" in c for c in old):
        build_kb.save(data, file)
        phrasing.tidy_up(data["chunks"])
    if changed:
        with CHANGES.open("a", encoding="utf-8") as log:
            log.write(json.dumps({"at": stamp, **changes, "review": review}, ensure_ascii=False) + "\n")
    last = state()
    result = {
        # Too many gaps to call it a full read: the next turn of the clock tries again.
        "checked_at": stamp, "full_at": last.get("full_at") if quick or len(read.failed) > 10 else stamp,
        "changed_at": stamp if changed else last.get("changed_at"),
        "entries": len(data["chunks"]), **counts, "without_questions": len(data["chunks"]) - asked, "failed": sorted(read.failed), "review": review,
        # A quick read does not look at laws and pages, so what was held there still is.
        "held": sorted({*read.held, *(h for h in last.get("held") or [] if quick)}),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    build_kb.save(result, STATE)
    _report(quick, result, changes)
    return result


def _report(quick: bool, r: dict, changes: dict[str, list[dict]]) -> None:
    logger.info(
        "%s read of gosi.gov.sa in %.0f s: %d entries, %d added, %d changed, %d removed",
        "Quick" if quick else "Full", r["seconds"], r["entries"], r["added"], r["changed"], r["removed"],
    )
    for what, entries in changes.items():
        for e in [e for e in entries if e["kind"] in {"law", "service"}][:20]:
            logger.info("  %s %s: %s", e["kind"], what, e["title"])
    if r["failed"]:
        logger.warning("%d did not load and keep their saved version: %s", len(r["failed"]), ", ".join(r["failed"][:8]))
    if r["held"]:
        logger.warning("Held back, much shorter than before (python -m gosi.update --accept takes them): %s", ", ".join(r["held"][:8]))
    if r["review"]:
        logger.warning("Written by hand and no longer on GOSI's pages, please review: %s", "; ".join(r["review"]))


def main() -> int:
    ap = argparse.ArgumentParser(description="Bring the knowledge up to date with gosi.gov.sa.")
    ap.add_argument("--quick", action="store_true", help="FAQs, contacts, branches and news only")
    ap.add_argument("--due", action="store_true", help="quick, or everything if the last full read is a day old")
    ap.add_argument("--accept", action="store_true", help="take what was held back for looking cut short")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        run(quick=args.quick or (args.due and not full_due()), accept=args.accept)
    except Exception as exc:  # noqa: BLE001 - stale knowledge beats none
        logger.warning("Update skipped, keeping the saved knowledge: %r", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
