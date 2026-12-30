"""Re-extract the outcome of calls already recorded.

    python -m gosi.resummarise              # only what an older extractor wrote
    python -m gosi.resummarise --all        # every sidecar
    python -m gosi.resummarise --dir PATH   # somewhere other than RECORDINGS_DIR

The outcome fields the dashboard shows are extracted once, when the call ends.
A recording made before a field existed keeps its older summary. This re-reads the transcript from each sidecar and applies the
same prompt the live recorder uses. The audio is never touched, and a sidecar
is rewritten atomically.

The backend runs this pass itself at startup (see gosi.server), so a deploy
that adds a field brings the recordings already on the disk up to date
without anyone remembering to run it by hand.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from gosi import config, providers
from gosi.recording import SUMMARY_SCHEMA, summarise_turns, summary_is_stale

# How many recordings the startup pass re-reads in one boot. Each one is a
# model call, so a long backlog catches up over a few restarts rather than
# holding a deploy open. The hand-run CLI has no limit.
STARTUP_LIMIT = 25


async def refresh(
    directory: Path | str,
    *,
    everything: bool = False,
    limit: int | None = None,
    report: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """Re-summarise the recordings in `directory` that need it.

    Returns how many were updated, skipped and failed. `report` takes one
    line per recording touched: the CLI prints it, the server logs it.
    """
    say = report or (lambda _line: None)
    counts = {"updated": 0, "skipped": 0, "failed": 0}
    for path in sorted(Path(directory).glob("*.json")):
        if limit is not None and counts["updated"] >= limit:
            counts["skipped"] += 1
            continue
        try:
            meta: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            say(f"skip  {path.name}: unreadable ({exc})")
            counts["failed"] += 1
            continue
        if not (meta.get("turns") or []):
            counts["skipped"] += 1  # No transcript: there is nothing to re-read.
            continue
        if not everything and not summary_is_stale(meta):
            counts["skipped"] += 1
            continue

        fresh = await summarise_turns(meta["turns"])
        if not fresh:
            say(f"fail  {path.name}: the model returned nothing usable")
            counts["failed"] += 1
            continue

        meta["summary"] = fresh
        # The stamp is what keeps this pass from re-reading the same call on
        # every boot when the model simply has nothing more to say about it.
        meta["summary_schema"] = SUMMARY_SCHEMA
        meta["summarised_at"] = datetime.now(tz=timezone.utc).isoformat(timespec="seconds")
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)  # Atomic: the dashboard never reads a half-written row.

        say(f"ok    {path.name}: {fresh['category']} -> {fresh['outcome']}")
        counts["updated"] += 1
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="re-summarise every recording, not only outdated ones")
    parser.add_argument("--dir", type=Path, default=Path(config.RECORDINGS_DIR))
    args = parser.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except AttributeError:
        pass
    config.require("GROQ_API_KEY", config.GROQ_API_KEY)

    if not sorted(args.dir.glob("*.json")):
        print(f"No recordings in {args.dir}")
        return 0

    async def runner() -> int:
        try:
            counts = await refresh(args.dir, everything=args.all, report=print)
        finally:
            await providers.aclose()
        print(f"{counts['updated']} updated, {counts['skipped']} skipped, {counts['failed']} failed")
        return 1 if counts["failed"] and not counts["updated"] else 0

    return asyncio.run(runner())


if __name__ == "__main__":
    raise SystemExit(main())
