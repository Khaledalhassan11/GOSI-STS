#!/usr/bin/env python3
"""Start the GOSI customer-service voice agent: realtime backend + browser UI.

    python run_gosi.py            # both, tail logs (Ctrl-C stops both)
    python run_gosi.py backend    # backend only
    python run_gosi.py demo       # web UI only

Works the same on Windows, macOS and Linux. Uses the interpreter it was started with, so run it from the
project's virtual environment:

    .venv\\Scripts\\python run_gosi.py      (Windows)
    .venv/bin/python run_gosi.py           (macOS / Linux)
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Load .env into this process so BOTH children inherit it. The backend reads
# .env itself; the web UI does not, and the two must agree on APP_PASSCODE
# and RECORDINGS_DIR or the dashboard gates one thing and lists another.
from gosi.config import load_dotenv  # noqa: E402

load_dotenv()

BACKEND_PORT = os.environ.get("REALTIME_PORT", "8765")
DEMO_PORT = os.environ.get("DEMO_PORT", "7860")


def _check_setup() -> None:
    if not (ROOT / ".env").exists():
        print("No .env found. Copy .env.example to .env and fill in GROQ_API_KEY and WITTIFY_TTS_API_KEY.")
        print("(Starting anyway: the UI loads, but the agent cannot hear or speak without keys.)\n")
    if not (ROOT / "data" / "gosi" / "knowledge.json").exists():
        print("No knowledge at data/gosi/knowledge.json. Collect it from GOSI's public site:")
        print("  python -m gosi.scrape && python -m gosi.build_kb\n")
    if not (ROOT / "demo" / "app" / "index.html").exists():
        print("The browser UI has not been built. It is a React app; build it once with:")
        print("  cd web && npm install && npm run build\n")


def start_backend() -> subprocess.Popen:
    env = {**os.environ, "REALTIME_PORT": BACKEND_PORT}
    print(f"-> realtime backend  ws://127.0.0.1:{BACKEND_PORT}/v1/realtime")
    return subprocess.Popen([sys.executable, "-m", "gosi.server"], cwd=ROOT, env=env)


def start_demo() -> subprocess.Popen:
    env = {
        **os.environ,
        # The browser dials the backend directly; the demo only needs to know
        # where it is (also used to proxy /api/service).
        "SPEECH_TO_SPEECH_URL": os.environ.get(
            "SPEECH_TO_SPEECH_URL", f"ws://localhost:{BACKEND_PORT}/v1/realtime"
        ),
    }
    print(f"-> web UI            http://127.0.0.1:{DEMO_PORT}/")
    return subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "--app-dir", "demo", "server:app",
            "--host", "127.0.0.1", "--port", DEMO_PORT,
        ],
        cwd=ROOT,
        env=env,
    )


def main(argv: list[str]) -> int:
    os.chdir(ROOT)
    _check_setup()
    which = argv[1] if len(argv) > 1 else "all"
    procs: list[subprocess.Popen] = []
    if which in {"all", "backend"}:
        procs.append(start_backend())
    if which in {"all", "demo"}:
        procs.append(start_demo())
    if not procs:
        print(__doc__)
        return 2
    print("\nOpen http://127.0.0.1:%s/ and start a call.  (Ctrl-C to stop)\n" % DEMO_PORT)

    def _stop(*_args) -> None:
        for proc in procs:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    try:
        while any(p.poll() is None for p in procs):
            time.sleep(0.5)
    finally:
        _stop()
        for proc in procs:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
