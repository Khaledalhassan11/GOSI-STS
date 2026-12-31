"""Many callers at once, against a running agent: does it stay up, and does the next call still get through?

    python tests/callers.py [callers] [seconds] [address]

Speaks no words and needs no keys: each caller sends loud noise in bursts, so
the detector, the recording and the hearing all have work to do.
"""

import asyncio
import base64
import json
import sys

import numpy as np
import websockets

RATE, FRAME = 16_000, 1_280  # 80 ms at a time, as the page sends it


async def call(address: str, seconds: float, seed: int) -> str:
    noise = np.random.default_rng(seed)
    async with websockets.connect(address, open_timeout=30, max_size=None) as ws:
        kinds: list[str] = []

        async def listen() -> None:
            async for raw in ws:
                kinds.append(json.loads(raw)["type"])

        listening = asyncio.create_task(listen())
        await ws.send(json.dumps({"type": "response.create"}))
        for i in range(int(seconds * RATE / FRAME)):
            loud = 9_000 if i % 38 < 19 else 30
            pcm = noise.integers(-loud, loud, FRAME).astype("<i2").tobytes()
            await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()}))
            await asyncio.sleep(FRAME / RATE)
        listening.cancel()
        return "answered" if "session.created" in kinds else "not answered"


async def main(callers: int = 15, seconds: float = 20, address: str = "ws://127.0.0.1:8765/v1/realtime") -> int:
    outcomes = await asyncio.gather(*(call(address, seconds, n) for n in range(callers)), return_exceptions=True)
    failed = [o for o in outcomes if o != "answered"]
    print(f"{callers} callers for {seconds:g} s: {callers - len(failed)} answered", *map(repr, failed))
    return bool(failed)


if __name__ == "__main__":
    given = sys.argv[1:]
    sys.exit(asyncio.run(main(int(given[0]) if given else 15, float(given[1]) if given[1:] else 20, *given[2:3])))
