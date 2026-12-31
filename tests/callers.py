"""Many callers at once, asking and being answered: does the server keep up?

    python tests/callers.py [callers] [questions each] [address] [login token]

Each caller does what the page does: sends the microphone, holds the connection
to the voice service (a stand-in here) and passes its sound on, and plays the
answer. The server they call needs tests/stand_ins.py for the rest. Prints how
long callers waited for an answer and whether the voice broke up; fails when a
question went unanswered or callers waited too long.
"""

import asyncio
import base64
import json
import statistics
import sys
import time

import numpy as np
import websockets

RATE, FRAME = 16_000, 1_280  # 80 ms at a time, as the page sends it
LONGEST_WAIT_S = 6.0


def encoded(pcm: np.ndarray) -> str:
    return base64.b64encode(pcm.astype("<i2").tobytes()).decode()


class Caller:
    def __init__(self, number: int) -> None:
        self.noise = np.random.default_rng(number)
        self.waits: list[float] = []
        self.break_up = 0.0  # the longest silence inside an answer
        self.busy = False
        self.first = self.playing_until = 0.0
        self.done = 0

    async def speak_for_wittify(self, ws, event: dict) -> None:
        """The browser's half of the voice: a line comes back faster than it plays."""
        say = lambda **message: ws.send(json.dumps({"type": "wittify.message", "id": event["id"], "data": json.dumps(message)}))  # noqa: E731
        if event["type"] == "wittify.open":
            await say(type="ready", sample_rate=RATE)
        elif event["type"] == "wittify.send" and (asked := json.loads(event["data"])).get("type") == "synthesize":
            await asyncio.sleep(0.3)
            await say(type="start", request_id=asked["request_id"], sample_rate=RATE)
            for _ in range(int(len(asked["text"]) * 0.07 / 0.1)):  # seconds of speech, a tenth at a time
                await ws.send(json.dumps({"type": "wittify.audio", "id": event["id"], "audio": encoded(self.noise.integers(-5000, 5000, RATE // 10))}))
                await asyncio.sleep(0.03)
            await say(type="end", request_id=asked["request_id"])

    async def listen(self, ws) -> None:
        jobs = set()
        async for raw in ws:
            event, now = json.loads(raw), time.monotonic()
            kind = event["type"]
            if kind.startswith("wittify."):
                jobs.add(asyncio.create_task(self.speak_for_wittify(ws, event)))
            elif kind == "response.output_audio.delta":
                if not self.first:
                    self.first = now
                elif now > self.playing_until:
                    self.break_up = max(self.break_up, now - self.playing_until)
                self.playing_until = max(now, self.playing_until) + len(event["delta"]) * 3 / 4 / 2 / RATE
            elif kind == "response.done":
                self.done += 1
            elif kind == "gosi.call.ended":
                self.busy = event["reason"] == "busy"

    async def call(self, address: str, token: str, questions: int) -> None:
        async with websockets.connect(address, open_timeout=30, max_size=None, additional_headers={"Cookie": f"gosi_session={token}"} if token else {}) as ws:
            listening = asyncio.create_task(self.listen(ws))
            talking = asyncio.Event()

            async def microphone() -> None:
                began, sent = time.monotonic(), 0
                while True:
                    loud = 9_000 if talking.is_set() else 30
                    await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": encoded(self.noise.integers(-loud, loud, FRAME))}))
                    sent += 1
                    await asyncio.sleep(max(0, began + sent * FRAME / RATE - time.monotonic()))

            speaking = asyncio.create_task(microphone())
            try:
                await ws.send(json.dumps({"type": "response.create"}))
                for question in range(questions + 1):  # the first thing heard is the greeting
                    self.first, before, asked_at = 0.0, self.done, time.monotonic()
                    if question:
                        talking.set()
                        await asyncio.sleep(2)
                        talking.clear()
                        self.first, asked_at = 0.0, time.monotonic()
                    async with asyncio.timeout(40):
                        while self.done == before or time.monotonic() < self.playing_until:
                            await asyncio.sleep(0.02)
                    if self.busy:
                        return
                    if question:
                        self.waits.append(self.first - asked_at if self.first else float("inf"))
                    await asyncio.sleep(0.5)
            finally:
                speaking.cancel()
                listening.cancel()


async def main(callers: int = 12, questions: int = 3, address: str = "ws://127.0.0.1:8765/v1/realtime", token: str = "") -> int:
    everyone = [Caller(n) for n in range(callers)]

    async def later(n: int, caller: Caller) -> None:
        await asyncio.sleep(n * 0.4)
        await caller.call(address, token, questions)

    outcomes = await asyncio.gather(*(later(n, c) for n, c in enumerate(everyone)), return_exceptions=True)
    broken = [repr(o)[:120] for o in outcomes if o is not None]
    waits = [w for c in everyone for w in c.waits] or [float("inf")]
    turned_away = sum(c.busy for c in everyone)
    print(
        f"{callers} callers: {len(waits)} answers, waited {statistics.median(waits):.1f} s (longest {max(waits):.1f} s), "
        f"longest break in the voice {max(c.break_up for c in everyone):.2f} s, {turned_away} told to try later, {len(broken)} failed",
        *set(broken),
    )
    return bool(broken) or len(waits) < (callers - turned_away) * questions or max(waits) > LONGEST_WAIT_S


if __name__ == "__main__":
    given = sys.argv[1:]
    sys.exit(asyncio.run(main(*(int(n) for n in given[:2]), *given[2:])))
