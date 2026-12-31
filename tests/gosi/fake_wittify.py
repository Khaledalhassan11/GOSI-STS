"""A stand-in for wss://api.wittify.ai/tts that follows its documentation:
ready once, then start / binary PCM / end per line, one line at a time with
later ones queued, cancel only for the line being generated."""

import asyncio
import json
import math
import struct

import websockets

RATE = 48_000
CHUNK = 4801 * 2 + 1  # an odd number of bytes: frames need not respect sample boundaries


class FakeWittify:
    def __init__(self, *, key="test-key", seconds_per_char=0.03, delay=0.002, drop_first=False):
        self.key, self.seconds_per_char, self.delay = key, seconds_per_char, delay
        self.drop_first = drop_first
        self.requests, self.cancelled, self.connections = [], [], 0

    async def __aenter__(self):
        self.server = await websockets.serve(self._serve, "127.0.0.1", 0)
        self.url = f"ws://127.0.0.1:{self.server.sockets[0].getsockname()[1]}/tts"
        return self

    async def __aexit__(self, *_exc):
        self.server.close()
        await self.server.wait_closed()

    async def _serve(self, ws):
        self.connections += 1
        if self.key not in (ws.request.headers.get("X-API-Key"), ws.request.path.partition("?api_key=")[2]):
            await ws.send(json.dumps({"type": "error", "request_id": None, "code": "unauthorized", "message": "Invalid API key"}))
            await ws.close(1008)
            return
        await ws.send(json.dumps({"type": "ready", "sample_rate": RATE, "encoding": "pcm_s16le"}))
        queue, state = asyncio.Queue(), {"now": None, "stop": False}

        async def generate():
            while True:
                req = await queue.get()
                if self.drop_first and self.connections == 1:
                    await ws.close(1011)
                    return
                state.update(now=req["request_id"], stop=False)
                await ws.send(json.dumps({"type": "start", "request_id": req["request_id"], "sample_rate": RATE}))
                n = int(RATE * self.seconds_per_char * len(req["text"]))
                pcm = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / RATE))) for i in range(n))
                for i in range(0, len(pcm), CHUNK):
                    if state["stop"]:
                        break
                    await ws.send(pcm[i : i + CHUNK])
                    await asyncio.sleep(self.delay)
                await ws.send(json.dumps({"type": "end", "request_id": req["request_id"], "cancelled": state["stop"]}))
                state["now"] = None

        worker = asyncio.create_task(generate())
        try:
            async for raw in ws:
                msg = json.loads(raw)
                if msg["type"] == "synthesize":
                    self.requests.append(msg)
                    if msg["text"] == "خطأ":
                        await ws.send(json.dumps({"type": "error", "request_id": msg["request_id"], "code": "bad_request", "message": "no"}))
                    else:
                        await queue.put(msg)
                elif msg["type"] == "cancel" and msg["request_id"] == state["now"]:
                    state["stop"] = True
                    self.cancelled.append(msg["request_id"])
        except websockets.ConnectionClosed:
            pass
        finally:
            worker.cancel()
