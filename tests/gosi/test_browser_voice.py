"""The voice by way of the caller's browser, with the file the browser really runs."""

import asyncio
import contextlib
import importlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gosi import config, realtime, tts
from gosi.speechnorm import normalize
from tests.gosi.fake_wittify import FakeWittify
from tests.gosi.test_call import Socket

NODE = shutil.which("node")
HAS_SOCKETS = bool(NODE) and int(subprocess.run([NODE, "-p", "parseInt(process.versions.node)"], capture_output=True, text=True).stdout or 0) >= 22
pytestmark = pytest.mark.skipif(not HAS_SOCKETS, reason="needs Node 22 or later")


@contextlib.asynccontextmanager
async def browser(receive):
    """A caller's browser: `send` is what the server sends it, `receive` gets what it sends back."""
    node = await asyncio.create_subprocess_exec(NODE, str(Path(__file__).with_name("relay_driver.mjs")), stdin=-1, stdout=-1, limit=2**24)

    async def pump():
        async for raw in node.stdout:
            receive(json.loads(raw))

    async def send(event):
        node.stdin.write(json.dumps(event).encode() + b"\n")
        await node.stdin.drain()

    reading = asyncio.create_task(pump())
    try:
        yield send
    finally:
        reading.cancel()
        node.stdin.close()
        await node.wait()


@contextlib.asynccontextmanager
async def voice_through_browser(monkeypatch, url, key="test-key"):
    monkeypatch.setattr(config, "WITTIFY_URL", url)
    monkeypatch.setattr(config, "WITTIFY_BROWSER_API_KEY", key)
    async with browser(lambda event: link.receive(event)) as send:
        link = tts.BrowserLink(send)
        voice = tts.WittifyTTS(link)
        yield voice
        await voice.close()


async def test_speaks_at_the_right_length_and_pitch(monkeypatch):
    async with FakeWittify() as server, voice_through_browser(monkeypatch, server.url) as voice:
        for line in ("السلام عليكم ورحمة الله وبركاته", "حياك الله"):
            parts = [p async for p in voice.stream(line, "muhannad")]
            pcm = np.concatenate(parts)
            assert len(parts) > 1, "audio should arrive before the line is finished"
            assert abs(pcm.size / 16_000 - 0.03 * len(normalize(line))) < 0.01
            assert abs(np.argmax(np.abs(np.fft.rfft(pcm))) * 16_000 / pcm.size - 440) < 5
            middle = pcm[800:-800].astype(float)
            assert 7_500 < np.abs(middle).max() < 8_500, "as loud as it was made, with no clicks at the joins"
    assert server.connections == 1 and server.requests[0]["voice"] == "muhannad"


async def test_the_browser_filters_as_the_server_does():
    """Same sound either way: a tone above what 16 kHz can carry must not fold back into the voice."""
    script = """
      import { readFileSync } from "node:fs";
      const sent = [];
      globalThis.WebSocket = class { static OPEN = 1; readyState = 1; on = {}; addEventListener(k, f) { this.on[k] = f; } close() {} send() {} constructor() { globalThis.line = this; } };
      const { WittifyRelay } = await import("./demo/ws/wittify-relay.js");
      const relay = new WittifyRelay((e) => sent.push(e));
      relay.handle({ type: "wittify.open", id: 1, url: "x" });
      line.on.message({ data: JSON.stringify({ type: "start", sample_rate: 48000 }) });
      const tone = (hz) => Int16Array.from({ length: 48000 }, (_, i) => 8000 * Math.sin((2 * Math.PI * hz * i) / 48000));
      const loud = (hz) => { sent.length = 1; line.on.message({ data: tone(hz).buffer }); const b = Buffer.from(sent[1].audio, "base64"); const s = new Int16Array(b.buffer, b.byteOffset, b.length / 2).slice(200); return Math.max(...s.map(Math.abs)); };
      console.log(JSON.stringify([loud(1000), loud(12000)]));
      process.exit(0);
    """
    done = await asyncio.create_subprocess_exec(NODE, "--input-type=module", "-e", script, stdout=-1, cwd=Path(__file__).parents[2])
    voice, above = json.loads((await done.communicate())[0])
    assert voice > 7_800 and above < 80


async def test_an_interruption_cancels_and_the_next_line_is_clean(monkeypatch):
    async with FakeWittify(seconds_per_char=0.2, delay=0.01) as server, voice_through_browser(monkeypatch, server.url) as voice:
        async with contextlib.aclosing(voice.stream("جملة طويلة جداً يقاطعها المتصل", "rakan")) as audio:
            async for _ in audio:
                break
        pcm = np.concatenate([p async for p in voice.stream("تفضل", "rakan")])
        assert abs(pcm.size / 16_000 - 0.8) < 0.01, "audio of the interrupted line leaked into the next"
    assert len(server.cancelled) == 1 and server.connections == 1


async def test_reopens_when_wittify_drops_the_line(monkeypatch):
    async with FakeWittify(drop_first=True) as server, voice_through_browser(monkeypatch, server.url) as voice:
        assert [p async for p in voice.stream("تمام", "reem")]
    assert server.connections == 2


async def test_says_why_when_it_cannot_speak(monkeypatch):
    async with FakeWittify(key="another") as server, voice_through_browser(monkeypatch, server.url) as voice:
        with pytest.raises(tts.TTSError, match="check the key"):
            [p async for p in voice.stream("تمام", "reem")]
    monkeypatch.setattr(tts, "CONNECT_ATTEMPTS", 1)
    async with voice_through_browser(monkeypatch, "ws://127.0.0.1:9/nobody") as voice:
        for _ in range(2):  # refused, as abroad
            with pytest.raises(tts.TTSError, match="only inside Saudi Arabia"):
                [p async for p in voice.stream("تمام", "reem")]
        assert voice._browser._opened == 1, "each line must not wait for the same refusal"


async def test_a_page_that_does_not_know_the_relay_is_not_waited_for(monkeypatch):
    async def ignored(_event):
        pass

    monkeypatch.setattr(tts, "OPEN_TIMEOUT_S", 0.1)
    monkeypatch.setattr(config, "WITTIFY_BROWSER_API_KEY", "test-key")
    with pytest.raises(tts.TTSError, match="browser could not reach"):
        [p async for p in tts.WittifyTTS(tts.BrowserLink(ignored)).stream("تمام", "reem")]


@pytest.mark.parametrize("via", ["browser", "server"])
async def test_a_whole_greeting_and_the_key_only_when_asked_for(monkeypatch, tmp_path, via):
    async with FakeWittify(seconds_per_char=0.01) as server:
        for name, value in {"WITTIFY_VIA": via, "WITTIFY_TTS_URL": server.url, "WITTIFY_URL": server.url, "WITTIFY_TTS_API_KEY": "test-key",
                            "WITTIFY_BROWSER_API_KEY": "test-key", "RECORDINGS_DIR": str(tmp_path), "RECORDING_SUMMARY": False}.items():
            monkeypatch.setattr(config, name, value)

        async def warm():
            pass

        monkeypatch.setattr(realtime.providers, "warm", warm)
        ws = Socket()
        async with browser(ws.inbox.put_nowait) as to_browser:
            plain = ws.send_text

            async def send_text(raw):
                await plain(raw)
                if (event := json.loads(raw))["type"].startswith("wittify."):
                    await to_browser(event)

            ws.send_text = send_text
            call = asyncio.create_task(realtime.RealtimeSession(ws).run())
            await ws.inbox.put({"type": "response.create"})
            await ws.until(lambda: ws.of("response.done"))
            await ws.inbox.put(None)
            await call
        assert ws.of("response.output_audio.delta") and not ws.of("error")
        assert server.connections == 1
        assert ("test-key" in json.dumps(ws.out)) == (via == "browser")


@pytest.mark.parametrize("passcode, via", [("something", "browser"), ("", "server")])
def test_no_key_is_given_out_without_a_login(monkeypatch, passcode, via):
    monkeypatch.setenv("WITTIFY_VIA", "browser")
    monkeypatch.setenv("APP_PASSCODE", passcode)
    try:
        assert importlib.reload(config).WITTIFY_VIA == via
    finally:
        monkeypatch.undo()
        importlib.reload(config)
