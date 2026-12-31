import asyncio
import contextlib

import numpy as np
import pytest
import websockets

from gosi import config, tts
from gosi.speechnorm import normalize
from tests.gosi.fake_wittify import FakeWittify


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setattr(config, "WITTIFY_TTS_API_KEY", "test-key")
    monkeypatch.setattr(config, "TTS_TIMEOUT_S", 3.0)


def dominant_hz(pcm):
    return np.argmax(np.abs(np.fft.rfft(pcm))) * 16_000 / pcm.size


async def test_streams_16k_audio_over_one_connection(key, monkeypatch):
    async with FakeWittify() as server:
        monkeypatch.setattr(config, "WITTIFY_TTS_URL", server.url)
        voice = tts.WittifyTTS()
        for line in ("السلام عليكم ورحمة الله وبركاته", "اتصل على 199044"):
            parts = [p async for p in voice.stream(line, "reem")]
            pcm = np.concatenate(parts)
            expected = 0.03 * len(normalize(line))
            assert len(parts) > 1, "audio should arrive before the line is finished"
            assert abs(pcm.size / 16_000 - expected) < 0.01
            assert abs(dominant_hz(pcm) - 440) < 5, "resampling must keep the pitch"
        await voice.close()
    assert server.connections == 1
    assert server.requests[0]["voice"] == "reem" and server.requests[0]["dialect"] == "najdi"
    assert "199044" not in server.requests[1]["text"]


async def test_barge_in_cancels_and_next_line_is_clean(key, monkeypatch):
    async with FakeWittify(seconds_per_char=0.2, delay=0.01) as server:
        monkeypatch.setattr(config, "WITTIFY_TTS_URL", server.url)
        voice = tts.WittifyTTS()
        async with contextlib.aclosing(voice.stream("جملة طويلة جداً يقاطعها المتصل", "rakan")) as audio:
            async for _ in audio:
                break
        pcm = np.concatenate([p async for p in voice.stream("تفضل", "rakan")])
        assert abs(pcm.size / 16_000 - 0.8) < 0.01, "audio of the interrupted line leaked into the next"
        await voice.close()
    assert len(server.cancelled) == 1 and server.connections == 1


async def test_cancelled_before_start_still_recovers(key, monkeypatch):
    async with FakeWittify(seconds_per_char=0.2, delay=0.01) as server:
        monkeypatch.setattr(config, "WITTIFY_TTS_URL", server.url)
        voice = tts.WittifyTTS()
        await voice.connect()

        async def speak():
            async with contextlib.aclosing(voice.stream("سطر أول طويل", "rakan")) as audio:
                async for _ in audio:
                    pass

        task = asyncio.create_task(speak())
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        pcm = np.concatenate([p async for p in voice.stream("تفضل", "rakan")])
        assert abs(pcm.size / 16_000 - 0.8) < 0.01
        await voice.close()


async def test_error_then_next_line_works(key, monkeypatch):
    async with FakeWittify() as server:
        monkeypatch.setattr(config, "WITTIFY_TTS_URL", server.url)
        voice = tts.WittifyTTS()
        with pytest.raises(tts.TTSError, match="bad_request"):
            [p async for p in voice.stream("خطأ", "reem")]
        assert [p async for p in voice.stream("تمام", "reem")]
        await voice.close()


async def test_reconnects_when_dropped_before_audio(key, monkeypatch):
    async with FakeWittify(drop_first=True) as server:
        monkeypatch.setattr(config, "WITTIFY_TTS_URL", server.url)
        assert (await tts.synthesize("تمام", "reem")).size
        assert server.connections == 2


async def test_bad_key_says_so(key, monkeypatch):
    async with FakeWittify(key="another") as server:
        monkeypatch.setattr(config, "WITTIFY_TTS_URL", server.url)
        with pytest.raises(tts.TTSError, match="WITTIFY_TTS_API_KEY"):
            await tts.synthesize("تمام", "reem")
        assert server.connections == 1, "a wrong key must not be retried"


@pytest.mark.parametrize("page, says", [
    ("<h1>Service Unavailable in Your Region</h1>", "does not serve the country"),
    ("<h1>Forbidden</h1>", "check WITTIFY_TTS_API_KEY"),
])
async def test_a_refusal_by_country_is_not_blamed_on_the_key(key, monkeypatch, page, says):
    async with websockets.serve(lambda ws: None, "127.0.0.1", 0, process_request=lambda c, r: c.respond(403, page)) as server:
        monkeypatch.setattr(config, "WITTIFY_TTS_URL", f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/tts")
        with pytest.raises(tts.TTSError, match=says):
            await tts.synthesize("تمام", "reem")


async def test_the_check_says_ready_or_why_not(key, monkeypatch):
    async with FakeWittify() as server:
        monkeypatch.setattr(config, "WITTIFY_TTS_URL", server.url)
        assert (await tts.check())["status"] == "ready"
    async with FakeWittify(key="another") as server:
        monkeypatch.setattr(config, "WITTIFY_TTS_URL", server.url)
        assert "WITTIFY_TTS_API_KEY" in (await tts.check())["status"]


@pytest.mark.parametrize("sent, says", [("the-token", "ready"), ("old-token", "check WITTIFY_GATEWAY_TOKEN"), ("", "check WITTIFY_GATEWAY_TOKEN")])
async def test_the_gateway_gets_its_token(key, monkeypatch, sent, says):
    seen = []

    async def ready(ws):
        await ws.send('{"type": "ready", "voices": ["muhannad"]}')
        await ws.wait_closed()

    def gate(connection, request):
        seen.append(request.headers.get("X-API-Key"))
        if request.headers.get("X-Gateway-Token") != "the-token":
            return connection.respond(401, "")

    async with websockets.serve(ready, "127.0.0.1", 0, process_request=gate) as server:
        monkeypatch.setattr(config, "WITTIFY_TTS_URL", f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/tts")
        monkeypatch.setattr(config, "WITTIFY_GATEWAY_TOKEN", sent)
        found = await tts.check()
    assert says in found["status"] and found["through"] == "gateway"
    assert seen == ["test-key"], "a wrong token must not be retried"


def test_wittify_itself_is_not_taken_for_the_gateway(monkeypatch):
    monkeypatch.setattr(config, "WITTIFY_TTS_URL", "wss://faseeh.wittify.ai/wittify_tts/v1/tts/stream")
    assert not tts._through_gateway()
    monkeypatch.setattr(config, "WITTIFY_TTS_URL", "wss://gateway.example/wittify_tts/v1/tts/stream")
    assert tts._through_gateway()


async def test_a_server_that_never_answers_fails_fast_and_once(key, monkeypatch):
    calls = []

    async def hold(reader, writer):  # takes the connection and says nothing
        calls.append(1)
        await reader.read(-1)
        writer.close()

    monkeypatch.setattr(tts, "OPEN_TIMEOUT_S", 0.3)
    async with await asyncio.start_server(hold, "127.0.0.1", 0) as server:
        monkeypatch.setattr(config, "WITTIFY_TTS_URL", f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/tts")
        voice, began = tts.WittifyTTS(), asyncio.get_running_loop().time()
        for _ in range(3):  # the greeting, then two answers
            with pytest.raises(tts.TTSError, match="gateway does not answer"):
                [p async for p in voice.stream("تمام", "muhannad")]
        assert asyncio.get_running_loop().time() - began < 1.5 and len(calls) == 1
        async with FakeWittify() as back:  # once it is up again, the same call speaks
            monkeypatch.setattr(config, "WITTIFY_TTS_URL", back.url)
            monkeypatch.setattr(tts, "DOWN_FOR_S", 0.0)
            assert [p async for p in voice.stream("تمام", "muhannad")]
            await voice.close()
