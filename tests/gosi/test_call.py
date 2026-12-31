"""Whole calls: real session, real knowledge, scripted hearing and thinking."""

import asyncio
import base64
import json
import wave
import re
import time

import httpx
import numpy as np
import pytest

from gosi import agent, config, knowledge, live, providers, realtime, recording, script, vad
from tests.gosi.fake_wittify import FakeWittify


class Socket:
    def __init__(self):
        self.inbox, self.out = asyncio.Queue(), []

    async def receive_text(self):
        item = await self.inbox.get()
        if item is None:
            raise realtime.WebSocketDisconnect(1000)
        return json.dumps(item)

    async def send_text(self, raw):
        self.out.append(json.loads(raw))

    def of(self, kind):
        return [e for e in self.out if e["type"] == kind]

    async def until(self, check, seconds=6):
        async with asyncio.timeout(seconds):
            while not check():
                await asyncio.sleep(0.01)


@pytest.fixture
async def line(monkeypatch, tmp_path):
    """A call in progress. `line.say(text)` is the caller speaking."""
    async with FakeWittify(seconds_per_char=0.01) as server:
        monkeypatch.setattr(config, "WITTIFY_TTS_URL", server.url)
        monkeypatch.setattr(config, "WITTIFY_TTS_API_KEY", "test-key")
        monkeypatch.setattr(config, "TURN_GRACE_MS", 20)
        monkeypatch.setattr(config, "RECORDINGS_DIR", str(tmp_path))
        monkeypatch.setattr(config, "RECORDING_SUMMARY", False)
        replies, prompts = [], []

        async def chat(messages, *, tools=None, **_kw):
            prompts.append({"messages": messages, "tools": tools})
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            if isinstance(reply, list):
                yield {"tool_calls": reply}
                return
            for word in reply.split(" "):
                yield {"text": word + " "}
                await asyncio.sleep(0)

        heard = []

        async def transcribe(_audio, *_a):
            return heard.pop(0)

        monkeypatch.setattr(providers, "stream_chat", chat)
        monkeypatch.setattr(config, "REWRITE_PATIENCE_S", 0.0)  # no test asks the hosted models
        monkeypatch.setattr(providers, "transcribe", transcribe)

        async def warm():  # the real one opens connections to the hosted services
            pass

        monkeypatch.setattr(providers, "warm", warm)
        ws = Socket()
        session = realtime.RealtimeSession(ws)
        task = asyncio.create_task(session.run())

        async def say(text, *, wait=True):
            heard.append(text)
            done = len(ws.of("response.done"))
            await session._on_speech_started({"audio_start_ms": 0})
            await session._on_speech_stopped({"audio_end_ms": 0, "audio": b"\1\0" * int(16_000 * max(1, len(text) / 15))})  # about 15 letters a second, as people speak
            if wait:
                await ws.until(lambda: len(ws.of("response.done")) > done and not session._turn)

        ws.say, ws.replies, ws.prompts, ws.session, ws.tts, ws.dir = say, replies, prompts, session, server, tmp_path
        ws.hang_up = lambda: (ws.inbox.put_nowait(None), task)[1]
        await ws.inbox.put({"type": "session.update", "session": {"audio": {"output": {"voice": "rakan"}}}})
        await ws.inbox.put({"type": "response.create"})
        await ws.until(lambda: ws.of("response.done"))
        yield ws
        if not task.done():
            await ws.hang_up()


def transcript(ws):
    return ws.of("response.output_audio_transcript.done")[-1]["transcript"]


async def test_greets_as_a_virtual_assistant_named_for_the_voice(line):
    assert "راكان" in transcript(line) and "الافتراضي" in transcript(line)
    assert line.of("response.output_audio.delta")
    assert not line.of("error")


async def test_answer_is_grounded_and_sources_are_shown(line):
    line.replies.append("المدة 12 شهراً كحد أقصى. وتقدر تقدم من حسابك في الموقع.")
    await line.say("كم مدة صرف تعويض ساند؟")
    system = line.prompts[0]["messages"][0]["content"]
    assert "مدة الاستفادة من التعويض 12 شهراً" in system
    sources = line.of("gosi.sources")[0]["sources"]
    assert any("ساند" in s["title"] for s in sources) and all(s["url"].startswith("https://") for s in sources)
    line.replies.append("نعم.")
    await line.say("وكم مدتها؟")
    assert "ساند" in line.prompts[1]["messages"][0]["content"].split("المعلومات المنشورة المتعلقة")[1]


async def test_pension_is_calculated_by_gosi_not_the_model(line, monkeypatch):
    async def calculator(args):
        assert args["last_salary"] == 10_000
        return {"amount_sar": 7500, "paid": "شهرياً"}

    monkeypatch.setattr(live, "calculate_pension", calculator)
    args = json.dumps({"system": "civil", "gender": "male", "last_salary": 10_000, "years": 30, "reason": "retirement_age"})
    line.replies += [[{"id": "c1", "name": "calculate_pension", "arguments": args}], "معاشك التقديري 7500 ريال شهرياً."]
    await line.say("احسب معاشي مدني راتبي عشرة آلاف وخدمتي ثلاثين سنة")
    assert transcript(line) == f"{agent.HOLDING_LINE} معاشك التقديري 7500 ريال شهرياً."
    tool = line.prompts[1]["messages"][-1]
    assert tool["role"] == "tool" and "7500" in tool["content"]
    assert line.of("gosi.sources")[-1]["sources"][0]["url"] == live.CALCULATOR_URL


async def test_tool_loop_ends(line):
    call = [{"id": "s", "name": "search_gosi", "arguments": '{"query": "ساند"}'}]
    line.replies += [call, call, "ما لقيت المعلومة، تواصل مع 199044."]
    await line.say("سؤال غريب عن التأمينات")
    assert line.prompts[-1]["tools"] is None and "199044" in transcript(line)


async def test_barge_in_stops_the_reply(line):
    line.tts.seconds_per_char, line.tts.delay = 0.3, 0.02
    line.replies += ["جواب طويل " * 12 + ".", "تفضل."]
    await line.say("وش هو ساند؟", wait=False)
    await line.until(lambda: len(line.of("response.output_audio.delta")) > 12)
    await line.say("لا أقصد الأمومة")
    assert [e["response"]["status"] for e in line.of("response.done")] == ["completed", "cancelled", "completed"]
    assert line.tts.cancelled


async def test_noise_does_not_become_a_turn(line):
    await line.say("", wait=False)
    await asyncio.sleep(0.1)
    assert not line.prompts and not line.session._user_speaking


async def test_repeat_replays_without_the_model(line):
    await line.say("ما سمعتك عيد")
    assert not line.prompts and "راكان" in transcript(line)


async def test_model_failure_is_spoken(line):
    line.replies.append(RuntimeError("down"))
    await line.say("وش هو ساند؟")
    assert line.of("response.done")[-1]["response"]["status"] == "failed"
    assert any("خلل" in r["text"] for r in line.tts.requests)


async def test_farewell_ends_the_call_but_not_after_a_question(line):
    line.replies.append(f"تبي أشرح لك الشروط؟ {config.FAREWELL}")
    await line.say("طيب")
    assert not line.of("gosi.call.ended")
    line.replies.append(config.FAREWELL)
    await line.say("لا شكراً مع السلامة")
    assert line.of("gosi.call.ended")


async def test_recording_masks_ids_and_keeps_sources(line):
    line.replies.append("ما أحتاج رقم الهوية.")
    await line.say("رقم هويتي 1012345678 وأبي أعرف مدة ساند")
    await line.hang_up()
    meta = json.loads(next(line.dir.glob("*.json")).read_text(encoding="utf-8"))
    assert "1012345678" not in json.dumps(meta) and "محجوب" in meta["turns"][1]["question"]
    assert meta["turns"][1]["sources"] and (line.dir / meta["audio"]).stat().st_size > 1000


async def test_recorder_lays_fast_audio_end_to_end_and_cuts_on_barge_in(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RECORDINGS_DIR", str(tmp_path))
    monkeypatch.setattr(config, "RECORDING_SUMMARY", False)
    rec = recording.CallRecorder("x", voice="reem")
    now = [0]
    monkeypatch.setattr(rec, "_offset", lambda: now[0])
    for _ in range(3):  # three seconds pushed at once
        rec.add_agent(np.ones(16_000, dtype=np.int16))
    assert rec._agent.end == 48_000
    now[0] = 24_000
    rec.cut_agent()
    assert rec._agent.end == 24_000
    now[0] = 400_000  # 25 seconds in: more than one block of the file
    rec.add_caller(np.full(16_000, 7, dtype=np.int16).tobytes())
    await rec.close()
    with wave.open(str(tmp_path / "x.wav")) as w:
        assert (w.getnchannels(), w.getframerate(), w.getnframes()) == (2, 16_000, 416_000)
        caller, agent_side = np.frombuffer(w.readframes(416_000), dtype=np.int16).reshape(-1, 2).T
    assert agent_side[:24_000].all() and not agent_side[24_000:].any()
    assert (caller[400_000:] == 7).all() and not caller[:400_000].any()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.json", "x.wav"]


def test_every_call_shares_one_detector_and_keeps_its_own_state():
    one, other = vad.TurnDetector(), vad.TurnDetector()
    assert one._vad._session is other._vad._session
    one.push((np.random.default_rng(1).integers(-9000, 9000, 16_000).astype(np.int16)).tobytes())
    assert one._vad._state.any() and not other._vad._state.any()


async def test_one_caller_too_many_is_told_so_and_the_line_closes(line):
    ws = Socket()
    task = asyncio.create_task(realtime.RealtimeSession(ws, busy=True).run())
    await ws.inbox.put({"type": "response.create"})
    await ws.until(lambda: ws.of("gosi.call.ended"))
    assert transcript(ws) == config.BUSY_REPLY and ws.of("gosi.call.ended")[0]["reason"] == "busy"
    assert ws.of("response.output_audio.delta")
    ws.inbox.put_nowait(None)
    await task


async def test_audio_reaches_the_client_as_pcm16(line):
    chunk = base64.b64decode(line.of("response.output_audio.delta")[0]["delta"])
    assert len(chunk) % 2 == 0 and np.abs(np.frombuffer(chunk, dtype=np.int16)).max() > 1000


async def test_thanks_brings_no_sources_and_yes_follows_the_offer(line):
    line.replies.append("المدة 12 شهراً. تبي أشرح لك شروط استحقاق ساند؟")
    await line.say("كم مدة صرف تعويض ساند؟")
    line.replies.append("الشروط كذا.")
    await line.say("ايه")
    assert "ساند" in line.prompts[1]["messages"][0]["content"].split("المعلومات المنشورة المتعلقة")[1]
    shown = len(line.of("gosi.sources"))
    line.replies.append(config.FAREWELL)
    await line.say("شكراً مع السلامة")
    assert len(line.of("gosi.sources")) == shown


@pytest.mark.parametrize("text,courtesy", [("شكراً مع السلامة", True), ("لا شكراً", True), ("يعطيك العافية", True), ("لا", False),
                                           ("شهادة السلامة المهنية", False), ("طيب شكراً، مع السلامة", True), ("تمام مشكور", True), ("ممتاز، ما قصرت", True), ("ممتاز", False), ("طيب", False), ("تمام", False), ("شكراً بس كم مدة ساند", False), ("نعم", False)])
def test_courtesy(text, courtesy):
    assert script.is_courtesy(text) is courtesy


def test_a_bare_no_is_heard():
    assert not providers.looks_hallucinated("لا.", 0.6) and not providers.looks_hallucinated("إي", 0.5)
    assert providers.looks_hallucinated("ه", 0.6) and providers.looks_hallucinated("", 0.6)


@pytest.mark.parametrize("answer", [
    "المعاش ينزل يوم الخميس 31 ديسمبر.", "مدة الصرف 12 شهراً كحد أقصى، والتقديم من حسابك في gosi.gov.sa خلال 90 يوماً من تاريخ ترك العمل الأخير.",
])
async def test_a_farewell_tacked_onto_an_answer_does_not_hang_up(line, answer):
    line.replies.append(f"{answer} {config.FAREWELL}")
    await line.say("كم مدة صرف تعويض ساند؟")
    assert not line.of("gosi.call.ended")
    spoken = line.of("response.output_audio_transcript.done")[-1]["transcript"]
    assert spoken == answer


async def test_a_real_goodbye_still_hangs_up(line):
    line.replies.append(f"العفو. {config.FAREWELL}")
    await line.say("شكراً مع السلامة")
    assert line.of("gosi.call.ended")


def test_thin_spaces_inside_a_number_are_closed_up():
    assert agent.clean_for_speech("المعاش 7\u202f500 ريال و 9\u202f%") == "المعاش 7500 ريال و 9 %"


@pytest.mark.parametrize("text,after,kind", [
    ("شكراً مع السلامة", "", "bye"), ("لا شكراً", "", "bye"), ("شكراً", "المدة 12 شهراً.", "thanks"),
    ("شكراً", "المدة 12 شهراً. هل تحتاج شيئاً آخر؟", "bye"), ("لا", config.THANKS_REPLY, "bye"), ("لا", "هل أنت مشترك؟", ""),
    ("السلام عليكم", "", ""), ("شكراً بس كم مدة ساند", "", ""),
])
def test_thanks_and_goodbye_are_told_apart(text, after, kind):
    assert script.courtesy(text, after) == kind


async def test_thanks_alone_keeps_the_line_open(line):
    line.replies.append("المدة 12 شهراً.")
    await line.say("كم مدة صرف تعويض ساند؟")
    await line.say("شكراً")
    assert line.of("response.output_audio_transcript.done")[-1]["transcript"] == config.THANKS_REPLY
    assert not line.of("gosi.call.ended")
    await line.say("لا")
    assert line.of("gosi.call.ended") and len(line.prompts) == 1


async def test_yes_takes_up_the_offer_just_made(line):
    line.replies += ["المدة 12 شهراً. تبي أشرح لك شروط الاستحقاق؟", "أن تكون سعودياً."]
    await line.say("كم مدة صرف تعويض ساند؟")
    await line.say("ايه")
    system = line.prompts[-1]["messages"][0]["content"]
    assert "تبي أشرح لك شروط الاستحقاق؟" in system and "ألا يكون مفصولاً من العمل" in system


@pytest.mark.parametrize("written,spoken", [
    ("إذا كان عمرك <29 سنة في 3‑يوليو‑2024", "إذا كان عمرك أقل من 29 سنة في 3 يوليو 2024"), ("مدة >15 سنة", "مدة أكثر من 15 سنة"), ("واحد — الأرملة — 50%", "واحد، الأرملة، 50%"),
])
def test_signs_become_words(written, spoken):
    assert agent.clean_for_speech(written) == spoken


async def test_an_empty_answer_is_asked_for_again(monkeypatch):
    asked = []

    async def once(key, payload, pending):
        asked.append(1)
        for text in ["", "أهلاً"][len(asked) - 1 : len(asked)]:
            if text:
                yield {"text": text}

    monkeypatch.setattr(providers, "_stream_once", once)
    monkeypatch.setattr(config, "GROQ_API_KEY", "test")
    assert [e async for e in providers.stream_chat([])] == [{"text": "أهلاً"}] and len(asked) == 2


async def test_a_busy_model_is_retried_when_it_says_and_the_account_stays_private(monkeypatch):
    import httpx

    waits = []

    async def nap(seconds):
        waits.append(seconds)

    busy = httpx.MockTransport(lambda r: httpx.Response(429, text="Rate limit in organization `org_secret`. Please try again in 926.16ms."))
    monkeypatch.setattr(providers, "client", lambda: httpx.AsyncClient(transport=busy))
    monkeypatch.setattr(providers.asyncio, "sleep", nap)
    monkeypatch.setattr(config, "GROQ_API_KEY", "test")
    with pytest.raises(RuntimeError) as failure:
        [e async for e in providers.stream_chat([])]
    assert "org_secret" not in str(failure.value) and waits == [0, 0, pytest.approx(1.026, abs=0.01)], "the other models at once, then a pause"


@pytest.mark.parametrize("text,general", [
    ("ما هي الخدمات التي تقدمونها؟", True), ("مرحباً وش الخدمات الي تقدر تقدمها", True), ("وش خدماتكم", True), ("ايش تقدمون؟", True), ("كيف تقدر تساعدني؟", True),
    ("وش تقدر تسوي لي", True), ("ما هي خدمات التأمينات الاجتماعية؟", True),
    # These name a subject, which is what should be looked up.
    ("وش الخدمات اللي تقدمونها للمتقاعدين؟", False), ("كيف أقدم على ساند؟", False), ("خدمات أصحاب العمل", False), ("أبي أقدم شكوى", False), ("كم مدة الخدمة؟", False), ("السلام عليكم", False),
])
def test_a_question_about_services_in_general_is_told_apart(text, general):
    assert script.asks_what_we_offer(text) is general


@pytest.mark.parametrize("text,more", [
    ("هذا كل شي؟", True), ("بس؟", True), ("بس هذي؟", True), ("طيب وش غيرها؟", True), ("فيه شي ثاني؟", True), ("وش بعد؟", True),
    ("هذا كل شي", False), ("بس كم مدة ساند؟", False), ("شكراً", False),
])
def test_is_that_all_is_a_question(text, more):
    assert script.asks_for_more(text) is more
    if more:
        assert not script.courtesy(text, "المدة 12 شهراً.")


async def test_general_question_gets_a_few_examples_and_the_page(line):
    first, second, third = agent.SERVICES_REPLIES
    for question, answer in (("ما هي الخدمات التي تقدمونها؟", first), ("هذا كل شي؟", second), ("بس؟", third), ("غيرها؟", third), ("وش خدماتكم؟", first)):
        await line.say(question)
        assert transcript(line) == answer
        assert line.of("gosi.sources")[-1]["sources"] == [agent.SERVICES_PAGE]
    assert len(line.of("gosi.sources")) == 5 and not line.prompts and not line.of("gosi.call.ended")
    line.replies.append("شروطه كذا.")
    await line.say("وش شروط ساند؟")
    system = line.prompts[0]["messages"][0]["content"]
    assert line.of("gosi.sources")[-1]["sources"] != [agent.SERVICES_PAGE] and all(f"- {who}: {what}." in system for who, what, _ in agent.SERVICES)


@pytest.mark.parametrize("reply", agent.SERVICES_REPLIES)
def test_the_services_reply_is_short_and_points_to_the_page(reply):
    assert len(reply.split()) <= 24 and "صفحة الخدمات" in reply


async def test_is_that_all_goes_on_with_the_subject(line):
    line.replies += ["المدة 12 شهراً. أكمل لك الباقي؟", "وفيه شرط العمر."]
    await line.say("كم مدة صرف تعويض ساند؟")
    await line.say("هذا كل شي؟")
    system = line.prompts[1]["messages"][0]["content"]
    assert agent.MORE_NOTE in system and "ساند" in system.split("المعلومات المنشورة المتعلقة")[1]
    assert not line.of("gosi.call.ended") and transcript(line) == "وفيه شرط العمر."


def test_every_service_named_is_one_gosi_publishes():
    published = {c["title"] for c in knowledge.load().chunks if c["kind"] == "service"}
    assert [t for _, _, titles in agent.SERVICES for t in titles if t not in published] == []


async def test_follow_up_is_answered_from_the_subject_under_discussion(line):
    """ "وكم مدتها؟" is looked up with what the call is about, and those pages stay in front of the model."""
    line.replies += ["نعم، تستحق.", "ثلاثة أشهر.", "حي المساعدية.", "شهر قبل الولادة."]
    await line.say("هل لي تعويض الأمومة؟")
    await line.say("وكم مدتها؟")
    system = line.prompts[1]["messages"][0]["content"]
    assert "الأمومة" in system.split("المعلومات المنشورة المتعلقة بآخر سؤال:")[1]
    assert [m["content"] for m in line.prompts[1]["messages"][1:]][-3:-1] == ["هل لي تعويض الأمومة؟", "نعم، تستحق."]
    last = line.prompts[1]["messages"][-1]["content"]
    assert last.startswith("وكم مدتها؟") and last.endswith(agent.WORKING_FIRST)
    await line.say("وين فرعكم في جدة؟")
    assert "جدة" in line.prompts[2]["messages"][0]["content"] and agent.EARLIER not in line.prompts[2]["messages"][0]["content"]


async def test_the_model_sees_the_whole_call(line):
    line.replies += [f"جواب {n}." for n in range(20)]
    await line.say("عمري 34 وراتبي 9000 وفصلوني من الشغل")
    for n in range(19):
        await line.say(f"طيب وش شروط ساند رقم {n}؟")
    assert "راتبي 9000" in line.prompts[-1]["messages"][2]["content"]


async def test_details_are_given_when_asked_for_and_only_then(line):
    line.replies += ["باختصار كذا. أكمل لك الباقي؟", "كل التفاصيل.", "شروط."]
    await line.say("وش شروط ساند؟")
    await line.say("ايه")
    await line.say("اشرح لي أكثر عن الشروط")
    notes = [p["messages"][0]["content"] for p in line.prompts]
    assert agent.SHORT_NOTE in notes[0] and agent.DETAIL_NOTE not in notes[0]
    assert all(agent.DETAIL_NOTE in n and agent.SHORT_NOTE not in n for n in notes[1:])


@pytest.mark.parametrize("text, wanted", [
    ("أبي التفاصيل", True), ("اشرح لي أكثر عن الشروط", True), ("كلمني أكثر عن البدلات", True), ("أبي الخطوات بالتفصيل", True),
    ("ما فهمت، اشرح لي", False), ("باختصار وش شروط ساند", False), ("ما أبي تفاصيل", False), ("كم مدة ساند؟", False), ("فصلوني من الشغل", False),
])
def test_wants_detail(text, wanted):
    assert script.wants_detail(text) is wanted


async def test_question_is_searched_in_gosis_words_too(line, monkeypatch):
    async def rewrite(talk, prompt):
        assert talk[-1]["content"] == "راتبي مين يدفعه وأنا في البيت؟"
        return ["ما مقدار البدل اليومي الذي يصرف للمشترك المصاب؟"]
    monkeypatch.setattr(providers, "rewrite_question", rewrite)
    line.replies.append("المؤسسة.")
    await line.say("راتبي مين يدفعه وأنا في البيت؟")
    assert "البدل اليومي بواقع (100%)" in line.prompts[0]["messages"][0]["content"]


@pytest.mark.parametrize("failure", ["slow", "refused", "nonsense"])
async def test_a_failed_rewrite_costs_nothing_but_its_patience(monkeypatch, failure):
    async def answer(request):
        if failure == "slow":
            await asyncio.sleep(5)
        return httpx.Response(429 if failure == "refused" else 200, json={"unexpected": True})
    monkeypatch.setattr(config, "GROQ_API_KEY", "test")
    monkeypatch.setattr(config, "REWRITE_PATIENCE_S", 0.05)
    async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as fake:
        monkeypatch.setattr(providers, "client", lambda: fake)
        assert await providers.rewrite_question([{"role": "user", "content": "كم؟"}], "") == []


@pytest.fixture
def groq(monkeypatch):
    """Groq with two models; `behave[model]` says how one answers, `asked` who was asked."""
    class Fake:
        behave: dict = {}
        asked: list = []

    fake = Fake()
    fake.behave, fake.asked = {}, []

    async def answer(request):
        body = json.loads(request.content)
        fake.asked.append(body["model"])
        said = fake.behave.get(body["model"], "تمام")
        if said == "slow":
            await asyncio.sleep(3)
            said = "متأخر"
        if isinstance(said, int):
            return httpx.Response(said, json={"error": "no"})
        if body.get("stream"):
            return httpx.Response(200, text=f'data: {json.dumps({"choices": [{"delta": {"content": said}}]})}\n\ndata: [DONE]\n\n')
        return httpx.Response(200, json={"choices": [{"message": {"content": said}}]})

    monkeypatch.setattr(providers, "client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(answer)))
    monkeypatch.setattr(providers, "_gone", set())
    for name, value in {"GROQ_API_KEY": "test", "GROQ_LLM_MODEL": "speaks", "GROQ_STANDIN_MODEL": "", "GROQ_HELPER_MODEL": "helps", "LLM_PATIENCE_S": 0.05, "REWRITE_PATIENCE_S": 1.0}.items():
        monkeypatch.setattr(config, name, value)
    return fake


@pytest.mark.parametrize("trouble", [429, 500, "slow", ""])
async def test_when_one_model_cannot_the_other_rewords_the_question(groq, monkeypatch, trouble):
    monkeypatch.setattr(providers, "_SECOND_READER_S", 0.05)
    for unwell, well in (("helps", "speaks"), ("speaks", "helps")):
        groq.behave = {unwell: trouble, well: "كم المدة؟"}
        assert await providers.rewrite_question([{"role": "user", "content": "كم؟"}], "") == ["كم المدة؟"]
    groq.behave = {"helps": trouble, "speaks": trouble}
    assert await providers.rewrite_question([{"role": "user", "content": "كم؟"}], "") == []


async def test_both_models_put_the_question_in_gosis_words(groq):
    groq.behave = {"speaks": "أ؟\nب؟", "helps": "- ج؟\nأ؟"}
    assert await providers.rewrite_question([{"role": "user", "content": "كم؟"}], "") == ["أ؟", "ج؟", "ب؟"]


@pytest.mark.parametrize("trouble", [429, 503, 404, "slow"])
async def test_when_the_answering_model_cannot_the_helper_answers(groq, trouble):
    groq.behave = {"speaks": trouble, "helps": "المدة 12 شهراً."}
    assert "".join([e["text"] async for e in providers.stream_chat([])]) == "المدة 12 شهراً."
    assert groq.asked == ["speaks", "helps"]


async def test_the_stand_in_answers_before_the_helper_does(groq, monkeypatch):
    monkeypatch.setattr(config, "GROQ_STANDIN_MODEL", "stands in")
    groq.behave = {"speaks": 429, "stands in": "المدة 12 شهراً.", "helps": "لا أدري"}
    assert "".join([e["text"] async for e in providers.stream_chat([])]) == "المدة 12 شهراً."
    groq.behave = {"speaks": 429, "stands in": 404, "helps": "المدة 12 شهراً."}
    assert "".join([e["text"] async for e in providers.stream_chat([])]) == "المدة 12 شهراً."
    assert groq.asked == ["speaks", "stands in", "speaks", "stands in", "helps"]


async def test_a_withdrawn_model_is_not_asked_again(groq):
    groq.behave = {"speaks": 404}
    for _ in range(2):
        [e async for e in providers.stream_chat([])]
    assert groq.asked == ["speaks", "helps", "helps"]


@pytest.mark.parametrize("model, quick, thinking", [
    ("openai/gpt-oss-120b", False, "medium"), ("openai/gpt-oss-120b", True, "low"), ("qwen/qwen3.8-27b", False, "none"), ("llama-3.3-70b", False, ""),
])
def test_each_model_is_told_how_much_to_think_in_its_own_terms(model, quick, thinking):
    assert providers.effort(model, quick=quick) == thinking


async def test_everything_near_the_question_is_in_front_of_the_model_best_first(line):
    line.replies.append("المؤسسة.")
    await line.say("انصبت في الشغل، راتبي مين يدفعه؟")
    told = line.prompts[0]["messages"][0]["content"]
    numbers = [int(n) for n in re.findall(r"^\[(\d+)\] ", told, re.M)]
    assert numbers == list(range(1, len(numbers) + 1)) and len(numbers) > 6


@pytest.mark.parametrize("text, topic, asks", [
    ("خدمتي عشر سنين متى أتقاعد مبكر؟", "", True), ("كانت 17 سنة", "التقاعد المبكر", True), ("كم باقي لي وأتقاعد بدري؟", "", True),
    ("كم معاشي لو تقاعدت مبكر؟", "", False), ("كيف أقدم على التقاعد المبكر؟", "", False), ("كانت 17 سنة", "ساند", False), ("أنا عسكري وأبي أتقاعد مبكر", "", False),
])
def test_how_long_to_early_retirement_is_told_apart(text, topic, asks):
    assert script.asks_how_long_to_early_retirement(text, topic) is asks


async def test_years_of_service_get_gosis_own_step_not_the_models(line):
    await line.say("خدمتي عشر سنين متى أقدر أتقاعد مبكر؟")
    assert not line.prompts, "the model was not asked"
    assert "يحتاج منك 30 سنة اشتراك" in line.of("response.output_audio_transcript.done")[-1]["transcript"]
    assert line.of("gosi.sources")[-1]["sources"][0]["title"].startswith(live.EARLY_TABLE)


async def test_a_caller_past_sixty_is_not_told_how_long_to_early_retirement(line):
    line.replies += ["أهلاً بك.", "لك تعويض الدفعة الواحدة."]
    await line.say("خدمتي 20 سنة في شركة، متى أقدر أتقاعد مبكر؟")
    before = len(line.prompts)
    await line.say("أنا عمري 60 واشتراكي 7 سنين فقط، والباقي؟")
    assert len(line.prompts) == before + 1, "the model answers, with his lump sum in front of it"
    assert "نحو 8.9 أضعاف" in line.prompts[-1]["messages"][0]["content"] + line.prompts[-1]["messages"][-1]["content"]


async def test_the_years_of_2024_are_taken_from_the_answer_to_his_question(line):
    line.replies.append("من 25 إلى 30 سنة. كم كانت مدة اشتراكك في 3 يوليو 2024؟")
    await line.say("أبي أتقاعد مبكر")
    await line.say("سبعة عشر سنة")
    assert len(line.prompts) == 1
    assert "يحتاج منك 27 سنة اشتراك" in line.of("response.output_audio_transcript.done")[-1]["transcript"]


async def test_a_soldier_is_never_given_the_insurances_early_retirement(line):
    line.replies.append("18 سنة خدمة فعلية.")
    await line.say("أنا عسكري وخدمتي 12 سنة متى أتقاعد مبكر؟")
    system = line.prompts[0]["messages"][0]["content"]
    assert "أحكام التقاعد العسكري. السؤال عن عسكري" in system and "كم كانت، ولا تسرد الدرجات" not in system
    assert "معاشه كله" in system and "وارث" not in system.split("المعلومات المنشورة المتعلقة")[0].split("أحكام التقاعد العسكري")[0]


async def test_a_soldiers_age_does_not_get_him_the_insurances_retirement_age(line):
    line.replies += ["أهلاً بك.", "حسب رتبتك. كم رتبتك؟"]
    await line.say("أنا عسكري وعمري 40")
    await line.say("متى أتقاعد؟")
    assert len(line.prompts) == 2, "his rank decides, so the model answers"
    assert "إن كان له اشتراك قبل 3 يوليو 2024، و65 سنة" not in line.prompts[1]["messages"][0]["content"]


@pytest.mark.parametrize("answer, asked", [
    ("من 25 إلى 30 سنة. كم كانت مدة اشتراكك في 3 يوليو 2024؟", "then"), ("حسب مدتك في 3 يوليو 2024. كم كانت وقتها مدتك؟", "then"),
    ("كم خدمتك اليوم؟", "now"), ("كم عمرك؟", ""), ("تبي التفاصيل؟", ""),
])
def test_what_years_were_asked_for(answer, asked):
    assert script.asked_for_years(answer) == asked


def test_condolences_are_for_the_bereaved():
    assert agent.without_misplaced_condolence("عظم الله أجرك، معاشك كامل.", ["انصبت في الشغل"]) == "سلامتك، معاشك كامل."
    assert agent.without_misplaced_condolence("عظم الله أجرك، لها المعاش.", ["أبوي توفى"]) == "عظم الله أجرك، لها المعاش."


@pytest.mark.parametrize("text, topic, asks", [
    ("أنا من مواليد 1980 متى أتقاعد؟", "", True), ("عمري خمسة وأربعين سنة متى أقدر أتقاعد؟", "", True), ("متى يحق لي أتقاعد؟", "", True), ("وأنا مواليد 1400 هجري؟", "كم سن التقاعد؟", True), ("عمري 40", "متى أتقاعد؟", True), ("أنا من مواليد 1980، متى تقاعد؟", "", True),
    ("عمري 40", "كم مدة ساند؟", False), ("متى أتقاعد مبكر؟", "", False), ("أنا عسكري متى أتقاعد؟", "", False), ("خدمتي 20 سنة متى أتقاعد؟", "", False), ("كم سن التقاعد؟", "", False), ("متى يتقاعد أبوي؟", "", False),
])
def test_when_do_i_retire_is_told_apart(text, topic, asks):
    assert script.asks_own_retirement_age(text, topic) is asks


async def test_a_caller_who_gives_an_age_hears_gosis_figure_not_the_models(line):
    line.replies += ["65 سنة في النظام الجديد.", "شروطه ترك العمل."]
    await line.say("كم سن التقاعد؟")
    await line.say("أنا مواليد 1960")
    assert len(line.prompts) == 1, "the model was not asked"
    reply = line.of("response.output_audio_transcript.done")[-1]["transcript"]
    assert "سن تقاعدك 58 سنة" in reply and line.of("gosi.sources")[-1]["sources"][0]["title"].startswith(live.AGE_TABLE)
    await line.say("ايه")
    assert "شروط التقاعد المبكر" in line.prompts[1]["messages"][0]["content"].split("الوضع الحالي")[1], "yes accepts what was offered"


async def test_a_caller_who_gives_no_age_is_answered_by_the_model(line):
    line.replies.append("65 سنة.")
    await line.say("متى أتقاعد؟")
    assert len(line.prompts) == 1


@pytest.mark.parametrize("question, stated", [
    ("كم غرامة التأخير على المؤسسة؟", "غرامة تأخير قدرها (2%)"), ("كيف ينحسب المعاش؟", "2.5% (جزء من أربعين)"),
    ("هل بدل السكن يدخل في الاشتراك؟", "بدل السكن"), ("هل العمالة المنزلية تتسجل عندكم؟", "خدم المنازل"),
    ("كم يوم معي أسجل الموظف؟", "اليوم الأخير من شهر التحاقه"), ("استقلت وأبي فلوسي كلها", "تعويض الدفعة الواحدة"),
    ("زوجتي حامل وتشتغل، كم يعطونها؟", "100%"), ("فصلوني من الشغل، كم يطلع لي؟", "(60%) من متوسط الأجور"),
])
def test_the_page_that_settles_it_is_in_front_of_the_model(question, stated):
    assert stated in knowledge.as_context(knowledge.load().find(question, [], top=8))


@pytest.mark.parametrize("written, spoken", [
    ("2.25 % من المتوسط", "2.25 % من المتوسط"), ("1983.75 ريال", "1983.75 ريال"), ("1. ادخل حسابك", "ادخل حسابك"),
    ("إذا ≥3 ورثة", "إذا 3 فأكثر ورثة"), ("المتوسط × 2.5 %", "المتوسط في 2.5 %"), ("لكل واحد ⅓", "لكل واحد ثلث"), ("بحد أقصى 10,000 ريال", "بحد أقصى 10000 ريال"), ("يطلع لك 5400 ر.س كل شهر", "يطلع لك 5400 ريال كل شهر"),
])
def test_figures_survive_being_spoken(written, spoken):
    assert agent.clean_for_speech(written) == spoken


WORKED = "السؤال: ضابط يسأل عن معاش العجز.\nالنص: [1] \"يستثنى الأفراد\".\nالحكم: يستحق، لأنه ضابط.\n"


@pytest.mark.parametrize("written, spoken", [
    (WORKED + "الرد: نعم، تستحق المعاش.", "نعم، تستحق المعاش."),
    ("**السؤال:** كم؟\n**النص:** [2]\n**الحكم:** سنة\n**الرد:** المدة سنة.", "المدة سنة."),
    ("نعم، تستحق المعاش مهما كانت مدتك.", "نعم، تستحق المعاش مهما كانت مدتك."),  # straight to the reply
    ("السؤال المهم متى بدأت اشتراكك؟", "السؤال المهم متى بدأت اشتراكك؟"),
    ("نعم.", "نعم."),
    ("الرد: نعم، تستحق.", "نعم، تستحق."),
    (WORKED, "يستحق، لأنه ضابط."),  # cut off before the reply
    ("[ورقة عمل]\n" + WORKED + "الرد: نعم، تستحق.", "نعم، تستحق."),  # the headings gpt-oss gives it
    ("ورقة عمل قصيرة لا يسمعها المتصل\n\n" + WORKED + "الرد: نعم، تستحق.", "نعم، تستحق."),
])
@pytest.mark.parametrize("size", [1, 7, 500])
async def test_the_working_is_never_spoken(written, spoken, size):
    async def stream():
        for i in range(0, len(written), size):
            yield {"text": written[i:i + size]}
    assert "".join([e.get("text", "") async for e in agent.reply_only(stream())]).strip() == spoken


async def test_the_page_it_quoted_is_the_one_shown(line):
    entry = next(c for c in knowledge.load().chunks if c["title"].startswith("ماهي شروط صرف معاش التقاعد"))
    context = knowledge.as_context([knowledge.Hit(c, 1.0) for c in (knowledge.load().chunks[0], entry)])
    number = int(re.search(rf"^\[(\d+)\] {re.escape(entry['title'])}", context, re.M)[1])
    assert [h.chunk["title"] for h in knowledge.numbered(context, [number, 99])] == [entry["title"]]
    assert agent.cites(f"السؤال: [7]\nالنص: [{number}] المادة (20) \"...\" و[12]\n") == [number, 12]

    line.replies += ["السؤال: كم؟\nالنص: [2] \"نص\"\nالحكم: سنة\nالرد: المدة سنة."]
    await line.say("كم مدة الاشتراك المطلوبة لتعويض ساند؟")
    shown = line.of("gosi.sources")[-1]["sources"]
    assert transcript(line) == "المدة سنة." and len(shown) == 1
    assert f"[2] {shown[0]['title']} (" in line.prompts[0]["messages"][0]["content"]


async def test_working_before_a_tool_call_is_not_an_answer():
    async def stream():
        yield {"text": WORKED}
        yield {"tool_calls": [{"id": "1", "name": "search_gosi", "arguments": "{}"}]}
    assert [e async for e in agent.reply_only(stream())] == [{"tool_calls": [{"id": "1", "name": "search_gosi", "arguments": "{}"}]}]


async def test_the_caller_hears_the_reply_and_the_call_remembers_only_that(line):
    line.replies += [WORKED + "الرد: نعم، تستحق معاش العجز.", "المدة سنة."]
    await line.say("أنا ضابط وصار عندي عجز، لي معاش؟")
    assert line.of("response.output_audio_transcript.done")[-1]["transcript"] == "نعم، تستحق معاش العجز."
    assert "النص: رقم المادة" in line.prompts[0]["messages"][0]["content"]
    await line.say("وكم مدة الاشتراك المطلوبة؟")
    assert "يستثنى الأفراد" not in json.dumps(line.prompts[1]["messages"][1:], ensure_ascii=False)


async def test_the_question_is_prepared_during_the_pause_and_asked_once(line, monkeypatch):
    asked = []

    async def rewrite(talk, _prompt):
        asked.append(talk[-1]["content"])
        return []

    monkeypatch.setattr(providers, "rewrite_question", rewrite)
    monkeypatch.setattr(config, "TURN_GRACE_MS", 60)
    line.replies += ["المدة سنة."]
    said = line.say("كم مدة الاشتراك المطلوبة لتعويض ساند؟", wait=False)
    await said
    await asyncio.sleep(0.03)
    assert len(asked) == 1 and not line.prompts  # begun before the turn is
    await line.until(lambda: transcript(line) == "المدة سنة.")
    assert len(asked) == 1


async def test_a_caller_who_goes_on_is_understood_as_a_whole(line, monkeypatch):
    asked = []

    async def rewrite(talk, _prompt):
        asked.append(talk[-1]["content"])
        return []

    monkeypatch.setattr(providers, "rewrite_question", rewrite)
    monkeypatch.setattr(config, "TURN_GRACE_MS", 60)
    line.replies += ["المدة سنة."]
    await line.say("أبي أعرف كم مدة الاشتراك", wait=False)
    await asyncio.sleep(0.03)
    await line.say("المطلوبة لتعويض ساند؟", wait=False)
    await line.until(lambda: transcript(line) == "المدة سنة.")
    assert asked[-1] == "أبي أعرف كم مدة الاشتراك المطلوبة لتعويض ساند؟" == line.prompts[0]["messages"][-1]["content"].removesuffix(agent.WORKING_FIRST)
    assert len(line.prompts) == 1


def test_what_the_model_thinks_is_never_part_of_the_answer():
    async def told(*pieces):
        async def stream():
            for piece in pieces:
                yield {"text": piece}

        return "".join([event["text"] async for event in providers.without_thinking(stream())])

    async def run():
        assert await told("<think>The user asks", " about <2 months>.</thi", "nk>\n\nتسدد عن طريق سداد.") == "تسدد عن طريق سداد."
        assert await told("<", "thi", "nk>x</think", ">نعم") == "نعم"
        assert await told("السؤال: كم؟ ", "<think>x</think>الرد: 9 ", "أشهر") == "السؤال: كم؟ الرد: 9 أشهر"
        assert await told("أقل من 5 <", " 6") == "أقل من 5 < 6"
        assert await told("<think>never closed") == ""

    asyncio.run(run())


async def test_a_farewell_from_the_model_is_said_whole_and_hangs_up(line):
    line.replies.append(config.FAREWELL)
    await line.say("خلصت أسئلتي كلها")
    assert line.of("response.output_audio_transcript.done")[-1]["transcript"] == config.FAREWELL
    assert line.of("gosi.call.ended")


def test_condolences_are_said_once():
    said, told = ["أبوي توفى"], ["عظم الله أجرك، لها المعاش."]
    assert agent.without_misplaced_condolence("عظم الله أجرك. لا، المتزوجة لا تستحق.", said, told) == "لا، المتزوجة لا تستحق."


@pytest.mark.parametrize("written, spoken", [
    ("لا أستطيع الاطلاع على رصيدي الشخصي.", "لا أستطيع الاطلاع على رصيدك الشخصي."), ("ثم تحفظ وتعتد الطلب.", "ثم تحفظ وتعتمد الطلب."), ("تقدر تطلع على بياناتك", "تقدر تطلع على بياناتك"),
    ("نعم، تقدر تخدمك الحكومية مع الخاص.", "نعم، تقدر تضم خدمتك الحكومية مع الخاص."), ("تقدر تخدمتك في الحكومة", "تقدر تضم خدمتك في الحكومة"),
    ("وعملك ما يزيد عن 59 سنة", "وعمرك ما يزيد عن 59 سنة"), ("كم كان راتبك وعملك يوم الإصابة؟", "كم كان راتبك وعمرك يوم الإصابة؟"),
    ("30 سنة،حسب مدتك", "30 سنة، حسب مدتك"), ("راتبك وعملك في الشركة", "راتبك وعملك في الشركة"), ("خدمة تخدمك", "خدمة تخدمك"), ("لو كانت وحدها ف50%", "لو كانت وحدها 50%"),
])
def test_slips_of_the_model_are_put_right(written, spoken):
    assert agent.clean_for_speech(written) == spoken


async def test_a_number_is_never_cut_at_its_comma():
    async def pieces():
        for text in ("أعلى راتب مسجل للاشتراك هو 45", ",", "000 ريال شهرياً، وما زاد عنه لا يحتسب."):
            yield {"text": text}
    assert "45000 ريال" in [e async for e in agent.speakable_chunks(pieces())][0]["text"]


def test_the_first_sound_of_a_sentence_is_kept(monkeypatch):
    """What trips the detector takes 192 ms; the utterance begins before that, not after."""
    detector = vad.TurnDetector()
    loud = iter([0.0] * 30 + [1.0] * 40 + [0.0] * 40)
    monkeypatch.setattr(detector._vad, "probability", lambda frame: next(loud))
    sound = np.concatenate([np.full(vad.WINDOW, 1000 + n, np.int16) for n in range(1, 111)])
    heard = np.frombuffer(next(e["audio"] for e in detector.push(sound.tobytes()) if e["type"] == "speech_stopped"), np.int16)
    before = (1031 - heard[0]) * vad.WINDOW / config.INPUT_SAMPLE_RATE * 1000
    assert config.VAD_SPEECH_PAD_MS <= before + 32 and 1070 in heard


@pytest.mark.parametrize("text, waits", [("لحظة", True), ("لحظة!", True), ("ثانية بس", True), ("طيب انتظر شوي", True), ("دقيقة لو سمحت", True), ("كم دقيقة ياخذ الطلب", False), ("لحظة، كم مدة ساند؟", False)])
def test_asking_to_wait(text, waits):
    assert script.asks_to_wait(text) is waits


async def test_a_pause_keeps_the_line_and_the_answer(line):
    line.replies.append("المدة 12 شهراً.")
    await line.say("كم مدة ساند؟")
    asked = len(line.prompts)
    await line.say("لحظة")
    assert line.of("response.output_audio_transcript.done")[-1]["transcript"] == config.WAIT_REPLY
    await line.say("أعد لو سمحت")
    assert line.of("response.output_audio_transcript.done")[-1]["transcript"] == "المدة 12 شهراً."
    assert len(line.prompts) == asked and not line.of("gosi.call.ended")


async def test_working_without_a_reply_is_asked_again_plainly(line):
    line.replies += ["السؤال: مدة ساند\nالنص: [1] المدة", "المدة 12 شهراً."]
    await line.say("كم مدة صرف تعويض ساند؟")
    assert line.of("response.output_audio_transcript.done")[-1]["transcript"] == "المدة 12 شهراً."
    assert not line.of("error")


@pytest.mark.parametrize("heard, said", [("كم سنة التقاعد؟", "كم سن التقاعد؟"), ("كم سنة التقاعد المبكر", "كم سنة التقاعد المبكر"), ("كم سنة للتقاعد", "كم سنة للتقاعد"),
                                         ("كيف استفيد من سند", "كيف استفيد من ساند"), ("تركت الشغل باستقالة يحق اللي يساند", "تركت الشغل باستقالة يحق لي ساند"), ("أحتاج مستند", "أحتاج مستند"), ("سند قبض", "سند قبض")])
def test_mishearings_put_right(heard, said):
    assert providers.repair(heard) == said


@pytest.mark.parametrize("text, short", [("أبي أعرف عن", True), ("أبي أعرف", True), ("طيب لو", True), ("ممكن أسأل", True), ("كم؟", False), ("طيب كم", False), ("عندي سؤال", False),
                                         ("أبي أعرف عن ساند", False), ("وش تقصد في؟", False), ("لا", False), ("إي", False)])
def test_a_sentence_that_stops_short(text, short):
    assert script.stops_short(text) is short


async def test_a_long_pause_after_half_a_sentence_is_waited_out(line, monkeypatch):
    monkeypatch.setattr(config, "TURN_GRACE_MS", 30)
    monkeypatch.setattr(config, "UNFINISHED_GRACE_MS", 400)
    line.replies += ["المدة من 25 إلى 30 سنة."]
    await line.say("أبي أعرف عن", wait=False)
    await asyncio.sleep(0.15)  # longer than the usual wait
    assert not line.prompts
    await line.say("التقاعد المبكر، كم سنة خدمة يحتاج؟", wait=False)
    await line.until(lambda: transcript(line) == "المدة من 25 إلى 30 سنة.")
    assert len(line.prompts) == 1 and "أبي أعرف عن التقاعد المبكر" in line.prompts[0]["messages"][-1]["content"]


async def test_a_click_after_the_question_does_not_lose_it(line, monkeypatch):
    monkeypatch.setattr(config, "TURN_GRACE_MS", 60)
    line.replies += ["المدة سنة."]
    await line.say("كم مدة الاشتراك المطلوبة لتعويض ساند؟", wait=False)
    await line.session._on_speech_started({"audio_start_ms": 0})
    await line.session._on_speech_stopped({"audio_end_ms": 0, "audio": b"\1\0" * 1600})
    await line.until(lambda: transcript(line) == "المدة سنة.")


def test_silence_is_not_looked_at_and_speech_after_it_is_heard(monkeypatch):
    detector = vad.TurnDetector()
    asked = []
    monkeypatch.setattr(detector._vad, "probability", lambda frame: asked.append(1) or 0.9)
    assert not detector.push(np.full(16_000, 20, dtype=np.int16).tobytes()) and not asked
    events = detector.push(np.full(16_000, 900, dtype=np.int16).tobytes()) + detector.push(np.zeros(48_000, dtype=np.int16).tobytes())
    assert [e["type"] for e in events] == ["speech_started", "speech_stopped"] and len(asked) <= 32


TOLD = [
    {"role": "assistant", "content": "السلام عليكم، تفضل، كيف أقدر أخدمك؟"},
    {"role": "user", "content": "كم سن التقاعد؟"},
    {"role": "assistant", "content": "سن التقاعد 65 سنة في النظام الجديد. وفي النظام السابق من 58 إلى 65."},
    {"role": "user", "content": "أنا من مواليد 1980"},
    {"role": "assistant", "content": "سن تقاعدك 60 سنة إذا كان لك اشتراك سابق. تبي أقول لك عن شروط التقاعد المبكر؟"},
    {"role": "user", "content": "كم راح يكون معاشي لو راتبي 12000؟"},
    {"role": "assistant", "content": "معاشك التقديري 6000 ريال شهرياً."},
]


@pytest.mark.parametrize("asked, answer", [
    ("وش قلت لي عن سن التقاعد في البداية؟", "سن التقاعد 65 سنة في النظام الجديد. وفي النظام السابق من 58 إلى 65."),
    ("طيب كم قلت لي سن تقاعدي؟", "سن تقاعدك 60 سنة إذا كان لك اشتراك سابق."),
    ("كم قلت معاشي؟", "معاشك التقديري 6000 ريال شهرياً."),
    ("وش قلت لي عن ساند؟", ""), ("كم سن التقاعد؟", None), ("كم معاشي؟", None),
])
def test_what_was_said_is_repeated_not_worked_out_again(asked, answer):
    assert script.recalled(asked, TOLD) == answer


async def test_a_caller_who_asks_what_was_said_hears_it_again(line):
    line.replies.append("مدة صرف تعويض ساند 12 شهراً.")
    await line.say("كم مدة صرف تعويض ساند؟")
    line.replies.append("غرامة التأخير 2% عن كل شهر.")
    await line.say("وكم غرامة تأخير الاشتراكات؟")
    asked = len(line.prompts)
    await line.say("وش قلت لي عن مدة ساند؟")
    assert transcript(line) == "قلت لك: مدة صرف تعويض ساند 12 شهراً." and len(line.prompts) == asked
    line.replies.append("ما ذكرت لك هذا بعد. سن التقاعد 65 سنة.")
    await line.say("وش قلت لي عن سن التقاعد؟")
    assert agent.RECALL_NOTE in json.dumps(line.prompts[-1]["messages"], ensure_ascii=False)


async def test_a_server_that_stands_still_says_so(caplog):
    from gosi import server
    watch = asyncio.create_task(server._watch_for_holdups(every=0.01, notice=0.05))
    await asyncio.sleep(0.05)
    assert "stood still" not in caplog.text
    time.sleep(0.15)  # noqa: ASYNC251 - the very thing it is there to notice
    await asyncio.sleep(0.05)
    watch.cancel()
    assert "stood still" in caplog.text
