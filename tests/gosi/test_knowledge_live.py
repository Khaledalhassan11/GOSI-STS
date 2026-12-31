import json
import re
from datetime import date, datetime
from pathlib import Path

import httpx
import pytest

from gosi import agent, build_kb, config, knowledge, live, phrasing, providers, recording, script
from gosi.speechnorm import normalize

QUESTIONS = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("question,wanted", QUESTIONS, ids=[q for q, _ in QUESTIONS])
def test_dialect_question_finds_its_answer(question, wanted):
    hits = knowledge.load().search(question)[:3]
    assert any(w in h.chunk["title"] + h.chunk["text"] for h in hits for w in wanted)


def test_every_entry_is_attributable():
    chunks = knowledge.load().chunks
    assert len(chunks) > 1500 and len({c["id"] for c in chunks}) == len(chunks)
    assert all(c["title"] and c["text"] and c["url"].startswith("https://") for c in chunks)


@pytest.mark.parametrize("today,payday", [
    (date(2026, 4, 2), date(2026, 4, 30)), (date(2026, 7, 5), date(2026, 7, 30)),  # both match GOSI's own calendar
    (date(2026, 12, 29), date(2026, 12, 31)), (date(2027, 1, 1), date(2027, 2, 1)), (date(2026, 3, 1), date(2026, 3, 1)),
])
def test_payday_rule(today, payday):
    assert live.pension_payday(today) == payday


def test_call_centre_hours():
    at = lambda d, h: live.call_centre_open(datetime(2026, 12, d, h, tzinfo=live.RIYADH))  # noqa: E731
    assert at(27, 8) and at(31, 19) and not at(31, 20) and not at(25, 12)  # Sunday, Thursday, Friday


@pytest.fixture
def calculator(monkeypatch):
    seen = []

    def reply(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"CalculationAmount": 5714.29, "ResultType": 0, "ReturnCode": 0, "Message": "المعاش التقاعدي الشهري"})

    http = httpx.AsyncClient(transport=httpx.MockTransport(reply))
    monkeypatch.setattr(live, "client", lambda: http)
    return seen


async def test_calculator_request(calculator):
    ask = {"system": "military", "gender": "male", "last_salary": 10_000, "years": 19, "months": 14, "reason": "early_retirement"}
    result = await live.calculate_pension(ask)
    assert result["amount_sar"] == 5714 and result["paid"] == "شهرياً"
    body = calculator[0]
    assert (body["YearsOfMilitaryServiceDuration"], body["MonthsOfMilitaryServiceDuration"]) == (20, 2)
    assert body["YearsOfCivilianServiceDuration"] == 0 and body["RetirmentReason"] == 7


@pytest.mark.parametrize("args", [
    {}, {"system": "civil", "gender": "male", "years": 20}, {"system": "private", "gender": "male", "last_salary": 5000, "years": 20},
    {"system": "civil", "gender": "male", "last_salary": 9000, "years": 20, "reason": "marriage"},
    {"system": "civil", "gender": "male", "last_salary": "abc", "years": 20},
])
async def test_calculator_never_guesses(calculator, args):
    result = await live.calculate_pension(args)
    assert not calculator and ("missing" in result or "error" in result)


async def test_calculator_down(monkeypatch):
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    monkeypatch.setattr(live, "client", lambda: http)
    result = await live.calculate_pension({"system": "civil", "gender": "female", "last_salary": 9000, "years": 25})
    assert "error" in result


def test_spoken_forms():
    said = normalize("اتصل على 199044 أو ادخل gosi.gov.sa، والمعاش 7,500 ريال")
    assert "199044" not in said and "قوسي" in said and "7500 ريال" in said


def test_summary_is_held_to_its_vocabulary():
    s = recording.parse_summary('x {"outcome": "تمت الإجابة.", "category": "؟", "topic": "ساند", "unanswered": "هويتي 1012345678"} y')
    assert s["resolved"] and s["category"] == "معلومات عامة" and "1012345678" not in s["unanswered"]
    assert recording.parse_summary("no json") == {}


def test_no_secret_defaults():
    source = (config.REPO_ROOT / "gosi" / "config.py").read_text(encoding="utf-8")
    assert "gsk_" not in source


@pytest.mark.parametrize("day,worker,employer", [(date(2025, 6, 30), "9.75%", "11.75%"), (date(2025, 7, 1), "10.25%", "12.25%"),
                                                 (date(2026, 12, 29), "10.75%", "12.75%"), (date(2030, 1, 1), "11.75%", "13.75%")])
def test_contribution_rates_follow_gosis_own_table(day, worker, employer):
    before, new, foreign = live.contribution_rates(day).split("؛")
    assert "2%" in foreign and "9.75" not in foreign
    assert "9.75%" in before and "11.75%" in before
    assert worker in new and employer in new
    assert ("11.75% و13.75% من 1 يوليو 2028" in new) is (day.year < 2030)
    assert ("10.75% و12.75% من 1 يوليو 2026" in new) is (day.year < 2026)


def test_no_rates_are_claimed_when_the_page_changes(monkeypatch):
    monkeypatch.setattr(knowledge, "load", lambda: knowledge.Index([]))
    assert live.contribution_rates(date(2026, 12, 29)) == ""


def test_a_short_reply_keeps_the_topic_it_answers():
    hits = knowledge.load().search("القطاع الخاص", top=6, recent=script.topic(
        "القطاع الخاص", "أبي أتقاعد بدري", "أنت في القطاع الخاص، أو المدني، أو العسكري؟"))
    assert "التقاعد المبكر" in hits[0].chunk["title"]


def test_a_private_employer_is_not_shown_civil_service_rates():
    hits = knowledge.load().search("عندي مؤسسة صغيرة، كم نسبة الاشتراك على الموظف السعودي؟", top=6)
    assert not any(h.chunk["group"] == "التقاعد المدني" for h in hits)


def test_early_retirement_depends_on_service_at_the_reform(monkeypatch):
    text = live.early_retirement()
    assert text.startswith("30 سنة لمن كانت مدته أقل من 15 سنة") and "من 29 إلى 26 سنة" in text and "25 سنة لمن كانت مدته 19 سنة فأكثر" in text
    monkeypatch.setattr(knowledge, "load", lambda: knowledge.Index([]))
    assert live.early_retirement() == ""


@pytest.mark.parametrize("question,recent,first", [
    ("أبي أتقاعد بدري كم سنة أحتاج", "", "المؤهلة لاستحقاق معاش التقاعد المبكر"),
    ("فصلوني من الشغل، هل لي تعويض من ساند؟", "", "شروط استحقاق منفعة التعطل"),
    ("ايه", "كم مدة صرف ساند؟ تبي أشرح لك شروط الاستحقاق", "شروط استحقاق منفعة التعطل"),
    ("كم نسبة المعاش للأرملة وعيالها؟", "", "نصيب أفراد العائلة"),
    ("أبوي متقاعد وتوفى، وش الأوراق المطلوبة؟", "", "المستندات المطلوبة في حال وفاة"),
    ("كم سن التقاعد؟", "", "السن النظامية للاستحقاق"),
    ("وكيف أقدم عليه؟", "كم مدة صرف ساند؟", "البيانات المطلوبة لطلب صرف منفعة التعطل"),
    ("حصلوني من الشغل هل لي تعويض من ساند", "انصبت وأنا اشتغل مين يدفع علاجي", "شروط استحقاق منفعة التعطل"),
])
def test_gosis_own_answer_comes_first(question, recent, first):
    assert first in knowledge.load().search(question, recent=recent)[0].chunk["title"]


def test_retirement_age_and_its_range(monkeypatch):
    assert live.retirement_age().startswith("في النظام الجديد 65 سنة ميلادية؛ وفي النظام السابق")
    assert "65 لمن كان أقل من 29 سنة" in live.retirement_age()
    assert "58 سنة ميلادية (60 هجرية)" in live.retirement_age()
    monkeypatch.setattr(knowledge, "load", lambda: knowledge.Index([]))
    assert live.retirement_age() == ""


def test_entries_of_the_new_law_say_so():
    context = knowledge.as_context(knowledge.load().search("كم نسبة المعاش للأرملة وعيالها؟")).split("\n")
    heads = [line for line in context if "النظام الجديد فقط" in line]
    assert any("توزيع المعاش بين ورثة" in h for h in heads) and not any("نصيب أفراد العائلة" in h for h in heads)
    assert any("نصيب أفراد العائلة" in line and "النظام السابق فقط" in line for line in context)


@pytest.mark.parametrize("written,said", [
    ("الدوام 8 ص‑8 م.", "الدوام 8 صباحاً إلى 8 مساءً."), ("من سن 21-26 سنة", "من سن 21 إلى 26 سنة"),
    ("عام 2024م", "عام 2024م"), ("بتاريخ 3-7-2024", "بتاريخ 3-7-2024"), ("نسبة 9.75 %", "نسبة 9.75 بالمئة"),
])
def test_hours_and_ranges_are_read_as_words(written, said):
    assert normalize(written) == said


def test_heirs_share_is_backed_by_both_laws(monkeypatch):
    assert "ثلاثة فأكثر يتقاسمون كامل المعاش" in live.heirs_share()
    monkeypatch.setattr(knowledge, "load", lambda: knowledge.Index([]))
    assert live.heirs_share() == ""


@pytest.mark.parametrize("question,title", [
    ("مين رئيس مجلس الإدارة؟", "أعضاء مجلس إدارة المؤسسة"), ("كم ميزانية المؤسسة؟", "الميزانية والمصروفات"),
    ("وش الجوائز اللي حصلتوا عليها؟", "جائزة"), ("كيف أحمل تطبيق الجوال؟", "تطبيق GOSI"), ("كيف أشارك في منافسات المؤسسة؟", "المنافسات والمشتريات"),
])
def test_the_rest_of_the_site_is_found_when_asked_for(question, title):
    assert any(title in h.chunk["title"] for h in knowledge.load().search(question, top=4))


@pytest.mark.parametrize("question", ["كم صرفت التأمينات في 2021؟", "كم صرفتوا على ساند في 2024؟", "كم ميزانية المؤسسة؟"])
def test_what_gosi_spends_is_not_mistaken_for_what_it_pays_the_caller(question):
    rewritten = ["كم مبلغ الصرف من التأمينات؟", "ما مقدار التعويض الذي يحصل عليه المشترك؟", "ما هو إجمالي ما يُصرف للمشترك؟"]
    assert "مجموع مصروفات المؤسسة" in knowledge.as_context(knowledge.load().find(question, rewritten, top=8))


@pytest.mark.parametrize("question", [q for q, _ in QUESTIONS])
def test_the_rest_of_the_site_stays_out_of_other_answers(question):
    assert not any(h.chunk["group"] == build_kb.REST for h in knowledge.load().search(question, top=8))


def _entry(n, **k):
    return {"id": str(n), "kind": "faq", "title": f"عنوان {n}", "text": "نص", "group": "مشترك", "url": "", "date": "", **k}


def test_callers_words_find_an_entry_that_never_uses_them_and_are_not_shown():
    filler = [_entry(n, text=f"مادة رقم {n} عن أمور أخرى") for n in range(30)]
    index = knowledge.Index([*filler, _entry(99, title="منفعة التعطل", text="تصرف بواقع 60%", asks=["طردوني وش آخذ؟", "قعدت بلا وظيفة"])])
    top = index.find("طردوني من وظيفة", [], top=3)[0].chunk
    assert top["id"] == "99" and "طردوني" not in knowledge.as_context([knowledge.Hit(top, 1.0)])


def test_every_entry_has_callers_questions_and_no_answers_among_them():
    chunks = knowledge.load().chunks
    without = [c["title"] for c in chunks if not c.get("asks")]
    assert len(without) < 0.02 * len(chunks), without[:5]
    assert phrasing._useful(["كم المدة؟", "المدة 12 شهراً حسب المادة", "متى ينزل؟", "ساند، تعويض، فصل، بطالة"]) == ["كم المدة؟", "متى ينزل؟", "ساند، تعويض، فصل، بطالة"]


@pytest.mark.parametrize("group, text, said", [
    ("مستفيد", "بنات المشترك مهما كان عمرهن", "كُتبت قبل نظام 3 يوليو 2024"),
    ("مستفيد", "منذ 3 يوليو 2024 صار العمر 21", ""), ("مستفيد", "قدّم الطلب من حسابك", ""), ("التقاعد المدني", "الابن حتى 21 سنة", ""),
])
def test_rules_older_than_the_reform_say_so(group, text, said):
    scope = knowledge._scope(_entry(1, group=group, text=text))
    assert said in scope if said else not scope


def test_the_flat_300_months_is_corrected_wherever_an_old_page_says_it():
    index = knowledge.load()
    old = [c for c in index.chunks if c["title"].startswith("ماهي شروط صرف معاش التقاعد المبكر") and "2024" not in c["text"]]
    assert old
    for c in old:
        assert "المدة الآن: 30 سنة لمن كانت مدته أقل من 15 سنة" in knowledge.as_context([knowledge.Hit(c, 1.0)])


def test_years_since_the_reform_follow_the_calendar():
    assert [live.years_since_reform(date(y, m, 1)) for y, m in ((2024, 8), (2026, 12), (2028, 7))] == ["0", "2.5", "4"]


@pytest.mark.parametrize("said, due", [
    ("أنا من مواليد 1980 متى أتقاعد؟", "من 59 سنة و8 أشهر إلى 60 سنة بحسب شهر ميلاده"), ("مواليد ألف وتسعمية وثمانين", "من 59 سنة و8 أشهر إلى 60 سنة بحسب شهر ميلاده"),
    ("عمري 30", "65 سنة"), ("عمري ثلاثين", "65 سنة"), ("عمري خمسة وأربعين سنة", "من 60 سنة إلى 60 سنة و4 أشهر بحسب شهر ميلاده"), ("عمري 55 وخدمتي 20", "58 سنة"),
    ("من مواليد 1390", "58 سنة"), ("ابني عمره 22", ""), ("كم سن التقاعد؟", ""), ("خدمتي 45 شهر", ""),
])
def test_a_callers_own_retirement_age_is_read_from_gosis_table(said, due):
    assert live.own_retirement_age(["السلام عليكم", said, "طيب"], date(2026, 12, 30)) == due


# ── Whose pension it is ──────────────────────────────────────────────────

@pytest.mark.parametrize("said, systems", [
    (["أنا رقيب، كم سن التقاعد؟"], {"military"}), (["أنا رائد"], {"military"}), (["أشتغل في الدفاع المدني"], {"military"}), (["موظف مدني في وزارة الدفاع"], {"civil"}),
    (["أنا موظف حكومي"], {"civil"}), (["أنا مقدم على ساند"], {"private"}), (["أبي تعريف بالراتب"], set()), (["كم سن التقاعد؟"], set()),
    (["أنا متقاعد عسكري", "وإذا اشتغلت في شركة؟"], {"military", "private"}), (["أشتغل بشركة", "وأبوي عسكري متقاعد"], {"military"}), (["أنا عسكري", "وكم المدة؟"], {"military"}),
])
def test_whose_pension_the_caller_speaks_of(said, systems):
    assert knowledge.whose(said) == systems


def test_a_soldiers_question_finds_the_military_pages_first():
    index, soldier = knowledge.load(), frozenset({"military"})
    for q in ("كيف توزع المنفعة بين أفراد عائلة المتوفى", "كيف يحسب المعاش", "سن التقاعد", "المستندات المطلوبة في حال وفاة صاحب المنفعة"):
        assert index.search(q, systems=soldier)[0].chunk["group"] == "نظام التقاعد العسكري", q
    assert all(h.chunk["group"] != "نظام التقاعد العسكري" for h in index.search("كيف توزع المنفعة بين أفراد عائلة المتوفى", top=2, systems=frozenset({"civil"})))


def test_another_systems_page_is_marked_and_never_added_as_a_related_one():
    index, soldier = knowledge.load(), frozenset({"military"})
    heirs = next(c for c in index.chunks if c["title"].startswith("ما مقدر نصيب أفراد العائلة"))
    hit = knowledge.Hit(heirs, 1.0)
    assert "ليست من أحكام نظام المتصل" in knowledge.as_context([hit], systems=soldier)
    assert "ليست من أحكام" not in knowledge.as_context([hit])
    assert knowledge.as_context([], extras=[hit], systems=soldier) == ""


def test_each_pension_has_its_own_facts():
    def facts(*said):
        return agent.build_system_prompt(voice="reem", context="", said=list(said)).split("خدمات المؤسسة لكل فئة")[0].split("حقائق ثابتة:")[1]
    soldier, civil, anyone, both = facts("أنا عسكري"), facts("أنا موظف حكومي"), facts("كم سن التقاعد؟"), facts("متقاعد عسكري وأشتغل في شركة")
    assert "الوارث الواحد يأخذه كاملاً" in soldier and "رقيب ورقيب أول 50" in soldier and "ساند" not in soldier and "75%، والواحد" not in soldier
    assert "تقسيم 480" in civil and "أحكام التقاعد العسكري" not in civil
    assert "أحكام التقاعد العسكري" not in anyone and "إجمالي الاشتراك في القطاع الخاص" in anyone
    assert "أحكام التقاعد العسكري" in both and "إجمالي الاشتراك في القطاع الخاص" in both


def test_military_facts_go_when_gosi_stops_saying_so(monkeypatch):
    monkeypatch.setattr(live, "still_published", lambda *names: False)
    monkeypatch.setattr(live, "military_ages", lambda: "")
    assert not agent._facts(frozenset({"military"}), [])[2:]


# ── Early retirement for this caller ─────────────────────────────────────

@pytest.mark.parametrize("text, years", [
    ("خدمتي عشر سنين وعمري 35", 10), ("خدمتي 20 سنة في شركة", 20), ("لي خمسة عشر سنة مشترك", 15), ("خدمتي خمستعش سنة", 15), ("عمري 45 وخدمتي ثلاث وعشرين سنة", 23), ("عمري 40 سنة", None), ("كم مدة ساند؟", None),
])
def test_years_of_service_are_read_from_speech(text, years):
    assert live.own_service([text]) == years


@pytest.mark.parametrize("served, need", [(1, (30, 30)), (10, (30, 30)), (17, (29, 30)), (20, (26, 27)), (23, (25, 25)), (26, (25, 25))])
def test_early_retirement_goes_by_the_years_on_the_day_of_the_reform(served, need):
    own = live.own_early_retirement(date(2026, 12, 30), served=served)
    assert (own["need"], own["need_most"]) == need


def test_early_retirement_of_someone_past_fifty_hijri_at_the_reform_is_unchanged():
    assert live.own_early_retirement(date(2026, 12, 30), served=12, said=["مواليد 1970"])["need"] == 25
    assert live.own_early_retirement(date(2026, 12, 30), then=17)["need_most"] == 27


@pytest.mark.parametrize("served, part", [(1, "بدأ بعد 3 يوليو 2024"), (10, "نحو 7 سنوات ونصف"), (20, "من 26 إلى 27 سنة"), (23, "تقريباً سنتين"), (26, "مدتك تكفي")])
def test_early_retirement_is_said_in_good_arabic(served, part):
    assert part in agent.own_early_reply(live.own_early_retirement(date(2026, 12, 30), served=served))


DAY = date(2026, 12, 30)


def prompt(*said: str) -> str:
    return agent.build_system_prompt(voice="reem", context="", said=list(said), now=datetime(2026, 12, 30, 10, tzinfo=live.RIYADH))


@pytest.mark.parametrize("said, wages", [
    ("اشتراكي 7 سنين", (7, 8.9)), ("اشتراكي خمس سنين", (5, 6.0)), ("أشتغل من 3 سنوات بس", (3, 3.6)), ("خدمتي 12 سنة", None),
    ("أشتغل من سنتين", (2, 0)), ("يتبقى لي سنتين وأتقاعد", None), ("متوسط أجري في آخر سنتين", None),
])
def test_a_lump_sum_is_worked_out_for_the_caller(said, wages):
    assert live.own_lump_sum([said], DAY) == wages
    text = prompt(said)
    assert ("نحو 8.9 أضعاف" in text) is (wages == (7, 8.9))
    assert ("وهو على النظام الجديد" in text) is (wages == (2, 0)), "two years ago was after the reform"


@pytest.mark.parametrize("said, both", [
    ("أنا موظف في القطاع الخاص وبيكون عندي تعويض دفعة واحدة، كيف يتم حسابه؟", True), ("كيف ينحسب تعويض الدفعة الواحدة؟", True),
    ("كيف ينحسب تعويض الدفعة الواحدة في النظام الجديد؟", False), ("اشتركت أول مرة في 2025، كم تعويض الدفعة الواحدة؟", False), ("متى ينزل الراتب؟", False),
])
def test_both_laws_are_given_when_the_callers_is_not_known(said, both):
    assert ("فقل له الحسابين معاً" in prompt(said)) is both


@pytest.mark.parametrize("said, told", [
    (("أنا متقاعد من الخدمة المدنية واشتغلت في شركة، يتوقف معاشي؟",), True), (("أنا متقاعد حكومي", "وإذا اشتغلت في شركة يوقف؟"), True),
    (("أنا متقاعد من الخدمة المدنية واشتغلت في شركة، لازم أدفع تأمينات على راتبي الجديد؟",), False),
    (("أنا متقاعد من الخدمة المدنية، وإذا اشتغلت في شركة ينطبق علي نظام التأمينات الجديد؟",), False),
])
def test_a_civil_pensioner_hears_of_his_pension_only_when_he_asks(said, told):
    text = prompt(*said)
    assert ("العمل في شركة لا يوقفه مهما كان عمره" in text) is told
    assert "فلا يطبق عليه نظام التأمينات الجديد" in text


def test_a_soldiers_heirs_are_told_a_share_of_his_pension_not_of_his_pay():
    text = prompt("والدي كان عسكري وتوفى، وش نسبة المعاش؟")
    assert "70% من آخر راتب" in text and "لا راتبه" in text and "ولا تسمّها" in text


@pytest.mark.parametrize("said, asks", [
    ("اشتراكاتي 20 سنة، كم لازم أشتغل زيادة عشان آخذ معاش التقاعد المبكر؟", True), ("كم معاش التقاعد المبكر لو خدمتي 26 سنة؟", False),
    ("خدمتي 20 سنة، كم معاشي لو تقاعدت مبكر؟", False),
])
def test_the_early_pension_is_a_name_and_not_a_sum(said, asks):
    assert script.asks_how_long_to_early_retirement(said) is asks


@pytest.mark.parametrize("years, salaries", [("4 سنوات", 4), ("7 سنوات", 9), ("12 سنة", 21)])
def test_a_soldiers_gratuity_is_worked_out_for_him(years, salaries):
    assert f"فمكافأتها {salaries} رواتب" in agent.build_system_prompt(voice="reem", context="", said=[f"أنا عسكري وخدمتي {years}"])


def test_a_civil_pensioner_in_a_company_is_not_given_the_insurances_rule():
    index = knowledge.load()
    q = "أنا متقاعد مدني ودخلت وظيفة في شركة، هل يتوقف المعاش؟"
    top = index.search(q, top=3, systems=knowledge.whose([q]))
    assert any("الجمع بين الوظيفة ومنفعة التقاعد" in h.chunk["title"] for h in top)
    assert "يستمر معاشه المدني ولا يتأثر" in agent.build_system_prompt(voice="reem", context="", said=[q])


@pytest.mark.parametrize("said, civil", [("أنا موظف حكومي وصار لي حادث في الشغل ونسبة العجز 40%", True), ("أنا موظف في شركة وصار لي حادث في الشغل ونسبة العجز 40%", False), ("أنا موظف حكومي، كيف ينحسب معاشي؟", False)])
def test_a_civil_servant_hurt_at_work_gets_the_civil_rule(said, civil):
    assert ("السؤال عن موظف مدني: العجز بسبب العمل" in prompt(said)) is civil


@pytest.mark.parametrize("chunk, said, spoken", [
    ("معاشه على أعلى راتب للرتبة اللي تعلو رتبتك، يعني رتبة مقدم.", "أنا رقيب وأصبت في التدريب", "معاشه على أعلى راتب للرتبة اللي تعلو رتبتك."),
    ("الرتبة اللي فوق رتبة أبوك، يعني رتبة رئيس رقباء.", "أبوي كان رقيب واستشهد", "الرتبة اللي فوق رتبة أبوك."),
    ("معاشه يكون على أعلى راتب للرتبة اللي تعلوه، يعني مقدم. إذا كان العجز كلي", "أنا رقيب وأصبت", "معاشه يكون على أعلى راتب للرتبة اللي تعلوه. إذا كان العجز كلي"),
    ("يعني رتبة مقدم.", "أنا رقيب وأصبت", "."),
    ("تقاعدك عند 48 سنة، يعني بعد سنتين.", "أنا رقيب", "تقاعدك عند 48 سنة، يعني بعد سنتين."),
    ("سن التقاعد لرتبتك، يعني رتبة نقيب، 48 سنة.", "أنا نقيب متى أتقاعد", "سن التقاعد لرتبتك، يعني رتبة نقيب، 48 سنة."),
])
def test_the_rank_above_is_not_guessed(chunk, said, spoken):
    assert agent.without_a_guessed_rank(chunk, [said]) == spoken


@pytest.mark.parametrize("said, months, years", [
    ("اشتراكاتي اللي ما عوضت عنها 250 شهر", 250, 20), ("اشتراكي 40 شهر", 40, 3), ("خدمتي 20 سنة", 240, 20), ("خدمتي 30 يوم", None, None),
])
def test_service_told_in_months_counts_too(said, months, years):
    assert live.own_service_months([said]) == months and live.own_service([said]) == years


def test_a_move_to_the_government_frees_the_lump_sum_only_under_a_year():
    q = "أنا موظف في شركة خاصة وشغال عندهم من {}، إذا رحت أخدم في القطاع الحكومي أستلم فلوسي دفعة وحدة؟"
    assert "فابدأ جوابك بـ«لا»" in prompt(q.format("3 سنين"))
    assert "فابدأ جوابك بـ«لا»" not in prompt(q.format("6 أشهر"))
    assert "18%" in prompt("أنا موظف حكومي معار لشركة خاصة، كم ينقص من راتبي؟")


@pytest.mark.parametrize("said, lent", [("أنا موظف حكومي معار لشركة خاصة، كم ينقص من راتبي؟", True), ("أنا موظف حكومي معار لوزارة ثانية، كم ينقص من راتبي؟", False)])
def test_a_civil_servant_lent_to_a_company_pays_it_all(said, lent):
    assert ("معار لجهة غير حكومية: يُستقطع 18%" in prompt(said)) is lent


def test_a_divorced_daughter_is_told_her_share_comes_back():
    text = prompt("أبوي متوفى وأنا تطلقت من شهرين، يرجع لي نصيبي؟")
    assert "ويعود نصيبها إذا طُلقت أو ترملت" in text and "ولا تسأل البنت عن عمرها" in text


async def test_a_stalled_answer_is_not_waited_for_a_whole_minute(monkeypatch):
    asked = []

    def groq(request: httpx.Request) -> httpx.Response:
        asked.append(request.extensions["timeout"]["read"])
        if len(asked) == 1:
            raise httpx.ReadTimeout("", request=request)
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"نعم"}}]}\n\ndata: [DONE]\n\n')

    monkeypatch.setattr(providers, "_client", httpx.AsyncClient(transport=httpx.MockTransport(groq)))
    monkeypatch.setattr(config, "GROQ_API_KEY", "k")
    said = [e["text"] async for e in providers.stream_chat([{"role": "user", "content": "؟"}])]
    assert said == ["نعم"] and max(asked) <= 10


@pytest.mark.parametrize("said, system, pension", [
    (["أنا عسكري وبتقاعد", "وكم يطلع لي؟ راتبي الأساسي 7000 وخدمتي عشرين سنة"], "military", (7000, 20, 4000)),
    (["راتبي سبعة آلاف وخدمتي 20 سنة"], "military", (7000, 20, 4000)),
    (["خدمتي 30 سنة وراتبي الأساسي 12,000 ريال"], "civil", (12000, 30, 9000)),
    (["خدمتي 38 سنة وراتبي 9000"], "military", (9000, 38, 9000)), (["خدمتي 42 سنة وراتبي 9000"], "civil", None),
    (["راتبي 7000 وخدمتي 10 سنين"], "military", None), (["خدمتي 20 سنة"], "military", None), (["خدمتي 20 سنة وعمري 45"], "military", None),
])
def test_a_state_pension_is_worked_out_as_gosis_calculator_does(said, system, pension):
    assert live.own_state_pension(said, system) == pension


def test_a_soldier_with_salary_and_years_is_not_asked_for_more():
    assert "فمعاشه التقديري 4000 ريالاً شهرياً" in prompt("أنا عسكري وبتقاعد", "وكم يطلع لي؟ راتبي الأساسي 7000 وخدمتي عشرين سنة")
    assert "فمعاشه التقديري" not in prompt("أنا عسكري راتبي 7000 وخدمتي 20 سنة، وأبوي متوفى كم نصيب أمي؟")
    assert "فمعاشه التقديري" not in prompt("أنا موظف في شركة وراتبي 7000 وخدمتي عشرين سنة")


@pytest.mark.parametrize("said, enlisted", [("أنا رقيب في الجيش، كم سن التقاعد حقي؟", True), ("أنا نقيب طيار، كم سن التقاعد حقي؟", False)])
def test_pilots_ages_are_for_officers_only(said, enlisted):
    assert ("لا تذكر له الطيارين" in prompt(said)) is enlisted


@pytest.mark.parametrize("said, years", [
    ("خدمتي تخلصت 15 سنة بالضبط يوم ما طلع النظام الجديد، متى أتقاعد بدري؟", 15), ("كانت مدة اشتراكي 18 سنة في 3 يوليو 2024", 18),
    ("خدمتي 20 سنة، متى أتقاعد مبكر؟", None), ("خدمتي 20 سنة، وش تغير في النظام الجديد؟", None),
])
def test_years_on_the_day_of_the_reform_are_not_todays(said, years):
    assert live.service_at_the_reform(said) == years


@pytest.mark.parametrize("said, death", [
    ("أبوي كان عسكري ووفاته قبل شهر، وش نسبة المعاش؟", True), ("والدي كان عسكري ورحمته الله", True), ("أبوي مات", True), ("أبوي الله يرحمه", True),
    ("السلام عليكم ورحمة الله وبركاته، انصبت في العمل", False), ("أبي أعرف خدماتكم، وانصبت في العمل", False), ("خصموا علي ميتين ريال وأنا مصاب", False),
])
def test_condolences_only_and_always_for_the_bereaved(said, death):
    assert agent.without_misplaced_condolence("عظم الله أجرك.", [said]) == ("عظم الله أجرك." if death else "سلامتك.")


def test_the_heirs_and_the_civil_rules_are_stated():
    for said in ("أبوي كان عسكري وتوفى ووقف نصيب أخوي", "أبوي كان موظف حكومي وتوفى ووقف نصيب أخوي"):
        assert "فلا ينتقل إلى الباقين" in prompt(said)
    assert "10 سنوات فأكثر" in prompt("أنا موظف حكومي وخدمتي 12 سنة، لي معاش؟")
    assert "فمن بلغ 21 ولا يدرس لا يستحق" in prompt("أبوي عسكري متوفى وعمري 25 وما أدرس")


@pytest.mark.parametrize("said,age,served,spared", [
    ("أنا عندي 51 سنة ولدي 18 سنة اشتراك، متى أقدر أتقاعد؟", 51, 18, True),
    ("أنا موظف حكومي عندي 48 سنة و5 شهور، وخدمتي 35 سنة", 48, 35, True),
    ("عندي 28 سنة اشتراك وعمري 47", 47, 28, True),
    ("عمري 38 وعندي 18 سنة اشتراك", 38, 18, False),
    ("هل لازم يكون عندي 25 سنة اشتراك؟", None, None, None),
    ("عندي 25 سنة وأبي أتقاعد", None, None, None),
])
def test_age_and_service_are_told_apart_and_show_whom_the_reform_spared(said, age, served, spared):
    day = date(2026, 12, 30)
    assert (live.own_age([said], day), live.own_service([said]), live.own_side_of_the_reform([said], day)) == (age, served, spared)


def test_whom_the_reform_spared_is_told_25_years_and_58():
    now = datetime(2026, 12, 30, 10, tzinfo=live.RIYADH)
    prompt = agent.build_system_prompt(voice="x", context="", said=["عندي 51 سنة ولدي 18 سنة اشتراك، متى أتقاعد؟"], now=now)
    assert "مستثنى من تعديلات 2024" in prompt.split("الوضع الحالي:")[1]
    prompt = agent.build_system_prompt(voice="x", context="", said=["عمري 38 وعندي 18 سنة اشتراك، متى أتقاعد؟"], now=now)
    assert "مستثنى من تعديلات 2024" not in prompt


def _pages(text="تُصرف المنفعة."):
    entry = {"kind": "faq", "group": "ساند", "url": "u", "date": "", "asks": "", "part": 0}
    return [{**entry, "id": "faq-1", "title": "متى تصرف؟", "text": text}, {**entry, "id": "faq-2", "title": "ما المهلة؟", "text": "المهلة 90 يوماً."}]


def test_a_note_is_shown_with_its_page_until_a_page_behind_it_changes():
    first, second = _pages()
    notes = [{"page": knowledge.digest([first]), "note": "المهلة 90 يوماً.", "from": [knowledge.digest([second])]}]
    assert knowledge.Index([first, second], notes=notes).note(first) == "المهلة 90 يوماً."
    renumbered = {**first, "id": "faq-77"}
    assert knowledge.Index([renumbered, second], notes=notes).note(renumbered) == "المهلة 90 يوماً."
    assert not knowledge.Index([_pages("تغيّر النص.")[0], second], notes=notes).note(first)
    assert not knowledge.Index([first, {**second, "text": "المهلة 60 يوماً."}], notes=notes).note(first)


def test_the_notes_on_file_hold_for_the_pages_on_file():
    index = knowledge.load()
    pages = index._pages()
    assert all(n["page"] in pages and set(n["from"]) <= set(pages) for n in index.notes) or index.built_at > max(n["written"] for n in index.notes)
    assert all(len(n["note"]) <= 300 for n in index.notes)


@pytest.mark.parametrize("asked,told,context", [
    ("أنا سعودي عمري 61 سنة وأرجع أشتغل مرة ثانية، هل لازم يسجلني؟", "وإن لم يكن له معاش فتسجيله واشتراكه إلزاميان", ""),
    ("أنا موظف حكومي عندي 48 سنة وخدمتي 35 سنة، هل أستحق المعاش؟", "يستحق التقاعد المبكر الآن", ""),
    ("أنا موظف حكومي، إذا استقلت واشتغلت في شركة هل أسجل في التأمينات؟", "يُسجل في التأمينات إلزامياً", ""),
    ("أعمل بالقطاع الخاص وعندي مدة عسكرية قديمة، هل تنضم لي؟", "لا آخر موعد للضم", ""),
    ("أنا صاحب مصنع، هل أقدر آخذ ساند؟", "لا يستحق ساند عن نفسه", ""),
    ("أنا مشترك بالنظام الجديد، متى تزيد نسبة الاشتراك من راتبي؟", "10.75%", ""),
    ("عندي اشتراك اختياري واشتغلت بشركة، هل يلغى تلقائياً؟", "لا يُلغى اشتراكه تلقائياً", ""),
    ("أنا موظف حكومي، هل يشملني ساند؟", "لا يشملهم ساند", ""),
    ("صاحب منشأة، ما رضيت بقرار اللجنة الطبية، أقدر أعترض؟", "لم يُنشر حق اعتراض لصاحب العمل", ""),
    ("هل مبادرة الإعفاء من الغرامات تشملني؟", "انتهت", ""),
    ("أبوي توفي وأنا موظف، أقدر أجمع بين راتبي ونصيبي؟", "وبقية الورثة في حدود 3000 ريال", ""),
])
def test_the_rule_that_decides_stands_beside_the_question(asked, told, context):
    messages = agent.build_messages([{"role": "user", "content": asked}], voice="x", context=context, length="جملتان")
    assert told in messages[-1]["content"] and messages[-1]["content"].endswith(agent.WORKING_FIRST)


@pytest.mark.parametrize("asked", ["كم يخصم البنك من راتبي لقرضي؟", "إذا أصيب عامل عندي هل أدفع له راتب؟", "متقاعد عسكري وأبي أشتغل بشركة", "كم راتب ساند؟", "وين أقرب فرع؟"])
def test_no_rule_is_pressed_on_another_question(asked):
    messages = agent.build_messages([{"role": "user", "content": asked}], voice="x", context="", length="جملتان")
    assert messages[-1]["content"] == asked + agent.WORKING_FIRST


async def test_what_would_change_the_answer_is_weighed_but_never_spoken():
    working = "السؤال: هل يعاد حساب معاشه\nالنص: [3] لا يعاد\nيتغير إذا: [9] على النظام السابق يعاد\nالحكم: حالتان\nالرد: إذا كنت على السابق يعاد."

    async def stream():
        for i in range(0, len(working), 7):
            yield {"text": working[i:i + 7]}

    assert "".join([e.get("text", "") async for e in agent.reply_only(stream())]).strip() == "إذا كنت على السابق يعاد."


def test_a_repaid_lump_sum_and_an_ended_waiver_are_told_as_they_stand_today():
    text = {c["id"]: knowledge._overtaken(c, c["text"]) for c in knowledge.load().chunks}
    assert any("الحكم هنا حالتان" in t for t in text.values()) and any("مبادرة مؤقتة" in t for t in text.values())


def test_a_note_pushes_no_page_out_of_sight():
    index = knowledge.load()
    hits = index.search("متى يعتبر الشخص تحت إعالة صاحب المعاش", top=20)
    shown = knowledge.as_context(hits, 12000, extras=[])
    kept, index._noted = index._noted, {}
    try:
        assert shown.count("\n[") == knowledge.as_context(hits, 12000, extras=[]).count("\n[") and "انتبه:" in shown
    finally:
        index._noted = kept


@pytest.mark.parametrize("said,side", [
    (["أنا عندي 51 سنة وعمري اشتراك 18 سنة، متى أستلم معاشي؟"], True),
    (["أنا موظف حكومي عندي 48 سنة و5 شهور، وخدمتي 35 سنة، هل أستحق المعاش؟"], True),
    (["عمري 40 سنة وعندي 15 سنة اشتراك، متى أتقاعد؟"], False),
    (["عمري حالي 52 سنة، متى أتقاعد؟"], True),
    (["أنا مشترك بالنظام الجديد وما عندي مدد اشتراك سابقة", "وإذا أبي أسحب المعاش قبل عمري 65؟"], None),
    (["عندي إعاقة من زمان", "بكم شهر اشتراك يقدر يتقاعد بدون ما ينتظر 60 سنة؟"], None),
    (["أنا موظف وعندي 34 سنة و10 شهور وقت ما دخلت التعديلات، متى أتقاعد؟"], None),
])
def test_only_an_age_or_service_the_caller_has_today_settles_his_side(said, side):
    assert live.own_side_of_the_reform(said, date(2026, 12, 30)) is side


def test_an_employer_is_told_both_shares_and_an_employee_his_own():
    both = "في الرد أربعة أرقام"
    assert both in agent._own_rules(["عندي مؤسسة صغيرة، كم نسبة الاشتراك على الموظف السعودي؟"])
    assert both in agent._own_rules(["كم نسبة الاشتراك في التأمينات؟"])
    asked = agent._own_rules(["كم يخصمون من راتبي للتأمينات؟"])
    assert "9.75%" in asked and both not in asked


@pytest.mark.parametrize("said, riyals", [
    ("آخر راتب أساسي عشرة آلاف وخدمتي ثلاثين سنة", 10000), ("راتبي ثمانية آلاف وخمسمائة", 8500), ("راتبي سبعة آلاف وخمسمية ريال", 7500),
    ("راتبي اثنا عشر ألف", 12000), ("راتبي خمسة عشر ألفاً", 15000), ("راتبي 8 آلاف ونص", 8500), ("راتبي أحد عشر ألفا ومئتين", 11200),
    ("راتبي عشرين ألف وخدمتي 26 سنة", 20000), ("راتبي خمسة وعشرين ألف", 25000), ("راتبي ألفين وخمسمية", 2500), ("راتبي 12٬500", 12500),
    ("راتبي 7 آلاف و20 سنة خدمة", 7000), ("راتبي تسعة آلاف وستمية وخمسين", 9650), ("خدمتي عشرين سنة", None),
])
def test_a_salary_said_in_words(said, riyals):
    assert live.own_salary([said]) == riyals


def test_a_pension_in_words_is_worked_out_and_not_guessed():
    assert "فمعاشه التقديري 7500 ريالاً شهرياً" in prompt("احسب معاشي، أنا رجل موظف مدني آخر راتب أساسي عشرة آلاف وخدمتي ثلاثين سنة وبلغت سن التقاعد")


@pytest.mark.parametrize("said, calls", [
    (["احسب معاشي، أنا موظف مدني راتبي 10000 وخدمتي 22 سنة وفصلوني"], True), (["أبغى تحسب لي معاشي", "أنا عسكري", "راتبي 9000"], True),
    (["أنا موظف حكومي راتبي 9000 وخدمتي 44 سنة، كم معاشي؟"], True),
    (["احسب معاشي، أنا رجل موظف مدني راتبي 10000 وخدمتي 30 سنة"], False), (["احسب لي معاشي أنا في شركة خاصة"], False),
    (["كيف ينحسب معاش الموظف الحكومي؟"], False), (["أنا موظف حكومي، كم سن التقاعد؟"], False),
])
def test_the_calculator_is_called_before_any_working(said, calls):
    assert agent.asks_for_the_calculator(said) is calls
    messages = agent.build_messages([{"role": "user", "content": text} for text in said], voice="x", context="", length="جملتان")
    assert (agent.WORKING_FIRST in messages[-1]["content"]) is not calls


@pytest.mark.parametrize("said, pension", [
    ("متوسط راتبي 8000 آخر سنتين واشتركت 20 سنة بشركة", (8000, 20, 4000, False)), ("اشتركت 17 سنة في شركة ومتوسط راتبي 12000", (12000, 17, 5100, False)),
    ("راتبي ستة آلاف وعندي 30 سنة اشتراك في القطاع الخاص", (6000, 30, 4500, False)), ("عندي عشر سنوات اشتراك في شركة وراتبي 5000", (5000, 10, 1983.75, True)),
    ("لي 41 سنة اشتراك وراتبي 7000", (7000, 41, 7000, False)), ("لي 2 سنة اشتراك وراتبي 9000", None), ("لي 8 سنوات اشتراك وراتبي 9000", None),
])
def test_a_private_pension_by_the_published_sum(said, pension):
    assert live.own_private_pension([said], date(2026, 12, 30)) == pension


def test_a_private_pension_is_given_only_when_asked_for():
    assert "ومعاشه التقديري 5100 ريالاً شهرياً" in prompt("اشتركت 17 سنة في شركة ومتوسط راتبي 12000 وعمري 60، كم المعاش؟")
    for other in ("اشتركت 17 سنة في شركة وراتبي 12000، وفصلوني كم يعطوني ساند؟", "أبوي توفي واشترك 17 سنة في شركة وراتبه 12000، كم معاش أمي؟", "اشتركت 17 سنة في شركة وراتبي 12000 وصار عندي عجز، كم معاشي؟"):
        assert "ومعاشه التقديري" not in prompt(other)


def test_every_page_a_rule_leans_on_is_one_that_is_checked():
    """`still_published` says yes to a name it does not know, so a misspelt one would never drop its rule."""
    root = Path(live.__file__).parent
    calls = re.findall(r"(?:still_published|published)\(((?:\s*\"\w+\",?)+)\s*\)", "".join((root / f).read_text(encoding="utf-8") for f in ("agent.py", "live.py")))
    names = {name for call in calls for name in re.findall(r"\"(\w+)\"", call)} | {name for _, pages, _ in agent._ABOUT for name in pages}
    assert len(names) > 60 and not names - set(live._WRITTEN_FROM)


def test_five_to_ten_years_can_be_made_up_to_a_pension():
    seven = prompt("أنا عمري 60 واشتراكي 7 سنين فقط في شركة، كم آخذ؟")
    assert "فقلهما معاً" in seven and "8.9 أضعاف" in seven
    four = prompt("خدمتي 4 سنين بشركة وعمري 60، كم يعطوني؟")
    assert "فليس له معاش" in four and "فقلهما معاً" not in four


@pytest.mark.parametrize("said, years", [
    ("عندي 5 سنين خدمة في الحكومة وبعدها اشتغلت في القطاع الخاص 16 سنة", None), ("خدمت 5 سنين بالقطاع الخاص ثم جيت للخدمة المدنية ولي 15 سنة", None),
    ("خدمتي 20 سنة وبعدها أبغى أتقاعد", 20), ("عمري 50 سنة وخدمتي 22 سنة", 22),
])
def test_two_jobs_are_not_taken_for_the_years_of_one(said, years):
    assert live.own_service([said]) == years


def test_the_share_of_pay_is_the_benefits_after_a_benefit():
    rule = agent._own_rules(["وش هو ساند؟", "كم مدة صرف التعويض؟", "طيب وكم نسبته من الراتب؟"])
    assert "نسبة ما يُصرف له" in rule and "11.75%" not in rule
    assert "11.75%" in agent._own_rules(["كم نسبة التأمينات من الراتب؟"])


def test_contributions_are_worked_out_in_riyals():
    sums = live.contributions(5000, date(2026, 12, 31))
    assert all(f" {n}" in sums for n in ("487.5", "587.5", "537.5", "637.5", "100"))
    assert "587.5" in agent._own_rules(["كم أدفع عن السعودي راتبه 5000؟"]) and live.contributions(60_000, date(2026, 12, 31)).count("4387.5") == 1


def test_a_pension_is_told_before_asking_where_they_work():
    prompt = agent.build_system_prompt(voice="muhannad", context="", said=["راتبي 10 آلاف وخدمتي 25 سنة، كم معاشي؟"])
    assert "6250 ريالاً شهرياً في القطاع الخاص، وهو كذلك للموظف المدني، وللعسكري 7143" in prompt
    assert "ولم يقل أين يعمل" not in agent.build_system_prompt(voice="muhannad", context="", said=["أنا عسكري راتبي 10 آلاف وخدمتي 25 سنة، كم معاشي؟"])


@pytest.mark.parametrize("question, rule", [
    ("متى يفتح فرع الدمام؟", "أوقات دوام الفروع غير منشورة"), ("نسيت كلمة المرور", "النفاذ الوطني"), ("وش الفرق بين النظام القديم والنظام الجديد؟", "الفرق بين النظامين"),
    ("أنا على التأمينات ولا التقاعد المدني؟", "فلا تفترض أيهما"), ("ولو توفيت، من يستحق المعاش؟", "فسمِّ الفئات وحدها"), ("كم نصيب زوجتي؟", "37.5%"), ("أشتغل عمل حر، أقدر أشترك في التأمينات؟", "إلا إن كان يعمل خارج المملكة"),
])
def test_rules_for_what_was_answered_wrong(question, rule):
    assert rule in agent._own_rules([question])
