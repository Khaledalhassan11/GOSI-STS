"""The knowledge following gosi.gov.sa by itself, against a stand-in for the site."""

import copy
import http.client
import json
import shutil
from datetime import datetime, timedelta, timezone

import pytest

from gosi import agent, build_kb, cms, config, knowledge, live, phrasing, scrape, update

LAW = "pages/SystemsAndRegulations_newSystem.json"
HOME = {"ReturnCode": 0, "PageTitle": "الصفحة الرئيسية", "PageContent": "<p>أهلاً</p>"}


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    """A copy of the crawl, with the knowledge built from it."""
    root = tmp_path_factory.mktemp("gosi")
    for part in ("lists", "services", "pages", "news"):
        shutil.copytree(build_kb.RAW / part, root / "raw" / part)
    build_kb.save(build_kb.build(), root / "knowledge.json")
    return root


@pytest.fixture(scope="module")
def crawl(saved):
    """Every file of it, read once."""
    raw = saved / "raw"
    return {f.relative_to(raw).as_posix(): json.loads(f.read_text(encoding="utf-8")) for f in raw.rglob("*.json")}


@pytest.fixture
def site(saved, crawl, monkeypatch, tmp_path):
    """GOSI's site as it was when crawled. Tests change `site.answers`; what a run writes lands in `site.written`."""
    monkeypatch.setattr(build_kb, "RAW", saved / "raw")

    class Site:
        answers: dict = {}
        written: dict = {}

        def edit(self, rel, change):
            payload = copy.deepcopy(crawl[rel])
            change(payload)
            self.answers[rel] = payload

    s = Site()
    s.answers, s.written = {}, {}
    pages = {json.dumps(d["_source"], sort_keys=True): rel for rel, d in crawl.items() if rel.startswith("pages/")}

    def get(endpoint, **params):
        if endpoint in cms.LISTS:
            rel = f"lists/{endpoint}.json"
        elif endpoint == "GetNewsContent":
            rel = build_kb.news_file({"PageName": params["pageName"]})
        elif "ServiceDetails" in endpoint:
            rel = f"services/{'Individual' if 'Individual' in endpoint else 'Business'}__{scrape.slug(params['serviceUrlID'])}.json"
        else:
            rel = pages.get(json.dumps({"endpoint": endpoint, **params}, sort_keys=True), json.dumps(params))
        answer = s.answers.get(rel, s.answers.get("*")) or crawl.get(rel)
        if isinstance(answer, Exception):
            raise answer
        if answer is None:
            raise OSError("404")
        return {k: v for k, v in copy.deepcopy(answer).items() if k != "_source"}

    monkeypatch.setattr(cms, "get", get)
    monkeypatch.setattr(update.time, "sleep", lambda _s: None)
    file = tmp_path / "knowledge.json"
    shutil.copy(saved / "knowledge.json", file)
    monkeypatch.setattr(config, "KNOWLEDGE_FILE", file)
    monkeypatch.setattr(update, "STATE", tmp_path / "update.json")
    monkeypatch.setattr(update, "CHANGES", tmp_path / "changes.jsonl")
    monkeypatch.setattr(phrasing, "FILE", tmp_path / "asks.json")
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    save = build_kb.save

    def keep(data, path):
        s.written[path.name] = data
        if saved not in path.parents:  # the copy of the crawl serves every test
            save(data, path)

    monkeypatch.setattr(build_kb, "save", keep)
    return s


def texts(kind=None):
    return "\n".join(c["title"] + c["text"] for c in json.loads(config.KNOWLEDGE_FILE.read_text(encoding="utf-8"))["chunks"] if kind in (None, c["kind"]))


def test_an_unchanged_site_changes_nothing(site):
    result = update.run()
    assert (result["added"], result["changed"], result["removed"], result["failed"], result["held"]) == (0, 0, 0, [], [])
    assert "knowledge.json" not in site.written and not update.CHANGES.exists()
    assert not update.full_due() and update.full_due(datetime.now(timezone.utc) + timedelta(hours=24))


def test_a_changed_law_and_a_changed_service_are_taken_up_and_written_down(site):
    site.edit(LAW, lambda d: d["SystemsList"][0]["ContentList"][3].update(Content=d["SystemsList"][0]["ContentList"][3]["Content"] + "<p>مادة مضافة بمرسوم جديد</p>"))
    rel = next(f"services/{k}__{scrape.slug(s)}.json" for k, s in build_kb.listed_services(build_kb.Raw()))
    site.edit(rel, lambda d: d["ServiceDetails"].update(ResponseTimeName="خمسة أيام عمل جديدة"))
    result = update.run()
    assert result["changed"] == 2 and "مادة مضافة بمرسوم جديد" in texts("law") and "خمسة أيام عمل جديدة" in texts("service")
    changed = json.loads(update.CHANGES.read_text(encoding="utf-8"))["changed"]
    law = next(c for c in changed if c["kind"] == "law")
    assert "مادة مضافة" in law["after"] and "مادة مضافة" not in law["before"]


def test_a_changed_entry_gets_new_callers_questions_and_the_rest_keep_theirs(site, monkeypatch):
    asked = []

    async def write(_client, chunk):
        asked.append(chunk["title"])
        return ["وش يصير لو؟", "كم المدة؟", "كلمة، كلمتين، ثلاث، أربع"]

    monkeypatch.setattr(config, "GROQ_API_KEY", "test")
    monkeypatch.setattr(phrasing, "_write", write)
    monkeypatch.setattr(update, "PHRASING_PER_MINUTE", 10**9)
    first = update.run()
    chunks = json.loads(config.KNOWLEDGE_FILE.read_text(encoding="utf-8"))["chunks"]
    assert first["without_questions"] == 0 and all(c["asks"] for c in chunks) and len(asked) == len({phrasing.key(c) for c in chunks})
    assert first["added"] == first["changed"] == first["removed"] == 0 and not update.CHANGES.exists(), "questions are not a change of GOSI's"
    asked.clear()
    site.edit("lists/GetFaqsList.json", lambda d: d["FaqGroupList"][0]["FaqsList"][0].update(Answer="<p>جواب جديد كلياً عن هذا السؤال بعد التعديل</p>"))
    assert update.run(quick=True)["changed"] == 1 and len(asked) == 1


def test_a_failure_to_write_questions_costs_only_the_questions(site, monkeypatch):
    async def broken(*_a, **_k):
        raise RuntimeError("no model today")

    monkeypatch.setattr(phrasing, "write", broken)
    site.edit("lists/GetFaqsList.json", lambda d: d["FaqGroupList"][0]["FaqsList"][0].update(Answer="<p>جواب جديد كلياً عن هذا السؤال بعد التعديل</p>"))
    assert update.run(quick=True)["changed"] == 1 and "جواب جديد كلياً" in texts("faq")


def test_a_quick_read_leaves_laws_for_the_daily_one(site):
    site.edit(LAW, lambda d: d["SystemsList"][0]["ContentList"][3].update(Content="<p>نص جديد</p>" * 400))
    site.edit("lists/GetContactUsContent.json", lambda d: d["ServiceCentersList"][0].update(Address="عنوان جديد للفرع"))
    update.run(quick=True)
    assert "عنوان جديد للفرع" in texts("branch") and "نص جديد" not in texts("law") and update.full_due()


def test_what_does_not_load_is_asked_for_again(site, monkeypatch):
    site.edit("lists/GetFaqsList.json", lambda d: d["FaqGroupList"][0]["FaqsList"][0].update(Answer="<p>جواب محدّث اليوم</p>"))
    asked, get = [], cms.get

    def flaky(endpoint, **params):
        asked.append(endpoint)
        if endpoint == "GetFaqsList" and asked.count(endpoint) == 1:
            raise http.client.RemoteDisconnected("closed")
        return get(endpoint, **params)

    monkeypatch.setattr(cms, "get", flaky)
    assert update.run()["failed"] == [] and "جواب محدّث اليوم" in texts("faq")


def test_what_does_not_load_keeps_its_saved_version(site):
    lost = [LAW, *(f"services/{k}__{scrape.slug(s)}.json" for k, s in list(build_kb.listed_services(build_kb.Raw()))[:3])]
    site.answers = {rel: http.client.RemoteDisconnected("closed") for rel in lost}
    result = update.run()
    assert result["failed"] == sorted(lost) and result["removed"] == 0


@pytest.mark.parametrize("answer", ["cut", "home"])
def test_a_law_that_comes_back_cut_short_is_held_until_accepted(site, answer):
    site.edit(LAW, lambda d: d["SystemsList"].clear() if answer == "cut" else (d.clear(), d.update(HOME)))
    result = update.run()
    assert result["held"] == [LAW] and result["removed"] == 0 and "knowledge.json" not in site.written
    assert update.run(quick=True)["held"] == [LAW]  # still waiting, though a quick read does not look
    if answer == "cut":
        assert update.run(accept=True)["removed"] > 10


@pytest.mark.parametrize("answers", [
    {"*": ConnectionError("down")},
    {f"lists/{n}.json": ConnectionError("down") for n in update.QUICK},
])
def test_nothing_is_saved_when_the_site_is_down(site, answers):
    site.answers = answers
    with pytest.raises(ConnectionError):
        update.run()
    assert not site.written


def test_empty_answers_do_not_empty_the_knowledge(site):
    site.answers = {"lists/GetFaqsList.json": {"ReturnCode": 0, "FaqGroupList": []},
                    "lists/GetIndividualServicesList.json": {"ReturnCode": 0, "Categories": []}}
    result = update.run()
    assert result["removed"] == 0 and len(result["held"]) == 2


def test_a_change_of_format_saves_nothing(site):
    site.edit("lists/GetFaqsList.json", lambda d: [g.update(Questions=g.pop("FaqsList")) for g in d["FaqGroupList"]])
    with pytest.raises(KeyError):
        update.run()
    assert not site.written


def test_yearly_spending_is_added_up_here_and_only_when_complete(crawl):
    rows = "\n".join(f"2024 | نظام | مصروفات {b} | {n}" for b, n in (("أ", "31,143,942,553"), ("ب", "1،249،219،476"), ("ج", "1,495,495,799"), ("د\n", "61,002,565,512.5")))
    assert build_kb.spending_by_year(rows) == "سنة 2024: المجموع 94.9 مليار ريال، منها أ 31.1 مليار، وب 1.2 مليار، وج 1.5 مليار، ود 61.0 مليار"
    assert build_kb.spending_by_year(rows[:-40]) == "" and build_kb.spending_by_year("نص بلا أرقام") == ""
    published = build_kb.spending_by_year(build_kb.to_text(crawl["pages/AboutGOSI_budget.json"]["PageContent"]))
    assert "سنة 2021: المجموع 80.4 مليار ريال" in published and "سنة 2025: المجموع 101.0" in published


def test_a_withdrawn_service_goes(site, crawl):
    services = [s for c in crawl["lists/GetIndividualServicesList.json"]["Categories"] for s in c["Services"]]
    gone = services[0]["ServiceID"]
    title = crawl[f"services/Individual__{scrape.slug(gone)}.json"]["ServiceDetails"]["Title"]
    site.edit("lists/GetIndividualServicesList.json", lambda d: [c.update(Services=[s for s in c["Services"] if s["ServiceID"] != gone]) for c in d["Categories"]])
    assert update.run()["removed"] == 1
    assert [e["title"] for e in json.loads(update.CHANGES.read_text(encoding="utf-8"))["removed"]] == [title]


def test_pages_and_laws_gosi_adds_are_found_by_their_links(site, monkeypatch):
    new = {
        "SystemsAndRegulations/Freelance": {"PageTitle": "نظام العمل الحر", "SystemsList": [{"Title": "الأحكام", "ContentList": [{"Title": "المادة الأولى", "Content": "<p>يسري على من يعمل لحسابه الخاص</p>"}]}]},
        "AboutGOSI/Museum": {"PageTitle": "متحف التأمينات", "PageContent": "<p>" + "يفتح المتحف أبوابه للزوار طوال أيام الأسبوع. " * 5 + "</p>"},
    }
    monkeypatch.setattr(update, "fetch_page", lambda route: (route, {**new[route], "_source": {"endpoint": "GetPageContent", "siteUrl": route.split("/")[0], "pageName": route.split("/")[1]}}) if route in new else None)
    site.edit("lists/GetHeaderMenu.json", lambda d: d["WebHeaderMenuList"].extend({"Title": "جديد", "RouterLink": f"/{r}"} for r in new))
    assert update.run()["added"] == 2
    chunks = json.loads(config.KNOWLEDGE_FILE.read_text(encoding="utf-8"))["chunks"]
    assert next(c for c in chunks if "يعمل لحسابه الخاص" in c["text"])["kind"] == "law"
    assert next(c for c in chunks if c["title"] == "متحف التأمينات")["url"] == "https://www.gosi.gov.sa/ar/AboutGOSI/Museum"


def test_a_written_fact_goes_when_its_page_no_longer_says_it(monkeypatch):
    prompt = lambda: agent.build_system_prompt(voice="reem", context="")  # noqa: E731
    lines = ("آخر موعد لطلب تعويض الأمومة", "ساند تعويض مالي شهري لمن فقد عمله", "المعاش القادم ينزل", "وهو الآن")
    assert all(line in prompt() for line in lines)
    chunks = [{**c, "text": c["text"].replace("قبل شهر من", "قبل شهرين من").replace("بمحض إرادته", "").replace("الأول من كل شهر", "الخامس من كل شهر").replace("8 مساءً", "4 مساءً")}
              for c in knowledge.load().chunks]
    monkeypatch.setattr(knowledge, "_index", knowledge.Index(chunks))
    assert not any(line in prompt() for line in lines) and "199044" in prompt()
    assert {"fact: maternity", "fact: hours", "fact: payday", "fact: saned_resignation"} == set(update.to_review(chunks))


def test_a_dropped_connection_is_tried_again(monkeypatch):
    calls = []

    class Answer:
        __enter__, __exit__ = (lambda self: self), (lambda self, *_: None)
        read = staticmethod(lambda: b'{"ReturnCode": 0}')

    def urlopen(*_a, **_k):
        calls.append(1)
        if len(calls) < 3:
            raise http.client.RemoteDisconnected("closed")
        return Answer()

    monkeypatch.setattr(cms.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(cms.time, "sleep", lambda _s: None)
    assert cms.get("GetFaqsList") == {"ReturnCode": 0} and len(calls) == 3


@pytest.mark.parametrize("code,newer,taken", [(0, True, True), (0, False, False), (1, True, False)])
async def test_the_server_takes_up_what_an_update_saved(monkeypatch, tmp_path, code, newer, taken):
    before = knowledge.load()
    file = tmp_path / "knowledge.json"
    build_kb.save({"built_at": "2027-01-01" if newer else before.built_at, "chunks": before.chunks[:50]}, file)
    monkeypatch.setattr(config, "KNOWLEDGE_FILE", file)
    monkeypatch.setattr(knowledge, "_index", before)

    class Child:
        returncode = code

        def __init__(self, command, **_k):
            assert command[1:] == ["-m", "gosi.update", "--due"]

        def poll(self):
            return code

    monkeypatch.setattr(live.subprocess, "Popen", Child)
    assert await live.refresh() is taken
    assert len(knowledge.load().chunks) == (50 if taken else len(before.chunks))


def test_a_long_arabic_address_still_makes_a_file_name_linux_accepts():
    long = "الهيئة-القومية-للتأمين-الاجتماعي-" * 8
    a, b = scrape.slug(long + "أ"), scrape.slug(long + "ب")
    assert a != b and max(len(f"{n}.json.12345.tmp".encode()) for n in (a, b)) <= 255
    assert scrape.slug("SystemsAndRegulations/Civil") == "SystemsAndRegulations_Civil"
