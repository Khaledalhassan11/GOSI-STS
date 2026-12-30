"""Turn the raw crawl into the knowledge the agent answers from.

    python -m gosi.build_kb

Only what a caller could need is kept: FAQs, service pages, the regulations,
terminology, contact channels, branches, customer policies and recent news,
then the text of every other page, which search ranks last. Old news and past
events are left out: read back as current, they would mislead a caller.
`gosi.update` runs this on what it has just fetched.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from gosi.cms import SITE
from gosi.htmltext import tidy, to_text
from gosi.scrape import slug

ROOT = Path(__file__).resolve().parent.parent / "data" / "gosi"
RAW, OUT = ROOT / "raw", ROOT / "knowledge.json"
NEWS_SINCE = "2025-01-01"
MAX_CHARS = 1100
REST = "موقع المؤسسة"  # the group of every page that is not about a service, a right or a rule

LAWS = {
    "newSystem": "نظام التأمينات الاجتماعية الجديد 1445هـ",
    "SocialInsurance": "نظام التأمينات الاجتماعية 1421هـ",
    "Saned": "نظام التأمين ضد التعطل عن العمل (ساند)",
    "Civil": "نظام التقاعد المدني",
    "Military": "نظام التقاعد العسكري",
    "BenefitExchange": "نظام تبادل المنافع",
    "InsuranceProtection": "النظام الموحد لمد الحماية التأمينية",
}
PAGES = {
    "AboutGOSI_Overview": "عن المؤسسة", "AboutGOSI_strategy": "عن المؤسسة", "AboutGOSI_initiatives": "عن المؤسسة",
    "Pages_CHACSPolicy": "الشكاوى ورضا العملاء", "Pages_SLA.aspx": "اتفاقية مستوى الخدمة",
    "Pages_ReportCorruption": "البلاغات", "Pages_PrivacyPolicy": "الخصوصية", "Pages_CallCenterTerms": "مركز الاتصال",
    "Taqdeer_AboutUs": "برنامج تقدير", "Taqdeer_AboutUs_Members": "برنامج تقدير", "Taqdeer_Paths_offers": "برنامج تقدير",
    "Taqdeer_Paths_funding": "برنامج تقدير", "Taqdeer_Paths_experience": "برنامج تقدير",
    "Taqdeer_Paths_event": "برنامج تقدير", "Taqdeer_Paths_social-responsibilities": "برنامج تقدير",
}


class Raw:
    """The saved crawl, with what has just been fetched laid over it.

    `fresh` maps a file of data/gosi/raw to its new content, or to None once GOSI has taken it down.
    """

    def __init__(self, fresh: dict[str, dict | None] | None = None) -> None:
        self.fresh = fresh or {}

    def get(self, rel: str) -> dict | None:
        if rel in self.fresh:
            return self.fresh[rel]
        path = RAW / rel
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def list(self, name: str) -> dict:
        return self.get(f"lists/{name}.json") or {}

    def pages(self) -> list[str]:
        """Shortest first: the site serves some pages under two addresses, and the plain one is the one to cite."""
        stems = {p.stem for p in (RAW / "pages").glob("*.json")} | {Path(r).stem for r in self.fresh if r.startswith("pages/")}
        return sorted((s for s in stems if self.fresh.get(f"pages/{s}.json", True)), key=lambda s: (len(s), s))


def split(text: str, limit: int = MAX_CHARS) -> list[str]:
    """Break long text on lines, then sentences; never mid-word."""
    if len(text) <= limit:
        return [text] if text else []
    parts, current = [], ""
    for line in re.split(r"\n|(?<=[.؛]) ", text):
        while len(line) > limit:
            cut = line.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            parts.append((current + "\n" + line[:cut]).strip()) if current else parts.append(line[:cut])
            current, line = "", line[cut:].strip()
        if len(current) + len(line) + 1 > limit:
            parts.append(current.strip())
            current = ""
        current = f"{current}\n{line}" if current else line
    if current.strip():
        parts.append(current.strip())
    return [p for p in parts if len(p) > 15]


class Builder:
    def __init__(self) -> None:
        self.chunks: list[dict] = []
        self._seen: set[str] = set()

    def add(self, kind: str, title: str, text: str, *, group: str = "", url: str = "", date: str = "") -> None:
        title, text = tidy(title), text.strip()
        if not text:
            return
        pieces = split(text)
        for n, piece in enumerate(pieces, 1):
            key = hashlib.md5(re.sub(r"\W+", "", title + piece).encode()).hexdigest()
            if key in self._seen:  # the same question is filed under several categories
                continue
            self._seen.add(key)
            self.chunks.append({
                "id": f"{kind}-{len(self.chunks):04d}", "kind": kind, "title": title, "group": tidy(group), "text": piece,
                "part": n if len(pieces) > 1 else 0, "url": url, "date": date[:10].replace("/", "-"),
            })


def add_faqs(b: Builder, data: dict) -> None:
    for g in data["FaqGroupList"]:
        url = f"{SITE}/ar/ContactUs/Faq/{'BySubject' if str(g['CategoryID']) == '2' else 'ByUser'}/{g['RouterLink']}"
        for q in g["FaqsList"]:
            title = re.sub(r"^\s*\d+\s*[-.–)]\s*", "", tidy(to_text(q["Title"])))
            b.add("faq", title, to_text(q["Answer"]), group=g["Title"], url=url)


def add_contacts(b: Builder, c: dict) -> None:
    contact = f"{SITE}/ar/ContactUs"
    lines = []
    for s in c["ServiceTypesList"]:
        line = f"{tidy(s['Title'])}: {tidy(s['ShortDescription'])} أوقات العمل: {tidy(s['WorkingHours'])}. مدة الاستجابة: {tidy(s['ResponseDuration'])}."
        lines.append(line)
        b.add("contact", f"قناة التواصل: {s['Title']}", line, group="قنوات التواصل", url=contact)
    b.add("contact", "كل قنوات التواصل مع التأمينات الاجتماعية", "\n".join(lines), group="قنوات التواصل", url=contact)
    b.add("contact", "أنواع الطلبات: استفسار، شكوى، اقتراح، بلاغ", "\n".join(f"{tidy(s['Title'])}: {tidy(s['ShortDescription'])}" for s in c["ContactUsTypesList"]), group="قنوات التواصل", url=contact)
    for s in c["ServiceCentersList"]:
        b.add("branch", f"فرع التأمينات الاجتماعية في {s['Title']}", f"العنوان: {tidy(s['Address'])}. الهاتف: {s['Phone']}.", group="فروع المؤسسة", url=s["GoogleMapUrl"] if str(s["GoogleMapUrl"]).startswith("https://") else contact)
    b.add("branch", "قائمة فروع المؤسسة العامة للتأمينات الاجتماعية", "الفروع في: " + "، ".join(tidy(s["Title"]) for s in c["ServiceCentersList"]), group="فروع المؤسسة", url=contact)


def news_url(item: dict) -> str:
    return f"{SITE}/ar/MediaCenter/News/NewsDetails/1/{item['PageName']}"


def news_file(item: dict) -> str:
    return f"news/{slug(item['PageName'])}.json"


def recent_news(raw: Raw) -> list[dict]:
    return [n for n in raw.list("GetAllNewsList")["NewsList"] if n.get("PageName") and (n.get("ArticleDate") or "") >= NEWS_SINCE]


def add_news(b: Builder, item: dict, body: str) -> None:
    b.add("news", item["Title"], body or tidy(item.get("ArticleAbstract") or ""), group="أخبار المؤسسة", url=news_url(item), date=item["ArticleDate"])


def listed_services(raw: Raw) -> dict[tuple[str, str], str]:
    """(audience, service) -> the category GOSI files it under."""
    return {
        (kind, s["ServiceID"]): cat["Title"]
        for kind, name in (("Individual", "GetIndividualServicesList"), ("Business", "GetBusinessServicesList"))
        for cat in raw.list(name)["Categories"] for s in cat["Services"] if s.get("ServiceID")
    }


def page_url(d: dict) -> str:
    src = d.get("_source", {})
    parts = [src.get("parentSiteUrl"), src.get("siteUrl"), src.get("pageName")]
    return "/".join([f"{SITE}/ar", *(str(p).removesuffix(".aspx") for p in parts if p and p != "default")])


_SPENT = re.compile(r"(20\d\d) \|[^\n]*?مصروفات ([^|\n]*)[|\s]+(\d[\d,،.]*)")


def spending_by_year(text: str) -> str:
    """GOSI publishes its spending by branch and quarter only. Asked for a year, the
    model adds up what it happens to see and gets it wrong, so it is added up here."""
    years: dict[str, dict[str, list[float]]] = {}
    for year, branch, amount in _SPENT.findall(text):
        years.setdefault(year, {}).setdefault(tidy(branch), []).append(float(re.sub(r"[,،]", "", amount).rstrip(".")) / 1e9)
    lines = []
    for year, by in sorted(years.items(), reverse=True):
        if len(by) == 4 and {len(v) for v in by.values()} in ({1}, {4}):  # every branch, for the year or for each quarter
            lines.append(f"سنة {year}: المجموع {sum(map(sum, by.values())):.1f} مليار ريال، منها " + "، و".join(f"{b} {sum(v):.1f} مليار" for b, v in by.items()))
    return "\n".join(lines)


def add_rest(b: Builder, raw: Raw, used: set[str]) -> None:
    """Everything else on the site, so that a page GOSI adds tomorrow is known without a code change."""
    for stem in raw.pages():
        d = raw.get(f"pages/{stem}.json")
        if stem in used or not d or stem.startswith("Pages_ServicePerformance"):  # that one is all statistics
            continue
        title, text = tidy(d.get("PageTitle") or ""), to_text(d.get("PageContent"))
        if stem.startswith("SystemsAndRegulations_") and "RequiredDocuments" not in stem:
            for part in d.get("SystemsList") or []:  # a law published since LAWS was written
                for art in part.get("ContentList") or []:
                    b.add("law", f"{title} - {part['Title']} - {art['Title']}", to_text(art["Content"]), group=title, url=page_url(d))
        if totals := spending_by_year(text):
            text = f"مجموع مصروفات المؤسسة المنشورة، للتأمينات الاجتماعية والتقاعد المدني معاً:\n{totals}"
        # Rows of statistics are for the eye: read out they mean little, and the model adds them up wrongly.
        text = "\n".join(line for line in text.split("\n") if line.count("|") < 2 or not re.search(r"\d", line))
        if len(text) >= 120:  # shorter ones only link to others
            b.add("page", title, text, group=REST, url=page_url(d), date=d.get("ModifiedDate") or "")

    people = lambda name, key: "\n".join(  # noqa: E731
        f"{tidy(p.get('Rank') or '')} {tidy(p['Title'])}: {tidy(p.get('Roles') or '')}{'، ' + tidy(p['Position']) if p.get('Position') else ''}" for p in raw.list(name).get(key) or [])
    about = f"{SITE}/ar/AboutGOSI"
    b.add("page", "أعضاء مجلس إدارة المؤسسة", people("GetBoardOfDirectorsList", "BoardOfDirectorsList"), group=REST, url=f"{about}/BoardOfDirectors")
    b.add("page", "الإدارة التنفيذية للمؤسسة", people("GetExecutiveManagementList", "ExecutiveManagementList"), group=REST, url=f"{about}/ExecutiveManagement")
    for a in raw.list("GetAwardsList").get("AwardsList") or []:
        b.add("page", a["Title"], to_text(a.get("Description")), group=REST, url=f"{about}/Awards")
    for i in raw.list("GetInitiativesAndPartnershipsList").get("InitiativesAndPartnershipsList") or []:
        b.add("page", i["Title"], to_text(i.get("ShortDescription")), group=REST, url=f"{SITE}/ar/MediaCenter/InitiativesAndPartnerships")
    for c in raw.list("GetMobileAppsList").get("Categories") or []:
        for a in c.get("MobileAppsList") or []:
            b.add("page", a["Title"], to_text(a.get("Description")), group=REST, url=f"{SITE}/ar/MobileApp")
    reports = [tidy(r["Title"]) for n in ("AnnualReport", "StatisticLetters") for r in raw.list(f"Get{n}List").get(f"{n}List") or []]
    b.add("page", "التقارير والنشرات الإحصائية المتاحة للتحميل", "، ".join(reports), group=REST, url=f"{SITE}/ar/StatisticsAndData/AnnualReport")
    for e in raw.list("GetAllEventsList").get("ComingEventsList") or []:
        when = " ".join(str(e.get(k) or "") for k in ("StartDate", "StartTime", "EndDate", "EndTime")).strip()
        body = "\n".join(x for x in (to_text(e.get("ArticleAbstract")), f"الموعد: {when}" if when else "", f"المكان: {tidy(e['Location'])}" if e.get("Location") else "") if x)
        b.add("news", f"فعالية قادمة: {tidy(e['Title'])}", body, group="الفعاليات القادمة", url=f"{SITE}/ar/MediaCenter/Events", date=str(e.get("StartDate") or e.get("EndDate") or ""))


def build(fresh: dict[str, dict | None] | None = None) -> dict:
    """The knowledge as data; `save` writes it."""
    b, raw = Builder(), Raw(fresh)

    add_faqs(b, raw.list("GetFaqsList"))

    for (kind, sid), category in sorted(listed_services(raw).items()):
        s = (raw.get(f"services/{kind}__{slug(sid)}.json") or {}).get("ServiceDetails") or {}
        if not s.get("Title"):
            continue
        audience = "خدمات الأفراد" if kind == "Individual" else "خدمات الأعمال"
        names = lambda key: "، ".join(tidy(x["Title"]) for x in s.get(key) or [] if x.get("Title"))  # noqa: E731
        fields = [
            ("", to_text(s.get("Description")) or to_text(s.get("ShortDescription"))), ("الفئة المستهدفة", names("TargetedRoleList")),
            ("المتطلبات", to_text(s.get("ServiceRequirements"))), ("المستندات", to_text(s.get("DocumentsRequirments"))),
            ("خطوات الخدمة", to_text(s.get("Steps"))), ("مدة التنفيذ", to_text(s.get("ResponseTimeName"))),
            ("التكلفة", names("CostList")), ("القنوات", names("ChannelList")), ("تنبيه", to_text(s.get("AttentionMessage"))),
        ]
        text = "\n".join(f"{k}: {v}" if k else v for k, v in fields if v)
        route = "IndividualsServices" if kind == "Individual" else "BusinessServices"
        b.add("service", s["Title"], text, group=f"{audience} - {category}",
              url=f"{SITE}/ar/{route}/ServiceDetails/{sid}")

    for page, law in LAWS.items():
        d = raw.get(f"pages/SystemsAndRegulations_{page}.json")
        url = f"{SITE}/ar/SystemsAndRegulations/{page}"
        b.add("law", law, to_text(d.get("PageContent")), group=law, url=url)
        for part in d.get("SystemsList") or []:
            for art in part.get("ContentList") or []:
                b.add("law", f"{law} - {part['Title']} - {art['Title']}", to_text(art["Content"]), group=law, url=url)
    for part in raw.get("pages/SystemsAndRegulations_RequiredDocuments.json").get("SystemsList") or []:
        for art in part.get("ContentList") or []:
            b.add("page", f"المستندات المطلوبة - {part['Title']} - {art['Title']}", to_text(art["Content"]), group="المستندات المطلوبة",
                  url=f"{SITE}/ar/SystemsAndRegulations/RequiredDocuments")
    for part in raw.get("pages/SystemsAndRegulations_Terminologies.json").get("SystemsList") or []:
        for art in part.get("ContentList") or []:
            b.add("term", art["Title"], to_text(art["Content"]), group=f"المصطلحات - {part['Title']}",
                  url=f"{SITE}/ar/SystemsAndRegulations/Terminologies")

    add_contacts(b, raw.list("GetContactUsContent"))

    for r in raw.list("GetRightsAndResponsibilities")["RightsAndResponsibilitiesCategoryList"]:
        body = "\n".join(f"{tidy(x.get('Title') or '')}: {to_text(x.get('Content') or x.get('Description') or x.get('ShortDescription'))}" for x in r["RightsAndResponsibilitiesList"])
        b.add("page", r["Title"], body, group="الحقوق والواجبات", url=f"{SITE}/ar/SystemsAndRegulations/CustomerRightsAndResponsibilities")
    for name, key, group, url in (("GetQuickVerificationServicesList", "QuickVerificationServicesList", "التحقق السريع", "/ar/Services/QuickVerification"),):
        for s in raw.list(name)[key]:
            b.add("service", s["Title"], to_text(s.get("ShortDescription") or s.get("Description")), group=group, url=SITE + url)
    guides = [tidy(g["Title"]) for g in raw.list("GetUserGuidesList")["UserGuidesList"]]
    books = [tidy(g["Title"]) for g in raw.list("GetSystemsBooksList")["SystemsBooksList"]]
    b.add("page", "أدلة الاستخدام والكتيبات المتاحة للتحميل", f"أدلة الاستخدام: {'، '.join(guides)}\nكتيبات الأنظمة: {'، '.join(books)}", group="أدلة وكتيبات", url=f"{SITE}/ar/ContactUs/UsersGuides")
    b.add("page", "المؤسسة بالأرقام", "، ".join(f"{tidy(n['Title']).rstrip(' *')}: {tidy(n['Value'])}" for n in raw.list("GetGosiNumbersList")["GosiNumbersList"]), group="عن المؤسسة", url=f"{SITE}/ar")

    for stem, group in PAGES.items():
        if d := raw.get(f"pages/{stem}.json"):
            b.add("page", d["PageTitle"], to_text(d["PageContent"]), group=group, url=page_url(d), date=(d.get("ModifiedDate") or ""))

    news_all = raw.list("GetAllNewsList")["NewsList"]
    recent = recent_news(raw)
    for n in recent:
        add_news(b, n, to_text((raw.get(news_file(n)) or {}).get("PageContent")))
    add_rest(b, raw, set(PAGES) | {f"SystemsAndRegulations_{p}" for p in (*LAWS, "RequiredDocuments", "Terminologies")})
    return {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": SITE,
        "counts": dict(Counter(x["kind"] for x in b.chunks)),
        "excluded": {"news_before": NEWS_SINCE, "old_news": len(news_all) - len(recent), "past_events": len(raw.list("GetAllEventsList").get("PreviousEventsList") or [])},
        "chunks": b.chunks,
    }


def save(data: dict, path: Path) -> None:
    """Whole or not at all: the server may be reading it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    draft.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(draft, path)


if __name__ == "__main__":
    d = build()
    save(d, OUT)
    print(len(d["chunks"]), "entries", d["counts"], f"{OUT.stat().st_size / 1e6:.1f} MB")
    print("left out:", {k: (len(v) if isinstance(v, list) else v) for k, v in d["excluded"].items()})
