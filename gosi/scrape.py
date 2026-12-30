"""Collect everything public on www.gosi.gov.sa.

    python -m gosi.scrape            # resume: only fetch what is missing
    python -m gosi.scrape --fresh    # fetch everything again

Writes the CMS's own JSON under data/gosi/raw/ (lists/, services/, news/,
events/, pages/) and a coverage report in data/gosi/raw/coverage.json that
names every link the crawl saw and what became of it.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import re
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

from gosi import cms
from gosi.htmltext import parse

RAW = Path(__file__).resolve().parent.parent / "data" / "gosi" / "raw"
WORKERS = 8  # polite: a page of the live site fires about this many at once

# Routes the site renders from a dedicated list endpoint or as an interactive
# form, so there is no CMS page body behind them.
FROM_LIST = {
    "ContactUs": "GetContactUsContent", "Services": "GeteServicesCategoryList",
    "IndividualsServices": "GetIndividualServicesList", "BusinessServices": "GetBusinessServicesList",
    "Services/QuickVerification": "GetQuickVerificationServicesList", "Services/CustomerCare": "GetGosiCustomerCareServicesList",
    "AboutGOSI/BoardOfDirectors": "GetBoardOfDirectorsList", "AboutGOSI/ExecutiveManagement": "GetExecutiveManagementList",
    "AboutGOSI/Awards": "GetAwardsList", "ContactUs/Faq": "GetFaqsList", "ContactUs/UsersGuides": "GetUserGuidesList",
    "SystemsAndRegulations": "GetSystemsAndRegulationsHomeList", "SystemsAndRegulations/Books": "GetSystemsBooksList",
    "SystemsAndRegulations/CustomerRightsAndResponsibilities": "GetRightsAndResponsibilities",
    "StatisticsAndData": "GetStatisticsAndDataHomeList", "StatisticsAndData/AnnualReport": "GetAnnualReportList",
    "StatisticsAndData/StatisticLetters": "GetStatisticLettersList", "StatisticsAndData/MonthlyLetters": "GetMonthlyLettersList",
    "StatisticsAndData/OpenedData": "GetOpenedDataList", "StatisticsAndData/OpenedData/download": "GetOpenedDataList",
    "CommunityParticipation": "GetCommunityParticipationHomeList", "CommunityParticipation/Consultings": "GetConsultingsList",
    "CommunityParticipation/CreativeIdeasAndCoDevelopment": "GetCreativeIdeasList", "CommunityParticipation/Feedback": "GetFeedbackList",
    "CommunityParticipation/SocialMedia": "GetSocialMediaList",
    "CommunityParticipation/Feedback/PortalPerformanceStatistics": "GetPortalStatisticsList",
    "CommunityParticipation/Feedback/ServicesPerformanceStatistics": "GetServicesPerformanceList",
    "CommunityParticipation/Feedback/CustomerSatisfactionIndicators": "GetCustomerSatisfactionList",
    "CommunityParticipation/Feedback/BeneficiaryVoiceReports": "GetBeneficiaryVoiceList",
    "Feedback/BeneficiaryVoiceReports": "GetBeneficiaryVoiceList", "MediaCenter": "GetMediaCenterHomeList",
    "MediaCenter/News": "GetAllNewsList", "MediaCenter/Events": "GetAllEventsList",
    "MediaCenter/InitiativesAndPartnerships": "GetInitiativesAndPartnershipsList", "MediaCenter/InsuranceCulture": "GetInsuranceCultureList",
    "MediaCenter/MediaReleases": "GetMediaReleasesList", "MediaCenter/GosiMagazine": "GetGosiMagazineList",
    "MobileApp": "GetMobileAppsList", "SiteMap": "GetHeaderMenu", "Sitemap": "GetHeaderMenu",
}
# Pages known from the site's routes and published sitemap but not from a menu.
SEEDS = ("AboutGOSI", "AboutGOSI/Careers", "AboutGOSI/Awards", "MediaCenter/Campaigns", "MediaCenter/Conferences",
         "MediaCenter/InsuranceCulture", "MediaCenter/GosiMagazine", "ContactUs/pension-disbursement-date",
         "ContactUs/MediaCommunication", "Taqdeer", "NewInsuranceSystem", "MaternityBenefits", "HealthInsurance",
         "Services/CustomerCare", "SystemsAndRegulations/RequiredDocuments/CivilianSystem",
         "SystemsAndRegulations/RequiredDocuments/MilitarySystem", "StatisticsAndData/MonthlyLetters",
         "StatisticsAndData/OpenedData/Archive", "Wafrah", "Jamiyah", "MobileApp")


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def slug(route: str) -> str:
    name = re.sub(r"[^\w.-]+", "_", unquote(route)).strip("_")
    if len(name.encode()) > 220:  # Linux allows 255 bytes, two to an Arabic letter
        name = f"{name.encode()[:200].decode(errors='ignore')}_{hashlib.md5(name.encode()).hexdigest()[:8]}"
    return name


def walk_links(node) -> list[str]:
    """Every RouterLink and every href inside rich text, anywhere in a payload."""
    found: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key in {"RouterLink", "FaqURL"} and isinstance(value, str):
                found.append(value)
            else:
                found.extend(walk_links(value))
    elif isinstance(node, list):
        for value in node:
            found.extend(walk_links(value))
    elif isinstance(node, str) and "href" in node:
        found.extend(parse(node)[1])
    return found


def classify(link: str) -> tuple[str, str]:
    """("route", path) for a page of this site, ("file", url), or ("external", url)."""
    link = link.strip()
    if not link or link.startswith(("#", "javascript:", "tel:", "mailto:")):
        return "ignore", link
    if link.startswith("//"):
        link = "https:" + link
    if not urlparse(link).scheme:
        link = f"{cms.SITE}/{link.lstrip('/')}"
    url = urlparse(link)
    host = url.netloc.lower()
    if re.search(r"\.(pdf|docx?|xlsx?|csv|pptx?|zip|jpe?g|png|mp4)$", url.path, re.I):
        return ("file", link.replace(cms.SITE, "https://cmsgosi.gosi.gov.sa")) if host.endswith("gosi.gov.sa") else ("external", link)
    if host not in {"www.gosi.gov.sa", "gosi.gov.sa", "cmsgosi.gosi.gov.sa"}:
        return "external", link
    route = re.sub(r"^/(?:ar|en|ur)(?=/|$)", "", url.path).strip("/")
    if route.startswith(("GOSIOnline", "wps", "portal", "sites/")):
        return "external", link
    return "route", unquote(route)


def is_fallback(data: dict, params: dict) -> bool:
    """The API answers an unknown address with a home page and ReturnCode 0.

    Those are not pages. A section's own home ("AboutGOSI" + default) is only
    accepted for that section, and only when it says something.
    """
    if (data.get("PageTitle") or "").strip() != "الصفحة الرئيسية":
        return False
    text = parse(data.get("PageContent"))[0]
    return len(text) < 120 or params.get("pageName") != "default" or "/" in str(params.get("siteUrl", ""))


def fetch_page(route: str) -> tuple[str, dict] | None:
    """The CMS body behind a route, trying the shapes the site itself uses."""
    parts = route.split("/")
    names = [parts[-1]] + ([parts[-1][:-5]] if parts[-1].lower().endswith(".aspx") else [])
    stem = [p for p in parts[:-1] if p.lower() != "pages"]
    tries: list[tuple[str, dict]] = []
    if len(parts) > 1:
        for name in names:
            tries.append(("GetPageContent", {"siteUrl": "/".join(stem) or parts[0], "pageName": name}))
            tries.append(("GetSiteContent", {"parentSiteUrl": "/".join(stem) or parts[0], "siteUrl": name}))
    tries.append(("GetPageContent", {"siteUrl": route, "pageName": "default"}))
    tries.append(("GetSiteContent", {"parentSiteUrl": parts[0], "siteUrl": "default"}) if len(parts) == 1
                 else ("GetPageContent", {"siteUrl": parts[0], "pageName": names[-1]}))
    for endpoint, params in tries:
        try:
            data = cms.get(endpoint, **params)
        except Exception:  # noqa: BLE001 - a 404 on one shape just means try the next
            continue
        if data.get("ReturnCode") == 0 and (data.get("PageContent") or data.get("SystemsList")) and not is_fallback(data, params):
            data["_source"] = {"endpoint": endpoint, **params}
            return route, data
    return None


def run(fresh: bool = False) -> dict:
    t0 = time.perf_counter()
    report: dict = {"lists": {}, "services": {}, "news": {}, "events": {}, "pages": {}, "no_body": {}, "failed": []}
    keep = lambda p: p.exists() and not fresh  # noqa: E731

    def job(path: Path, endpoint: str, **params):
        if keep(path):
            return path, _load(path)
        try:
            data = cms.get(endpoint, **params)
        except Exception as exc:  # noqa: BLE001
            report["failed"].append({"endpoint": endpoint, **params, "error": repr(exc)[:160]})
            return path, None
        _save(path, data)
        return path, data

    with cf.ThreadPoolExecutor(WORKERS) as pool:
        lists = {n: d for n, (_, d) in zip(cms.LISTS, pool.map(lambda n: job(RAW / "lists" / f"{n}.json", n), cms.LISTS)) if d}
        report["lists"] = {n: d.get("ReturnCode") for n, d in lists.items()}

        jobs = []
        for kind, name in (("Individual", "GetIndividualServicesList"), ("Business", "GetBusinessServicesList")):
            ids = {s["ServiceID"] for c in lists[name]["Categories"] for s in c["Services"] if s.get("ServiceID")}
            jobs += [(RAW / "services" / f"{kind}__{slug(i)}.json", f"Get{kind}ServiceDetails", {"serviceUrlID": i}) for i in sorted(ids)]
        jobs += [(RAW / "news" / f"{slug(n['PageName'])}.json", "GetNewsContent", {"pageName": n["PageName"]})
                 for n in lists["GetAllNewsList"]["NewsList"] if n.get("PageName")]
        events = lists["GetAllEventsList"]
        jobs += [(RAW / "events" / f"{slug(e['PageName'])}.json", "GetEventContent", {"pageName": e["PageName"]})
                 for e in events["ComingEventsList"] + events["PreviousEventsList"] if e.get("PageName")]
        details = list(pool.map(lambda j: job(j[0], j[1], **j[2]), jobs))
        for path, data in details:
            report[path.parent.name][path.stem] = bool(data)

        # Pages: breadth-first from the menus, following side navigation and links in the text.
        seen: dict[str, str] = {}
        files: dict[str, str] = {}
        external: set[str] = set()
        queue: list[str] = []

        def discover(payload, origin: str) -> None:
            for link in walk_links(payload):
                kind, value = classify(link)
                if kind == "file":
                    files.setdefault(value, origin)
                elif kind == "external":
                    external.add(value)
                elif kind == "route" and value.lower() not in seen:
                    seen[value.lower()] = value
                    queue.append(value)

        discover([{"RouterLink": s} for s in SEEDS], "seed")
        for name, data in lists.items():
            discover(data, name)
        for path, data in details:
            discover(data, path.stem)
        while queue:
            batch, queue[:] = queue[:], []
            todo = []
            for route in batch:
                head = route.split("/")[0]
                if re.search(r"ServiceDetails/|NewsDetails/|EventDetails/|/Faq/|^Search", route):
                    continue  # already collected through the lists
                if route in FROM_LIST:
                    report["pages"][route] = f"list:{FROM_LIST[route]}"
                    if route.count("/") == 0:
                        todo.append(route)  # section homes may carry a body as well
                    continue
                if head:
                    todo.append(route)

            def page(route: str):
                path = RAW / "pages" / f"{slug(route)}.json"
                if keep(path):
                    saved = _load(path)
                    if not is_fallback(saved, saved.get("_source") or {}):
                        return route, saved
                    path.unlink()
                got = fetch_page(route)
                if got:
                    _save(path, got[1])
                return route, got[1] if got else None

            for route, data in pool.map(page, todo):
                if data:
                    report["pages"].setdefault(route, "page")
                    discover(data, route)
                elif route not in report["pages"]:
                    report["no_body"][route] = "no CMS body (interactive form or retired link)"

    report["files"], report["external"] = files, sorted(external)
    report["seconds"] = round(time.perf_counter() - t0, 1)
    _save(RAW / "coverage.json", report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect the public GOSI website.")
    ap.add_argument("--fresh", action="store_true", help="ignore what is already on disk")
    r = run(ap.parse_args().fresh)
    print(f"{r['seconds']}s  lists={len(r['lists'])} services={len(r['services'])} news={len(r['news'])} events={len(r['events'])} "
          f"pages={len(r['pages'])} no_body={len(r['no_body'])} files={len(r['files'])} external={len(r['external'])} failed={len(r['failed'])}")


if __name__ == "__main__":
    main()
