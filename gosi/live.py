"""Live data from GOSI's public endpoints.

Both sources are what gosi.gov.sa itself calls for any anonymous visitor: no
key, no login, no personal data.

  * the pension calculator, asked during a call;
  * the content API, read again while the server runs (`gosi.update`).

Neither is a documented, versioned API, so every call has a short timeout and
a fallback: the agent keeps answering from the saved knowledge without them.
"""

from __future__ import annotations

import asyncio
import calendar
import logging
import os
import re
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from typing import Any

import httpx

from gosi import cms, config, knowledge
from gosi.providers import client
from gosi.speechnorm import normalize

logger = logging.getLogger(__name__)

RIYADH = timezone(timedelta(hours=3))
CALCULATOR_URL = f"{cms.SITE}/ar/IndividualsServices/ServiceDetails/Pension_Calculator"
_CALCULATE = "https://gptapi.gosi.gov.sa/GosiPortalAPI/api/PensionCalculator/CalculatePension"
_SERVICE_ID = "3A853160-028A-4742-9DAA-6D88A6880B49"
_SYSTEMS = {"civil": "e188131f-10bd-44b7-abdb-28c8668dce3a", "military": "c327ac99-f37d-46e7-bf82-950fc42e0070"}
REASONS = {
    "retirement_age": 1, "death_or_full_disability_work": 2, "death_or_full_disability_other": 3, "marriage": 4,
    "partial_disability_work": 5, "resignation": 6, "early_retirement": 7, "disciplinary": 8, "job_abolished": 9,
    "other_termination": 10, "partial_disability_other": 13,
}
_ONLY = {"marriage": "civil", "partial_disability_work": "military"}


# ── Pension calculator ───────────────────────────────────────────────────


async def calculate_pension(args: dict[str, Any]) -> dict[str, Any]:
    """GOSI's own estimate for the civil and military systems.

    Returns what the model should say next: a figure, or what is missing.
    """
    system, reason = str(args.get("system") or ""), str(args.get("reason") or "retirement_age")
    gender = {"male": "1", "female": "2"}.get(str(args.get("gender") or ""))
    try:
        salary = float(args.get("last_salary") or 0)
        months = int(args.get("months") or 0)
        years = int(args.get("years") or 0) + months // 12
        months %= 12
    except (TypeError, ValueError):
        return {"error": "الأرقام غير واضحة. اطلب من المتصل إعادتها."}
    missing = [name for name, ok in (
        ("النظام: مدني أو عسكري", system in _SYSTEMS), ("ذكر أو أنثى", gender),
        ("آخر راتب أساسي", salary > 0), ("مدة الخدمة", years or months),
    ) if not ok]
    if missing:
        return {"missing": missing, "note": "اسأل المتصل عن أول عنصر ناقص فقط."}
    if reason not in REASONS or _ONLY.get(reason, system) != system or (reason == "marriage" and gender != "2"):
        return {"error": "سبب انتهاء الخدمة لا ينطبق على هذا النظام. اسأل المتصل عن السبب."}
    if not (salary <= 500_000 and 0 <= years <= 60 and months >= 0):
        return {"error": "الأرقام خارج النطاق المعقول. تأكد منها مع المتصل."}

    branch = "Civilian" if system == "civil" else "Military"
    body = {f"{unit}Of{b}ServiceDuration": 0 for unit in ("Years", "Months") for b in ("Civilian", "Military")}
    body |= {
        f"YearsOf{branch}ServiceDuration": years, f"MonthsOf{branch}ServiceDuration": months, "Gender": gender,
        "LastSalaryAmount": salary, "RetirmentReason": REASONS[reason], "ServiceType": _SYSTEMS[system],
        "ServiceId": _SERVICE_ID,
    }
    try:
        response = await client().post(_CALCULATE, json=body, timeout=8.0)
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("pension calculator unavailable: %r", exc)
        return {"error": "حاسبة المعاش غير متاحة الآن. وجّه المتصل لحاسبة المعاش في موقع المؤسسة."}
    amount = data.get("CalculationAmount")
    if data.get("ReturnCode") != 0 or not isinstance(amount, (int, float)):
        return {"error": str(data.get("Message") or "تعذر الحساب.")[:200]}
    return {
        "amount_sar": round(amount), "type": str(data.get("Message") or ""),
        "paid": "شهرياً" if data.get("ResultType") == 0 else "مرة واحدة",
        "note": "تقدير من حاسبة المؤسسة وليس قراراً نهائياً. اذكر ذلك للمتصل.",
    }


# ── Dates the site publishes as rules ────────────────────────────────────


def pension_payday(today: date) -> date:
    """The next payday under the published rule: the 1st of each Gregorian
    month, or the last working day before it. Weekends only: the agent says
    that official holidays can move it."""

    def of(year: int, month: int) -> date:
        day = date(year, month, 1)
        while day.weekday() in (calendar.FRIDAY, calendar.SATURDAY):
            day -= timedelta(days=1)
        return day

    # The payday of next month can fall in this one, so look two months ahead.
    for step in range(3):
        month = today.month - 1 + step
        day = of(today.year + month // 12, month % 12 + 1)
        if day >= today:
            return day
    raise AssertionError("unreachable")


_RATE_ROW = re.compile(r"(\d{1,2}) يوليو (\d{4}) \|[^|]*\| ([\d.]+)% \| ([\d.]+)%")
_SHARES = re.compile(r"فرع المعاشات.*?\((\d+)%\).*?فرع الاخطار المهنية.*?\((\d+)%\).*?\(ساند\).*?صاحب العمل نسبة \(([\d.]+)%\)", re.S)


def contribution_rates(today: date) -> str:
    """What private-sector employees and their employers pay today, or "" if GOSI's pages changed.

    Under the new law the pension share climbs each July. Handed the table, the
    model quotes its last row, so the row in force is picked here instead.
    """
    rates = _rates(today)
    if not rates:
        return ""
    before, now, ahead, hazards = rates
    rising = f"، وترتفع إلى {'، ثم '.join(f'{w:g}% و{e:g}% من {day} يوليو {year}' for day, year, w, e in ahead)}" if ahead else ""
    return (
        f"من له مدة اشتراك قبل 3 يوليو 2024 يُخصم من أجره {before[0]:g}% ويدفع صاحب العمل {before[1]:g}%؛ "
        f"ومن يخضع للنظام الجديد (لا مدة له قبل ذلك التاريخ) يُخصم منه {now[0]:g}% ويدفع صاحب العمل {now[1]:g}%{rising}؛ "
        f"وغير السعودي مشمول بالأخطار المهنية فقط: يدفع صاحب العمل {hazards:g}% ولا يُخصم من الموظف شيء"
    )


def contributions(wage: int, today: date) -> str:
    """The same for one wage, in riyals. Left to do the sum, the model gives the percentages and stops."""
    rates = _rates(today)
    if not rates:
        return ""
    (worker, employer), (new_worker, new_employer), _, hazards = rates
    due = min(wage, 45_000)
    part = lambda percent: f"{round(due * percent / 100, 2):g}"  # noqa: E731
    return (
        f"على أجر {wage} ريال شهرياً. سعودي له اشتراك قبل 3 يوليو 2024: يُخصم منه {part(worker)} ريالاً ويدفع صاحب العمل {part(employer)}. "
        f"سعودي على النظام الجديد: يُخصم منه {part(new_worker)} ويدفع صاحب العمل {part(new_employer)}. غير السعودي: يدفع صاحب العمل {part(hazards)} ولا يُخصم منه شيء"
    )


def _rates(today: date) -> tuple | None:
    """((worker, employer) before the reform, the same under the new law today, its rises to come, the hazards share), in percent."""
    table = shares = None
    for c in knowledge.load().chunks:
        if c["kind"] == "faq" and "الزيادة التدريجية في نسب اشتراكات" in c["title"]:
            table = table or _RATE_ROW.findall(c["text"])
        elif c["kind"] == "faq" and c["title"].startswith("ما هي فروع الاشتراك في نظام التأمينات"):
            shares = shares or re.search(r"نسبة \((\d+)%\)، ونسبة \((\d+)%\)", c["text"]) and _SHARES.search(c["text"])
            before = re.search(r"نسبة \((\d+)%\)، ونسبة \((\d+)%\)", c["text"])
    due = [r for r in table or () if date(int(r[1]), 7, int(r[0])) <= today]
    if not due or not shares:
        return None
    hazards, saned = float(shares[2]), float(shares[3])
    old_employer, old_worker = float(before[1]), float(before[2])
    worker, employer = float(due[-1][2]), float(due[-1][3])
    ahead = [(int(day), year, float(w) + saned, float(e) + saned + hazards) for day, year, w, e in table[len(due):]]
    return (old_worker + saned, old_employer + saned + hazards), (worker + saned, employer + saned + hazards), ahead, hazards


EARLY_TABLE = "ما هي المدة المؤهلة لاستحقاق معاش التقاعد المبكر"  # the entry that holds it
_EARLY_ROW = re.compile(r"من \((\d+)\) شهراً إلى \((\d+)\) شهراً[^|\n]*\| \((\d+)\) شهراً")


_NUMBER_WORDS = {"واحد": 1, "اثن": 2, "ثنت": 2, "ثلاث": 3, "اربع": 4, "خمس": 5, "ست": 6, "سبع": 7, "ثمان": 8, "تسع": 9}
_TEENS = re.compile(rf"\b({'|'.join(_NUMBER_WORDS)})\w{{0,3}}? ?(?:عشر|عشره|طعش|تعش|طعشر|تعشر|عش)\b|\b(?:اثنا|اثني) عشر\b|\b(?:احد|حد|احدي) ?عشر?\b|\bعشره?\b")
_FEW = re.compile(rf"\b({'|'.join(_NUMBER_WORDS)})\w{{0,3}}(?= (?:سنه|سنين|سنوات|عام|اعوام))")
_YEARS = re.compile(r"(?<!\d)(\d{1,2})(?!\d) ?(?:سنه|سنين|سنوات|عام|اعوام)")
_SERVED = re.compile(r"(?:خدم|اشتراك|مشترك|اشتركت(?! قبل)|مدتي|(?<!بقي )(?<!بقى )(?<!باقي )\bلي\b|اشتغل|شغال|موظف|مداوم|ادفع|ندفع)(?:(?!عمر|مواليد|باقي|نتظر|يبلغ|ابلغ|بلوغ|اوصل)[^\d]){0,28}?(?<!\d)(\d{1,2})(?!\d) ?(?:سنه|سنين|سنوات|عام|اعوام)")
_SERVED_MONTHS = re.compile(r"(?:خدم|اشتراك|مشترك|اشتركت(?! قبل)|مدتي|(?<!بقي )(?<!بقى )(?<!باقي )\bلي\b|اشتغل|شغال|موظف|مداوم|ادفع|ندفع)(?:(?!عمر|مواليد|باقي|نتظر|يبلغ|ابلغ|بلوغ|اوصل)[^\d]){0,28}?(?<!\d)(\d{2,3})(?!\d) ?(?:شهر|اشهر)")


_HELD_YEARS = re.compile(r"(?<!يكون )(?<!صار )(?<!يصير )(?:عندي|لدي|معي|كملت|اكملت|صار لي)\s+(\d{1,2}) ?(?:سنه|سنين|سنوات|عام|اعوام) (?:(?:و ?\d+ ?(?:شهر|شهور|اشهر)|من|في) )?(?:ال)?(?:اشتراك|خدم)")


def _teen(m: re.Match) -> str:
    if m[1]:
        return str(10 + _NUMBER_WORDS[m[1]])
    return "12" if "اثن" in m[0] else "11" if "حد" in m[0] else "10"


def _years_in_digits(text: str) -> str:
    """ "خدمتي خمسة عشر سنة" -> "خدمتي 15 سنه"."""
    text = re.sub(r"(?<!اخر )(?<!بعد )(?<!قبل )\bسنتين\b", "2 سنه", _in_digits(text))
    return _FEW.sub(lambda m: str(_NUMBER_WORDS[m[1]]), _TEENS.sub(_teen, text))


_THEN_ANOTHER_JOB = re.compile(r"\bثم\b|(?:سنه|سنين|سنوات)\b.{0,40}\b(?:و?بعدها|و?بعدين|و?بعد كذا|و?انتقلت|و?رحت|و?جيت|و?تحولت|و?نقلت)\b.{0,60}\d{1,2} ?(?:سنه|سنين|سنوات)")


def own_service_months(said: list[str]) -> int | None:
    """Months of contributions the caller says they have today, whether told in years or in months."""
    for text in reversed(said):
        digits = _years_in_digits(text)
        if len(_YEARS.findall(digits)) > 1 and _THEN_ANOTHER_JOB.search(digits):
            return None  # "5 years at a ministry, then 16 at a company": neither is the whole of it
        if (m := _AGE_HELD.search(digits)) and (int(m[1]) > 40 or _SERVED.search(digits[m.end():])):
            digits = digits[:m.start()] + " . " + digits[m.end():]  # their age, not their service
        if m := _HELD_YEARS.search(digits):
            return int(m[1]) * 12
        if m := _SERVED.search(digits):
            return int(m[1]) * 12
        if m := _SERVED_MONTHS.search(digits):
            return int(m[1])
    return None


def own_service(said: list[str]) -> int | None:
    """Full years of contributions the caller says they have today."""
    months = own_service_months(said)
    return months // 12 or None if months else None


_AT_REFORM = re.compile(r"(?:يوم|وقت|لما|عند|حين|تاريخ)\W+(?:\w+\W+){0,4}?(?:النظام|نظام التامينات) الجديد|سريان النظام|قبل (?:ما )?(?:\w+ ){0,2}?(?:ال)?نظام|(?:يوليو|7[-/])\W*2024|2024[-/]0?7")


def service_at_the_reform(text: str) -> int | None:
    """Years "on the day the new law began", when that is how the caller put it: those are not today's."""
    return own_service([text]) if _AT_REFORM.search(knowledge.fold(normalize(text))) else None


def years_named(text: str) -> int | None:
    """The one number of years in a short reply ("كانت 17 سنة", or just "17")."""
    digits = _years_in_digits(f"{text} سنه" if len(text.split()) <= 2 else text)
    found = _YEARS.findall(digits)
    return int(found[0]) if len(found) == 1 else None


def _early_steps() -> tuple[list[tuple[int, int, int]], int] | None:
    """GOSI's table: (months served on 3 July 2024 from, to, months needed), and what is needed below it."""
    for c in knowledge.load().chunks:
        if c["kind"] == "faq" and c["title"].startswith(EARLY_TABLE):
            rows = [tuple(int(n) for n in r) for r in _EARLY_ROW.findall(c["text"])]
            newest = re.search(r"لم تبلغ[^.]*?\((\d+)\) شهراً[^.]*?إذا بلغت مدد اشتراكه \((\d+)\)", c["text"])
            if len(rows) > 1 and newest and rows[0][0] == int(newest[1]) and all(b[0] == a[1] + 1 for a, b in zip(rows, rows[1:])):
                return rows, int(newest[2])
    return None


def own_age(said: list[str], today: date) -> int | None:
    """The caller's age in full years, if they gave it or their year of birth."""
    born = _said_birth(said)
    return int((today - _birth(born, today)[1]).days / 365.25) if born else None


def own_early_retirement(today: date, *, served: int | None = None, then: int | None = None, said: list[str] | None = None) -> dict[str, int] | None:
    """Years this caller needs for early retirement, from the years served today or those on 3 July 2024.

    `need` to `need_most` years (one figure when they agree), `then` years on
    the day of the reform, and `served` today. Asked to do this sum, the model
    takes today's years for those of 2024.
    """
    steps = _early_steps()
    if steps is None or (served is None and then is None):
        return None
    rows, newcomers = steps

    def due(months: float) -> int:
        if months < rows[0][0]:
            return newcomers
        return next((need for low, high, need in rows if months < high + 1), rows[-1][2])

    since = (today - _REFORM).days / 30.44
    low = max(0.0, served * 12 - since) if then is None else then * 12
    needs = sorted({due(low), due(low + 11.9)})
    if (born := _said_birth(said or [])) and all((_REFORM - day).days / 365.25 >= 48.5 for day in _birth(born, today)):
        needs = [rows[-1][2]]  # past 50 Hijri that day: the reform left them alone
    return {
        "need": needs[0] // 12, "need_most": needs[-1] // 12, "then": round(low / 12 * 2) / 2,
        "served": served if served is not None else int(then + since / 12),
    }


_SALARY = re.compile(r"(?:راتب|الاساسي|اساسي|اجري|اجوري|متوسط)(?:(?!معاش|اعلي|اقصي|خدم|سنه)[^\d]){0,20}?(?<!\d)(\d{1,3}(?:[,٬]\d{3})+|\d+)(?!\d)")
_A_THOUSAND = r" ?(?:الاف|الفا?)\b"
_THOUSANDS = re.compile(
    rf"(?<!\d)(\d{{1,3}}){_A_THOUSAND}"
    rf"(?: ?و ?(?:(\d{{3}})\b(?! ?شهر)|(ميتين|مايتين)\b|(?:({'|'.join(_NUMBER_WORDS)})\w{{0,2}} ?)?(ميه|مايه)\b|(نصف?)\b))?"
    r"(?: ?و ?(\d\d)\b(?! ?(?:سنه|سنين|سنوات|عام|شهر)))?"
)


def _riyals_in_digits(text: str) -> str:
    """ "راتبي ثمانية آلاف وخمسمية" -> "راتبي 8500"."""
    def amount(m: re.Match) -> str:
        hundreds = int(m[2]) if m[2] else 200 if m[3] else 100 * _NUMBER_WORDS.get(m[4], 1) if m[5] else 500 if m[6] else 0
        return str(int(m[1]) * 1000 + hundreds + int(m[7] or 0))

    text = re.sub(r"\bالفين\b", "2 الاف", _in_digits(text))
    text = re.sub(rf"(?:{_TEENS.pattern})(?={_A_THOUSAND})", _teen, text)
    text = re.sub(rf"\b({'|'.join(_NUMBER_WORDS)})\w{{0,3}}(?={_A_THOUSAND})", lambda m: str(_NUMBER_WORDS[m[1]]), text)
    return _THOUSANDS.sub(amount, text)


def own_salary(said: list[str]) -> int | None:
    """The basic salary the caller gives, in riyals ("راتبي الأساسي 7000", "راتبي سبعة آلاف وخمسمية")."""
    for text in reversed(said):
        if m := _SALARY.search(_riyals_in_digits(text)):
            amount = int(re.sub(r"\D", "", m[1]))
            if 1000 <= amount <= 100_000:
                return amount
    return None


def own_state_pension(said: list[str], system: str) -> tuple[int, int, int] | None:
    """(salary, years, monthly pension) for a soldier or civil servant who gives both, as GOSI's calculator works it out.

    The last basic salary by the months served, over 420 for a soldier and 480
    for a civil servant. None under the years that earn a pension. A soldier's
    never passes his salary: the law says so, though GOSI's calculator lets it
    after 35 years. No page says it of a civil servant past 40 years, so there is none.
    """
    rule, over, least = {"military": ("military_cap", 420, 15), "civil": ("civil_sum", 480, 25)}[system]
    salary, months = own_salary(said), own_service_months(said)
    if not salary or not months or months < least * 12 or not still_published(rule):
        return None
    if system == "civil" and months > over:
        return None
    return salary, months // 12, min(salary, round(salary * months / over))


def own_private_pension(said: list[str], today: date) -> tuple[int, int, float, bool] | None:
    """(average wage, years, monthly pension, whether it is the minimum) for a private-sector caller under the previous law.

    A fortieth of the average wage of the last two years for each year, never
    over that average nor under the published minimum. None for one who may be
    under the new law: whoever has contributed for longer than it has existed
    began before it.
    """
    wage, months = own_salary(said), own_service_months(said)
    if not wage or not months or months < 120 or months / 12 <= (today - _REFORM).days / 365.25 or not still_published("private_sum", "private_least", "wage_cap"):
        return None
    monthly = min(1.0, months / 480) * min(wage, 45_000)
    return wage, months // 12, max(round(monthly), 1983.75), monthly < 1983.75


def own_lump_sum(said: list[str], today: date) -> tuple[int, float] | None:
    """For a caller who names under ten years of contributions: the years, and how many monthly wages they come to as a lump sum.

    By the previous law: 10% of the average wage for each month of the first
    five years, 12% for each one after. Zero wages means that, counted back
    from today, they started after the reform: the new law pays the
    contributions themselves instead.
    """
    years, months = own_service(said), own_service_months(said)
    if not years or years >= 10 or not still_published("lump_sum_before", "lump_sum_new", "years_before"):
        return None
    if years <= (today - _REFORM).days / 365.25:
        return years, 0
    return years, round(0.10 * min(months, 60) + 0.12 * max(0, months - 60), 1)


def years_since_reform(today: date) -> str:
    return f"{round((today - _REFORM).days / 365.25 * 2) / 2:g}"


def early_retirement() -> str:
    """Years of contributions early retirement takes, or "" if GOSI's page changed.

    An older page still says a flat 300 months. Since the 2024 reform that holds
    only for those who already had long service, and telling the rest "25 years"
    would be wrong by up to five.
    """
    for c in knowledge.load().chunks:
        if c["kind"] == "faq" and c["title"].startswith(EARLY_TABLE):
            rows = [tuple(int(n) // 12 for n in r) for r in _EARLY_ROW.findall(c["text"])]
            newest = re.search(r"لم تبلغ[^.]*?\((\d+)\) شهراً[^.]*?إذا بلغت مدد اشتراكه \((\d+)\)", c["text"])
            if len(rows) > 1 and newest:
                first, last = rows[0], rows[-1]
                return (
                    f"{int(newest[2]) // 12} سنة لمن كانت مدته أقل من {first[0]} سنة في 3 يوليو 2024 أو اشترك بعده؛ "
                    f"وتنزل من {first[2]} إلى {rows[-2][2]} سنة لمن كانت مدته بين {first[0]} وأقل من {last[0]} سنة؛ "
                    f"و{last[2]} سنة لمن كانت مدته {last[0]} سنة فأكثر أو بلغ وقتها 50 سنة هجرية"
                )
    return ""


def retirement_age() -> str:
    """The statutory retirement age and who it slides for, or "" if GOSI's pages changed."""
    newest = oldest = None
    for c in knowledge.load().chunks:
        if c["kind"] == "faq" and "السن النظامية" in c["title"] + c["text"]:
            newest = newest or re.search(r"لم يبلغ[^.]*?سن \((\d+)\) ميلادية[^.]*?سن \((\d+)\) ميلادية", c["text"])
            oldest = oldest or re.search(r"وهي \((\d+)\) سنة ميلاديه \(ما يعادل 60 سنة هجرية\)", c["text"])
    if not newest or not oldest:
        return ""
    return (
        f"في النظام الجديد {newest[2]} سنة ميلادية؛ وفي النظام السابق بحسب عمره في 3 يوليو 2024: "
        f"{newest[2]} لمن كان أقل من {newest[1]} سنة، وتنزل تدريجياً كلما كان أكبر حتى {oldest[1]} سنة ميلادية (60 هجرية)"
    )


_REFORM = date(2024, 7, 3)
AGE_TABLE = "ما هي السن النظامية للاستحقاق والمدة المطلوبة"  # the entry that holds it
_AGE_ROW = re.compile(r"\((\d+)\) سنة فأكثر، وأقل من \(\d+\)(?: و ?\(\d+\) أشهر)? \| \((\d+)\) سنة(?: و ?\((\d+)\) أشهر)?")
_OWN_AGE = re.compile(r"(?<!قبل )(?<!عند )(?<!يصير )(?<!يكون )(?<!صار )(?<!لين )(?<!حتي )(?:عمري|سني)\s*(?:(?:الحين|الحالي|حاليا|حالي|الان|الآن|اليوم|هو|تقريبا|صار|يعني|حوالي)\s*){0,2}(\d{2})(?!\d)|مواليد\s*(?:سنة|سنه|عام)?\s*(1[34]\d\d|19\d\d|20\d\d|\d\d)(?!\d)")
# "I am 51 and have 18 years of contributions": "عندي 51 سنة" is an age when the service is told apart from it.
_AGE_HELD = re.compile(r"(?:عندي|انا)\s+(\d{2}) سنه(?! ?(?:و ?\d+ ?(?:شهر|شهور|اشهر) ?)?(?:خدم|اشتراك|في |شغل|عمل|تامين|وانا (?:ادفع|مشترك|اشتغل)))")
_UNITS = {"واحد": 1, "وحده": 1, "اثن": 2, "ثنت": 2, "ثلاث": 3, "اربع": 4, "خمس": 5, "ست": 6, "سبع": 7, "ثمان": 8, "تسع": 9}
_TENS = {"عشرين": 20, "ثلاثين": 30, "اربعين": 40, "خمسين": 50, "ستين": 60, "سبعين": 70, "ثمانين": 80, "تسعين": 90}
_TWO_DIGITS = re.compile(rf"(?:\b({'|'.join(_UNITS)})(?:ه|ين|يه)? و ?|\b(و ?)?)({'|'.join(_TENS)})\b")
_CENTURY = re.compile(r"\bالف و ?(تسع|اربع)\w* و ?(\d\d)\b")


def _in_digits(text: str) -> str:
    """ "عمري خمسة وأربعين" -> "عمري 45", as far as ages and years of birth go."""
    text = knowledge.fold(normalize(text))
    text = _TWO_DIGITS.sub(lambda m: (m[2] or "") + str(_UNITS.get(m[1], 0) + _TENS[m[3]]), text)
    return _CENTURY.sub(lambda m: ("19" if m[1] == "تسع" else "14") + m[2], text)


def _birth(said: re.Match, today: date) -> tuple[date, date]:
    """The first and last day the caller can have been born on."""
    if said[1]:
        youngest = date(today.year - int(said[1]), today.month, min(today.day, 28))
        return youngest - timedelta(days=365), youngest
    year = int(said[2]) + (1900 if len(said[2]) == 2 else 0)
    if year < 1500:  # Hijri
        first = date(622, 7, 19) + timedelta(days=round((year - 1) * 354.367))
        return first, first + timedelta(days=354)
    return date(year, 1, 1), date(year, 12, 31)


def _said_birth(said: list[str]) -> re.Match | None:
    for text in reversed(said):
        digits = _in_digits(text)
        if m := _OWN_AGE.search(digits):
            return m
        if (m := _AGE_HELD.search(digits)) and (int(m[1]) > 40 or _SERVED.search(digits[m.end():])):
            return re.match(r"(\d+)()", m[1])
    return None


def military_ages() -> str:
    """The age at which each rank is retired, or "" if GOSI's table changed."""
    for c in knowledge.load().chunks:
        if c["kind"] == "law" and c["title"].endswith("الإحالة على التقاعد") and "يحال الضابط إلى التقاعد" in c["text"]:
            officers = re.findall(r"^([^|\n]+?) \| (\d\d) \| (\d\d)$", c["text"], re.M)
            ranks = re.findall(r"^([^|\n]+?) \| (\d\d)$", c["text"], re.M)
            if len(officers) == 7 and len(ranks) == 5:
                return (
                    f"الأفراد: {'، '.join(f'{rank} {age}' for rank, age in ranks)}. "
                    f"الضباط: {'، '.join(f'{rank} {age}' for rank, age, _ in officers)}. "
                    f"الضباط الطيارون: {'، '.join(f'{rank} {age}' for rank, _, age in officers)}"
                )
    return ""


def own_retirement_age(said: list[str], today: date) -> str:
    """The retirement age of a caller who told us an age or a year of birth, or "".

    GOSI's table goes by the age on 3 July 2024, in steps of four months. Asked
    to read it, the model picks a neighbouring row or drops the months.
    """
    found = _said_birth(said)
    rows: dict[int, int] = {}
    for c in knowledge.load().chunks:
        if found and c["kind"] == "faq" and c["title"].startswith(AGE_TABLE):
            rows |= {int(at): int(years) * 12 + int(months or 0) for at, years, months in _AGE_ROW.findall(c["text"])}
    if sorted(rows) != list(range(29, 49)):
        return ""

    def due(born: date) -> int:
        age = (_REFORM - born).days / 365.25
        return 65 * 12 if age < 29 else 58 * 12 if age >= 48.5 else rows[int(age)]

    spoken = lambda months: f"{months // 12} سنة" + (f" و{months % 12} أشهر" if months % 12 else "")  # noqa: E731
    low, high = sorted(due(born) for born in _birth(found, today))
    return spoken(low) if low == high else f"من {spoken(low)} إلى {spoken(high)} بحسب شهر ميلاده"


_NEWCOMER = re.compile(r"النظام الجديد|التامينات (?:الاجتماعيه )?الجديد|(?:ما|ماكان|بدون) ?(?:كان )?(?:عندي|لي|لدي)? ?(?:اي )?(?:مدد|مده|اشتراك\w*) (?:اشتراك )?سابق|اول (?:مره|وظيفه)")
_SERVICE_NAMED = re.compile(r"(?:خدمت|اشتراك|مدت)\w*\D{0,12}\d{1,2} ?(?:سنه|سنين|سنوات)|\d{1,2} ?(?:سنه|سنين|سنوات) (?:ال)?(?:خدم|اشتراك)")
_YEARS_AND_MONTHS = re.compile(r"عندي \d{1,2} سنه و ?\d+ ?(?:شهر|شهور|اشهر)(?! ?(?:خدم|اشتراك|من |في ))")


def own_side_of_the_reform(said: list[str], today: date) -> bool | None:
    """Whether the 2024 amendments leave this caller alone: past 50 Hijri, or with over 240 months, on 3 July 2024.

    None when neither the age nor the years they gave settles it, or GOSI's page changed.
    """
    text = _years_in_digits(" . ".join(said))
    if not still_published("spared") or _NEWCOMER.search(text):
        return None
    born, months = _said_birth(said), own_service_months(said)
    if months and (months > 45 * 12 or not re.search(r"خدم|اشتراك|مشترك|مدتي|اشتغل|شغال|مداوم|ادفع", text) or (_YEARS_AND_MONTHS.search(text) and not _SERVICE_NAMED.search(text))):
        months = None  # "عندي 34 سنة و10 شهور" may be an age, and an age is not told by its months alone
    ages = [(_REFORM - day).days / 365.25 for day in _birth(born, today)] if born else []
    then = months - (today - _REFORM).days / 30.44 if months else None
    if (ages and min(ages) >= 48.5) or (then is not None and then >= 240):
        return True
    return False if ages and max(ages) < 48.5 and then is not None and then < 228 else None


def heirs_share() -> str:
    """How a pension is split among heirs under each law, or "" if GOSI's pages no longer say so."""
    texts = [c["text"] for c in knowledge.load().chunks if c["kind"] == "faq" and "المعاش" in c["title"]]
    before = any(re.search(r"ثلاثة فأكثر يوزع بينهم كامل المعاش.*اثنين[^%]*\(75%\).*واحد[^%]*\(50%\)", t, re.S) for t in texts)
    new = any(re.search(r"واحد يمنح 50%.*اثنين فأكثر، يمنحون 75%", t, re.S) for t in texts)
    if not (before and new):
        return ""
    return "في النظام السابق: ثلاثة فأكثر يتقاسمون كامل المعاش بالتساوي، واثنان يتقاسمان 75% منه، والواحد له 50%؛ وفي النظام الجديد: اثنان فأكثر يتقاسمون 75% بالتساوي، والواحد له 50%"


def call_centre_open(now: datetime) -> bool:
    """Sunday to Thursday, 8:00 to 20:00 Riyadh time."""
    now = now.astimezone(RIYADH)
    return now.weekday() not in (calendar.FRIDAY, calendar.SATURDAY) and 8 <= now.hour < 20


# ── Facts written by hand ────────────────────────────────────────────────

# Lines of the instructions worded by us from one of GOSI's pages, and what that
# page says. When it stops saying so the line is dropped, and the published text
# alone answers: a law can change overnight, a sentence in the code cannot.
_WRITTEN_FROM = {
    "voluntary": ("service", r"^تسجيل مشترك اختياري", r"مشمولًا بالنظام الجديد، يجب أن يكون يعمل خارج المملكة"),
    "nafath": ("service", r"^احتساب مدة إعارة", r"النفاذ الوطني الموحد"),
    "hours": ("contact", r"مركز الاتصال", r"199044.*920014000.*من الأحد إلى الخميس 8 صباحًا - 8 مساءً"),
    "payday": ("faq", r"متى سيصرف معاشي", r"الأول من كل شهر ميلادي"),
    "maternity": ("faq", r"تعويض الأمومة", r"قبل شهر من التاريخ المحدد للولادة"),
    "saned_dismissal": ("faq", r"شروط استحقاق منفعة التعطل", r"ألا يكون مفصولاً من العمل بسبب راجع للمشترك"),
    "years_before": ("faq", r"^ماهي شروط صرف معاش التقاعد؟", r"لا تقل عن \(120\)"),
    "leaves_state": ("faq", r"أنا موظف \(على رأس العمل\) بعمل خاضع لنظام التقاعد المدني", r"لن تكون خاضعًا لنظام التأمينات الاجتماعية الجديد"),
    "back_at_sixty": ("faq", r"^على من يطبق فرع المعاشات إلزاميا", r"60.*(?:يخير|خي).*يعفى من الاشتراك.*استئناف"),
    "owner_joins": ("faq", r"أمتلك نشاطاً تجارياً.*كمشترك اختياري", r"منشأته مسجلة وكافة العاملين.*سداد الاشتراكات المستحقة"),
    "support_day": ("faq", r"^متى يُودع تعويض الشهر المستحق", r"السابع والعشرين من الشهر الميلادي السابق لشهر الاستحقاق"),
    "owner_saned": ("faq", r"أنا أملك منشأة، هل أستحق منفعة التعطل", r"ألا يكون للمشترك دخل من عمل أو نشاط خاص"),
    "support_checked": ("faq", r"تخضع المنشآت المستفيدة لإعادة التقييم", r"للمتابعة وإعادة التقييم بصورة دورية"),
    "on_the_job": ("faq", r"هل يشترط أن يكون الموظف على رأس العمل", r"يشترط أن يكون المشترك على رأس العمل"),
    "saned_causes": ("faq", r"أسباب الاستبعاد المؤهلة لاستحقاق صرف منفعة التعطل", r"."),
    "notional": ("faq", r"شروط صرف معاش التقاعد", r"\(60\) شهراً على الأقل مع إضافة مدة اعتبارية"),
    "notional_civil": ("faq", r"المقصود بالمدة الاعتبارية لأغراض الحصول على المعاش في نظام التقاعد المدني", r"60 شهراً فأكثر.*ألا يتجاوز مقدار المدة الاعتبارية 60 شهراً"),
    "six_unpaid": ("faq", r"ما المدد المحتسبة.*تعليق مدد الاشتراك", r"ستة أشهر محتسبه.*وما تجاوز عن ذلك يعتبر غير مغطى"),
    "foreign_lump": ("faq", r"ماذا يدفع للمشترك غير السعودي المستحق لعائدة شهرية", r"\(84\) مرة.*\(60\) مرة"),
    "maternity_longer": ("faq", r"تمديد تعويض الأمومة لشهر إضافي", r"طلب سابق لا يتجاوز 3 أشهر"),
    "voluntary_join": ("faq", r"التحقت بعمل خاضع للنظام إلزامياً هل يتم إلغاء الاشتراك الاختياري", r"لا يتم إلغاء الاشتراك الاختياري مباشرة.*لا يتجاوز عن 10%.*سن 50"),
    "voluntary_age": ("faq", r"تجاوزت عمر 60 سنة وأرغب بالتسجيل في الاشتراك الاختياري", r"18 سنة ودون 60 سنة.*دون 65"),
    "voluntary_sum": ("faq", r"المشترك الاختياري معاشاً تقاعدياً إذا كان اشتراكه الالزامي السابق", r"لأنه أكمل المدة المؤهلة لاستحقاق المعاش 120"),
    "civil_no_saned": ("faq", r"\(ساند\) على الموظفين الحكوميين الخاضعين لنظام الخدمة المدنية", r"لن يتم تطبيق"),
    "abroad_voluntary": ("service", r"^تسجيل مشترك اختياري", r"مدة اشتراك نشطة.*بالنظام الجديد، يجب أن يكون يعمل خارج المملكة"),
    "objects": ("faq", r"هل يحق للمشترك الاعتراض على القرار الصادر بحقه من اللجان الطبية الابتدائية", r"خلال 21 يوم عمل"),
    "objects_new": ("law", r"الباب الخامس: الأحكام المشتركة", r"للمشترك، أو المستحقين عنه.*\(ثلاثين\) يوماً من تاريخ تبليغ القرار"),
    "not_new": ("faq", r"الفئات المستثناة من تطبيق نظام التأمينات الاجتماعية الجديد", r"مدد اشتراك سابقة.*لم يعوض عنها"),
    "spared": ("faq", r"^ما هي الفئات المستثناة من تعديلات", r"\(50\) هجرية.*240 شهر فأكثر"),
    "years_new": ("faq", r"أقل مدة مؤهلة لاستحقاق معاش التقاعد عند بلوغ السن النظامية.*النظام الجديد", r"\(180\) شهراً"),
    "children_before": ("faq", r"أفراد العائلة وما شروط استحقاقهم", r"تقل أعمارهم عن 21 سنة.*إلى عمر 26 سنة.*بنات المشترك أيَاً كان عمرهن"),
    "children_new": ("faq", r"أفراد عائلة المشترك المتوفى.*النظام الجديد", r"أبناء وبنات.*21 سنه.*الرابعة والعشرين"),
    "lump_sum_before": ("faq", r"احتساب تعويض الدفعة الواحدة", r"\(10%\).*\(5\) سنوات.*\(12%\)"),
    "lump_sum_new": ("faq", r"بلغ أو تجاوز السن النظامية", r"تعويض مقطوع.*مجموع الاشتراكات المدفوعة من صاحب العمل والمشترك.*إعادة تثمينها"),
    "military_right": ("faq", r"^متى يستحق العسكري", r"\(18\) عام.*\(20\) عام.*\(8\) سنوات.*\(55\).*\(15\) عام.*وموافقة الوزير.*مهما كانت مدة خدمته"),
    "military_cap": ("law", r"نظام التقاعد العسكري", r"خمسة وثلاثين جزء.*على ألا يتجاوز المعاش مقدار هذا الراتب"),
    "military_sum": ("faq", r"احتساب منفعة التقاعد للعسكري", r"مدة الخدمة بالأشهر / 420"),
    "military_gratuity": ("law", r"^نظام التقاعد العسكري.*معاشات التقاعد والمكافآت", r"راتب شهر عن كل سنة من السنوات الخمس الأولى.*راتب شهرين.*راتب ثلاثة أشهر"),
    "military_heirs": ("faq", r"كيف توزع المنفعة بين أفراد عائلة", r"وريث واحد يصرف له 100%.*2 وأكثر يصرف لهم 100%"),
    "military_work": ("faq", r"العجز المهني وطريقة احتساب المنفعة في نظام التقاعد العسكري", r"العجز الجزئي:\s*الراتب الأساسي الأخير\s*[×xX*]\s*80%.*?أو الوفاة:\s*الراتب الأساسي الأخير\s*[×xX*]\s*100%"),
    "military_not_work": ("faq", r"احتساب منفعة العجز غير المهني في نظام التقاعد العسكري", r"المتوفى أو المفصول.*\(70%\) من الراتب الشهري الأخير.*أيهما أكثر"),
    "military_rates": ("faq", r"استقطاعها لنظام التقاعد العسكري", r"\(9%\).*\(13%\)"),
    "military_stops": ("faq", r"حالات إيقاف منفعة التقاعد للمستفيدين", r"إذا تزوجت اعتبار.*إذا طلقت أو ترملت.*وظائف ثابتة في الحكومة"),
    "civil_heirs": ("faq", r"كيف توزع المنفعة بين أفراد عائلة", r"ثلاثة ورثة.*بالتساوي.*وريثين يصرف لهم 75%.*وريث واحد يصرف له 50%"),
    "private_sum": ("law", r"نظام التأمينات الاجتماعية 1421", r"جزء من أربعين من متوسط الأجور الشهرية خلال السنتين الأخيرتين"),
    "wage_cap": ("faq", r"ما هو الحد الأدنى لأجر الاشتراك والحد الأعلى", r"الحد الأقصى للاشتراك هو \(45000\) ريال"),
    "private_least": ("faq", r"هل هناك حد أدنى للمعاش", r"\(1983\.75\) ريال"),
    "civil_least": ("faq", r"ما هو الحد الأدنى لمنفعة التقاعد", r"1985 ريال"),
    "civil_sum": ("faq", r"احتساب منفعة التقاعد في نظام التقاعد المدني", r"÷ 480"),
    "civil_work": ("faq", r"للمتقاعد الخاضع لأنظمة التقاعد المدني الجمع بين الوظيفة", r"خاضعة لنظام التأمينات الاجتماعية، لا تؤثر على استحقاق.*خاضعة لنظام التقاعد المدني، لا يجوز الجمع"),
    "civil_lent": ("faq", r"الاستقطاع للمعار لجهة غير حكومية", r"18%.*كاملة"),
    "one_pension": ("faq", r"هل يمكن للوريث الجمع", r"أكثر من منفعة تقاعدية.*المنفعة الأكبر"),
    "lump_sum_early": ("faq", r"طلب صرف تعويض الدفعة الواحدة قبل بلوغ", r"التقاعد المدني أو العسكري وكانت مدة اشتراكه في التأمينات الاجتماعية أقل من سنة"),
    "share_stays": ("faq", r"هل يعاد توزيع منفعة أفراد العائلة في حال أوقف", r"فلا يؤدى إلى باقي المستحقين.*50%.*فيكمل للباقين"),
    "civil_right": ("faq", r"حالات صرف منفعة التقاعد في نظام التقاعد المدني", r"لبلوغه السن النظامي بشرط ألا تقل مدة خدمته عن سنة.*\(10\) سنوات على الأقل، وبلغ السن النظامية، فيستحق منفعة.*\(5\) سنوات على الأقل"),
    "civil_disabled": ("faq", r"احتساب المنفعة في حال العجز أو الوفاة بسبب العمل", r"80% من آخر راتب تقاضاه"),
    "pensioners_before": ("faq", r"صاحب معاش وفق أحكام نظام التقاعد المدني أو التأمينات", r"لا يطبق النظام الجديد على أصحاب المعاشات"),
    "daughter_before": ("faq", r"البنت.*في حال زواجها", r"استبعادها من المعاش.*منحة زواج"),
    "daughter_back": ("faq", r"كيف يتم توزيع المعاش في حالة طلاق أو ترمل", r"إعادة إدراجها في المعاش من الشهر التالي للتقدم بالطلب"),
    "death_grant": ("faq", r"أي مبالغ لأفراد العائلة في حالة وفاة المشترك بالإضافة", r"ثلاثة أشهر من قيمة العائدة أو المعاش المستحق وبحد أقصى 10,000"),
    "civil_rates": ("faq", r"الاستقطاع من راتب الموظف المدني", r"\(9%\)"),
    "merge_terms": ("faq", r"شروط ضم مدد الاشتراك", r"مكافأة أو معاشا.*عن سنة.*59 عام.*بسبب العجز.*سن 60.*التحول أو التخصيص.*الوفاة أو العجز أو التنسيق"),
    "merge_in_time": ("law", r"شروط ضم مدد الاشتراك", r"قبل انتهاء خدمته في النظام الأخير"),
    "merge_no_repay": ("faq", r"استلمت مكافأة عن مدة عملي السابقة", r"لا يسمح النظام بإعادة المبالغ"),
    "merge_to_civil": ("faq", r"حساب المعاش عند ضم المدة إلى نظام التقاعد", r"كامل المدد.*آخر راتب تقاضاه.*÷40"),
    "merge_to_insurance": ("faq", r"حساب المعاش عند ضم المدة إلى نظام التأمينات", r"كامل المدد.*متوسط الأجر في السنتين الأخيرتين، ما لم يكن هذا المتوسط يزيد على الراتب الأخير"),
    "merge_papers": ("faq", r"إجراءات طلب الضم وما هي المستندات", r"قرار التعيين.*لا يزال على رأس العمل.*شهادة مدد وأجور.*أو صورة لوثيقة إنهاء الخدمة"),
    "merge_again": ("faq", r"يتنقل من نظام لآخر أكثر من مرة", r"نعم، يحق.*يبقى حقه في ذلك قائما.*هو النظام الأخير"),
    "merge_withdraw": ("faq", r"العدول عن ضم الخدمة", r"حتى لو تمت الموافقة.*قبل انتهاء مدة اشتراكه في النظام الأخير"),
    "repay_new": ("faq", r"هل يمكنه إعادة مبلغ المدة المصروفة", r"لا يمكن للمشترك إعادة مبلغ الدفعة المصروفة"),
    "saned_90": ("faq", r"شروط استحقاق منفعة التعطل", r"خلال 90 يوم من تاريخ ترك"),
    "initiative_ask": ("faq", r"المستندات المطلوبة لتقديم طلب دعم للمنشأة", r"نموذج طلب الشمول.*الجهة المشرفة لقطاعها.*المستندات الداعمة"),
    "widow_both": ("faq", r"يعتبر الشخص تحت إعالة صاحب المعاش", r"أرملة المشترك.*الجمع بين نصيبها من المعاش والدخل من العمل بلا حدود.*\(3000\) ريال"),
    "heir_both_limit": ("law", r"اللائحة التنفيذية لنظام التأمينات الاجتماعية - الباب السادس", r"يمنح له الأكبر منها فقط.*\(3000\)"),
    "heir_works": ("faq", r"التقاعد المدني هل التحاقها بوظيفة خاضعة لنظام التأمينات الاجتماعية يؤثر", r"لا يؤثر على استحقاقها"),
    "heir_both_new": ("faq", r"للوريث المستحق الجمع بين استحقاقه كوريث واستحقاقه عن نفسه.*الجديد", r"يحق له الجمع"),
    "dependants": ("faq", r"إضافة المعالين إلى معاش التقاعد", r"تسبق 1422/01/01.*10%.*15%.*20%"),
    "disabled_back": ("faq", r"عودة صاحب معاش العجز الغير المهني إلى عمل جديد", r"يتم عرضه على اللجنة الطبية.*قد زالت"),
    "disabled_back_new": ("faq", r"عودة صاحب معاش العجز غير المهني.*الجديد", r"يتم إيقاف معاشه خلال فترة عمله"),
    "disabled_first": ("faq", r"عاجزاً قبل التحاقه في العمل", r"لا يستفيد من أحكام العجز.*دون انتظار بلوغه عمر \(60\).*\(120 شهراً\).*\(60 شهراً\)"),
    "next_bracket": ("service", r"تعديل شريحة الدخل للمشترك الاختياري", r"آخر يوم من شهر يناير.*هي الشريحة التالية للشريحة السابقة"),
    "bracket_tenth": ("faq", r"مشترك اختياري وأرغب برفع متوسط الأجر", r"\(10%\) من الشريحة السابقة"),
    "maternity_ways": ("faq", r"كيف يتم التقديم على تعويض الأمومة", r"من خلال التكامل مع وزارة الصحة.*في غير حالات التكامل.*التقرير الطبي"),
    "abroad": ("faq", r"المقصود بلفظ المشترك", r"خارج المملكة لحساب صاحب عمل مقره الرئيس داخل المملكة ويخضع هذا العامل الأخير لفرع المعاشات فقط"),
    "waiver_ended": ("news", r"28 فبراير آخر يوم للاستفادة من مبادرة الإعفاء", r"قبل تاريخ 3 مارس 2024"),
    "waiver_service": ("service", r"^الإعفاء من غرامات التأخير", r"بشرط سداد كامل المبلغ المتبقي من المديونية"),
    "saned_resignation": ("faq", r"شروط استحقاق منفعة التعطل", r"ألا يكون قد ترك العمل بمحض إرادته"),
}
_WRITTEN_FROM = {k: (kind, re.compile(title), re.compile(text, re.S)) for k, (kind, title, text) in _WRITTEN_FROM.items()}


def unsupported(chunks: list[dict]) -> list[str]:
    """The hand-written facts that no page backs any more."""
    return [
        name for name, (kind, title, text) in _WRITTEN_FROM.items()
        if not any(c["kind"] == kind and title.search(c["title"]) and text.search(c["text"]) for c in chunks)
    ]


def still_published(*names: str) -> bool:
    index = knowledge.load()
    if index.unsupported is None:
        index.unsupported = set(unsupported(index.chunks))
    return index.unsupported.isdisjoint(names)


# ── Content refresh ──────────────────────────────────────────────────────


async def refresh() -> bool:
    """Run `gosi.update` beside the server, then take up what it saved. True if the knowledge changed.

    A process of its own: reading the whole site takes about a minute, and the
    calls in progress need this one's attention.
    """
    child = subprocess.Popen(
        [sys.executable, "-m", "gosi.update", "--due"], cwd=config.REPO_ROOT, env={**os.environ, "PYTHONUTF8": "1"},
    )
    try:
        while child.poll() is None:
            await asyncio.sleep(0.5)
    finally:
        if child.poll() is None:
            child.kill()
    return child.returncode == 0 and await asyncio.to_thread(knowledge.reload)


async def keep_fresh() -> None:
    """Refresh at startup and then on the configured interval, for as long as the server runs."""
    while config.LIVE_REFRESH_MINUTES > 0:
        try:
            if await refresh():
                logger.info("Now answering from the updated knowledge: %d entries", len(knowledge.load().chunks))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - stale knowledge beats none
            logger.warning("Live refresh skipped, keeping saved knowledge: %r", exc)
        await asyncio.sleep(config.LIVE_REFRESH_MINUTES * 60)


def spoken_date(day: date) -> str:
    names = ("الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد")
    months = ("يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر")
    return f"{names[day.weekday()]} {day.day} {months[day.month - 1]} {day.year}"


def clean_id(text: str) -> str:
    """Mask long digit runs (IDs, IBANs, phone numbers) before anything is stored."""
    return re.sub(r"(?<!\d)(?:\d[\s-]?){9,}\d?(?!\d)", "[رقم محجوب]", text)
