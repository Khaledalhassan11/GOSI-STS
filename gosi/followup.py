"""Recognise conversational repair turns.

"ما سمعتك، عيد" is not a new question; it is a request to hear the last
answer again. Searching for it would derail the call, while replaying the
previous line costs nothing and is instant.

Only two kinds are recognised. Short words like "تمام" and "أيوه" answer
whatever the agent just asked, so they go to the model.
"""

from __future__ import annotations

import re

# Asking for the same line again. The short verbs are anchored to the start
# of a word: "عيد" on its own is a request, inside "سعيد" or "بعيد" it is
# not, and "عيد الفطر" is a holiday.
_REPEAT = (
    r"(?:^|\s)عيد(?!\s*(?:الفطر|الاضحي|الأضحى|الاضحى|مبارك|سعيد))",
    r"(?:^|\s)أعد", r"(?:^|\s)اعد", r"إعادة", r"(?:^|\s)كرر", r"كررها",
    r"كمان مرة", r"مرة ثانية", r"مرة تانية", r"مرة أخرى", r"ثاني مرة", r"(?:^|\s)تاني(?:\s|$)",
    r"ما سمعت", r"ماسمعت", r"ما سمعتك", r"لم أسمع", r"وش قلت", r"ايش قلت",
    r"إيش قلت", r"ما وصلني", r"انقطع", r"الصوت مو واضح", r"الصوت مقطع",
    r"ارجع\s*(?:قول|كرر)", r"(?:^|\s)قولها", r"(?:^|\s)عاود",
)

# Understood the words, wants it in plainer terms.
_CLARIFY = (
    r"ما فهمت", r"مافهمت", r"لم أفهم", r"مو فاهم", r"مش فاهم", r"مو واضح",
    r"مش واضح", r"غير واضح", r"وضح", r"وضّح", r"بسط", r"بسّط", r"اشرح",
    r"تشرح", r"صعب", r"ما استوعبت", r"يعني إيش", r"يعني ايش", r"قصدك",
)

# If the turn names something the call is actually about, it is a question
# even when phrased as "ما فهمت شروط ساند": the model should take it.
_DOMAIN = (
    r"تقاعد", r"معاش", r"ساند", r"تعطل", r"اشتراك", r"مشترك", r"تأمين", r"تامين", r"أموم", r"اموم", r"إصاب", r"اصاب",
    r"تعويض", r"منشأ", r"منشا", r"صاحب", r"غرام", r"وريث", r"ورث", r"عائل", r"أجر", r"اجر", r"راتب", r"نسب", r"مدة", r"مده",
    r"ضم", r"تسجيل", r"أسجل", r"اسجل", r"شهاد", r"شكو", r"فرع", r"نظام", r"خدم", r"تقدير", r"موعد", r"صرف", r"ريال", r"حساب",
    r"عجز", r"لجن", r"مستند", r"شرط", r"شروط", r"تطبيق", r"موقع", r"رقم",
)

_MAX_REPAIR_WORDS = 10


def _hits(patterns: tuple[str, ...], text: str) -> bool:
    return any(re.search(p, text) for p in patterns)


def classify(text: str) -> str | None:
    """Return "repeat", "clarify", or None for a turn the model should answer."""
    stripped = text.strip()
    if not stripped:
        return None

    # A long turn is carrying new content even if it opens with "ما فهمت".
    if len(stripped.split()) > _MAX_REPAIR_WORDS:
        return None

    # Naming a real topic makes it a question, not a repair.
    if _hits(_DOMAIN, stripped):
        return None

    if _hits(_REPEAT, stripped):
        return "repeat"
    if _hits(_CLARIFY, stripped):
        return "clarify"
    return None
