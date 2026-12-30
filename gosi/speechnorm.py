"""Turn written Arabic into text a speech synthesiser reads correctly.

The model is handed digits, Latin domains and acronyms exactly as they appear
on GOSI's pages, and reads some of them badly: "199044" becomes a quantity,
"gosi.gov.sa" is unintelligible, "SAR" is guessed at. None of that is fixable
by prompting; the reliable place to solve it is between the text and the
synthesiser, where the rules are deterministic.

Applied to everything sent for synthesis, so the on-screen transcript keeps
the readable digits while the audio gets spoken words.
"""

from __future__ import annotations

import re

# ── Arabic cardinals ─────────────────────────────────────────────────────

_ONES = ["", "واحد", "اثنان", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة"]
_TEENS = [
    "عشرة", "أحد عشر", "اثنا عشر", "ثلاثة عشر", "أربعة عشر",
    "خمسة عشر", "ستة عشر", "سبعة عشر", "ثمانية عشر", "تسعة عشر",
]
_TENS = ["", "", "عشرون", "ثلاثون", "أربعون", "خمسون", "ستون", "سبعون", "ثمانون", "تسعون"]
_HUNDREDS = [
    "", "مئة", "مئتان", "ثلاثمئة", "أربعمئة",
    "خمسمئة", "ستمئة", "سبعمئة", "ثمانمئة", "تسعمئة",
]

_LETTERS = {
    "a": "إيه", "b": "بي", "c": "سي", "d": "دي", "e": "إي", "f": "إف",
    "g": "جي", "h": "إتش", "i": "آي", "j": "جيه", "k": "كيه", "l": "إل",
    "m": "إم", "n": "إن", "o": "أو", "p": "بي", "q": "كيو", "r": "آر",
    "s": "إس", "t": "تي", "u": "يو", "v": "في", "w": "دبليو", "x": "إكس",
    "y": "واي", "z": "زد",
}

# Words for the parts of a web address, so a domain reads as speech.
_DOMAIN_WORDS = {
    "gosi": "قوسي", "gov": "قوف", "sa": "إس إيه", "com": "كوم",
    "org": "أورغ", "net": "نت", "www": "دبليو دبليو دبليو", "edu": "إي دي يو",
    "sadad": "سداد", "absher": "أبشر", "whatsapp": "واتساب", "ameen": "أمين",
}

_ACRONYMS = {
    "GOSI": "قوسي", "SAR": "ريال", "SMS": "إس إم إس", "OTP": "أو تي بي",
    "PDF": "بي دي إف", "IBAN": "آيبان", "API": "إيه بي آي", "VAT": "في إيه تي",
}

# Numbers read digit by digit rather than as a quantity. The unified
# customer-service line is the one the agent actually says.
_SHORT_CODES = ("199044",)
_SHORT_CODE = re.compile(rf"(?<!\d)(?:{'|'.join(_SHORT_CODES)})(?!\d)")

_ARABIC_INDIC_DIGITS = {ord("٠") + i: ord("0") + i for i in range(10)}
_ARABIC_INDIC_DIGITS.update({ord("۰") + i: ord("0") + i for i in range(10)})


def _under_hundred(n: int) -> str:
    if n < 10:
        return _ONES[n]
    if n < 20:
        return _TEENS[n - 10]
    tens, ones = divmod(n, 10)
    if ones == 0:
        return _TENS[tens]
    # Arabic says the unit first: "خمسة وعشرون".
    return f"{_ONES[ones]} و{_TENS[tens]}"


def _under_thousand(n: int) -> str:
    hundreds, rest = divmod(n, 100)
    parts = []
    if hundreds:
        parts.append(_HUNDREDS[hundreds])
    if rest:
        parts.append(_under_hundred(rest))
    return " و".join(parts)


def _scale(n: int, one: str, two: str, few: str, many: str) -> str:
    """Arabic pluralises by count: 1, 2, 3-10, then 11+."""
    if n == 1:
        return one
    if n == 2:
        return two
    if 3 <= n <= 10:
        return f"{_under_thousand(n)} {few}"
    return f"{_under_thousand(n)} {many}"


def number_to_words(n: int) -> str:
    if n == 0:
        return "صفر"
    if n < 0:
        return f"سالب {number_to_words(-n)}"

    parts: list[str] = []
    for divisor, forms in (
        (1_000_000_000, ("مليار", "ملياران", "مليارات", "مليار")),
        (1_000_000, ("مليون", "مليونان", "ملايين", "مليون")),
        (1_000, ("ألف", "ألفان", "آلاف", "ألف")),
    ):
        count, n = divmod(n, divisor)
        if count:
            parts.append(_scale(count, *forms))
    if n:
        parts.append(_under_thousand(n))
    return " و".join(parts)


def _digits_one_by_one(text: str) -> str:
    return " ".join(_ONES[int(d)] if d != "0" else "صفر" for d in text if d.isdigit())


# ── Patterns ─────────────────────────────────────────────────────────────

_DOMAIN = re.compile(r"\b((?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})\b")
_EMAILISH = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+")
# Digit runs are bounded by "not another digit" rather than \b: Arabic glues
# its one-letter prefixes onto numbers ("و57 هللة", "بـ599 ريال"), and a
# letter next to a digit is not a word boundary, so \b would skip them.
_PHONE = re.compile(r"\+\d[\d\s-]{6,}\d|(?<!\d)\d{7,}(?!\d)")
_THOUSANDS = re.compile(r"(?<![\d.,])\d{1,3}(?:[.,٬]\d{3})+(?![\d])")
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
# "8 ص" is an hour; "2024م" is a year, so only 1 to 12 counts.
_HOUR = re.compile(r"(?<![\d.])(1[0-2]|[1-9])\s*([صم])(?!\w)")
# "21-26" is a span; "3-7-2024" is a date and is left alone.
_RANGE = re.compile(r"(?<![\d.\-‑–])(\d{1,3}|\d{1,2} (?:صباحاً|مساءً))\s*[-‑–]\s*(?=\d{1,3}(?![\d\-‑–]))")
_ACRONYM = re.compile(r"\b[A-Z]{2,6}\b")
_LATIN_WORD = re.compile(r"\b[A-Za-z]{2,}\b")
# "375 الف" is 375 *thousand*; "40000 ألف" is 40,000 written loosely, where
# the word is redundant. The number's own size tells them apart.
# The riyal in its written abbreviations, expanded before any number rule
# runs so "1,250.14 ر.س" is read as an amount rather than a decimal.
_RIYAL_ABBREV = re.compile(r"ر\s?[.٫]?\s?س(?![\w])|\bSAR\b|ريالاً|ريالا(?![\w])")
# An amount with a fractional part in riyals is riyals and halalas, which is
# how a person reads "1252.14 ريال" aloud.


def _spell_label(label: str) -> str:
    lowered = label.lower()
    if lowered in _DOMAIN_WORDS:
        return _DOMAIN_WORDS[lowered]
    if lowered.isdigit():
        return number_to_words(int(lowered))
    return " ".join(_LETTERS.get(ch, ch) for ch in lowered if ch.isalnum())


def _say_domain(match: re.Match) -> str:
    labels = match.group(1).split(".")
    return " دوت ".join(_spell_label(part) for part in labels)


def normalize(text: str) -> str:
    """Rewrite `text` so the synthesiser pronounces it correctly.

    Wittify turns quantities, dates and currency into spoken Najdi itself, so
    those are only tidied here. What it cannot know is that 199044 is a phone
    number, that gosi.gov.sa is an address, or how GOSI says its own name.
    """
    if not text:
        return text
    text = text.translate(_ARABIC_INDIC_DIGITS)
    text = _RIYAL_ABBREV.sub("ريال", text)
    text = _EMAILISH.sub(lambda m: _say_domain_email(m.group(0)), text)
    text = _DOMAIN.sub(_say_domain, text)
    # A number written with thousands separators is one quantity, not a decimal.
    text = _THOUSANDS.sub(lambda m: re.sub(r"[.,٬]", "", m.group(0)), text)
    text = _HOUR.sub(lambda m: f"{m.group(1)} {'صباحاً' if m.group(2) == 'ص' else 'مساءً'}", text)
    text = _RANGE.sub(r"\1 إلى ", text)
    text = _PERCENT.sub(r"\1 بالمئة", text)
    text = _PHONE.sub(lambda m: _digits_one_by_one(m.group(0)), text)
    text = _SHORT_CODE.sub(lambda m: _digits_one_by_one(m.group(0)), text)
    text = _ACRONYM.sub(lambda m: _ACRONYMS.get(m.group(0), _spell_label(m.group(0))), text)
    text = _LATIN_WORD.sub(lambda m: _spell_latin_word(m.group(0)), text)
    text = re.sub(r"(?<=\d)\s*هـ?(?![\w])", " هجري", text)
    text = re.sub(r"(?<!\d)\+(?!\d)", " ", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _spell_latin_word(word: str) -> str:
    lowered = word.lower()
    if lowered in _DOMAIN_WORDS:
        return _DOMAIN_WORDS[lowered]
    if word.upper() in _ACRONYMS:
        return _ACRONYMS[word.upper()]
    return " ".join(_LETTERS.get(ch, ch) for ch in lowered)


def _say_domain_email(raw: str) -> str:
    local, _, domain = raw.partition("@")
    said_domain = " دوت ".join(_spell_label(p) for p in domain.split("."))
    return f"{_spell_label(local)} آت {said_domain}"
