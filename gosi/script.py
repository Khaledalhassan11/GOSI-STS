"""Recognise courtesies: the agent's sign-off, which ends a call, and the caller's thanks."""

from __future__ import annotations

import re

from gosi import config, knowledge


def normalise(text: str) -> str:
    """Fold the spelling variations of Arabic, so a match does not hang on a hamza."""
    text = (text or "").strip().casefold()
    text = re.sub(r"[ً-ْـ]", "", text)          # diacritics, tatweel
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    # Punctuation, question marks included, becomes a space: "نعم؟" has to
    # match the same pattern as "نعم".
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _farewell_markers() -> tuple[str, ...]:
    markers = ["في امان الله", "مع السلامه"]
    scripted = normalise(config.FAREWELL)
    if scripted:
        markers.append(scripted)
    return tuple(m for m in markers if m)


def is_farewell(text: str) -> bool:
    """True when the agent's reply signs the call off.

    The prompt asks for the scripted farewell verbatim; the two everyday
    sign-offs are accepted as well, because a model that paraphrases should
    still end the call rather than leave the line open.
    """
    folded = normalise(text)
    if not folded:
        return False
    return any(marker in folded for marker in _farewell_markers())


def asks_question(text: str) -> bool:
    return "؟" in (text or "") or "?" in (text or "")


def without_farewell(text: str) -> str:
    """`text` less any sign-off sentence in it.

    The model likes to end an ordinary answer with the farewell, which would
    hang up on a caller who is still talking. Matched by its opening words
    too, because the text arrives in pieces and may be cut inside it.
    """
    opening = " ".join(normalise(config.FAREWELL).split()[:2])
    sentences = re.findall(r"(?:[^.؟?!]|[.](?=\S))+[.؟?!]*\s*", text)
    return "".join(
        s for s in sentences
        if not is_farewell(s) and not (opening and normalise(s).startswith(opening))
    ).strip()


_COURTESY = re.compile(
    r"(?:^|\s)(?:شكرا|مشكور|مشكوره|جزيلا|لك|لكم|مع السلامه|السلام عليكم|في امان الله|الله يحفظك|الله يعافيك|يعطيك العافيه"
    r"|ممتاز|رائع|جميل|حلو|كويس|عظيم|الله يسعدك|الله يوفقك|بيض الله وجهك|طيب|تمام|زين|ماشي|اوكي|اوك|اوكيه|يلا|حسنا|ابد|سلمت|سلمتي|كفيت|ووفيت|كفيتي|ووفيتي"
    r"|ما قصرت|ما قصرتي|باي|خلاص|لا|بس|كذا|ما عندي شي ثاني|هذا كل شي|جزاك الله خير|تسلم|تسلمين)(?=\s|$)"
)


# On their own these answer what the agent just asked.
_ANSWERS = {"لا", "ممتاز", "رائع", "جميل", "حلو", "كويس", "عظيم", "طيب", "تمام", "زين", "ماشي", "اوكي", "اوك", "اوكيه", "حسنا", "يلا"}


def is_courtesy(text: str) -> bool:
    """True for thanks and goodbyes with no question in them. A bare "لا" is an answer, not one of these."""
    folded = normalise(text)
    return bool(folded) and folded not in _ANSWERS and not asks_for_more(text) and not _COURTESY.sub("", _COURTESY.sub("", folded)).strip()


_LEAVING = re.compile(r"مع السلامه|في امان الله|باي|خلاص|ما عندي شي ثاني|هذا كل شي|^لا(?=\s)")
_THANKS = re.compile(r"شكرا|مشكور|العافيه|يعافيك|يحفظك|يسعدك|يوفقك|بيض الله|ما قصرت|تسلم|جزاك")
_OFFERS_MORE = re.compile(r"شي(?:ء|يا)? (?:ثاني|اخر)|استفسار اخر|خدمه اخري")
_NO = re.compile(r"لا(?: لا| ابد| سلامتك| ولا شي| ما ابي(?: شي)?| ما احتاج(?: شي)?)?")


_GENERAL = re.compile(r"خدمات|خدماتكم|خدماتك|تقدم(?:ون|و|ونه|ونها|ها|ه|ي)?|تسوون|تسوي|تسوونه|تساعد(?:ني|نا|وني|ونا|ون)?|تفيد(?:ني|نا|وني|ونا)?")
_AROUND = re.compile(
    r"مرحبا|هلا|اهلا|السلام|عليكم|طيب|ابي|ابغي|اعرف|ممكن|لو|سمحت|سمحتي|قول|قولي|قل|لي|لنا|علمني|علميني|عطني|عطيني|اعطني|اذكر|ما|ماهي|هي|هو|وش|ويش|ايش|شنو|كيف|بايش|بوش|في|ايه"
    r"|انواع|نوع|كل|جميع|اهم|الخدمات|الخدمه|اللي|الي|التي|تقدر|تقدرون|تقدرين|انت|انتم|انتو|فيه|عندكم|عندك|لديكم|لكم|الموجوده|المتوفره|المتاحه|متاحه|التامينات|الاجتماعيه|الموسسه|العامه|للتامينات|بالضبط|و"
)


def asks_what_we_offer(text: str) -> bool:
    """True for "وش الخدمات اللي تقدمونها؟" and its like, which name no subject.

    Searching for one finds whichever pages happen to say "خدمة" most, and the
    answer then passes a few of them off as everything there is.
    """
    words = normalise(text).split()
    general = [w for w in words if _GENERAL.fullmatch(w.removeprefix("ال"))]
    return bool(general) and all(_GENERAL.fullmatch(w.removeprefix("ال")) or _AROUND.fullmatch(w) for w in words)


_DETAIL = re.compile(
    r"بالتفصيل|بتفصيل|تفصيل|التفاصيل|تفاصيل|فصل(?:ي)? لي|اشرح(?:ي|يها|ها|ه)?|تشرح(?:ي|ين|ها|ه)?|شرح|وضح(?:ي)?(?: لي)? اكثر|توسع|خطوه (?:ب)?خطوه"
    r"|(?:معلومات|كلمني|كلميني|قول لي|قولي لي|عطني|عطيني|علمني) اكثر|اكثر عن|كل (?:الشروط|الخطوات|الاوراق|المستندات|المعلومات)|كل شي عن|بالكامل"
)
_NOT_DETAIL = re.compile(r"ما فهمت|مو فاهم|ما استوعبت|مو واضح|بسط|باختصار|مختصر|بدون|بلا تفاصيل|ما ابي|ما ابغي|ما احتاج")


def wants_detail(text: str) -> bool:
    """True for "بالتفصيل" or "اشرح لي أكثر", but not for "ما فهمت، اشرح", which wants it simpler."""
    folded = normalise(text)
    return bool(_DETAIL.search(folded)) and not _NOT_DETAIL.search(folded)


def without_detail(text: str) -> str:
    """What is left to look up once "أبي التفاصيل" and its like are taken out."""
    return re.sub(r"\b(?:اكثر|زياده|كلها|كله)\b", " ", _DETAIL.sub(" ", normalise(text))).strip()


_MORE = re.compile(
    r"(?:(?:طيب|يعني|و|بس) )*(?:بس|كذا|(?:هذا|هذي|هذه|هاذي) (?:كل شي|كل شيء|كلها|كل الخدمات|كل اللي عندكم|اللي عندكم|بس)|بس (?:هذي|هذا|هذه|كذا)(?: الخدمات)?"
    r"|(?:في|فيه|عندكم|وش|ايش)? ?(?:غيرها|غيره|غير كذا|غير هذا|غير هذي|بعد|شي ثاني|شيء اخر|شي غيره|خدمات ثانيه|خدمات اخري))"
)


def asks_for_more(text: str) -> bool:
    """True for "هذا كل شي؟" or "غيرها؟": a question, where the same words said flatly are a goodbye."""
    return asks_question(text) and bool(_MORE.fullmatch(normalise(text)))


def courtesy(text: str, last_answer: str = "") -> str:
    """"bye", "thanks", or "" for anything that needs an answer.

    Settled here rather than by the model, which would hang up on "شكراً" one
    time and keep a caller who said "مع السلامة" the next.
    """
    folded = normalise(text)
    offered = bool(_OFFERS_MORE.search(normalise(last_question(last_answer))))
    if offered and _NO.fullmatch(folded):
        return "bye"
    if not is_courtesy(text):
        return ""
    if _LEAVING.search(folded):
        return "bye"
    if _THANKS.search(folded):
        return "bye" if offered else "thanks"
    return ""


_WAIT = re.compile(
    r"(?:(?:طيب|بس|لا|ايه|اي|ممكن|لو سمحت|لو سمحتي|معليش) )*(?:لحظه|لحظات|ثانيه|ثواني|دقيقه|دقايق|انتظر(?:ني|يني|ي)?|اصبر|استني|خلك معي|خليك معي)"
    r"(?: (?:لحظه|ثانيه|دقيقه|بس|وحده|واحده|من فضلك|لو سمحت|لو سمحتي|شوي|شويه|معي|علي|طيب))*"
)


def asks_to_wait(text: str) -> bool:
    """ "لحظة", "ثانية بس": nothing to answer, only a line to keep open."""
    return bool(_WAIT.fullmatch(normalise(text)))


_SAID_BEFORE = re.compile(
    r"(?:وش|ايش|شو|كم|ماذا|متي|وين) (?:هو |هي )?(?:اللي |الي )?(?:انت |انتي )?(?:قلتلي|قلتيلي|قلته|قلتي|قلت|ذكرته|ذكرتي|ذكرت)(?: لي)?\b"
    r"|\b(?:قلت|قلتي|قلتلي) (?:لي )?(?:كم|وش|ايش)\b|\bذكر(?:ني|يني) (?:ب|كم|وش|ايش)"
)
_FIRST = re.compile(r"(?:في|ب) ?(?:ال)?بدايه|اول (?:المكالمه|شي|مره)|في الاول|بالاول")
_WHEN_SAID = re.compile(rf"{_FIRST.pattern}|(?:من |قبل )(?:شوي|شويه|قليل|لحظات)|قبل|عن|طيب|لو سمحت|\b(?:هو|هي|كان|كانت)\b")


def recalled(text: str, history: list[dict]) -> str | None:
    """What the caller was told about the thing in "وش قلت لي عن سن التقاعد؟", word for word.

    Not left to the model: asked for an age it had given eleven turns before, it
    worked out another. "" when the call holds no such answer; None for any other question.
    """
    folded = normalise(text)
    if len(folded.split()) > 14 or not _SAID_BEFORE.search(folded):
        return None
    wanted = set(knowledge.tokens(_WHEN_SAID.sub(" ", _SAID_BEFORE.sub(" ", folded))))
    if not wanted:
        return None

    def names(word: str, said: str) -> bool:  # "سن تقاعدك" for "سن التقاعد", but not "سنة" for "سن"
        ending = "(?:ت?(?:ك|كم|ي|ه|ها|هم))?" if len(word) > 2 else "(?:ك|كم|ي)?"
        return bool(re.search(rf"\b[وف]?[بل]?(?:ال|ل)?{re.escape(word)}{ending}\b", said))

    told, asked = [], ""
    for message in history:
        if message["role"] == "user":
            asked = message["content"]
        elif _SAID_BEFORE.search(normalise(asked)) is None:
            said = normalise(message["content"])
            if any(names(w, said) for w in wanted) and all(names(w, f"{normalise(asked)} {said}") for w in wanted):
                told.append(message["content"])
    if not told:
        return ""
    answer = told[0] if _FIRST.search(folded) else told[-1]
    question = last_question(answer)
    return answer[: answer.rindex(question)].strip() or answer if question and question in answer else answer


_STOPS_SHORT = re.compile(
    r"(?:^|\s)(?:عن|في|من|علي|الي|مع|لو|اذا|هل|او|ان|اني|عشان|علشان|اللي|بخصوص|بالنسبه|بالنسبه ل|و)$"
    r"|(?:^|\s)(?:ابي|ابغي|ابغا|ودي|بغيت|حاب|حابه|ممكن) (?:اعرف|اسال|استفسر|اسالك|اسالكم)$"
)


def stops_short(text: str) -> bool:
    """ "أبي أعرف عن": more is coming, so the caller is given longer to say it."""
    return not text.rstrip().endswith(("؟", "?")) and bool(_STOPS_SHORT.search(normalise(text)))


_EARLY = re.compile(r"مبكر|بدري|قبل السن")
_NOT_HOW_LONG = re.compile(r"معاش|راتب|رواتب|كم (?:يطلع|يعط|اخذ|يصرف|يجي)|كيف|طريقه|اوراق|مستند|عسكر|ضم|ساند|زوج|ابوي|اخوي|اختي|ولدي")


def asks_how_long_to_early_retirement(text: str, topic: str = "") -> bool:
    """ "خدمتي 20 سنة، متى أتقاعد مبكر؟", or the years given in answer to that; not what it pays or how to apply."""
    folded = re.sub(r"(?<!كم )معاش (?:ال)?(?:تقاعد (?:ال)?)?(?=مبكر)", "تقاعد ", normalise(text))  # "early pension" is its name, not a question about the sum
    return bool(_EARLY.search(f"{folded} {normalise(topic)}")) and not _NOT_HOW_LONG.search(folded)


def asked_for_years(last_answer: str) -> str:
    """Whether the reply ended by asking for years of contributions: "then" (on 3 July 2024), "now", or ""."""
    question = normalise(last_question(last_answer))
    if not re.search(r"كم", question) or not re.search(r"مده|مدتك|خدمتك|اشتراكك|سنه|سنوات", question):
        return ""
    return "then" if re.search(r"كانت|كان|وقتها|2024|ذلك|هذاك|حينها", question) else "now"


_WHEN_DO_I_RETIRE = re.compile(r"متي.{0,25}(?:اتقاعد|التقاعد|تقاعدي)|سن تقاعدي|سن التقاعد.{0,12}(?:لي|عندي|حقي)")
_ABOUT_RETIREMENT_AGE = re.compile(r"سن التقاعد|سن تقاعد|متي.{0,25}تقاعد")
_MORE_THAN_AGE = re.compile(r"مبكر|بدري|عسكر|ضابط|جندي|خدمت|خدمه|مدتي|مده|اشتراك|معاش|راتب|عجز|زوج|ابوي|ابوه|والد|امي|اخوي|اختي|ولدي|ابني|بنتي")


def asks_own_retirement_age(text: str, topic: str = "") -> bool:
    """ "متى أتقاعد؟" from a caller, or their age given in answer to that; not when more than age decides it."""
    folded = normalise(text)
    if _MORE_THAN_AGE.search(folded):
        return False
    if _WHEN_DO_I_RETIRE.search(folded):
        return True
    # With their age in the sentence "متى تقاعد" is enough: transcripts lose the alef of "أتقاعد".
    return bool(re.search("عمري|مواليد", folded) and _ABOUT_RETIREMENT_AGE.search(f"{folded} {normalise(topic)}"))


def last_question(text: str) -> str:
    """The question a reply ends on, so that a bare "نعم" can be looked up."""
    questions = re.findall(r"[^.؟?!]+(?=[؟?])", text or "")
    return questions[-1].strip() if questions else ""


_YES = re.compile(r"(?:اي|ايه|ايوه|نعم|اكيد|طيب|تمام|اوكي|ياليت|يا ليت|كمل|كملي|اشرح|اشرحي|وضح|وضحي|ابي|لو سمحت|لو سمحتي|من فضلك|\s)+")


def is_yes(utterance: str) -> bool:
    return bool(_YES.fullmatch(normalise(utterance)))


def offers_the_rest(offer: str) -> bool:
    """True if what the agent offered was to go on, or to go into detail."""
    return bool(re.search(r"الباقي|باقي|تفاصيل|تفصيل|اشرح|اكمل", normalise(offer)))


def topic(utterance: str, last_asked: str, last_answer: str) -> str:
    """What a short reply is about: the caller's last question, and for a bare yes the agent's offer too.

    Only for a bare yes. A clarifying question lists every option ("الخاص أو
    المدني أو العسكري؟"), which would drown the one the caller just picked.
    """
    if is_yes(utterance) or asks_for_more(utterance):
        return f"{last_asked} {last_question(last_answer)}".strip()
    return last_asked
