"""Search over GOSI's published content.

BM25 with light Arabic stemming, in numpy. No embedding model and no key: a
search takes about a millisecond, so it costs a live call nothing, and what it
finds can be explained. Callers speak dialect while the site is written in
formal Arabic, so the query is widened with the official word for what people
actually say ("ينزل الراتب" -> صرف المعاش).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from gosi import config
from gosi.build_kb import REST

logger = logging.getLogger(__name__)

_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})
_STOP = set("""في من علي عن الي ما هي هو هل كيف كم متي اين وين لماذا ليش اللي الي عشان اقدر يتم تم او ان كان كانت مع بعد قبل عند لدي هذا هذه
ذلك التي الذي لو سمحت ممكن ابي ابغي ودي حاب اعرف استفسار سوال بخصوص بالنسبه انا عندي هناك يوجد ايش وش شنو كذا يا اخي لي له لها لك علي قد كل اي
ثم حيث كما لا لم لن ليس مو مب مش طيب السلام عليكم ورحمه الله نعم ايه اسال سؤالي عندكم انتم احد شي شيء بس فيه فيها منه منها تكون يكون اذا وقت""".split())
_PREFIX = re.compile(r"^(?:وال|بال|فال|كال|ولل|لل|ال)(?=\w{3})")
_CONJ = re.compile(r"^[وفبلك](?=ال\w{3})")
_SUFFIX = re.compile(r"(?:يات|ات|ون|ين|ان|تين|يه|ها|هم|هن|كم|نا|ه|ي)$")

# One word in several shapes: "كيف يحسب", "طريقة الحساب" and "آلية احتساب" ask the same thing.
_SAME = {
    form: word
    for word, forms in {
        "احتساب": "يحسب تحسب يحتسب تحتسب حساب احتساب محسوب حسابها حسابه احسب ينحسب يحسبون",
        "مقدار": "مقدار مقدر مبلغ مبالغ قيمه يبلغ تبلغ يقدر تقدير",
        "ايقاف": "ايقاف يوقف توقف يتوقف تتوقف وقف يقطع ينقطع ينتهي انتهاء",
        "مستند": "مستندات المستندات وثائق الوثائق اوراق الاوراق",
        "مده": "مده مدد المده المدد فتره الفتره",
        "تسجيل": "تسجيل يسجل تسجل سجل اسجل",
        "استبعاد": "استبعاد يستبعد استبعد",
        "عوده": "عوده عاد يعود عودته عاده",
        "زواج": "زواج زواجها زواجه تزوجت تزوج متزوجه الزواج",
        "سجين": "سجين السجين سجن السجن مسجون المسجون",
        "ابن": "ابن الابن ابناء الابناء ولد اولاد الاولاد",
        "بنت": "بنت البنت بنات البنات ابنه الابنه",
        "راتب": "راتب الراتب رواتب الرواتب اجر الاجر اجور الاجور",
        "اصابه": "اصابه الاصابه اصابات الاصابات المصاب مصاب",
    }.items()
    for form in forms.split()
}

# What callers say -> the words GOSI writes. Folded spelling on both sides.
_SAYS = (
    (r"راتب التقاعد|رواتب المتقاعدين|راتب المتقاعد|ينزل الراتب|ينزل المعاش|ينزل معاش|ينزل راتب|نزول الراتب|نزول المعاش|موعد الراتب|رواتب التقاعد", "موعد صرف المعاشات التقاعدية يوم الأول من كل شهر ميلادي"),
    (r"[فوحت]صلوني من|فصلوني|انفصلت|طردوني|فقدت وظيفتي|بدون وظيفه|عاطل|تركت الشغل|طلعت من الشغل|طلعت من العمل|خسرت وظيفتي|بلا عمل", "التعطل عن العمل ساند تعويض شروط"),
    (r"اتقاعد بدري|التقاعد بدري|تقاعد بدري|اطلع تقاعد مبكر", "التقاعد المبكر شروط مدة الاشتراك"),
    (r"يخصمون|الخصم|ينخصم|نسبه الخصم|يقتطعون|نسبه الاشتراك|نسب الاشتراك|كم اشتراك|كم ادفع", "فروع الاشتراك نسبة الاشتراك في كل فرع حصة المشترك صاحب العمل آلية تطبيق الزيادة التدريجية في نسب اشتراكات فرع المعاشات"),
    (r"النظام الجديد|النظام القديم|النظام السابق|بين النظامين", "أهم ملامح نظام التأمينات الاجتماعية الجديد المشمولين"),
    (r"ما سجل|مو مسجل|غير مسجل|ماني مسجل|رافض يسجل|لم يسجل", "إضافة مدة اشتراك بأثر رجعي لم يسجلها صاحب العمل"),
    (r"اصابه|انصبت|طحت|حادث في العمل|حادث بالعمل", "إصابة عمل الأخطار المهنية إبلاغ"),
    (r"ولاده|حامل|حمل|وضعت|اجازه الامومه|امومه", "تعويض الأمومة"),
    (r"اجنبي|غير سعودي|وافد|مقيم", "التغطية التأمينية للمشترك غير السعودي الأخطار المهنية"),
    (r"ارمله|عيالها|عياله|ايتام|نصيب|توزيع المعاش", "طريقة توزيع المعاش بين ورثة المشترك المستحقين أفراد العائلة"),
    (r"علاجي|علاج المصاب|مصاريف العلاج", "العناية الطبية التي تقدمها المؤسسة للمصاب"),
    (r"(?:توفي|مات|وفاه).*(?:اوراق|مستند|مطلوب)|(?:اوراق|مستند|مطلوب).*(?:توفي|مات|وفاه)", "المستندات المطلوبة في حال وفاة صاحب المنفعة"),
    (r"توفي|مات|وفاه|المتوفي|ورث|ابوي الله يرحمه", "وفاة مشترك متقاعد الورثة أفراد العائلة معاش"),
    (r"سن التقاعد|كم عمر التقاعد|متي اتقاعد", "سن التقاعد النظامية الاستحقاق"),
    (r"رقم التامينات|اتصل عليكم|رقمكم|اتواصل|اكلم موظف|خدمه العملاء|دوامكم|ساعات العمل", "قنوات التواصل مركز الاتصال 199044 أوقات العمل"),
    (r"فرعكم|فروعكم|مكتبكم|اقرب فرع|عنوان", "فرع التأمينات الاجتماعية العنوان"),
    (r"غرامه|غرامات|متاخرات", "غرامة تأخير المنشأة إعفاء الغرامات"),
    (r"^(?!.*(?:حامل|ولد|ولاد|امومه)).*(?:زوجتي|زوجي|زوج)", "الزوج الزوجة أفراد العائلة"),
    (r"اشتكي|شكوي|شكوه", "الشكاوى تقديم شكوى سياسة التعامل مع الشكاوى"),
    (r"اسجل موظف|اضيف موظف|موظف جديد", "تسجيل مشترك صاحب العمل"),
    (r"اسجل المنشاه|افتح ملف|اسجل موسستي|اسجل شركتي", "تسجيل منشأة"),
    (r"(?:قفل|اقفل|سكر|اغلق|غلقت|اغلاق|شطب|صفي).{0,25}(?:محل|منشا|مكتب|شرك|موسس|نشاط|فرع|سجل)", "إنهاء نشاط المنشأة لدى التأمينات الاجتماعية"),
    (r"(?:صاحب (?:ال)?(?:منشا|شرك|عمل|مصنع|موسس|محل)|منشاتي|شركتي|مصنعي|موسستي|موظفيني|موظفيي|عمالي).*ساند|(?:برنامج|دعم) ساند", "مبادرة دعم أجور السعوديين العاملين في المنشآت طلب الدعم للمنشأة"),
    (r"طلقت|تطلقت|مطلقه|طلاق", "إيقاف المنفعة الزواج يعاد الاستحقاق بعد الطلاق"),
    (r"احسب|حاسبه|كم يطلع معاشي|كم راتبي التقاعدي", "حاسبة المعاش احتساب المعاش"),
    (r"شهاده راتب|تعريف بالراتب|تعريف بالمعاش", "شهادة بمقدار المعاش التعريف بالمعاش"),
    (r"الكويت|الامارات|البحرين|قطر|عمان|دول الخليج|الخليجيين", "مد الحماية التأمينية لمواطني دول مجلس التعاون الخليجي العاملين خارج دولهم"),
    (r"نظامين|القطاع العام والخاص|من الحكومه للخاص|ضم", "ضم المدد تبادل المنافع"),
    (r"دخلت الوظيفه جديد|اول وظيفه|توظفت جديد", "المشمولين نظام التأمينات الاجتماعية الجديد"),
)
_SAYS = tuple((re.compile(p), extra) for p, extra in _SAYS)
# Questions GOSI answers in one known place, by how that entry's title starts.
# Word overlap alone ranks its neighbours first, and those answer something else.
_LEADS = (
    (r"^(?!.*(?:ارمل|توفي|وفاه|مات)).*(?:حامل|ولاده|ولدت|امومه)", ("ما هو المقصود بتعويض الأمومة", "كيف يتم احتساب تعويض الأمومة", "ماهي شروط استحقاق تعويض الأمومة")),
    (r"فلوسي|اشتراكاتي (?:كلها|اللي)|استرد|استرجع", ("ماهي الحالات التي يحق للمشترك طلب صرف تعويض الدفعة الواحدة", "ما المقصود بالمكافأة/تعويض الدفعة الواحدة")),
    (r"متي.{0,30}(?:يبدا|بدا|يطبق|تطبيق|سريان|يسري|ينطبق).{0,30}(?:النظام الجديد|نظام التامينات الجديد|نظام التامينات الاجتماعيه الجديد)|(?:تاريخ|موعد) (?:بدء |بدا )?(?:سريان|تطبيق).{0,12}(?:النظام الجديد|نظام التامينات)", ("متى سيتم سريان نظام التأمينات الاجتماعية الجديد",)),
    (r"(?:متي|تاريخ).*(?:وافد|اجنبي|غير سعودي|غير السعودي)|(?:وافد|اجنبي|غير سعودي|غير السعودي).*(?:متي|تاريخ)", ("متى يعتبر العامل الغير سعودي",)),
    (r"(?:ساند|التعطل).*(?:عمري|عمره|عمرها|سن معين|العمر|\bسن\b)|(?:عمري|عمره|عمرها|سن معين).*(?:ساند|التعطل)", ("هل هناك سن معين لتطبيق نظام التعطل عن العمل",)),
    (r"(?:ضم|اضم|دمج|ادمج).*(?:رجعت|عدت|مره ثاني|اكثر من مره)|(?:رجعت|عدت|مره ثاني).*(?:ضم|اضم|دمج|ادمج)", ("هل يحق للمشترك أن يتنقل من نظام لآخر أكثر من مرة",)),
    (r"خدم المنازل|منزلي|شغاله|سواق|سائق|مستثن", ("ماهي الفئات المستثناة من الخضوع",)),
    (r"(?:اسجل|يسجل|تسجيل|استبعد|استبعاد).*(?:مهله|كم يوم|ايام|خلال كم|متي|اخر موعد)|(?:مهله|كم يوم|ايام|خلال كم|متي|اخر موعد).*(?:اسجل|يسجل|تسجيل|استبعد|استبعاد)", ("ما هي المهلة المحددة لصاحب العمل لتسجيل",)),
    (r"^(?!.*عسكري).*(?:تقاعد مبكر|التقاعد المبكر|بدري)", ("ما هي المدة المؤهلة لاستحقاق معاش التقاعد المبكر للمشتركين المشمولين",)),
    (r"(?:فرق|يختلف|اختلاف).*نظام|النظام (?:القديم|السابق) والجديد", ("ما هي أهم ملامح نظام التأمينات الاجتماعية الجديد",)),
    (r"سن التقاعد|عمر التقاعد|متي اتقاعد|متي اقدر اتقاعد", ("ما هي السن النظامية للاستحقاق والمدة المطلوبة للحصول على المعاش للمشتركين", "ما هي السن النظامية للاستحقاق في النظام الجديد")),
    (r"ساند.*(?:اقدم|التقديم|اسجل|اوراق|مستند)|(?:اقدم|التقديم|اسجل|اوراق|مستند).*ساند", ("ماهي البيانات المطلوبة لطلب صرف منفعة التعطل عن العمل",)),
    (r"(?:ساند|فصلوني|التعطل|عاطل).*(?:كم يطلع|كم يعط|كم المبلغ|كم مبلغ|مقدار|احتساب|يحسب|كم اخذ|كم بالشهر)|(?:كم يطلع|كم يعط|مقدار|احتساب|يحسب).*(?:ساند|التعطل)", ('كيف يتم احتساب منفعة التعطل عن العمل',)),
    (r"فصل|طرد|[وحت]صلوني من|استقل|استقال|شروط.*ساند|ساند.*شروط|تعويض.*ساند|ساند.*تعويض|استحق.*ساند|(?:لي|يعطوني|يجيني) ساند", ('ما هي شروط استحقاق منفعة التعطل عن العمل', "ما هي أسباب الاستبعاد المؤهلة")),
    (r"(?:كيف|ابي|ابغي|ودي|طريقه|خطوات).*(?:اسجل|نسجل|تسجيل|اضيف).{0,12}(?:موظف|عامل|عمال)", ("تسجيل مشترك",)),
    (r"ارمله|عيالها|عياله|نصيب|توزيع المعاش|يتوزع", ("ما مقدر نصيب أفراد العائلة من المعاش", "ما هي طريقة توزيع المعاش بين ورثة المشترك")),
    (r"(?:توفي|مات|وفاه).*(?:اوراق|مستند|مطلوب)|(?:اوراق|مستند|مطلوب).*(?:توفي|مات|وفاه)", ("ماهي المستندات المطلوبة في حال وفاة صاحب المنفعة", "ماهي المستندات اللازمة لصرف مستحقات معاش الورثة")),
)
_LEADS = tuple((re.compile(p), titles) for p, titles in _LEADS)
# The same, for what GOSI states only inside the law: found by a phrase of its text.
_PENSION_SUM = r"^(?!.*(?:مدني|عسكري|عجز|اعتباري|ضم )).*(?:(?:ينحسب|يحسب|احتساب|حساب|معادله).*(?:المعاش|معاش التقاعد|معاشي)|(?:المعاش|معاش التقاعد|معاشي).*(?:ينحسب|يحسب|احتساب|معادله))"
_LEAD_TEXTS = (
    (r"غرام.*(?:تاخير|تاخر|كم|نسب|مقدار)|(?:كم|نسب|مقدار).*غرام", ("فعلى صاحب العمل دفع غرامة تأخير قدرها", "صاحب العمل أو المشترك -بصورة اختيارية- بدفع مبالغ الاشتراكات خلال المهلة")),
    (r"^(?!.*مجلس).*(?:مين|منو|من هو|اسم).*(?:رييس|محافظ|مدير|مسوول)", ("معالي محافظ المؤسسة العامة للتأمينات الاجتماعية الأستاذ",)),
    (r"^(?!.*(?:مدني|عسكري|حكوم)).*(?:معاش.*(?:اشتغل|اشتغلت|اعمل|ارجع|عوده|العمل|وظيف)|(?:اشتغل|اشتغلت|اعمل|ارجع|عوده|وظيف).*(?:معاش|متقاعد)|متقاعد.*(?:اشتغل|اتوظف|وظيف))", ("إلا إذا كانت عودته بعد بلوغه سن الستين", "يحق له الجمع بين أجره أو راتبه وما يعادل 50%")),
    (r"تطبيق.*(?:جوال|ايفون|اندرويد|احمل|تحميل|عندكم)|(?:احمل|تحميل|حمل|عندكم|لكم).*تطبيق", ("يأتي التطبيق الرسمي للمؤسسة",)),
    (r"ميزاني|(?:كم|اجمالي|مجموع).*(?:صرفت|مصروف|انفق|انفاق).*(?:التامينات|الموسسه|20\d\d)|مصروفات (?:التامينات|الموسسه)", ("مجموع مصروفات المؤسسة المنشورة",)),
    (_PENSION_SUM, ("يحتسب المعاش في نظام التأمينات الجديد بضرب", "يحسب معاش التقاعد بضرب جزء من أربعين")),
    (r"بدلات.*اشتراك|اشتراك.*بدلات|بدل السكن|الاجر (?:الذي يخضع|الخاضع)|(?:يدخل|تدخل|يخضع|تخضع).*(?:بدلات|راتب|اجر)", ("الأجر الذي يخضع للاشتراك هو",)),
)
# The private sector's insurance and the civil and military pensions share their
# vocabulary but not their rules, so a caller who names one is kept to it.
_PRIVATE = re.compile(r"موسستي|موسسه صغيره|عندي موسسه|شركه|شركتي|منشاه|منشاتي|قطاع خاص|القطاع الخاص|ساند|صاحب عمل|محل")
_PUBLIC = re.compile(r"مدني|عسكري|حكوم|وزاره|معلم|ضابط|جندي|القطاع العام")
# Who is speaking of which pension. A rank is taken for one only where a person holds it ("أنا رائد").
_MILITARY = re.compile(
    r"عسكر|\b(?:ال|و)?(?:ضابط|ضباط|جندي|جنود|عريف|رقيب|نقيب|عقيد|ملازم)\b|رييس رقباء|رتبت(?:ي|ه|ها)\b|\b(?:انا|رتبت\w*|ابوي|والدي|الوالد|زوجي|اخوي|ولدي|كان|متقاعد) (?:رايد|مقدم|عميد|لواء|فريق)\b(?! (?:علي|طلب|لي|اوراق|علي|عمل))"
    r"|القوات (?:المسلحه|الجويه|البريه|البحريه|الخاصه)|\bالجيش\b|الحرس (?:الوطني|الملكي)|حرس الحدود|الدفاع (?:المدني|الجوي)|امن الدوله|الامن العام|\bالشرطه\b|\bشرطي\b"
)
_CIVIL_STAFF = re.compile(r"موظف\w* (?:\w+ )?مدني(?! و)|(?:وظيفه|وظيفتي) مدنيه")
_CIVIL = re.compile(r"(?<!الدفاع )\b(?:ال|و)?مدني(?:ه|ين)?\b|\b(?:ال)?حكومي(?:ه|ين)?\b|\bالحكومه\b|موظف\w* (?:ال)?دوله|\b(?:ب|في )(?:ال)?وزاره|القطاع العام")
_SUBJECT = re.compile(r"ساند|امومه|حامل|اصابه|انصبت|معاش|تقاعد|اتقاعد|اشتراك|غرام|ارمله|ورث|عجز|تسجيل|شهاده")
_INITIATIVE = re.compile(r"مبادره|دعم|اجور|اعفاء|غرام")
_PUBLIC_ONLY = re.compile(r"^(?!.*(?:التامينات الاجتماعيه|تعديلات)).*(?:مدني|عسكري)")
# The 2024 law and the one before it answer the same question differently, and an
# entry's own text rarely says which it is, so the model is told.
_OLD_LAW = re.compile(r"1421|نصيب افراد العايله من المعاش")
# FAQ sections older than the 2024 reform. Their rules now hold for one group of
# people only, which the pages do not say.
_BEFORE_REFORM = re.compile(r"^(?:متقاعد|مستفيد|المعاشات و التقاعد|تعويض الدفعه الواحده)$")
_RULE = re.compile(r"\d|نسب|عمر")
_FLAT_300 = re.compile(r"300\)?\s*(?:ثلاثمائة\s*)?شهر")
_NEW_LAW = re.compile(r"^(?!.*الغير مشمولين).*(?:حول المشمولين بنظام|بنظام) التامينات الاجتماعيه الجديد")
# A spoken question deserves the FAQ or service page before the statute behind it.
_PRIOR = {"faq": 1.12, "service": 1.05, "contact": 1.15, "branch": 1.1, "page": 1.0, "term": 0.9, "news": 0.82, "law": 0.8}


# What a question can be about. "الاشتراك" and "المعاش" are left out: "وكم مدة
# الاشتراك المطلوبة؟" after Saned is still about Saned.
_TOPIC = re.compile(
    r"ساند|امومه|حامل|ولاد|اصاب|انصبت|تقاعد|ارمل|ورث|وريث|توفي|وفاه|المتوفي|عجز|غرام|شكوي|اشتكي|شهاد|حاسبه|احسب|ضم |تبادل|لجن|فرعكم|فروعكم|منشات|منشاه|موسست"
    r"|اختياري|مد الحمايه|تقدير|المهني|فصلوني|فصلني|استقلت|عاطل|رقمكم|دوامكم|واتساب|تطبيق"
)


def names_a_topic(text: str) -> bool:
    """True if `text` says what it is about, rather than carrying on with what was being discussed."""
    folded = fold(text)
    return bool(_TOPIC.search(folded)) or (len(set(tokens(text))) > 2 and any(p.search(folded) for p, _ in _SAYS))


def whose(said: list[str]) -> frozenset[str]:
    """The pension systems the caller speaks of: "military", "civil", "private"; empty while they have not said.

    The last thing said about it counts, so a soldier may go on to ask for his
    brother in a company. A company named after the army is usually where the
    soldier went to work, and both then matter.
    """
    named: list[set[str]] = []
    for text in reversed(said):
        folded = fold(text)
        staff = bool(_CIVIL_STAFF.search(folded))
        here = {
            *(("military",) if _MILITARY.search(folded) and not (staff and "عسكر" not in folded) else ()),
            *(("civil",) if staff or _CIVIL.search(folded) else ()),
            *(("private",) if _PRIVATE.search(folded) else ()),
        }
        if here:
            named.append(here)
            if here != {"private"} or len(named) == 2:
                break
    return frozenset(set().union(*named))


# Sections that hold the rules of the private sector's insurance (or its and the civil pension's), and none of the military's.
_INSURANCE = re.compile(r"^(?:متقاعد|مستفيد|مشترك|مشترك اختياري|المعاشات و التقاعد|تعويض الدفعه الواحده|الاشتراكات|الاخطار المهنيه|تعويض الامومه|ساند|صاحب العمل|التسجيل)$|التامينات الاجتماعيه|ساند")


def _system(chunk: dict) -> str:
    """Whose pension an entry is about, or "" when it is anybody's."""
    group = fold(chunk["group"])
    if group == "نظام التقاعد العسكري":
        return "military"
    if group in ("التقاعد المدني", "نظام التقاعد المدني"):
        return "civil"
    if chunk["kind"] in ("faq", "law") and _INSURANCE.search(group) and "عسكري" not in chunk["title"] + chunk["text"]:
        return "private"
    return ""


def foreign(chunk: dict, systems: frozenset[str]) -> bool:
    """True for an entry whose rules are not this caller's: a soldier's pension has little in common with the others."""
    system = _system(chunk)
    return (systems == {"military"} and system in ("civil", "private")) or (system == "military" and bool(systems) and "military" not in systems)


def fold(text: str) -> str:
    text = re.sub(r"[\u064b-\u0652\u0670\u0640]", "", text.lower()).translate(_FOLD)
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text)).strip()


# Terms of use, budgets, awards: known if asked for, never in the way of a right or a rule.
_REST = fold(REST)
_ORGANISATION = re.compile(
    r"ميزاني|مصروفات الموسسه|(?:كم|اجمالي|مجموع).*(?:صرفت|مصروف|انفق|انفاق).*(?:التامينات|الموسسه|20\d\d)|جايزه|جوايز|الايزو|مجلس (?:ال)?اداره|الاداره التنفيذيه|محافظ|مساعد المحافظ|منافسات|مناقص|مشتريات|موردين"
    r"|مستدام|استدام|شرك(?:اء|اتكم|ايكم)|شروط (?:ال)?استخدام|اتفاقيه (?:ال)?استخدام|حريه المعلومات|بيانات مفتوحه|البيانات المفتوحه|هويتكم|الهويه البصريه"
    r"|تطبيق.*(?:جوال|ايفون|اندرويد|احمل|تحميل)|(?:احمل|تحميل|حمل|اسم).*تطبيق|احصاي|عدد المعاملات|كم معامله|تقرير سنوي|التقارير السنويه|النشرات|وفره"
)


def stem(word: str) -> str:
    if word in _SAME:
        return _SAME[word]
    word = _PREFIX.sub("", _CONJ.sub("", word))
    return _SUFFIX.sub("", word) if len(word) > 4 else word.rstrip("ه") if len(word) == 4 else word


def tokens(text: str) -> list[str]:
    return [stem(w) for w in fold(text).split() if w not in _STOP and len(w) > 1]


# (what is read, what a word in it is worth, how much a long one counts for less).
# A question's own wording is the best evidence of what it answers. "asks" is how
# callers would put it (gosi/phrasing.py).
_FIELDS = (
    (lambda c: c["text"], 1.0, 0.55),
    (lambda c: c["title"], 2.5, 0.4),
    (lambda c: " ".join(c.get("asks") or ()), 2.0, 0.3),
    (lambda c: c["group"], 0.6, 0.0),
)
_K = 1.4


@dataclass(frozen=True)
class Hit:
    chunk: dict
    score: float


@dataclass
class Index:
    chunks: list[dict]
    built_at: str = ""
    notes: list[dict] = field(default_factory=list, repr=False)
    _post: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict, repr=False)
    _texts: list[tuple[list[int], re.Pattern]] = field(default_factory=list, repr=False)
    unsupported: set[str] | None = field(default=None, repr=False)  # see live.still_published
    _parts: dict[tuple[str, str, str], list[dict]] = field(default_factory=lambda: defaultdict(list), repr=False)
    # What is weighed at every search, worked out once: seven searches a question took an eighth of a second.
    _titles: list[str] = field(default_factory=list, repr=False)
    _noted: dict[str, str] = field(default_factory=dict, repr=False)
    _marks: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        for c in self.chunks:
            if c.get("part"):
                self._parts[c["kind"], c["title"], c["url"]].append(c)
        self._noted = self._current_notes()
        # BM25F: each field is weighed against its own usual length, so a long law does not
        # drown its title, nor callers' questions the text they were written for.
        weight: list[Counter] = [Counter() for _ in self.chunks]
        for read, worth, by_length in _FIELDS:
            words = [Counter(tokens(read(c))) for c in self.chunks]
            sizes = [sum(w.values()) for w in words]
            usual = max(1.0, sum(sizes) / max(1, sum(1 for n in sizes if n)))
            for i, w in enumerate(words):
                scale = worth / (1 - by_length + by_length * sizes[i] / usual)
                for t, n in w.items():
                    weight[i][t] += n * scale
        post = defaultdict(list)
        for i, w in enumerate(weight):
            for t, n in w.items():
                post[t].append((i, n))
        # What a word is worth in each entry, worked out here once instead of at every search.
        for t, rows in post.items():
            idf = math.log(1 + (len(self.chunks) - len(rows) + 0.5) / (len(rows) + 0.5))
            at, n = np.asarray([i for i, _ in rows]), np.asarray([n for _, n in rows], dtype=np.float32)
            self._post[t] = (at, idf * n * (_K + 1) / (n + _K))
        self._texts = [
            ([i for phrase in phrases for i, c in sorted(enumerate(self.chunks), key=lambda ic: ic[1].get("date") or "", reverse=True) if phrase in c["text"]][:3], re.compile(pattern))
            for pattern, phrases in _LEAD_TEXTS
        ]
        self._titles = [fold(c["title"]) for c in self.chunks]
        groups = [fold(c["group"]) for c in self.chunks]
        self._marks = {
            "prior": np.asarray([_PRIOR.get(c["kind"], 1.0) for c in self.chunks], dtype=np.float32),
            "public only": np.asarray([bool(_PUBLIC_ONLY.search(g)) for g in groups], dtype=bool),
            "initiative": np.asarray(["مبادره" in g for g in groups], dtype=bool),
            "rest": np.asarray([g == _REST for g in groups], dtype=bool),
        }

    def _whose(self, systems: frozenset[str]) -> tuple[np.ndarray, np.ndarray]:
        """Which entries are another pension's, and which are of the caller's own; remembered for each kind of caller."""
        name = "+".join(sorted(systems))
        if f"not {name}" not in self._marks:
            self._marks[f"not {name}"] = np.asarray([foreign(c, systems) for c in self.chunks], dtype=bool)
            self._marks[f"own {name}"] = np.asarray([bool(systems) and _system(c) in systems - {"private"} for c in self.chunks], dtype=bool)
        return self._marks[f"not {name}"], self._marks[f"own {name}"]

    def find(
        self, utterance: str, rewritten: list[str], *, top: int = 6, recent: str = "", follows: bool = False, systems: frozenset[str] = frozenset(),
    ) -> list[Hit]:
        """Search for what was said and for the same question put in GOSI's words; an entry both find comes first."""
        if not rewritten:
            return self.search(utterance, top=top, recent=recent, follows=follows, systems=systems)
        ranks: dict[str, float] = defaultdict(float)
        hits: dict[str, Hit] = {}
        # Rewriting puts everything in terms of benefits: "how much did you spend?" becomes "how much is paid to me?".
        own = 1.6 if _ORGANISATION.search(fold(utterance)) else 1.0
        said = (own, self.search(utterance, top=top, recent=recent, follows=follows, systems=systems))
        for weight, found in (said, *((1.0, self.search(q, top=top, systems=systems)) for q in rewritten)):
            for place, hit in enumerate(found):
                key = hit.chunk["id"]
                ranks[key] += weight / (4 + place)
                if key not in hits or hits[key].score < hit.score:
                    hits[key] = hit
        return [hits[key] for key in sorted(ranks, key=lambda k: -ranks[k])[:top]]

    def _pages(self) -> dict[str, list[dict]]:
        """Every entry by its digest, a long one's parts together."""
        whole: dict[tuple, list[dict]] = defaultdict(list)
        for c in self.chunks:
            whole[(c["kind"], c["title"], c["url"]) if c.get("part") else (c["id"],)].append(c)
        return {digest(parts): parts for parts in whole.values()}

    def _current_notes(self) -> dict[str, str]:
        """The notes that still hold, by entry: a note goes as soon as its page, or one it was written from, says something else."""
        if not self.notes:
            return {}
        pages = self._pages()
        return {
            c["id"]: n["note"] for n in self.notes if n["page"] in pages and all(source in pages for source in n["from"])
            for c in pages[n["page"]]
        }

    def note(self, chunk: dict) -> str:
        """What changes this entry's ruling and is written somewhere else, or ""."""
        return self._noted.get(chunk["id"], "")

    def around(self, chunk: dict) -> tuple[str, set[str]]:
        """An entry's text with the parts before and after it, when it is one part of a long one; and which those are.

        Long entries are stored in parts, and a rule's exception is often in the next one.
        """
        parts = self._parts.get((chunk["kind"], chunk["title"], chunk["url"]), []) if chunk.get("part") else []
        at = next((i for i, c in enumerate(parts) if c["id"] == chunk["id"]), None)
        if at is None:
            return chunk["text"], {chunk["id"]}
        near = [c for c in parts[max(0, at - 1): at + 2] if abs(c["part"] - chunk["part"]) <= 1]
        return "\n".join(c["text"] for c in near), {c["id"] for c in near}

    def _leads(self, folded: str) -> list[int]:
        wanted = [fold(t) for pattern, titles in _LEADS if pattern.search(folded) for t in titles]
        leads = [
            i for w in wanted for i, c in enumerate(self.chunks)
            if (c["kind"] == "faq" and self._titles[i].startswith(w)) or (c["kind"] == "service" and self._titles[i] == w)
        ]
        for rows, pattern in self._texts:
            if pattern.search(folded):
                leads += [i for i in rows if i not in leads]
        return leads

    def search(
        self, query: str, *, top: int = 6, recent: str = "", follows: bool = False, systems: frozenset[str] = frozenset(),
    ) -> list[Hit]:
        """Best entries for `query`; `recent` is what was asked before, which gives a short one its subject.

        `systems` is whose pension the caller speaks of (`whose`).

        `follows` says the question is known to carry on with `recent`, however long it is.
        """
        folded = fold(query)
        weights: Counter = Counter()
        for t in tokens(query):
            weights[t] = 1.0
        topical = False
        for pattern, extra in _SAYS:
            if pattern.search(folded):
                for t in tokens(extra):
                    weights[t] = max(weights[t], 0.6)
                    topical = True
        # "وكم مدتها؟" is about whatever was asked before it; a full question is about itself,
        # and so is a short one that names its subject.
        lean = 0.8 if len(weights) <= 2 else 0.35 if len(weights) <= 5 else 0.0
        if _SUBJECT.search(folded) and len(set(tokens(query))) > 2:
            lean = 0.0
        if follows:
            lean = max(lean, 0.5)
        if lean:
            before = fold(recent)
            for t in tokens(recent):
                weights[t] = max(weights[t], lean)
            for pattern, extra in _SAYS if not topical else ():
                if pattern.search(before):
                    for t in tokens(extra):
                        weights[t] = max(weights[t], lean)
        if not weights:
            return []
        total = len(self.chunks)
        scores = np.zeros(total, dtype=np.float32)
        for t, w in weights.items():
            if t in self._post:
                at, worth = self._post[t]
                scores[at] += w * worth
        about = folded if _PRIVATE.search(folded) or _PUBLIC.search(folded) or not lean else fold(recent)
        private = bool(_PRIVATE.search(about)) and not _PUBLIC.search(about)
        marks, (others, own) = self._marks, self._whose(systems)
        scores *= marks["prior"]
        if private:
            scores[marks["public only"]] *= 0.5
        # A temporary programme's conditions are not the benefit's own.
        if not _INITIATIVE.search(about):
            scores[marks["initiative"]] *= 0.6
        scores[others] *= 0.45
        scores[own & ~others] *= 1.4
        scores[marks["rest"]] *= 2.0 if _ORGANISATION.search(folded) else 0.6
        leads = self._leads(folded) or (self._leads(fold(f"{recent} {query}")) if lean else [])
        leads = [i for i in leads if not foreign(self.chunks[i], systems)]
        for place, i in enumerate(leads):
            scores[i] = scores.max() + 1 if not place else scores[leads[0]] - 0.01 * place
        hits, titles = [], Counter()
        for i in np.argsort(-scores)[: top * 5]:
            if scores[i] <= 0 or len(hits) == top:
                break
            c = self.chunks[int(i)]
            if titles[c["title"]] >= 2:
                continue
            titles[c["title"]] += 1
            hits.append(Hit(c, float(scores[i])))
        return hits


NOTED = 8  # the entries shown with their note: further down they are seldom about the question


def digest(parts: list[dict]) -> str:
    """What an entry says, in twelve letters: its number changes from one update to the next."""
    return hashlib.sha1("\n".join([parts[0]["title"], *(c["text"] for c in parts)]).encode()).hexdigest()[:12]


def _notes() -> list[dict]:
    """GOSI writes a rule on one page and its exception on another, and the model answers from the page it is given.

    So all its pages were read beforehand, and what each leaves out was written
    down with the pages that say it.
    """
    return json.loads(config.NOTES_FILE.read_text(encoding="utf-8")) if config.NOTES_FILE.exists() else []


_index: Index | None = None


def load(path: Path | None = None) -> Index:
    global _index
    if _index is None:
        source = path or config.KNOWLEDGE_FILE
        data = json.loads(source.read_text(encoding="utf-8")) if source.exists() else {"chunks": []}
        _index = Index(data["chunks"], built_at=data.get("built_at", ""), notes=_notes())
        logger.info("Knowledge: %d entries, built %s", len(_index.chunks), _index.built_at or "never")
    return _index


def reload() -> bool:
    """Take up a newer knowledge file, if there is one. Calls in progress simply see it next turn."""
    global _index
    data = json.loads(config.KNOWLEDGE_FILE.read_text(encoding="utf-8"))
    if _index is not None and data.get("built_at", "") == _index.built_at:
        return False
    _index = Index(data["chunks"], built_at=data.get("built_at", ""), notes=_notes())
    return True


# Read out as "40%" otherwise.
_FORTIETH = re.compile(r"جزء من أربعين(?: جزءاً)?")


# "A month before the birth" is the earliest she may apply. Taken for the last
# day, it tells a mother who has given birth that she has lost the money.
_BEFORE_BIRTH = re.compile(r"قبل شهر من (?=(?:ال)?(?:تاريخ|موعد)[^\n.]{0,40}(?:ولادة|للولادة))")


# The new law's rates climb each July, and GOSI lists them all to 2028: the last
# row was quoted as today's.
_FROM_JULY = re.compile(r"(\d{1,2}) يوليو (20\d\d)(?= \|)")


def _overtaken(chunk: dict, text: str) -> str:
    """What to say before an entry that no longer holds for somebody asking today."""
    from gosi import live  # it reads the current rule from this same knowledge

    if "أن يرد مبلغ التعويض كامل" in text and "2024" not in text and live.still_published("repay_new"):
        return (
            "تنبيه: الحكم هنا حالتان، فقلهما معاً ما لم يذكر المتصل تاريخ عودته. من عاد للعمل على النظام السابق (قبل 3 يوليو 2024، أو بقيت له مدة قبله لم يُصرف عنها تعويض): له أن يرد المبلغ كما في النص التالي. "
            "ومن صُرف له عن كل مدته ثم عاد بعد ذلك التاريخ: هو على النظام الجديد، فلا يمكنه رد المبلغ ولا ترجع له المدة:\n"
        )
    if chunk["group"] == "مبادرة الإعفاء عن الغرامات" and live.still_published("waiver_ended", "waiver_service"):
        return (
            "تنبيه: هذه مبادرة مؤقتة لمديونيات ما قبل 3 مارس 2024، وآخر موعد نشرته المؤسسة للاستفادة منها 28 فبراير 2025. ابدأ جوابك بأنها انتهت، ثم قل إن المتاح اليوم خدمة الإعفاء من غرامات التأخير، "
            "تُطلب من حساب المنشأة بشرط سداد كامل المتبقي من المديونية:\n"
        )
    return ""


def _plain(text: str, today: date | None = None) -> str:
    today = today or date.today()
    text = _FROM_JULY.sub(lambda m: f"{m[0]} (لم يبدأ العمل به بعد)" if date(int(m[2]), 7, int(m[1])) > today else m[0], text)
    text = _BEFORE_BIRTH.sub("ابتداءً من شهر (وهذا أبكر موعد وليس آخر موعد، ويمكن التقديم بعد الولادة أيضاً) قبل ", text)
    text = _FORTIETH.sub("2.5% (جزء من أربعين)", text)
    for published, clearer in _CLEARER.items():
        text = text.replace(published, clearer)
    return text


_CLEARER = {
    # Read as "ten years more".
    "فيجوز له- ليستحق المنفعة الضم- (10) سنوات": "فيجوز له، ليستحق المنفعة، أن يضم المدة التي تكمل خدمته إلى (10) سنوات",
    # Read as "each of them gets half".
    "نصيب من بقي منهم في جميع الحالات": "مجموع أنصبة من بقي منهم معاً في جميع الحالات",
    "في عدد سنوات وأشهر مدة الاشتراك": "في عدد سنوات الاشتراك (الأشهر مقسومة على 12)",
    # "The new law" of 2001 is not the one callers mean today.
    "النظام الجديد للفترة اللاحقة على 1422": "نظام 1421هـ، للفترة اللاحقة على 1422",
    "النظام القديم للفترة السابقة على 1422": "النظام الأقدم، للفترة السابقة على 1422",
}


def _scope(chunk: dict) -> str:
    if "امومه" in fold(chunk["title"]):
        return " | في النظامين السابق والجديد"
    if chunk["kind"] == "faq" and _NEW_LAW.search(fold(chunk["group"])):
        return " | النظام الجديد فقط، لمن لا مدة له قبل 3 يوليو 2024"
    if _OLD_LAW.search(fold(f"{chunk['group']} {chunk['title']}")):
        return " | النظام السابق فقط، لمن له مدة قبل 3 يوليو 2024"
    if chunk["kind"] == "faq" and _BEFORE_REFORM.match(fold(chunk["group"])) and _RULE.search(chunk["text"]) and "2024" not in chunk["text"]:
        return " | كُتبت قبل نظام 3 يوليو 2024، فهي لمن له مدة اشتراك قبله"
    return ""


def _remark(text: str) -> str:
    """What to add to an entry that the 2024 reform overtook and GOSI has not rewritten."""
    if not _FLAT_300.search(text) or "2024" in text or "(348)" in text:
        return ""
    from gosi import live  # it reads the current rule from this same knowledge

    now = live.early_retirement()
    return f"\n(تغيّرت مدة 300 شهر للتقاعد المبكر منذ 3 يوليو 2024. المدة الآن: {now}.)" if now else ""


def as_context(hits: list[Hit], limit: int | None = None, *, extras: list[Hit] | None = None, systems: frozenset[str] = frozenset(), start: int = 1) -> str:
    """The hits as numbered sources for the model, from `start`; the `extras` after them without the parts around them."""
    limit = limit or config.CONTEXT_CHARS
    out: list[str] = []
    used, shown = 0, set()
    for hit in [*hits, *(h for h in extras or [] if not foreign(h.chunk, systems))]:
        c = hit.chunk
        if c["id"] in shown:
            continue
        aside = extras is not None and hit not in hits
        text, parts = (c["text"], {c["id"]}) if aside else load().around(c)
        note = f"انتبه: {note}\n" if len(out) < NOTED and (note := load().note(c)) else ""
        date = f" | بتاريخ {c['date']}" if c["kind"] == "news" and c["date"] else ""
        block = f"[{start + len(out)}] {c['title']} ({c['group']}{date}{_scope(c)}{' | ليست من أحكام نظام المتصل' if foreign(c, systems) else ''})\n{_overtaken(c, text)}{note}{_plain(text)}{_remark(text)}"
        if used and used + len(block) > limit:
            if aside:
                break
            continue
        out.append(block)
        shown |= parts
        used += len(block) - len(note)  # a note pushes no page out
    return "\n\n".join(out)


def numbered(context: str, numbers: list[int]) -> list[Hit]:
    """The entries that stand under these numbers in what `as_context` wrote."""
    titles = {c["title"]: c for c in reversed(load().chunks)}
    lines = {int(n): line for n, line in re.findall(r"^\[(\d+)\] (.*)$", context, re.M)}
    found = []
    for line in (lines.get(n, "") for n in numbers):
        # The longest title that opens the line: some are the beginning of another.
        if title := max((t for t in titles if line.startswith(f"{t} (")), key=len, default=""):
            found.append(Hit(titles[title], 1.0))
    return found
