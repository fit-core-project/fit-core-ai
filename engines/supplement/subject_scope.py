"""Leave out explicit supplement asides and standalone present medication non-use before timing questions.

"밀크씨슬은 물어보는 거 아니에요. 마그네슘은 언제 먹나요?" asks about magnesium alone. Only a clause worded entirely in
the ways listed here is removed. A reason, a condition or a medicine inside it is not listed, so "아연은 속이 쓰려서
끊었어요" and "와파린은 끊은 지 오래예요" stay. When in doubt the clause stays.
"""
from __future__ import annotations

import re

from engines.supplement.query_understanding import ALIAS_REGISTRY, EntityType, IntentType, parse_supplement_query

# Two-letter symbols are left out: "30 mg은" is an amount.
_ALIASES = sorted(
    {alias for entry in ALIAS_REGISTRY if entry.entity_type == EntityType.SUPPLEMENT_INGREDIENT
     for alias in entry.aliases if not (alias.isascii() and alias.isalpha() and len(alias) <= 2)},
    key=len, reverse=True,
)
_WORD_START = r"(?<![가-힣A-Za-z0-9])"
_WORD_END = r"(?![가-힣A-Za-z0-9])"
_NAME = rf"(?:{'|'.join(map(re.escape, _ALIASES))})\d{{0,2}}(?:제|\s?(?:보충제|영양제|파우더|분말|가루))?"
_NAMES = rf"{_NAME}(?:\s*(?:,|·|/|및|이랑|랑|하고|과|와)\s*{_NAME})*"

_WHEN = (
    r"(?:이제는?|이젠|요즘은?|요새는?|지금은?|현재는?|더\s?이상은?|더는|원래|아예|전혀|이미|벌써|진작에?|그냥|따로|결국"
    r"|예전에|이전에|(?:한참|오래)\s?전에|전에|작년에|지난달에|지난번에|저번에|아까|이번에는?|이번엔|오늘은)"
)
_LEAD = rf"(?:(?:아|그리고|그런데|근데|참고로|참|{_WHEN})(?:\s*,\s*|\s+)){{0,3}}"
_FILLER = rf"(?:(?:{_WHEN}|저는|제가|전(?=\s)|먹다가)\s*){{0,3}}"

# Endings that state something. "안 먹어도", "안 먹으면", "끊을까", "끊었다가" are none of them.
_PAST = r"(?:어요|습니다|거든요|으니까요?|으니|는데요?|네요|고요?|구요|죠|지요|음|어)"
_AND = r"고(?!\s*(?:나서|나니|나면|있|싶|살|버티|지내))"
_PRESENT = rf"(?:고\s?있{_PAST}|[어아]요|습니다|거든요|으니까요?|으니|는데요?|네요|고요|구요|{_AND}|음|어)"
_PRESENT_HA = rf"(?:하고\s?있{_PAST}|해요|합니다|하거든요|하니까요?|하니|하는데요?|하네요|하고요|하구요|하{_AND}|함|해)"
_IT_IS = (
    r"(?:거(?:예요|에요|고요?|구요|라서요?|라|니까요?|거든요|야|임)|건데요?|겁니다"
    r"|것(?:입니다|이에요|이고요?|이라서?|이니까요?|인데요?))"
)
_IS_NOT = r"(?:아니(?:에요|예요|고요?|구요|니까요?|라서?|거든요|야)|아닙니다|아닌데요?|아녜요|아님)"
_FINE = r"(?:돼요|되세요|됩니다|괜찮아요|괜찮습니다)"

# Said outright: not what is asked.
_DISMISSED = (
    r"(?:"
    rf"(?:물어보는|묻는|여쭤보는|여쭙는|궁금한|질문하는|문의하는|말하는|얘기하는)\s?(?:거는?|게|것[은이]?|건)\s?{_IS_NOT}"
    rf"|질문[이은]?\s?{_IS_NOT}"
    r"|(?:안\s?궁금해요|안\s?궁금합니다|궁금하지\s?않(?:아요|습니다|고요?))"
    rf"|신경\s?(?:안\s?쓰셔도|쓰지\s?않으셔도|안\s?써도)\s?{_FINE}|신경\s?쓰지\s?(?:마세요|말아\s?주세요)"
    rf"|(?:답변?|대답|설명)은?\s?안\s?(?:하셔도|해\s?주셔도|주셔도)\s?{_FINE}"
    rf"|무시(?:하셔도\s?{_FINE}|해\s?주세요|하세요)|넘어가(?:셔도\s?{_FINE}|\s?주세요)"
    r"|나중에\s?(?:따로\s?|다시\s?)?(?:(?:물을|물어볼|여쭤볼|여쭐|질문할|질문드릴|문의할)게요"
    r"|(?:물어보|여쭤보|질문하|문의하)겠습니다)"
    r"|(?:빼|제외하)(?:고요|구요)|(?:빼|제외해)\s?주세요"
    r")"
)
# What may follow the reason a supplement is left out.
_TAIL = (
    rf"(?:(?:그건|이건|그러니까?)\s*)?(?:{_DISMISSED}|빼고|제외하고|(?:상관|필요)\s?없(?:어요|습니다|고요?)"
    r"|(?:제|저의|내)\s?질문은?\s?따로\s?(?:있어요|있습니다|있고요?|있거든요))"
)

_RELATIVE = (
    r"(?:(?:우리|저희|제)\s?)?(?:부모님|시어머니|시아버지|어머님|어머니|아버님|아버지|엄마|아빠|할머니|할아버지|장모님|장인어른"
    r"|아내|와이프|남편|신랑|여동생|남동생|동생|누나|언니|오빠|형|아들|딸|아이|애|조카|사촌|이모|고모|삼촌|가족"
    r"|여자\s?친구|남자\s?친구|여친|남친|친구|(?:직장\s?)?동료|룸메이트)"
)
# "동생이 줬어요" is a present to the user, and not among these.
_SOMEONE_ELSES = (
    rf"(?:{_RELATIVE}(?:한테|에게|께|을|를)?\s?(?:다\s?)?(?:(?:줬|주었|드렸|줘\s?버렸|넘겼|선물했){_PAST}"
    rf"|(?:주려고|드리려고)\s?(?:산\s?{_IT_IS}|샀{_PAST}))"
    rf"|{_RELATIVE}(?:이|가|께서)?\s?(?:먹는|먹을|드시는|드실|복용하는|복용할|복용하시는|복용하실)\s?{_IT_IS}"
    rf"|{_RELATIVE}(?:이|가|께서|만)\s?(?:먹{_PRESENT}|드세요|드십니다|드시(?:고\s?있{_PAST}|고요|거든요|니까요?|는데요?)))"
)

_LONG_AGO = (
    r"(?:이미\s?|벌써\s?|한\s?)?(?:(?:꽤\s?)?오래|한참|(?:\d+|한|두|세|네|몇|반)\s?(?:달|개월|년|해)(?:\s?(?:정도|쯤|도))?)"
)
_NOT_TAKEN = (
    r"(?:"
    rf"(?:끊은|안\s?먹은|그만\s?먹은|그만\s?둔|중단한)\s?지는?\s?{_LONG_AGO}\s?"
    rf"(?:(?:됐|되었|넘었|지났){_PAST}|예요|이에요|에요|입니다|이고요?|이라서?|라서?|인데요?|거든요|이거든요)"
    rf"|(?:복용을?\s?)?(?:끊었|그만\s?뒀|그만두었|그만\s?먹었|관뒀|중단했|안\s?먹기로\s?했){_PAST}"
    rf"|(?:안\s?먹|(?:먹|복용하|섭취하|먹고\s?있|복용하고\s?있)지는?\s?않){_PRESENT}"
    rf"|(?:(?:복용|섭취)\s?안\s?|안\s?(?:복용|섭취)){_PRESENT_HA}"
    rf"|(?:사려(?:고\s?하)?|살까\s?하|구매하려(?:고\s?하)?|먹으려(?:고\s?하)?|먹을까\s?하)다가?\s?"
    rf"(?:말았|안\s?샀|관뒀|그만\s?뒀|포기했|접었){_PAST}"
    rf"|안\s?(?:샀|사기로\s?했){_PAST}"
    rf"|(?:답변?|대답|설명|안내)[을를은]?\s?(?:이미\s?|다\s?|충분히\s?)?(?:들었|받았){_PAST}"
    rf"|(?:물어봤|여쭤\s?봤){_PAST}"
    r"|빼고|제외하고|됐고요?"
    r")"
)

_NAME_RE = re.compile(_WORD_START + _NAME, re.IGNORECASE)
_EXCLUDED = re.compile(
    rf"{_WORD_START}{_LEAD}(?P<names>{_NAMES})(?:\s?(?:얘기|이야기|질문))?[은는이가을를도]?\s*{_FILLER}"
    rf"(?:(?P<dismissed>{_DISMISSED})|(?P<other>{_SOMEONE_ELSES})|{_NOT_TAKEN}){_WORD_END}"
    rf"(?P<tail>(?:[\s,.!~]*{_TAIL}{_WORD_END}){{0,2}})"
    r"(?!\s*[~.…ㅠㅜㅋㅎ]*\s*[?？])"  # "아연은 이제 안 먹어요?" asks
    r"[ \t]*[.,!~…ㅠㅜㅋㅎ]*\s*",
    re.IGNORECASE,
)

# 필요 and 중요 end in 요 without ending a sentence.
_SENTENCE_END = re.compile(
    r"(?<=[?？!\n;])\s*|(?<=\.)(?!\d)\s*|(?<=[가-힣]요)(?<!필요)(?<!중요)(?<!주요)(?<!소요)\s+|(?<=니다)\s+|(?<=죠)\s+"
)
_ASKS = re.compile(
    r"[?？]|나요|까요|가요|[은는인한던]지|될까|되나|도\s?(?:돼|되|괜찮)|궁금|알려|알고\s?싶|가르쳐|추천|설명|주세요"
    r"|어때|어떤|어떻게|언제|얼마|몇|왜|뭐|무엇"
)
# The question goes back to what was just left out.
_REFERS_BACK = re.compile(r"다시|재개|이어서|대신|[그이]\s?(?:거|건|게|걸|것|제품|용량|답)|드[시셔세]|끊|중단|그만|안\s?먹|먹지\s?않")
_PARTNER_ONLY = re.compile(
    r"\s*(?:이랑|랑|하고|과|와)\s*(?:같이|함께|한\s?번에|동시에|병용|먹|드[시셔]|복용|섭취)"
)
_CONNECTIVE = re.compile(r"(?:데|고|니|까|라|서)[\s,]*$")
_SYMPTOM = re.compile(
    r"쓰(?:리|린|림|렸|라[려렸]|려(?!고))|아[프픈파팠플픕]|토[했하할]|구토|출혈|피가\s|멍이|두통|발진|두드러기|부작용|알[레러]르?[기지]"
    r"|안\s?맞|이상\s?반응|이상해|두근|숨이|호흡|저리|저려|부었|어지[러럽]|메스[꺼껍]|울렁|설사|변비|복통"
)
_REACTION = re.compile(r"알[레러]르?[기지]|부작용|이상\s?반응")
_STOP = re.compile(r"끊었|중단했|그만\s?(?:뒀|먹었)|복용\s?중단")
_REASON_BEFORE = re.compile(r"(?:때문에|[가-힣]서|니까|라|느라)[\s,]*$")
_JOINED_BEFORE = re.compile(r"(?:이랑|랑|하고|과|와|및|[·/&+])\s*$")
_LISTED_BEFORE = re.compile(r"(?<![요고데니서만죠다까지])\s*,\s*$")  # "와파린, 아연은", not "먹나요, 아연은"
_ABOUT_RELATIVE = re.compile(rf"드[시셔세]|으[시셔세신]|계[시셔세신]|{_RELATIVE}(?:이|가|은|는|께서|도|한테|의)")
_OTHER_PRODUCT = re.compile(r"콘드로이친|홍국|글루코사민|홍삼|세인트존스워트|은행잎|쏘팔메토|프로폴리스|빌베리")
_ANY_PRODUCT = re.compile(r"영양제|보충제|비타민|추천")


def _supplements(text: str) -> set[str]:
    return {e.canonical for e in parse_supplement_query(text).entities if e.type == EntityType.SUPPLEMENT_INGREDIENT}


def _sentences(text: str) -> list[str]:
    return [part for part in _SENTENCE_END.split(text) if part and part.strip()]


def _has_own_subject(sentence: str) -> bool:
    """"칼슘이랑 같이 드셔도 되나요?" leaves out what is taken with the calcium."""
    if _OTHER_PRODUCT.search(sentence):
        return True
    if not _supplements(sentence):
        return False
    names = list(_NAME_RE.finditer(sentence))
    return not names or any(not _PARTNER_ONLY.match(sentence, name.end()) for name in names)


def _has_symptom(text: str) -> bool:
    return bool(_SYMPTOM.search(text)) or IntentType.SIDE_EFFECT in parse_supplement_query(text).intents


def _still_needed(span: re.Match[str], rest: str) -> bool:
    """Whether what is left of the question depends on this clause. `rest` is the question with the clauses blanked."""
    before, after = rest[:span.start()], rest[span.end():]
    if _JOINED_BEFORE.search(before) or _LISTED_BEFORE.search(before) or _REASON_BEFORE.search(before):
        return True
    if _supplements(span["names"]) & _supplements(rest):
        return True

    earlier, later = _sentences(before), _sentences(after)
    beside = [text for text in earlier[-1:] + later[:1] if not _supplements(text)]
    # A stop can itself be a medication safety event. Don't discard a recent
    # change or a symptom preceding the next ingredient as an aside.
    if _STOP.search(span[0]) and any(e.type == EntityType.DRUG_OR_DRUG_CLASS
                                     for e in parse_supplement_query(rest).entities):
        return True
    if later and _SYMPTOM.search(_NAME_RE.split(later[0], maxsplit=1)[0]):
        return True
    if any(_REACTION.search(text) or _has_symptom(text) for text in beside):
        return True
    if span["dismissed"]:
        return False
    if span["other"] and later and not _supplements(later[0]) and _ABOUT_RELATIVE.search(later[0]):
        return True
    if span["tail"]:
        return False

    # A preface introducing the next person's question has no subject of its own.
    if (len(later) > 1 and _has_own_subject(later[1])
            and re.fullmatch(r"(?:저는|전|제가)\s*(?:이게|이것이|다음이)\s*궁금(?:해요|합니다)[.!]?", later[0].strip())):
        return False
    asked = next((i for i, text in enumerate(later) if _ASKS.search(text)), None)
    if asked is None or _has_own_subject(later[asked]):
        return False
    # "아연은 안 먹는데 괜찮나요?", or a question with nothing else to be about
    runs_on = asked == 0 and _CONNECTIVE.search(span[0])
    return bool(runs_on or _REFERS_BACK.search(later[asked]) or not _supplements(before))


def _blanked(question: str, spans: list[re.Match[str]]) -> str:
    for span in spans:
        question = question[:span.start()] + " " * (span.end() - span.start()) + question[span.end():]
    return question


def _without(question: str, spans: list[re.Match[str]]) -> str:
    kept, position = "", 0
    for span in spans:
        kept += question[position:span.start()]
        position = span.end()
        if kept and not kept[-1].isspace():
            kept += " "
    rest = question[position:]
    return kept + rest if rest else kept.rstrip(" \t\r\n,")


def _has_subject(text: str) -> bool:
    asked_about = {EntityType.SUPPLEMENT_INGREDIENT, EntityType.DRUG_OR_DRUG_CLASS, EntityType.FOOD_OR_COMPOUND}
    return bool(
        _OTHER_PRODUCT.search(text) or _ANY_PRODUCT.search(text)
        or any(e.type in asked_about for e in parse_supplement_query(text).entities)
    )


_MEDICINE = "|".join(sorted({
    re.escape(alias) for entry in ALIAS_REGISTRY if entry.entity_type == EntityType.DRUG_OR_DRUG_CLASS
    for alias in entry.aliases if len(alias) > 1
}, key=len, reverse=True))
_NON_USE = re.compile(
    rf"^\s*(?:저는\s*|제가\s*)?(?:(?:현재|지금)[은는]?\s*)?(?:{_MEDICINE})[은는을를]?\s*"
    r"(?:안\s*먹|(?:먹|복용하)지(?:는)?\s*않)(?:어요|아요|습니다|는데요?|고\s*있(?:어요|습니다))"
    r"(?:[.,。]\s*|\s+)", re.I,
)
_DRUG_FOLLOWUP = re.compile(
    r"다시|중단|끊|처방|바꾸|대신|시작|재개|예정|약|같이|함께|병용|상호작용|출혈|부작용|증상"
)


def _separate_non_use(question: str) -> str:
    """Only an independent timing question may drop an explicit present non-use preface.

    A condition, another drug, stopped treatment or an ambiguous follow-up must stay visible.
    """
    match = _NON_USE.match(question)
    if not match:
        return question
    rest = question[match.end():]
    if not re.match(_NAME, rest, re.I) or _DRUG_FOLLOWUP.search(rest):
        return question
    parsed = parse_supplement_query(rest)
    timing = parsed.intents == (IntentType.TIMING,)
    spacing = (len(parsed.entities) >= 2 and "간격" in rest
               and set(parsed.intents) <= {IntentType.UNKNOWN, IntentType.TIMING, IntentType.SUPPLEMENT_INTERACTION})
    if ((timing or spacing) and parsed.entities
            and all(e.type == EntityType.SUPPLEMENT_INGREDIENT for e in parsed.entities)):
        return rest
    return question


def scoped_question(question: str) -> str:
    """Remove explicit asides. An empty result means there is no remaining subject to rank."""
    if not question:
        return question
    question = _separate_non_use(question)
    spans = list(_EXCLUDED.finditer(question))
    # A clause that stays names its supplement again, which the others are then checked against.
    while spans:
        rest = _blanked(question, spans)
        removable = [span for span in spans if not _still_needed(span, rest)]
        if len(removable) == len(spans):
            break
        spans = removable
    if not spans:
        return question
    scoped = _without(question, spans)
    return scoped if _has_subject(scoped) or _has_symptom(scoped) else ""
