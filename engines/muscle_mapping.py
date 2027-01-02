"""Muscle target passthrough and pain-area wording helpers."""
import re
import unicodedata
from typing import Dict, List, Tuple

from .registry import DOMS_LEVEL_MAP, MUSCLE_SLUGS, SPLIT_LABEL_TO_MUSCLES
from .schemas import DomEntry, PainAreaEntry

# One-syllable parts (등, 팔) only count as their own word: not 발등, 등산, 등등 or 팔굽혀펴기.
_WORD_HEAD = r"(?<![가-힣])(?:윗|왼쪽?|오른쪽?|양쪽?)?"
_WORD_TAIL = (
    r"(?:쪽|근육|부위)?(?:이|은|에|에서|을|도|과|이랑|이나|만|까지|부터|하고)?"
    r"(?:(?![가-힣])|(?=통|부상|아프|아파|아픔|결림|저림))"
)
# Korean pain wording -> names the pain filter already enforces: a Korean joint key of
# candidate_ranker._PAIN_GROUPS, or a spreadsheet muscle slug.
# Order matters: matched text is consumed, so "대퇴이두" is not read again as "이두".
_KOREAN_PAIN_TERMS: Tuple[Tuple[re.Pattern, Tuple[str, ...]], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), names)
    for pattern, names in (
        (r"어깨|회전근개|삼각근|오십견|견관절", ("어깨",)),
        (r"무릎|무릅|슬관절|슬개|십자인대|반월", ("무릎",)),
        (r"손목|팔목", ("손목",)),
        (r"팔꿈치|엘보", ("팔꿈치",)),
        (r"고관절|골반|사타구니|서혜부", ("고관절",)),
        # A bare "디스크" means the lower back unless the neck is named.
        (r"허리|요추|요통|기립근|척추|(?<!목)(?<!목 )(?<!경추)(?<!경추 )디스크", ("허리",)),
        (r"발목|아킬레스", ("발목",)),
        # After 손목, 팔목 and 발목 are consumed. "목" is one syllable too: not 목요일, 목표 or 종목.
        (rf"(?:경추|거북목|일자목|[뒷뒤앞옆]목|목덜미"
         rf"|{_WORD_HEAD}목(?:뒤|뼈|의(?![가-힣])|(?=디스크|뻐근|뻣뻣|당김|염좌|관절|주변|부근)|{_WORD_TAIL}))"
         r"(?:\s*디스크)?", ("neck",)),
        (r"대퇴이두|햄스트링|뒷벅지", ("hamstring",)),
        (r"대퇴사두|앞벅지", ("quadriceps",)),
        (r"내전근", ("adductor",)),
        (r"허벅지|대퇴", ("quadriceps", "hamstring", "adductor")),
        (r"종아리", ("calves",)),
        (r"(?<!사)다리", ("quadriceps", "hamstring", "adductor", "calves")),
        (r"엉덩이|둔근", ("gluteal",)),
        (r"가슴", ("chest",)),
        (r"광배|견갑|날개뼈", ("upper-back",)),
        (r"승모", ("trapezius",)),
        (r"전완", ("forearm",)),
        (r"이두", ("biceps",)),
        (r"삼두", ("triceps",)),
        (r"복근|복부", ("abs",)),
        (r"옆구리", ("obliques",)),
        (rf"{_WORD_HEAD}팔{_WORD_TAIL}", ("biceps", "triceps", "forearm")),
        # "등의 통증" is the back only when it opens the clause; "발목 등의 통증" means "etc.".
        (rf"{_WORD_HEAD}등[짝판]?{_WORD_TAIL}|^\s*등의(?=\s)", ("등",)),
        # Everyday English forms of a name that the name itself does not match.
        *((rf"(?<![a-z])(?:{form})(?![a-z])", forms_of) for form, forms_of in (
            (r"(?:upper|low(?:er)?)\s*(?:/|&|and|or)\s*(?:upper|low(?:er)?)[\s_-]+back", ("upper-back", "lower-back")),
            (r"low[\s_-]+back|lumbar", ("lower-back",)),
            (r"cervical", ("neck",)),
            (r"kneecaps?", ("knee",)),
            (r"calf", ("calves",)),
            (r"hamstrings", ("hamstring",)),
            (r"forearms", ("forearm",)),
            (r"bicep", ("biceps",)),
            (r"tricep", ("triceps",)),
            (r"oblique", ("obliques",)),
            (r"adductors", ("adductor",)),
            (r"abductor", ("abductors",)),
            (r"glutes?", ("gluteal",)),
            (r"quads?", ("quadriceps",)),
            (r"traps", ("trapezius",)),
        )),
    )
)
# Training days such as "화/목" or "월, 수, 목" name Thursday, not the neck.
_WEEKDAY_LIST = re.compile(
    r"(?<![가-힣])(?:[월화수금토일]|목(?=\s*[,/·]\s*[금토]))(\s*[,/·]\s*)[월화수목금토일](?:\1[월화수목금토일])*"
    r"(?:마다|에|은|만)?(?![가-힣])"  # not 요일: "목, 금요일" may be the neck and then a day
)
# English names the pain filter already enforces; in a phrase ("left knee pain") they only need finding.
_ENGLISH_PAIN_NAME = re.compile(
    r"(?<![a-z])(?:"
    + "|".join(sorted(MUSCLE_SLUGS, key=len, reverse=True)).replace("-", r"[\s_-]+")
    + r"|lowerback|shoulders?|knees?|wrists?|elbows?|ankles?|hips?(?![\s_-]*hop)"
    # Not the body part: "knee pain is back", "knee pain came back", "back of the knee", "back squat".
    # "pain is back" only at the end: "my pain is back and shoulder" does name it.
    r"|(?!(?<=pain is )back[\s!]*$)(?<!came )(?<!come )(?<!comes )back(?![\s_-]+(?:(?:of|to)(?![a-z])|squat))"
    r")(?![a-z])",
    re.IGNORECASE,
)
# What is left of a clause that only denies pain ("무릎 통증 없음") once each body part became "/".
# Anything longer, such as "쉬면 통증 없음", still counts as pain.
_NO_PAIN = re.compile(
    r"(?:왼쪽|오른쪽|양쪽|[은는이가도에과와랑하고/·:\s])*"
    r"(?:(?:(?:통증|부상|이상|문제|불편함?)[은는이가도\s]*)?(?:(?:전혀|아예)\s*)?없(?:음|어요|습니다|다|어)?"
    r"|(?:전혀\s*)?안\s*아(?:픔|파요?|픕니다))[!~\s]*"
)
# The same for English: "no knee pain", "no pain in my knee", "knee: none".
_ENGLISH_PARTS = r"(?:(?:my|the|left|right|both)[\s_-]+)*/+(?:[\s_-]+or[\s_-]+/+)*"
_ENGLISH_TROUBLE = r"(?:pain|injury|injuries|issues?|problems?)"
_NO_PAIN_ENGLISH = re.compile(
    rf"\s*(?:no[\s_-]+(?:{_ENGLISH_PARTS}[\s_-]+{_ENGLISH_TROUBLE}"
    rf"|{_ENGLISH_TROUBLE}[\s_-]+(?:in|with)[\s_-]+{_ENGLISH_PARTS})"
    rf"|{_ENGLISH_PARTS}(?:[\s_-]+{_ENGLISH_TROUBLE})?[\s:_-]+(?:none|no(?:[\s_-]+{_ENGLISH_TROUBLE})?))[!\s]*",
    re.IGNORECASE,
)


def split_label_to_muscles(label: str) -> List[str]:
    """targetSplitLabel("push" 등)을 spreadsheet slug 리스트로 변환한다."""
    return SPLIT_LABEL_TO_MUSCLES.get(label.lower(), [])


def get_mapped_targets(raw_muscles: List[str]) -> Tuple[List[str], List[str]]:
    """
    FE에서 넘어온 target_muscles slug를 값 변경 없이 보존한다.
    반환: (ai_targets, db_enums) - shim 호환을 위해 같은 리스트를 두 번 반환한다.
    """
    seen: set[str] = set()
    targets: List[str] = []
    for raw in raw_muscles:
        normalized = raw.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        targets.append(normalized)
    return targets, targets


def _filter_name(name: str) -> str:
    """The spelling candidate_ranker.pain_trigger_tokens compares: "Lower back" -> "lower-back"."""
    return re.sub(r"[\s_-]+", "-", name.strip().lower())


def _korean_pain_names(wording: str) -> List[str]:
    names: List[str] = []
    denied: List[str] = []
    unplaced = False
    # The marker keeps "화/목 무릎 통증 없음" from reading as a full denial.
    wording = _WEEKDAY_LIST.sub("요일", unicodedata.normalize("NFC", wording))
    for clause in re.split(r"[,;.\n]|(?<=없)고|(?i:\bbut\b)", wording):
        found: List[str] = []
        for pattern, pattern_names in _KOREAN_PAIN_TERMS:
            clause, hits = pattern.subn("/", clause)
            if hits:
                found.extend(pattern_names)
        found.extend(_filter_name(match[0]) for match in _ENGLISH_PAIN_NAME.finditer(clause))
        clause = _ENGLISH_PAIN_NAME.sub("/", clause)
        is_denial = bool(_NO_PAIN.fullmatch(clause) or _NO_PAIN_ENGLISH.fullmatch(clause))
        if found:
            (denied if is_denial else names).extend(found)
        elif clause.strip() and not is_denial:
            unplaced = True
    # "왼쪽 무릎은 통증 없음, 오른쪽은 아픔": the leftover clause may be about the denied part, so keep it.
    return [*names, *denied] if unplaced else names


def expand_korean_pain_areas(pain_areas: List[PainAreaEntry]) -> List[PainAreaEntry]:
    """
    "오른쪽 무릎 통증"이나 "left knee pain"처럼 문구로 온 통증 부위에 필터가 아는 부위명("무릎", "knee")을 덧붙인다.
    원본 항목은 지우지 않고 추가만 하므로 기존 제약이 약해지지 않는다.
    """
    seen = {_filter_name(area.body_part) for area in pain_areas}
    extra: List[PainAreaEntry] = []
    for area in pain_areas:
        for name in _korean_pain_names(area.body_part):
            if name not in seen:
                seen.add(name)
                extra.append(area.model_copy(update={"body_part": name}))
    return [*pain_areas, *extra]


_PAIN_CUE = re.compile(
    r"통증|부상|아프|아파|아픔|아픈|아팠|다쳤|다친|불편|안\s*좋|좋지\s*않|"
    r"\b(?:pain|painful|hurts?|injur(?:y|ed|ies))\b", re.IGNORECASE,
)


def routine_restrictions(areas: List[PainAreaEntry], doms: Dict[str, int], note: str = "") -> List[PainAreaEntry]:
    """Use the existing pain vocabulary for severe soreness and explicit pain in a note."""
    blocked = {part for part, level in doms.items() if level >= 3}
    for clause in re.split(r"[,;.?!\n]|(?<=없)고|(?i:\bbut\b)", note):
        if _PAIN_CUE.search(clause):
            blocked.update(_korean_pain_names(clause))
    blocked.difference_update(area.body_part for area in areas)
    return [*areas, *(PainAreaEntry(body_part=part) for part in sorted(blocked))]


def map_doms_to_db(doms: List[DomEntry]) -> Dict[str, int]:
    """DomEntry 배열을 값 변경 없이 {body_part_slug: level_int} 딕셔너리로 변환한다."""
    result: Dict[str, int] = {}
    for entry in doms:
        level_int = DOMS_LEVEL_MAP.get(entry.level.lower(), 1)
        normalized = entry.body_part.strip()
        if normalized:
            result[normalized] = max(result.get(normalized, 0), level_int)
    return result
