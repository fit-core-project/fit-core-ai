"""Muscle target passthrough and pain-area wording helpers."""
import re
import unicodedata
from typing import Dict, List, Tuple

from .registry import DOMS_LEVEL_MAP, SPLIT_LABEL_TO_MUSCLES
from .schemas import DomEntry, PainAreaEntry

# Korean pain wording -> names the pain filter already enforces: a Korean joint key of
# candidate_ranker._PAIN_GROUPS, or a spreadsheet muscle slug.
# Order matters: matched text is consumed, so "대퇴이두" is not read again as "이두".
_KOREAN_PAIN_TERMS: Tuple[Tuple[re.Pattern, Tuple[str, ...]], ...] = tuple(
    (re.compile(pattern), names)
    for pattern, names in (
        (r"어깨|회전근개|삼각근", ("어깨",)),
        (r"무릎|슬개|십자인대|반월", ("무릎",)),
        (r"손목", ("손목",)),
        (r"팔꿈치|엘보", ("팔꿈치",)),
        (r"고관절|골반", ("고관절",)),
        (r"허리|요추|요통|기립근", ("허리",)),
        (r"발목|아킬레스", ("발목",)),
        (r"대퇴이두|햄스트링", ("hamstring",)),
        (r"대퇴사두", ("quadriceps",)),
        (r"내전근", ("adductor",)),
        (r"허벅지|대퇴", ("quadriceps", "hamstring", "adductor")),
        (r"종아리", ("calves",)),
        (r"엉덩이|둔근", ("gluteal",)),
        (r"가슴", ("chest",)),
        (r"광배", ("upper-back",)),
        (r"승모", ("trapezius",)),
        (r"전완", ("forearm",)),
        (r"이두", ("biceps",)),
        (r"삼두", ("triceps",)),
        (r"복근|복부", ("abs",)),
        (r"옆구리", ("obliques",)),
        # One syllable, so only as its own word: not 발등, 손등, 등산 or 등등.
        (
            r"(?<![가-힣])(?:윗|왼쪽|오른쪽|양쪽)?등(?:쪽|근육)?(?:이|은|에|에서|을|도|과|이랑|하고)?"
            r"(?:(?![가-힣])|(?=통증|부상))",
            ("등",),
        ),
    )
)
# What is left of a clause that only denies pain ("무릎 통증 없음") once body parts are consumed.
# Anything longer, such as "쉬면 통증 없음", still counts as pain.
_NO_PAIN = re.compile(
    r"(?:왼쪽|오른쪽|양쪽|[은는이가도에과와\s])*(?:(?:통증|부상|이상|문제|불편함?)[은는이가도\s]*)?"
    r"없(?:음|어요|습니다|다|어)[.!~\s]*"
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


def _korean_pain_names(wording: str) -> List[str]:
    names: List[str] = []
    for clause in re.split(r"[,/;·\n]", unicodedata.normalize("NFC", wording)):
        found: List[str] = []
        for pattern, pattern_names in _KOREAN_PAIN_TERMS:
            clause, hits = pattern.subn(" ", clause)
            if hits:
                found.extend(pattern_names)
        if found and not _NO_PAIN.fullmatch(clause):
            names.extend(found)
    return names


def expand_korean_pain_areas(pain_areas: List[PainAreaEntry]) -> List[PainAreaEntry]:
    """
    "오른쪽 무릎 통증"처럼 문구로 온 통증 부위에 필터가 아는 부위명("무릎")을 덧붙인다.
    원본 항목은 지우지 않고 추가만 하므로 기존 제약이 약해지지 않는다.
    """
    seen = {area.body_part.strip().lower() for area in pain_areas}
    extra: List[PainAreaEntry] = []
    for area in pain_areas:
        for name in _korean_pain_names(area.body_part):
            if name not in seen:
                seen.add(name)
                extra.append(area.model_copy(update={"body_part": name}))
    return [*pain_areas, *extra]


def map_doms_to_db(doms: List[DomEntry]) -> Dict[str, int]:
    """DomEntry 배열을 값 변경 없이 {body_part_slug: level_int} 딕셔너리로 변환한다."""
    result: Dict[str, int] = {}
    for entry in doms:
        level_int = DOMS_LEVEL_MAP.get(entry.level.lower(), 1)
        normalized = entry.body_part.strip()
        if normalized:
            result[normalized] = max(result.get(normalized, 0), level_int)
    return result
