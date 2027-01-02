"""Diet-only log parser.

Extracts food items, meal_type, and time_of_day.
Does NOT output estimated_calories — BE calculates kcal from macros (4/4/9).
Macros are floats with 1 decimal place, or null when unknown.
"""

from __future__ import annotations

import contextvars
import logging
import os
import re
from typing import List, Optional

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_serializer, model_validator

from engines.llm_router import _parse_json_content, get_llm, resolve_llm_provider
from engines.log_redaction import sanitize_exception_for_log, summarize_text_for_log

from engines.food.curated_products import find_processed_product, product_family_density, product_nutrition
from engines.food.food_query_normalization import FOOD_SEARCH_ALIAS_RULES, translate_english_food_name
try:
    from engines.food.food_engine import category_nutrition
except Exception:  # pragma: no cover - food engine optional
    def category_nutrition(*_args, **_kwargs):
        return None
from engines.food.food_units import (
    FOOD_UNIT_GRAMS as _SHARED_FOOD_UNIT_GRAMS,
    GRAM_UNITS as _G_OR_ML_SPELLINGS,
    MEASURE_OR_SPOON_PATTERN,
    MEASURE_UNIT_PATTERN,
    UNIT_DEFAULT_GRAMS as _SHARED_UNIT_DEFAULT_GRAMS,
    is_measure_unit,
    logged_unit_words,
    food_unit_overrides,
    portion_confidence,
    preferred_basis_unit,
    resolve_portion_grams,
    serving_grams,
    unit_to_grams as _shared_unit_to_grams,
)
from engines.quicklog.diet_personal import (
    confirms_part, is_nutrient_count, keep_meals_apart, restate_measures, restate_people, restate_portions, restate_who_had, spell_out_measures,
    spell_out_shares, weighed_pieces, without_food_particle, without_unclear_counts)
from engines.quicklog.diet_subject import drop_others_items

try:
    from engines.food.food_engine import get_food_engine
except Exception:
    get_food_engine = None
try:
    from engines.food.standard_estimate import standard_table
except Exception:  # pragma: no cover - food engine optional
    def standard_table():
        return None

logger = logging.getLogger(__name__)

_TRUE_VALUES = {"true", "1", "yes", "on"}

# ---------- Schema ----------

class DietParseItem(BaseModel):
    food_name: str
    amount: Optional[float] = None
    unit: Optional[str] = None
    protein_g: Optional[float] = None
    carbs_g: Optional[float] = None
    fat_g: Optional[float] = None
    kcal: Optional[float] = None
    source: Optional[str] = None
    meal_type: Optional[str] = None   # breakfast | lunch | dinner | snack | null
    time_of_day: Optional[str] = None  # "HH:mm" | null

    # Pipeline state, never serialised (private attributes survive model_copy).
    _order_total: bool = PrivateAttr(default=False)
    _not_eaten: bool = PrivateAttr(default=False)            # the LLM marked it as not consumed
    _consumed: Optional[tuple] = PrivateAttr(default=None)   # LLM: (amount, unit) personally eaten
    _fraction: Optional[float] = PrivateAttr(default=None)   # LLM: eaten fraction of `amount`
    # "count": amount/unit already are the eater's own part of an order (no sharing, no fraction);
    # "own": the eater's own dish (no sharing, "반은 남김" still applies).
    _settled: Optional[str] = PrivateAttr(default=None)
    _side_of: Optional[str] = PrivateAttr(default=None)      # part of this main dish's set / tray
    # Grams the LLM's macros were made for, once amount/unit are the user's count ("1그릇" for 410 g).
    _weighed: Optional[float] = PrivateAttr(default=None)
    # (food_name, amount, unit) when the user wrote this weight or volume of this very food; see `_mark_measured`.
    _measured: Optional[tuple] = PrivateAttr(default=None)
    _name_only: bool = PrivateAttr(default=False)            # `_measured`, and the text says nothing else that counts
    # The `StandardEstimate` behind source "db_estimate": publisher, date and spread of the values.
    _reference: Optional[object] = PrivateAttr(default=None)
    _nutrition_basis: Optional[str] = PrivateAttr(default=None)
    _assumed_portion: bool = PrivateAttr(default=False)
    # The text shows that `amount` is not what it says about this food; see `_mark_unwritten`.
    # "unclear": it gives no single amount ("100~150g"); "borrowed": that weight is another food's.
    _unwritten: Optional[str] = PrivateAttr(default=None)

    @model_serializer(mode="wrap")
    def serialize_with_reference(self, handler):
        item = handler(self)
        if self._nutrition_basis:
            item["nutrition_basis"] = self._nutrition_basis
        if self._assumed_portion:
            item["assumed_portion"] = True
        ref = self._reference
        if ref is not None and self.source == ref.source:
            item["reference"] = dict(publisher=ref.publisher, published=ref.published,
                                     food_id=ref.food_id, basis_unit=ref.basis_unit,
                                     other_basis_differs=ref.other_basis_differs, recipe_known=False)
        return item


class ParsedDietLog(BaseModel):
    items: List[DietParseItem] = Field(default_factory=list)


# What the LLM fills in (internal; the public JSON stays ParsedDietLog). Every field is required and
# nullable and no extra key is allowed, which is the subset OpenAI strict structured output accepts.
class LLMDietItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    food_name: str
    eaten: Optional[bool]
    amount: Optional[float]
    unit: Optional[str]
    protein_g: Optional[float]
    carbs_g: Optional[float]
    fat_g: Optional[float]
    consumed_amount: Optional[float]
    consumed_unit: Optional[str]
    consumed_fraction: Optional[float]
    meal_type: Optional[str]
    time_of_day: Optional[str]

    @model_validator(mode="before")
    @classmethod
    def _tolerate_loose_providers(cls, data):
        # providers without strict mode may omit null fields or add keys
        return {name: data.get(name) for name in cls.model_fields} if isinstance(data, dict) else data


class LLMDietLog(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: List[LLMDietItem]


# ---------- Common food table (per 100 g) ----------

_FOOD_PER_100G: dict[str, dict[str, float]] = {
    "닭가슴살": {"protein_g": 31.0, "carbs_g": 0.0,  "fat_g": 3.6},
    "쌀밥":    {"protein_g": 2.4,  "carbs_g": 28.6, "fat_g": 0.3},
    "밥":      {"protein_g": 2.4,  "carbs_g": 28.6, "fat_g": 0.3},
    "잡곡밥":  {"protein_g": 3.1,  "carbs_g": 32.4, "fat_g": 0.7},
    "현미밥":  {"protein_g": 2.6,  "carbs_g": 23.5, "fat_g": 0.9},
    "계란":    {"protein_g": 12.6, "carbs_g": 0.7,  "fat_g": 9.5},
    "달걀":    {"protein_g": 12.6, "carbs_g": 0.7,  "fat_g": 9.5},
    "고구마":  {"protein_g": 1.6,  "carbs_g": 20.1, "fat_g": 0.1},
    "두부":    {"protein_g": 8.1,  "carbs_g": 1.9,  "fat_g": 4.8},
    "연어":    {"protein_g": 20.0, "carbs_g": 0.0,  "fat_g": 13.5},
    "오트밀":  {"protein_g": 16.9, "carbs_g": 66.3, "fat_g": 6.9},
    "삶은 달걀": {"protein_g": 12.6, "carbs_g": 0.7, "fat_g": 9.5},
    # DB(food_db) 에 행이 없는 흔한 항목 (per 100 g / 100 ml)
    "콜라":    {"protein_g": 0.0,  "carbs_g": 10.6, "fat_g": 0.0},
    "사이다":  {"protein_g": 0.0,  "carbs_g": 10.0, "fat_g": 0.0},
    "치킨":    {"protein_g": 19.0, "carbs_g": 9.0,  "fat_g": 15.0},
    # 주류: 알코올 열량(7 kcal/g)은 P/C/F(4/4/9)로 표현되지 않아 kcal 를 명시 (라벨 기준, per 100 ml).
    # 이 값이 없으면 LLM 이 매크로 0 을 써서 소주 1병이 0 kcal 로 기록됐다.
    "맥주":    {"protein_g": 0.4, "carbs_g": 3.5, "fat_g": 0.0, "kcal": 43.0},
    "생맥주":  {"protein_g": 0.4, "carbs_g": 3.5, "fat_g": 0.0, "kcal": 43.0},
    "생맥":    {"protein_g": 0.4, "carbs_g": 3.5, "fat_g": 0.0, "kcal": 43.0},
    "소주":    {"protein_g": 0.0, "carbs_g": 0.5, "fat_g": 0.0, "kcal": 113.0},
    "막걸리":  {"protein_g": 1.3, "carbs_g": 3.0, "fat_g": 0.0, "kcal": 50.0},
    "와인":    {"protein_g": 0.1, "carbs_g": 2.6, "fat_g": 0.0, "kcal": 83.0},
    "레드와인": {"protein_g": 0.1, "carbs_g": 2.6, "fat_g": 0.0, "kcal": 85.0},
    "화이트와인": {"protein_g": 0.1, "carbs_g": 2.6, "fat_g": 0.0, "kcal": 82.0},
    "소맥":    {"protein_g": 0.3, "carbs_g": 2.8, "fat_g": 0.0, "kcal": 60.0},
    "물":      {"protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0, "kcal": 0.0},
    # brand beers / makgeolli / spirits share the generic label values (per 100 ml)
    "카스":    {"protein_g": 0.4, "carbs_g": 3.5, "fat_g": 0.0, "kcal": 43.0},
    "테라":    {"protein_g": 0.4, "carbs_g": 3.5, "fat_g": 0.0, "kcal": 43.0},
    "하이트":  {"protein_g": 0.4, "carbs_g": 3.5, "fat_g": 0.0, "kcal": 43.0},
    "켈리":    {"protein_g": 0.4, "carbs_g": 3.5, "fat_g": 0.0, "kcal": 43.0},
    "장수막걸리": {"protein_g": 1.3, "carbs_g": 3.0, "fat_g": 0.0, "kcal": 50.0},
    "위스키":  {"protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0, "kcal": 250.0},
    "양주":    {"protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0, "kcal": 250.0},
    "하이볼":  {"protein_g": 0.0, "carbs_g": 5.0, "fat_g": 0.0, "kcal": 50.0},
    "논알콜맥주": {"protein_g": 0.2, "carbs_g": 5.0, "fat_g": 0.0, "kcal": 21.0},
    "생수":    {"protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0, "kcal": 0.0},
    # Alcohol: ethanol (7 kcal/g) is not in protein/carbs/fat, so an LLM macro estimate reads
    # ~0 kcal. Category label values per 100 ml (MFDS / 국가표준식품성분표 typical ranges).
    "청하":    {"protein_g": 0.2, "carbs_g": 4.0, "fat_g": 0.0, "kcal": 105.0},
    "청주":    {"protein_g": 0.2, "carbs_g": 4.0, "fat_g": 0.0, "kcal": 110.0},
    "사케":    {"protein_g": 0.2, "carbs_g": 4.0, "fat_g": 0.0, "kcal": 110.0},
    "정종":    {"protein_g": 0.2, "carbs_g": 4.0, "fat_g": 0.0, "kcal": 110.0},
    "고량주":  {"protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0, "kcal": 300.0},
    "백주":    {"protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0, "kcal": 300.0},
    "보드카":  {"protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0, "kcal": 230.0},
    "데킬라":  {"protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0, "kcal": 230.0},
    "진":      {"protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0, "kcal": 230.0},
    "럼":      {"protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0, "kcal": 230.0},
    "복분자주": {"protein_g": 0.2, "carbs_g": 12.0, "fat_g": 0.0, "kcal": 137.0},
    "매실주":  {"protein_g": 0.0, "carbs_g": 12.0, "fat_g": 0.0, "kcal": 150.0},
    "과실주":  {"protein_g": 0.0, "carbs_g": 12.0, "fat_g": 0.0, "kcal": 150.0},
    "과일소주": {"protein_g": 0.0, "carbs_g": 8.0, "fat_g": 0.0, "kcal": 105.0},
    # soju brands: MFDS labels (대선159 88, 새로 89, 좋은데이 89 kcal/100 ml)
    **{brand: {"protein_g": 0.0, "carbs_g": 0.5, "fat_g": 0.0, "kcal": 88.0} for brand in (
        "참이슬", "처음처럼", "진로", "진로이즈백", "대선", "새로", "좋은데이", "한라산", "잎새주",
        "c1", "시원", "맛있는참", "이제우린")},
    # flavoured soju (새로 다래 68) and canned soju highballs (순하리 레몬진/자몽진 9% 53-54)
    **{brand: {"protein_g": 0.0, "carbs_g": 6.0, "fat_g": 0.0, "kcal": 68.0} for brand in (
        "자몽에이슬", "청포도에이슬", "자두에이슬", "새로 다래", "새로다래", "새로 오미자")},
    **{brand: {"protein_g": 0.0, "carbs_g": 4.0, "fat_g": 0.0, "kcal": 53.0} for brand in (
        "순하리", "순하리 레몬진", "레몬진", "자몽진", "순하리 자몽진")},
    # drinks missing from the generic DB (label values per 100 ml); their names otherwise
    # land on look-alike rows (파워에이드 -> 라임에이드, 몬스터 -> 몬스터 아이스크림)
    "파워에이드": {"protein_g": 0.0, "carbs_g": 3.0, "fat_g": 0.0, "kcal": 12.0},
    "게토레이": {"protein_g": 0.0, "carbs_g": 6.0, "fat_g": 0.0, "kcal": 24.0},
    "몬스터":  {"protein_g": 0.0, "carbs_g": 11.5, "fat_g": 0.0, "kcal": 47.0},
    "몬스터 에너지": {"protein_g": 0.0, "carbs_g": 11.5, "fat_g": 0.0, "kcal": 47.0},
    "몬스터 울트라": {"protein_g": 0.0, "carbs_g": 0.9, "fat_g": 0.0, "kcal": 3.0},
    "레드불":  {"protein_g": 0.0, "carbs_g": 11.0, "fat_g": 0.0, "kcal": 46.0},
    # protein powders (label category values per 100 g; 1 스쿱 = 30 g)
    **{name: {"protein_g": 75.0, "carbs_g": 10.0, "fat_g": 6.0, "kcal": 390.0} for name in (
        "프로틴", "웨이 프로틴", "웨이프로틴", "프로틴 파우더", "단백질 파우더", "단백질 보충제", "WPI", "wpi")},
    # supplement capsules (per 100 g; one 알 ≈ 1 g, see food_units): fish-oil softgel ≈ 9 kcal
    "오메가3":  {"protein_g": 0.0, "carbs_g": 0.0, "fat_g": 100.0, "kcal": 900.0},
    "멀티비타민": {"protein_g": 0.0, "carbs_g": 60.0, "fat_g": 0.0, "kcal": 250.0},
    "종합비타민": {"protein_g": 0.0, "carbs_g": 60.0, "fat_g": 0.0, "kcal": 250.0},
}

_GRAM_UNITS = {"g", "gram", "grams", "그램", "ml", "밀리리터", "cc"}

# ---------- Unit → gram conversion tables ----------
# 단일 출처: engines/food/food_units.py (food_engine 과 공유). 모든 값은 추정 기본값.
_UNIT_DEFAULT_GRAMS: dict[str, float] = _SHARED_UNIT_DEFAULT_GRAMS
_FOOD_UNIT_GRAMS: dict[str, dict[str, float]] = _SHARED_FOOD_UNIT_GRAMS


def _unit_to_grams(food_name: str, unit: str | None) -> float | None:
    """비그램 단위를 gram으로 환산. 변환 불가면 None 반환."""
    return _shared_unit_to_grams(food_name, unit)


# Spellings food_units has no weight for: "라면 1봉" would be a generic 100 g instead of one 봉지.
_UNIT_LOOKUP_ALIASES = {"봉": "봉지", "사발": "그릇"}


def _lookup_unit(food_name: str | None, unit: str | None) -> str | None:
    """The unit to look weights up by. The logged unit stays the one the user wrote."""
    key = (unit or "").strip().lower()
    return unit if key in food_unit_overrides(food_name) else _UNIT_LOOKUP_ALIASES.get(key, unit)


def _portion_grams(food_name: str | None, amount, unit: str | None) -> float | None:
    return resolve_portion_grams(food_name, amount, _lookup_unit(food_name, unit))


# ---------- Regex patterns ----------

_MEAL_OF_WORD = {"아침": "breakfast", "조식": "breakfast", "점심": "lunch", "중식": "lunch",
                 "저녁": "dinner", "석식": "dinner", "간식": "snack", "야식": "snack"}

_TIME_RE = re.compile(r"(\d{1,2})시\s*(\d{1,2})?\s*분?|(\d{1,2}):(\d{2})")

_BASE_UNIT_WORDS = (
    "g|그램|ml|공기|개|알|인분|스쿱|조각|캔|병|그릇|봉지|팩|컵|잔|장|모|줄|쪽|"
    "줌|접시|마리|판|송이|통|봉|입|사발|대접|리터|"
    "뚝배기|냄비|피스|덩이|"  # food_units weighs them. 점, 젓가락 and 토막 have no known weight and stay unread.
    "근(?![데처육력래])"  # 600 g, but not "1/2 근데"
)
# A count may end the sentence as its predicate: "1개였어", "6개야" ("1줄이었어" is covered by 이), or the
# clause: "라면은 1개고 김밥은 …".
_COPULA_START = r"였|야(?![가-힣])|예요|입니다|임(?![가-힣])|고(?![가-힣])|인데(?![가-힣])"
_COPULA = r"(?:(?:이?였|이었)[가-힣]*|이?야|이?에요|예요|입니다|임|이?고|인데)"
_CHANGED_TO_AHEAD = r"(?:으로|로)(?=\s*(?:정정|수정|변경|바꿔|고쳐))"  # "한 줄로 정정"
_UNIT_WORDS = logged_unit_words(_BASE_UNIT_WORDS)
_AMOUNT_UNIT_RE = re.compile(
    r"(?P<food>[가-힣A-Za-z][가-힣A-Za-z0-9\s]{0,20}?)"
    # digits glued to a name are part of it ("오메가3", "비타민D3", "B12"), not an amount
    # and the 500 of "500 mg짜리 2알" is the size of one piece, not a bare amount
    rf"\s*(?<!오메가)(?<![A-Za-z])(?P<amount>\d+(?:\.\d+)?)(?!\s*{MEASURE_UNIT_PATTERN}(?:짜리|\s+짜리\s*\d))\s*"
    rf"(?P<unit>{_UNIT_WORDS})?"
    # a particle may follow the unit ("반공기에", "1/3공기만", "2개씩"); a dot only ends the number
    # when no digit follows ("우유 0.5L" is not 0)
    r"(?=[\s,!?~)]|\.(?!\d)|$|만|씩|정도|쯤|이랑|랑|에|을|를|은|는|도|하고|과|와|이|가|의|밖에|나(?![가-힣])"
    rf"|{_COPULA_START})",
    re.IGNORECASE,
)
# A written quantity ("2조각") and what may follow its unit.
_QTY_PLAIN = rf"(?<![A-Za-z\d.])\d+(?:\.\d+)?\s*(?:{_UNIT_WORDS})"
_UNIT_END = (r"(?=[\s,.!?~/()]|$|만|씩|정도|쯤|이랑|랑|에|을|를|은|는|도|하고|과|와|이|가|의|밖에|까지|짜리"
             rf"|(?:나|으로|로)(?![가-힣])|{_COPULA_START})")
_COPULA_AFTER_QTY_RE = re.compile(rf"(?P<qty>{_QTY_PLAIN}){_COPULA}(?![가-힣])", re.IGNORECASE)
# "1인당", "한 사람당": the counts that follow are for each person.
_PER_HEAD_RE = re.compile(r"(?:(?:\d+|한)\s*)?(?:인|명|사람)당(?![가-힣])")

# Korean number words before a unit ("한 공기", "두 조각", "반 팩", "열댓 개").
_KOREAN_NUMBERS = {
    "한": 1, "하나": 1, "두": 2, "둘": 2, "세": 3, "셋": 3, "석": 3, "네": 4, "넷": 4, "넉": 4,
    "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9, "열": 10, "열댓": 12, "스무": 20,
    "반": 0.5,
}
_NATIVE_TENS = {"열": 10, "스물": 20, "서른": 30, "마흔": 40, "쉰": 50}
_NATIVE_ONES = {"한": 1, "두": 2, "세": 3, "네": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9}
_KOREAN_NUMBERS.update({ten: value for ten, value in _NATIVE_TENS.items() if ten != "스물"})
_KOREAN_NUMBERS.update({ten + one: tens + ones for ten, tens in _NATIVE_TENS.items() for one, ones in _NATIVE_ONES.items()})
_KOREAN_NUMBER_UNIT_RE = re.compile(
    rf"(?<![가-힣])(?P<num>(?:{'|'.join(_NATIVE_TENS)})\s?(?:{'|'.join(_NATIVE_ONES)})|서른|마흔|쉰|"
    r"열댓|다섯|여섯|일곱|여덟|아홉|하나|스무|한|두|둘|세|셋|석|네|넷|넉|열|반)"
    rf"\s*(?P<unit>{_UNIT_WORDS})"
    r"(?=[\s,.!?~)(]|$|만|씩|정도|쯤|이랑|랑|에|을|를|은|는|도|하고|과|와|이|가|의|밖에|나(?![가-힣])"
    rf"|{_COPULA_START}|{_CHANGED_TO_AHEAD})"
)
# "한 열댓개" / "한 3개": 한 = "about", not one.
_APPROX_HAN_RE = re.compile(r"(?<![가-힣])한\s+(?=\d|열댓|다섯|여섯|일곱|여덟|아홉|스무|스물|서른|마흔|쉰|열)")
# "1 작은 술" is the unit 작은술, not one piece.
_SPACED_SPOON_RE = re.compile(
    rf"(?P<n>(?:\d|(?<![가-힣])(?:{'|'.join(_KOREAN_NUMBERS)}))\s*)(?P<size>큰|작은)\s+술{_UNIT_END}")
# "500 mg 2알", "1.25 L x 2병", "200 g짜리 2개": the size of one piece, then the count of the pieces.
_SIZED_PIECES_RE = re.compile(
    rf"(?<![A-Za-z\d.])(?P<size>\d+(?:\.\d+)?)\s*(?P<measure>{MEASURE_UNIT_PATTERN})\s*(?:짜리\s*)?(?:[xX×*]\s*)?"
    rf"(?P<n>\d+(?:\.\d+)?)\s*(?P<unit>{_UNIT_WORDS}){_UNIT_END}", re.IGNORECASE)
# What a measure leaves in the name of a food: "루테인 500mg", "ml짜리 우유", the "L" of "콜라 1.25L 1병", "큰 술로 계란".
_SIZE_IN_NAME_RE = re.compile(
    rf"(?<!\S)(?:\d+(?:\.\d+)?\s*)?{MEASURE_OR_SPOON_PATTERN}(?:\s*짜리|로)?(?:\s*[xX])?(?!\S)", re.IGNORECASE)
# A measure that _UNIT_WORDS leaves out because it may not be the amount ("1 kg 고구마", "1 큰 술 남겼어"). The number
# before it is no bare count either, except before the adverb 미리 ("만두 2 미리 먹음").
_UNREAD_UNIT_RE = re.compile(rf"\s+(?!미리\s){MEASURE_OR_SPOON_PATTERN}(?![A-Za-z])")
_FRACTION_UNIT_RE = re.compile(rf"(?P<a>\d+)\s*/\s*(?P<b>\d+)\s*(?P<unit>{_UNIT_WORDS})")
# "1개 반", "한 공기 반" -> +0.5 ("1개 반 남김" is one, half of it left)
_AND_HALF_RE = re.compile(
    rf"(?P<n>\d+(?:\.\d+)?)\s*(?P<unit>{_UNIT_WORDS})\s*반(?![가-힣])(?!\s*(?:정도\s*)?(?:남[기김겼긴]|버[리림렸]))")


def _fmt_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.3f}".rstrip("0")


# Amounts written in another notation. Each needs its unit right behind it: "3분의 1은 내가" is a share and
# "사과 1,계란 2개" are two foods.
_THOUSANDS_RE = re.compile(rf"(?<![\d.,])\d{{1,3}}(?:,\d{{3}})+(?=(?:\.\d+)?\s*{MEASURE_UNIT_PATTERN}(?![A-Za-z]))")
_PART_OF_UNIT_RE = re.compile(rf"(?<![\d./])(?P<b>[1-9]\d?)\s*분의\s*(?P<a>\d{{1,2}})(?=\s*(?:{_UNIT_WORDS}){_UNIT_END})")
_FRACTION_SIGNS = {"½": 1 / 2, "⅓": 1 / 3, "⅔": 2 / 3, "¼": 1 / 4, "¾": 3 / 4}
_FRACTION_SIGN_RE = re.compile(
    rf"(?<![\d.,/])(?P<n>\d*)(?P<sign>[{''.join(_FRACTION_SIGNS)}])(?=\s*(?:{_UNIT_WORDS}){_UNIT_END})")
_QUARTER_RE = re.compile(rf"(?<![가-힣])반의\s?반(?=\s*(?:{_UNIT_WORDS}){_UNIT_END})")
_SINO_DIGITS = {digit: value for value, digit in enumerate("일이삼사오육칠팔구", 1)}
_SINO_MEASURE_RE = re.compile(
    r"(?<![가-힣])(?=[이삼사오육칠팔구]?[십백천])(?P<k>[이삼사오육칠팔구]?천)?(?P<h>[이삼사오육칠팔구]?백)?(?P<t>[이삼사오육칠팔구]?십)?"
    rf"(?P<o>[일이삼사오육칠팔구])?\s*(?P<unit>g|ml|cc|㎖|그램|그람|밀리리터|밀리|미리리터|미리|씨씨){_UNIT_END}", re.IGNORECASE)


def _sino_value(m: re.Match) -> int:
    total = _SINO_DIGITS.get(m["o"], 0)
    for part, size in ((m["k"], 1000), (m["h"], 100), (m["t"], 10)):
        if part:
            total += _SINO_DIGITS.get(part[:-1], 1) * size
    return total


def _measures_in_digits(text: str) -> str:
    """"1,000g" -> "1000g", "이백 그램" -> "200g", "백 cc" -> "100ml"."""
    text = _THOUSANDS_RE.sub(lambda m: m.group().replace(",", ""), text)
    return _SINO_MEASURE_RE.sub(lambda m: f"{_sino_value(m)}{preferred_basis_unit(m['unit'])}", text)


def _write_amounts_in_digits(text: str) -> str:
    """`_measures_in_digits`, and "3분의 1공기" -> "0.333공기", "1½공기" -> "1.5공기"."""
    text = _measures_in_digits(text)
    text = _PART_OF_UNIT_RE.sub(lambda m: _fmt_number(int(m["a"]) / int(m["b"])), text)
    text = _FRACTION_SIGN_RE.sub(lambda m: _fmt_number(int(m["n"] or 0) + _FRACTION_SIGNS[m["sign"]]), text)
    return _QUARTER_RE.sub("0.25", text)


def _normalize_number_words(text: str) -> str:
    """Rewrite Korean number words / fractions before a unit as digits for the regex parser."""
    text = _write_amounts_in_digits(text)
    text = _SPACED_SPOON_RE.sub(r"\g<n>\g<size> 술", _APPROX_HAN_RE.sub("", text))  # one space, as in _UNIT_WORDS
    # Bare counting words without a unit ("햄버거 하나", "사과 둘") are pieces.
    text = re.sub(r"(?<![가-힣])(하나|둘|셋|넷)(?=[\s,.!?~)]|$|랑|이랑|하고|만|씩|도|를|을|는|은|와|과|에|만"
                  rf"|{_COPULA_START}|{_CHANGED_TO_AHEAD})",
                  lambda m: f"{_KOREAN_NUMBERS[m.group(1)]}개", text)
    text = _FRACTION_UNIT_RE.sub(
        lambda m: f"{_fmt_number(int(m['a']) / max(1, int(m['b'])))}{m['unit']}", text)
    text = _KOREAN_NUMBER_UNIT_RE.sub(
        lambda m: f"{_fmt_number(_KOREAN_NUMBERS[''.join(m['num'].split())])}{m['unit']}", text)
    text = _AND_HALF_RE.sub(lambda m: f"{_fmt_number(float(m['n']) + 0.5)}{m['unit']}", text)
    return _read_in_advance(text) if "미리" in text else text


# ---------- spoken corrections in the text ----------
# "김밥 2줄 아니 1줄", "1공기가 아니라 2공기", "둘이서 아니 셋이서": the measure said before the marker
# was taken back. It is cut from the text once, so every later rule reads only the corrected one.
_RETRACTION = (r"(?:(?<![가-힣])(?:아|앗|엇|어)[\s,.~…!]*)?아(?:니(?:다|야|지|고|라|네|구나|요|에요)?|닌데)(?![가-힣])"
               r"|정정|수정(?!과)")
_RETRACTION_RE = re.compile(_RETRACTION)
_SPOKEN_SEP = r"[\s,.!?~…:;ㅋㅎㅠ(]*"
# a particle and a finished eating verb may stand between ("2개 먹었어 아니다 3개"); "먹고 / 시켜서"
# go on with something else
_EATEN_TAIL = r"(?:(?:먹|마[시셨신심]|드[셨심]|시[켜켰킴])[가-힣]*(?<![고서]))?"
_RETRACTED_TAIL = r"\s*(?:이|가|은|는|을|를|도|만|정도|쯤)?\s*" + _EATEN_TAIL + _SPOKEN_SEP
# "아 1공기 더", "아 2조각 남겼어", "아니 1줄에 5천원": more food, a leftover or a price, not a new count
_NOT_RESTATED = (r"(?!\s*(?:은|는|을|를|만|정도|쯤)?\s*(?:더|또|추가|남|버[리림렸]|줬|주고|줌"
                 r"|먹(?:으|을|었(?:어야|으면)|고\s*싶)|마(?:실|시(?:려|면|고\s*싶)))"  # a wish, a plan, a regret
                 r"|에\s*(?:\d|[가-힣]{0,3}원))")
_PEOPLE_WORD = r"(?<![가-힣0-9])(?:[둘셋넷]|(?:\d{1,2}|두|세|네|다섯|여섯|일곱|여덟|아홉|열)\s*명)이서?"
_PART_WORD = (r"(?:(?<![\d./])\d{1,2}\s*/\s*\d{1,2}(?![\d/])|\d{1,2}\s*분의\s*\d{1,2}"
              r"|(?<![가-힣])(?:절반|반)(?![가-힣]*(?:찬|죽|숙)))")
_RETRACTED_RES = (
    re.compile(rf"{_QTY_PLAIN}{_RETRACTED_TAIL}(?:{_RETRACTION}){_SPOKEN_SEP}(?:(?:다시|그게|사실|참)\s*)?"
               rf"(?={_QTY_PLAIN}{_UNIT_END}{_NOT_RESTATED})", re.IGNORECASE),
    # a bare "아" only corrects a count of the same unit ("한 그릇 아 반 그릇만")
    re.compile(rf"(?<![A-Za-z\d.])\d+(?:\.\d+)?\s*(?P<unit>{_UNIT_WORDS}){_RETRACTED_TAIL}(?<![가-힣])아[\s,.~…!]+"
               rf"(?=\d+(?:\.\d+)?\s*(?P=unit){_UNIT_END}{_NOT_RESTATED})", re.IGNORECASE),
    # "1개 말고 2개 먹었어": another count of the same food, not a refused food
    re.compile(rf"{_QTY_PLAIN}\s*(?:이|가|을|를)?\s*(?:말고(?!도)|대신에?)\s*"
               rf"(?={_QTY_PLAIN}\s*(?:만|정도|쯤|씩|을|를|이나|나)?\s*(?:$|[,.!?~)]|먹|마[시셨신심]|드[셨심]))",
               re.IGNORECASE),
    re.compile(rf"{_PEOPLE_WORD}{_SPOKEN_SEP}(?:{_RETRACTION}){_SPOKEN_SEP}(?={_PEOPLE_WORD})"),
    re.compile(rf"{_PART_WORD}\s*(?:은|는|만|정도|쯤)?\s*{_EATEN_TAIL}{_SPOKEN_SEP}(?:{_RETRACTION}){_SPOKEN_SEP}"
               rf"(?={_PART_WORD})"),
)


def _unit_of(quantity: str) -> str:
    return re.sub(r"[\d.\s]", "", quantity).lower()


def _food_bodies(names) -> dict[str, str]:
    """Compact food name -> a pattern that finds it however it is spaced."""
    return {key: r"\s*".join(map(re.escape, key)) for key in map(_compact_name, names) if key}


def _counted_foods(said: str, bodies: dict[str, str]) -> list[tuple[re.Match, Optional[str]]]:
    """Every written count with the food named last before it, or the one right after it when a new list
    entry or clause begins with the count ("맥주 마시고 2조각 피자")."""
    spots = [(hit.end(), -hit.start(), key) for key, body in bodies.items()
             for hit in re.finditer(body, said, re.IGNORECASE)]
    counted = []
    for qty in re.finditer(_QTY_PLAIN, said, re.IGNORECASE):
        before, ahead = max((s for s in spots if s[0] <= qty.start()), default=None), None
        if before is None or re.compile(r"(?:랑|고|와|과|[,.!?\n])\s*$").search(said, before[0], qty.start()):
            name_start = re.compile(r"\s*(?:의|짜리)?\s*").match(said, qty.end()).end()
            ahead = max((s for s in spots if -s[1] == name_start), default=None)
        counted.append((qty, (ahead or before or (0, 0, None))[2]))
    return counted


def _retracted_count(text: str, counts: list, key: str, new: str, meal: str | None, until: int,
                     explicit: bool = False) -> re.Match | None:
    """The count of food `key` that `new` replaces: its last one, in the same unit when there is one.
    A meal named with the correction selects that meal; without one it does not reach an earlier meal,
    unless the wording is an `explicit` correction and the food was counted only once."""
    mine = [qty for qty, food in counts if food == key
            and (not meal or _meal_before(text, qty.start()) == _extract_meal_type(meal))]
    old = next((q for q in reversed(mine) if _unit_of(q.group()) == _unit_of(new)), mine[-1] if mine else None)
    if old is None or meal or (explicit and len(mine) == 1):
        return old
    return None if _MEAL_WORD_RE.search(text, old.end(), until) else old


_COUNT_TAIL_RE = re.compile(rf"(?:씩)?(?:만|정도|쯤)?(?:을|를|은|는)?(?:{_COPULA}|(?:이|가)?\s*맞[가-힣]*)?(?![가-힣])")


def _with_counts(text: str, swaps: list[tuple[re.Match, str]], cut_start: int, cut_end: int) -> str:
    """`text` with every (old count, new count) swapped in place and the spoken correction cut out."""
    said = text[:cut_start]
    for old, new in sorted(swaps, key=lambda swap: -swap[0].start()):
        said = f"{said[:old.start()]}{new}{said[old.end():]}"
    tail = _COUNT_TAIL_RE.match(text, cut_end)
    return f"{said} {text[tail.end() if tail else cut_end:]}"


# "정정할게", "바꿔줘": a request about the log. "바꿔야지", "내일부터는 … 변경": a plan about the next meal.
_CHANGE_REQUEST = (r"(?:(?:정정|수정|변경)(?![가-힣\s]*(?:야지|야겠|려고|까))[가-힣]*(?:\s*(?:줘|주세요|할게|부탁)[가-힣]*)?"
                   r"|(?:바꿔|고쳐)\s*(?:줘|주세요|주라|줄래)[가-힣]*)")
_FROM_NOW_ON_RE = re.compile(r"내일|모레|앞으로|이제부터|다음\s*(?:에|엔|번|부터|주)")

# What may stand between the marker and the new count: "아니 근데 내가 먹은 건 1줄", "정정할게, 1줄".
_SUBJECT = r"(?<![가-힣])(?:나는|난|내가|저는|제가|나|(?:먹은|마신)\s*(?:건|거는|거|것은|게))(?![가-힣])"
_ASIDE = (r"(?:(?:(?:다시|그게|그건|사실은?|실은|참|맞다|근데|그런데|진짜|정말|아마|원래|그냥|딱|겨우|약|음|어|에서|잠깐만?|잠시만요?"
          r"|생각해\s*보니까?|다시\s*보니까?|실제로는?|정확히는?|정확하게는?|잘못\s*(?:적|썼|말|입력|봤)[가-힣]*|미안[가-힣]*"
          rf"|할게요?|합니다|해요|하자면|해\s*(?:줘|주세요)|부탁[가-힣]*)(?![가-힣])|{_SUBJECT}){_SPOKEN_SEP})*")
_THING = r"(?:말한|적은|쓴|먹은|시킨|나온)?\s*(?:거|건|것|꺼|껀|메뉴|음식)"
_NTH = (rf"(?:(?:첫|두|세)\s*번째|첫째|둘째|셋째|[123]번째)(?:\s*{_THING})?"
        rf"|(?:맨\s*)?(?:앞|처음|먼저|마지막|뒤)(?:에|의)?\s*{_THING}|마지막(?=은|는)")
_NTH_INDEX = {"첫": 0, "1": 0, "앞": 0, "처": 0, "먼": 0, "두": 1, "둘": 1, "2": 1, "세": 2, "셋": 2, "3": 2, "마": -1, "뒤": -1}
# "둘 다 1줄": the number word counts the foods, not pieces of one.
_ALL_OF_THEM_RE = re.compile(r"(?<![가-힣])(?P<n>[둘셋넷])\s+다(?![가-힣])")
# A count that can be the new one: not "1줄도", "1줄에 4천원", "1줄이 왜 이렇게 커".
_NEW_COUNT = rf"{_UNIT_END}{_NOT_RESTATED}(?!\s*(?:도|까지|짜리)(?![가-힣])|에(?![가-힣])|(?:이|가)\s+(?!맞|정확))"
_NEW_COUNT_RE = re.compile(rf"{_QTY_PLAIN}(?:씩)?{_NEW_COUNT}", re.IGNORECASE)
# `weak`: "아 맞다 1줄이었어" corrects only as a statement. `instead`: only "2줄 말고 1줄" with the 2줄 said before.
_LOOSE_MARKER_RE = re.compile(
    rf"(?P<strong>{_RETRACTION}|잘못\s*(?:적었|썼|말했|입력했|봤)[가-힣]*)|(?P<instead>말고(?!도)|대신에?)"
    r"|(?P<weak>(?<![가-힣])(?:아|앗|엇|어)[\s,.~…!]+(?:(?:맞다|참)(?![가-힣]))?)")
_MARKED_AFTER_RE = re.compile(
    rf"{_QTY_PLAIN}(?:씩)?(?:\s*(?:으로|로|{_COPULA})?{_SPOKEN_SEP}(?!수정과){_CHANGE_REQUEST}|(?:이|가)\s*맞(?:아|음|습|네|다)[가-힣]*)",
    re.IGNORECASE)
_HESITATION_RE = re.compile(r"(?:(?<![가-힣])(?:아|앗|엇|어|음|잠깐만?|잠시만요?)[\s,.~…!]+)+$")
# "배고픈 건 아닌데", "콜라 안 마신 건 아니고": what is denied is no count.
_OTHER_DENIAL_RE = re.compile(r"(?<!먹은)(?<!마신)(?<!시킨)\s(?:건|게|거|것[은이])\s*$|(?:안|못)\s*(?:먹은|마신|시킨)\s*(?:건|게|거|것[은이])\s*$")
_JUST_BEFORE_RE = re.compile(_RETRACTED_TAIL)
_AND_ALSO_RE = re.compile(r"\s*(?:만|정도|쯤)?\s*(?:이랑|랑|하고|과|와|그리고|이?었고|였고|이?고|이?며|인데|,|(?:먹|마시|먹었|마셨)고)?\s*")
_POURED_NAME_RE = re.compile(r"우유|두유|요구르트|식혜|와인|하이볼|(?:물|주|국|탕)$")


def _same_count(a: str, b: str) -> bool:
    return _compact_name(a).lower() == _compact_name(b).lower()


def _restated_re(bodies: dict[str, str], end: str) -> re.Pattern:
    """A count said again, with what it says about its food: "첫 번째 건 …", "둘 다 …", a logged name, any
    other word ("제육은 …"), or nothing."""
    names = "|".join(bodies[key] for key in sorted(bodies, key=len, reverse=True)) or r"(?!)"
    return re.compile(
        rf"{_SPOKEN_SEP}(?P<aside>{_ASIDE})(?P<meal>{_MEAL_WORD_RE.pattern}\s*)?"
        rf"(?:(?:(?P<nth>{_NTH})|(?P<all>[둘셋넷]다|모두|각각)|(?P<name>{names})"
        r"|(?P<word>[가-힣A-Za-z]+(?:\s+[가-힣A-Za-z]+)??))"
        rf"\s*(?:은|는|이|가|을|를)?(?![가-힣A-Za-z]){_SPOKEN_SEP}(?P<then>{_ASIDE}))?"
        rf"(?P<qty>{_QTY_PLAIN})(?P<each>씩)?{end}", re.IGNORECASE)


def _refers(said: re.Match) -> bool:
    return bool(said["nth"] or said["all"] or said["name"] or said["word"])


def _is_own_part(text: str, said: re.Match, until: int) -> bool:
    """"셋이서 만두 9개 시켰어 아니 나는 4개": the eater's part of an order, not another size of the order."""
    return bool(re.search(_SUBJECT, f"{said['aside']} {said['then'] or ''}") and _ORDER_CONTEXT_RE.search(text, 0, until))


def _clause_begin(text: str, pos: int) -> int:
    """Where the statement at `pos` begins: after the last count, eating verb or punctuation."""
    ends = [m.end() for regex in (_HARD_BREAK_RE, _ATE_RE, re.compile(_QTY_PLAIN, re.IGNORECASE))
            for m in regex.finditer(text, 0, pos)]
    return max(ends, default=0)


def _foods_in_order(said: str, bodies: dict[str, str]) -> list[str]:
    spots = sorted((hit.start(), -hit.end(), key) for key, body in bodies.items()
                   for hit in re.finditer(body, said, re.IGNORECASE))
    order, reach = [], 0
    for _start, end, key in spots:
        if -end > reach:  # else it stands inside a longer name
            reach = -end
            order.append(key)
    return order


def _is_short_for(word: str, food: str) -> bool:
    """"제육" / "아아" / "밥" for 제육볶음 / 아이스아메리카노 / 공기밥."""
    if len(word) >= len(food):
        return False
    letters = iter(food)
    return food.endswith(word) if len(word) == 1 else (
        word in food or (word[:1] == food[0] and all(letter in letters for letter in word)))


def _foods_called(said: re.Match, foods: list[str], own_names: bool) -> list[str]:
    """The counted `foods` that the word in `said` may stand for. `own_names`: the names come from the LLM, so
    a logged name that was not counted before is another food."""
    called = said["name"] or said["word"]
    words = [_compact_name(part) for part in (called, called.split()[-1])]
    words += [word[:-1] for word in words if len(word) > 1 and word[-1] in "은는이가을를"]
    exact = [food for food in foods if food.lower() in {word.lower() for word in words}]
    if exact or (said["name"] and own_names):
        return exact[:1]
    return [food for food in foods if any(
        _is_short_for(word, food) or (own_names and len(food) >= 2 and word.endswith(food)) for word in words)]


def _is_poured(food: str) -> bool:
    return bool(_DRINK_NAME_RE.search(food) or _POURED_NAME_RE.search(food))


def _may_become(food: str, said: str, unit: str) -> bool:
    """`food`, counted in `said`, may be corrected to a count in `unit`: a volume only for a drink."""
    if unit == said or _may_be_counted_in(food, said, unit):
        return True
    if preferred_basis_unit(unit) == "ml" and unit not in {"캔", "병"}:
        return _is_poured(food)
    return unit in GRAM_LIKE_UNITS


def _reads_count(food: str, amount: float | None, unit: str | None, written: str) -> bool:
    """The LLM's `amount` is the written count, or the weight of it."""
    number, said = float(re.match(r"[\d.]+", written)[0]), _unit_of(written)
    unit, said = ("g" if u == "그램" else u for u in ((unit or "개").strip().lower(), said))
    if amount is None:
        return False
    if unit == said:
        return abs(amount - number) <= 0.01
    if unit not in GRAM_LIKE_UNITS or said in GRAM_LIKE_UNITS:
        return False
    weight, expected = _portion_grams(food, amount, unit), _portion_grams(food, number, said)
    return bool(weight and expected) and abs(weight - expected) <= 0.05 * expected


def _llm_reads(taken, food: str, written: str) -> bool:
    """The LLM logged `food` once, in the amount `written`."""
    mine = [item for item in taken or () if _compact_name(item.food_name) == food]
    return len(mine) == 1 and _reads_count(food, *(mine[0]._consumed or (mine[0].amount, mine[0].unit)), written)


def _foods_the_llm_corrected(taken, counts: list, new: str) -> list[str]:
    """The foods whose logged amount is `new` and none of the counts the text gave them before."""
    return [food for food in dict.fromkeys(food for _qty, food in counts if food) if _llm_reads(taken, food, new)
            and not any(_llm_reads(taken, food, qty.group()) for qty, other in counts if other == food)]


def _counts_meant(text: str, said: re.Match, new: str, counts: list, until: int, bodies: dict[str, str], taken,
                  *, explicit: bool = False, was_said: bool = False, follows: bool = False) -> list[re.Match]:
    """The earlier counts that `new` replaces, given what `said` tells about their food; [] when that is unclear.
    A name or an ordinal decides, then the unit. The LLM's own reading decides where the wording leaves it open.
    `was_said`: `counts` are only those equal to the count taken back. `follows`: the new count comes right
    after the last one, which `_RETRACTED_RES` corrects."""
    unit, meal = _unit_of(new), said["meal"]
    if meal:
        counts = [(qty, food) for qty, food in counts if _meal_before(text, qty.start()) == _extract_meal_type(meal)]
    units = {food: _unit_of(qty.group()) for qty, food in counts if food}  # the last unit of each food
    foods = list(units)
    if not foods:
        return []
    alike = [food for food in foods if any(
        other == food and _unit_of(qty.group()) == unit and not _same_count(qty.group(), new) for qty, other in counts)]
    corrected = _foods_the_llm_corrected(taken, counts, new)
    if said["all"]:
        meant, explicit = [food for food in foods if units[food] == unit], True
    elif said["nth"]:
        named, index = _foods_in_order(text[:until], bodies), _NTH_INDEX[re.sub(r"^맨\s*", "", said["nth"])[0]]
        meant, explicit = named[index:][:1], True
        if meant and meant[0] in units and alike and meant[0] not in alike and not _may_become(meant[0], units[meant[0]], unit):
            meant = []  # "두 번째 건 1줄", but the first food is the one counted in 줄
    elif said["name"] or said["word"]:
        meant = _foods_called(said, foods, taken is not None)
        if not said["name"] or meant and _compact_name(said["name"]).lower() != meant[0].lower():
            meant = [food for food in meant if units[food] == unit or (taken is not None and _may_become(food, units[food], unit))]
            explicit = True
            if len(meant) != 1:
                meant = corrected if len(corrected) == 1 and (not meant or corrected[0] in meant) else []
    else:
        last_qty, last = counts[-1]
        named = _foods_in_order(text[:until], bodies)[-1]
        known = food_unit_overrides(named)
        if last is None:
            return []
        if not meal and not was_said and named not in foods and (unit in known or not known):
            meant = corrected if len(corrected) == 1 else []  # "사과 2개랑 바나나 먹었어 아니 1개"
        else:
            choice = last if _may_become(last, units[last], unit) and (meal or was_said or named in foods) else None
            if len(corrected) == 1 and (choice is None or _llm_reads(taken, last, last_qty.group())):
                choice, explicit = corrected[0], True
            if choice is None and len(alike) == 1:
                choice = alike[0]
            if choice is None and preferred_basis_unit(unit) == "ml" and unit not in {"캔", "병"}:
                poured = [food for food in foods if _is_poured(food)]
                choice = poured[0] if len(poured) == 1 else None
            meant = [] if choice is None or (follows and choice == last) else [choice]
    olds = [_retracted_count(text, counts, food, new, meal, until, explicit) for food in meant]
    return [] if None in olds else olds


def _swaps(text: str, olds: list[re.Match], said: re.Match) -> list[tuple[re.Match, str]]:
    """(old count, new count) pairs. "아니 만두는 5개씩" makes a total a count per person, and "아니 4개" for
    "5개씩" leaves it one."""
    each = said["each"] and not said["all"]
    return [(old, said["qty"] + ("씩" if each and not text.startswith("씩", old.end()) else "")) for old in olds]


def _replace_restated_food(text: str, names, taken=None) -> str:
    """"스콘 1개랑 라떼 1잔 아 아니다 스콘 2개" -> "스콘 2개랑 라떼 1잔". Several foods may be said again
    ("아니 김밥은 1줄이고 라면은 2개야"), a meal may say which count is meant ("아니 아침에 계란 1개"), and the food
    may be named loosely or not at all (`_counts_meant`). `taken`: the LLM's items, None without an LLM."""
    bodies = _food_bodies(names)
    for marker in _LOOSE_MARKER_RE.finditer(text):
        until = marker.start()
        counts = _counted_foods(text[:until], bodies)
        if not counts:
            continue
        again = _restated_re(bodies, _NEW_COUNT)  # slow to build, so only for a log with a marker
        new = again.match(text, marker.end())
        if new is None or _is_own_part(text, new, until):
            continue
        last = counts[-1][0]
        if _OTHER_DENIAL_RE.search(text, last.end(), until) or (
                marker["weak"] and not re.compile(_COPULA).match(text, new.end())):
            continue
        if not _refers(new) and re.compile(r"\s*(?:이|가)?\s*").fullmatch(text, last.end(), until):
            # "… 먹었어. 2줄이 아니라 1줄이야": the count taken back is said again as well
            begin = _clause_begin(text, last.start())
            was = _restated_re(bodies, "").match(text, begin)
            earlier = [(qty, food) for qty, food in counts if qty.end() <= begin and _same_count(qty.group(), last.group())]
            if earlier and was and was.start("qty") == last.start():
                olds = _counts_meant(text, was, new["qty"], earlier, begin, bodies, taken, explicit=True, was_said=True)
                if olds:
                    return _with_counts(text, _swaps(text, olds, new), begin, new.end())
        if marker["instead"]:
            continue
        follows = not (new["aside"] or new["meal"]) and _JUST_BEFORE_RE.fullmatch(text, last.end(), until) is not None
        swaps: dict[int, tuple[re.Match, str]] = {}
        end = marker.end()
        while new is not None and (_refers(new) or not swaps):
            olds = _counts_meant(text, new, new["qty"], counts, until, bodies, taken, follows=follows)
            if not olds or any(old.start() in swaps for old in olds):
                break
            swaps.update((old.start(), (old, count)) for old, count in _swaps(text, olds, new))
            end = new.end()
            new = again.match(text, _AND_ALSO_RE.match(text, end).end())
        if swaps:
            hesitation = _HESITATION_RE.search(text, 0, until)
            return _with_counts(text, list(swaps.values()), hesitation.start() if hesitation else until, end)
    return text


def _replace_count_before_marker(text: str, names, taken=None) -> str:
    """The marker at the end: "김밥 2줄이랑 라면 1개 먹었어. 1줄로 정정할게", "… 김밥은 1줄이었어, 정정!"."""
    bodies = _food_bodies(names)
    for hit in _MARKED_AFTER_RE.finditer(text):
        begin = _clause_begin(text, hit.start())
        counts, said = _counted_foods(text[:begin], bodies), _restated_re(bodies, "").match(text, begin)
        if (not counts or said is None or said.start("qty") != hit.start() or _is_own_part(text, said, begin)
                or _FROM_NOW_ON_RE.search(re.split(r"[.!?\n]", text[:hit.start()])[-1])
                # "라면 1개. 정정할게, 2개야": the marker belongs to the count after it
                or re.compile(rf"{_SPOKEN_SEP}{_ASIDE}{_QTY_PLAIN}", re.IGNORECASE).match(text, hit.end())):
            continue
        olds = _counts_meant(text, said, said["qty"], counts, begin, bodies, taken, explicit=True)
        if olds:
            return _with_counts(text, _swaps(text, olds, said), begin, hit.end())
    return text


def _replace_corrected_topic(text: str, names) -> str:
    """A food named again to correct its earlier count: "김밥 2줄이랑 라면 1개 … 김밥은 2줄이 아니라 1줄",
    "… 김밥은 1줄로 정정할게". Otherwise the retracted count would stay next to the new one."""
    if not re.search(r"아니|아닌|정정|수정|변경|바꿔|고쳐", text):
        return text  # no marker of either wording: the patterns below are slow to build
    bodies = _food_bodies(names)
    for key, body in bodies.items():
        named = (rf"(?:(?:{_RETRACTION}){_SPOKEN_SEP})?(?P<meal>{_MEAL_WORD_RE.pattern}\s*)?"
                 rf"(?<![가-힣A-Za-z0-9]){body}\s*")
        not_but = (rf"{named}(?:은|는|이|가)\s*(?P<was>{_QTY_PLAIN})\s*(?:이|가)?\s*(?:{_RETRACTION}){_SPOKEN_SEP}"
                   rf"(?P<qty>{_QTY_PLAIN}){_UNIT_END}{_NOT_RESTATED}")
        moved = rf"{named}(?:은|는|을|를)?\s*(?P<qty>{_QTY_PLAIN})\s*(?:으로|로)\s*{_CHANGE_REQUEST}"
        for hit in [*re.finditer(not_but, text, re.IGNORECASE), *re.finditer(moved, text, re.IGNORECASE)]:
            if _FROM_NOW_ON_RE.search(re.split(r"[.!?\n]", text[:hit.start()])[-1]):
                continue
            counts = _counted_foods(text[:hit.start()], bodies)
            was = _compact_name(hit.groupdict().get("was"))
            if was:  # only the very count that is taken back
                counts = [(qty, food) for qty, food in counts if _compact_name(qty.group()).lower() == was.lower()]
            old = _retracted_count(text, counts, key, hit["qty"], hit["meal"], hit.start(), explicit=True)
            if old is not None:
                return _with_counts(text, [(old, hit["qty"])], hit.start(), hit.end())
    return text


# Units that may measure the same food in turn ("떡볶이 1접시 아니 2인분", "주스 1병 아니 1잔").
_ALIKE_SERVINGS = frozenset({"인분", "그릇", "접시", "대접", "사발", "뚝배기"})
_ALIKE_UNITS = (_ALIKE_SERVINGS, frozenset({"잔", "컵", "캔", "병", "팩"}), frozenset({"개", "조각", "알", "쪽", "장"}))
_WHOLE_UNITS = frozenset({"판", "마리", "통", "모", "송이", "줄"})  # eaten in parts: "피자 1판 아니 2조각"


def _may_be_counted_in(food: str, said: str, unit: str) -> bool:
    """`food`, just counted in `said`, may as well be counted in `unit`. A unit of another kind is not
    enough: whoever says "만두 5개랑 라면 1봉지 … 아니 6개" keeps counting each food the same way."""
    known = food_unit_overrides(food)
    if said in GRAM_LIKE_UNITS or said in _WHOLE_UNITS:
        return unit in known or (said in GRAM_LIKE_UNITS and unit in _ALIKE_SERVINGS)
    alike = any(said in units and unit in units for units in _ALIKE_UNITS)
    return alike and (not known or unit in known or unit in _ALIKE_SERVINGS)


def _replace_count_by_unit(text: str, names, taken=None) -> str:
    """"김밥 2줄이랑 라면 1개 먹었어 아니 1줄" -> "김밥 1줄이랑 라면 1개": an earlier food was just counted in that
    unit and the one right before the marker was not, so the correction is about the earlier one (the one the
    LLM corrected, when it corrected one)."""
    bodies = _food_bodies(names)
    for hit in _RETRACTED_RES[0].finditer(text):
        new = re.compile(_QTY_PLAIN, re.IGNORECASE).match(text, hit.end())
        marker = _RETRACTION_RE.search(text, hit.start(), hit.end())
        if new is None or marker is None:
            continue
        counts = _counted_foods(text[:marker.start()], bodies)
        said, last = next(((qty, food) for qty, food in counts if qty.start() == hit.start()), (None, None))
        unit = _unit_of(new.group())
        if last is None or unit == _unit_of(said.group()) or _may_be_counted_in(last, _unit_of(said.group()), unit):
            continue
        corrected = _foods_the_llm_corrected(taken, counts, new.group())
        old = next((qty for qty, food in reversed(counts) if food not in (None, last) and _unit_of(qty.group()) == unit
                    and (len(corrected) != 1 or food == corrected[0])), None)
        # the amount it already had is no correction of it
        if old is None or _compact_name(old.group()).lower() == _compact_name(new.group()).lower():
            continue
        # to reach a food of another meal the unit must clearly rule out the last food
        if _MEAL_WORD_RE.search(text, old.end(), hit.start()) and (
                unit in GRAM_LIKE_UNITS or unit in _ALIKE_SERVINGS or not food_unit_overrides(last)):
            continue
        return _with_counts(text, [(old, new.group())], marker.start(), new.end())
    return text


# "200g은 취소하고 150g이 맞아", "200g은 잘못 말한 거고 150g이야": an amount called wrong, then the right one. Only next to
# another amount that is stated as such: "콜라 1캔은 취소하고 2캔 마셨어" may be about the order, "… 취소하고 귤 2개" is another food.
_SET_TO = r"(?:으로|로)\s*(?:해|할|기록|적어|정정|수정|변경|바꿔|고쳐)"
_IS_RIGHT = rf"\s*(?:(?:이|가)\s*(?:맞|정확)|{_SET_TO}|{_COPULA}(?![가-힣]))"
_CALLED_WRONG_RE = re.compile(
    rf"(?P<was>{_QTY_PLAIN})\s*(?:은|는|이|가)?\s*(?:"
    rf"(?:취소|무시|삭제)(?:하고|했고|할게요?|해\s*(?:줘|주세요)|고|요)?(?![가-힣])(?={_SPOKEN_SEP}{_ASIDE}{_QTY_PLAIN}{_IS_RIGHT})"
    r"|(?:잘못\s*(?:말|적|쓴|썼|입력|기록|잰|쟀|봤|본)|틀[려렸린]|착각|오타)[가-힣]*(?:\s+(?:거|것|건)[가-힣]*)?"
    rf"(?={_SPOKEN_SEP}{_ASIDE}{_QTY_PLAIN}(?:{_IS_RIGHT}|\s*(?:을|를|만)?\s*(?:먹었|마셨))))"
    rf"(?:{_SPOKEN_SEP}{_ASIDE}(?P<to>{_QTY_PLAIN}){_SET_TO}[가-힣]*(?:\s*(?:줘|주세요))?)?", re.IGNORECASE)


def _corrected_text(user_text: str, names=(), taken=None) -> str:
    """The log without what the user took back. Unchanged (not even normalised) when nothing was.
    `taken`: the LLM's items, whose amounts show which food it read a loosely worded correction for."""
    original = text = _normalize_number_words(_ALL_OF_THEM_RE.sub(r"\g<n>다", user_text or ""))
    text = _CALLED_WRONG_RE.sub(lambda m: f"{m['was']}이 아니라" + (f" {m['to']}이야" if m["to"] else ""), text)
    for _ in range(4):  # "1개 아니 2개 아니 3개"
        before = text
        # first the corrections that say which food they are about; the patterns read the last count only
        text = _replace_count_by_unit(_replace_corrected_topic(text, names), names, taken)
        text = _replace_count_before_marker(_replace_restated_food(text, names, taken), names, taken)
        for pattern in _RETRACTED_RES:
            text = pattern.sub("", text)
        if text == before:
            break
    return user_text if text == original else re.sub(r"(?<![가-힣])[둘셋넷]다(?![가-힣])", "다", text)


_CONNECTOR_RE = re.compile(r"랑|이랑|하고|그리고|와\s+|,\s*")
_MEAL_WORD_RE = re.compile(r"(?:아침|조식|점심|중식|저녁|석식|간식|야식)(?:으로는|에는|으론|엔|에|은|는|으로|로)?")
_TIME_WORD_RE = re.compile(r"\d{1,2}시\s*\d{0,2}분?|\d{1,2}:\d{2}")
_FILLER_RE = re.compile(
    r"(?:먹었|먹음|먹고|먹어|먹은|먹을|먹기|먹으려|섭취|마셨|마심|마시고|마시려|마신|마실|드셨|드심)[가-힣]*"
)


# ---------- Helpers ----------

def _extract_meal_type(text: str) -> str | None:
    """The first meal of the day that `text` says was eaten (`_MealScopes`). Each food's own meal: `_label_meals`."""
    eaten = {mark.meal or mark.said for mark in _MealScopes(text or "").marks if mark.state == "eaten"}
    return next((meal for meal in _MEAL_OF_WORD.values() if meal in eaten), None)


def _extract_time_of_day(text: str, meal_type: str | None = None) -> str | None:
    m = _TIME_RE.search(text)
    if not m:
        return None
    if m.group(1) is not None:
        hour = int(m.group(1))
        minute = int(m.group(2)) if m.group(2) else 0
        # 저녁 + hour <= 12 → PM heuristic
        if meal_type == "dinner" and hour <= 12:
            hour += 12
        return f"{hour:02d}:{minute:02d}"
    return f"{int(m.group(3)):02d}:{m.group(4)}"


def _r1(v: float) -> float:
    return round(v, 1)


# Flavoured / branded drinks named by their category at the end ("용과망고 하이볼", "대선 샤인머스캣 소주",
# "필라이트 맥주"): the category's label values apply. Only drink categories: a food name ending in
# a food word is a different dish.
_DRINK_TABLE_KEYS = ("논알콜맥주", "생맥주", "맥주", "과일소주", "소주", "막걸리", "레드와인", "화이트와인", "와인",
                     "하이볼", "위스키", "양주", "청주", "사케", "고량주", "보드카", "소맥", "매실주", "복분자주")


def _curated_table_key(food_name: str | None) -> str | None:
    name = (food_name or "").strip()
    if name in _FOOD_PER_100G:
        return name
    compact = "".join(name.split())
    for key in _DRINK_TABLE_KEYS:
        if compact.endswith(key) and compact != key and key in _FOOD_PER_100G:
            return key
    return None


def _macros_from_table(food_name: str, amount: float | None, unit: str | None) -> dict[str, float | None]:
    nutrition = _FOOD_PER_100G.get(food_name.strip())
    if not nutrition:
        return {"protein_g": None, "carbs_g": None, "fat_g": None}
    if not amount:
        # 수량 미기재 → 1인분 ("콜라", "밥" 만 적어도 기본 한 잔 / 한 공기)
        grams = serving_grams(food_name.strip())
    else:
        grams = _portion_grams(food_name.strip(), amount, unit)
    if grams is None:
        return {"protein_g": None, "carbs_g": None, "fat_g": None}
    factor = grams / 100
    macros = {
        "protein_g": _r1(nutrition["protein_g"] * factor),
        "carbs_g":   _r1(nutrition["carbs_g"]   * factor),
        "fat_g":     _r1(nutrition["fat_g"]      * factor),
    }
    if nutrition.get("kcal") is not None:
        macros["kcal"] = _r1(nutrition["kcal"] * factor)
    return macros


# ---------- Deterministic fallback ----------

# Particles are stripped only at the END of a word, and never from words whose
# final syllable is part of the word itself (삶은 달걀, 포도, 아보카도).
_PARTICLE_RE = re.compile(r"(?<=[가-힣A-Za-z0-9])(?:에서|에는|에|으로|은|는|도|을|를)(?=\s|,|$)")
_PARTICLE_PROTECTED_WORDS = frozenset({
    "삶은", "구운", "볶은", "찐", "튀긴", "데친", "익은", "작은", "얇은", "굵은",
    "포도", "청포도", "적포도", "샤인머스캣포도", "아보카도", "오레가노",
    "망고", "애플망고", "소다", "크림소다", "식은", "남은",
    "고구마", "누룽지", "만두", "우동", "두부", "라면",
})
_WORD_RE = re.compile(r"[^\s,]+|[\s,]+")

# Non-food chatter tokens dropped by the connector fallback.
_CHATTER_WORDS = frozenset({
    "오늘", "어제", "그제", "방금", "아까", "지금", "너무", "진짜", "정말", "좀", "조금",
    "많이", "약간", "그냥", "그래도", "근데", "그런데", "그리고", "그래서", "하지만",
    "나", "난", "내가", "저", "전", "제가", "우리", "다", "또", "안", "못", "같이",
    "엔", "에", "때", "후", "전에", "후에", "다음", "먼저", "미리", "대충", "간단히", "든든하게",
    "아", "어", "음", "잘", "다시", "혼자", "많이", "배부르게",
    "만", "씩", "정도", "쯤", "의", "이나", "씩이나", "정도나", "쯤이나",  # what "200g이나 먹었어" leaves behind its count
    "내일", "모레", "이따", "이따가", "나중에", "결국", "전혀", "아예", "절대", "일부러", "딱", "겨우",
    "참고", "참다가", "남김없이", "나눠", "나눠서", "노나", "반띵", "반씩", "사둔", "사온", "그중", "그중에",
    "각자", "각각", "아니", "아니다", "아니야", "정정", "중", "중에", "중에서", "나서", "뒤",
    "아니고", "아니라", "사실", "실은", "실제로",
})
# Order / leftover verbs and "who ate" words: never food names.
_ORDER_TALK_RE = re.compile(
    r"^(?:시키|시켜|시켰|시킨|시킴|주문|남기|남김|남겼|남긴)"
    r"|^(?:친구들?|두|세|네|둘이서?|셋이서?|넷이서?|(?:다섯|여섯|\d+)?명이서?)$")
# Workout / non-food words that may share a sentence with food.
_NON_FOOD_WORDS = frozenset({
    "운동", "헬스", "스쿼트", "벤치프레스", "데드리프트", "러닝", "달리기", "조깅", "걷기",
    "산책", "수영", "요가", "필라테스", "플랭크", "푸시업", "팔굽혀펴기", "턱걸이", "풀업",
    "런지", "사이클", "자전거", "등산", "스트레칭", "유산소", "웨이트",
})
# A kilogram is a lifted weight, a body weight, a distance ("5킬로 뛰고") or food ("닭가슴살 1kg").
_KG_QTY = r"\d+(?:\.\d+)?\s*(?:kg|㎏|[킬키]로(?:그램)?)(?![A-Za-z])"
_KG_QTY_RE = re.compile(_KG_QTY, re.IGNORECASE)
_MOVEMENT = "|".join(sorted(_NON_FOOD_WORDS)) + "|푸쉬업|버피|점핑잭|윗몸일으키기|싯업|딥스|줄넘기"
_WORKOUT_WORD = (rf"(?:{_MOVEMENT}|벤치|데드|스쾃|덤벨|바벨|케틀벨|프레스|풀다운|레그|숄더"
                 r"|체스트|벤트오버|레이즈|익스텐션|머신|[쓰스]러스트|킥백|슈러그|(?:(?<!꿔바)로우|컬|플라이)(?![가-힣])"
                 r"|(?<![가-힣])들고|들었|뛰|달리|달렸|걸었|걷고|걸어|체중|몸무게|인바디|감량|증량|빠졌)")
# Where a clause ends, kept in the text while the verbs and meal words are taken out of it.
_VERB_END, _MEAL_START = "\x00", "\x01"
# In front of a word that tells what was done with a dish and names none (`_mark_role_words`); the second one marks the verb.
_ROLE, _PUT_AWAY = _ROLE_MARKS = "\x03\x04"
_WORKOUT_WORD_RE = re.compile(  # with its "후": behind "1kg" any word left over would hide the amount
    rf"(?<![^\s{_VERB_END}{_MEAL_START}])[^\s{_VERB_END}{_MEAL_START}]*{_WORKOUT_WORD}[^\s{_VERB_END}{_MEAL_START}]*"
    r"(?:\s+[전후뒤]에?(?![가-힣]))?", re.IGNORECASE)
_WORKOUT_CLAUSE_RE = re.compile(rf"({_VERB_END}|[;!?\n]|[./](?!\d))")
# "혼자", "다 같이", "오늘": words that are never a food, so the weight still belongs to the workout after them.
_ASIDE_WORDS = rf"(?:(?:{'|'.join(sorted(_CHATTER_WORDS))})[\s{_MEAL_START}]+){{0,5}}"
# What a workout is counted in, with a weight behind it ("5회 100kg"). "1 보쌈", "1 회덮밥" and "1 분짜" are food.
# `_TIME_WORD_RE` leaves only the 간 of "3시간", which is a liver unless a workout or a time word stands next to it.
_WORKOUT_QTY_RE = re.compile(
    rf"(?:{_MOVEMENT})(?:\s*\d+\s*(?:개|번|m(?![A-Za-z])|미터)| 간(?![가-힣]))"
    r"|(?:벤치|데드|스쾃)\s*\d+(?:\.\d+)?(?=\s|$)(?!\s*(?:kg|㎏|[킬키]로))"  # "벤치 60 하고"
    rf"|(?<![가-힣])간(?= (?:반 )?(?:동안|정도|쯤|만에|넘게|전에|(?:[가-힣]{{1,6}} )?[후뒤]에?(?![가-힣])|{_ASIDE_WORDS}\S*{_WORKOUT_WORD}))"
    rf"|(?:\d+(?:\.\d+)?\s*(?:(?:회(?!덮밥|무침|냉면|국수|전초밥)|세트)(?:씩|으?로)?(?:\s*{_KG_QTY})?"
    r"|분(?!도미|짜(?!리))(?:의\s*\d+)?|시간|km|㎞|[킬키]로(?:미터|칼로리)|바퀴|층|[천만]?\s*보(?!쌈|리|드카))"
    r"|(?<![가-힣])만\s?보(?![가-힣]))(?:\s*(?:씩|간|동안|정도|쯤|만에?|이?나)(?![가-힣]))?",
    re.IGNORECASE)
_MAX_FOOD_KG = 10.0
_LOAD_RE = re.compile(rf"{_KG_QTY}(?:(?:씩|으?로)?\s*\d+\s*[개번]씩?)?", re.IGNORECASE)  # "60kg 10개"
# What follows a weight that was lifted ("60kg 벤치"), run ("5키로 천천히 뛰고") or is over and done with ("8kg 후").
_LOAD_END = rf"(?:나|만|씩|정도|쯤|으?로)?\s*{_ASIDE_WORDS}"
_LIFTED_NEXT_RE = re.compile(
    rf"{_LOAD_END}(?:(?:[가-힣]{{1,7}}히|(?:가볍|무겁|빠르|느리)게)\s+)?\S*{_WORKOUT_WORD}", re.IGNORECASE)
_RAN_NEXT_RE = re.compile(rf"{_LOAD_END}(?:[가-힣]{{1,8}}\s+)?(?:뛰|달리(?!기)|달렸|걷|걸었|걸어)")
_OVER_NEXT_RE = re.compile(r"\s?(?:한\s)?[후뒤]에?(?![가-힣])")
# The end of what is told about the workout: "뛰고", "뛰었는데", "10회 후", "3세트 끝"; not the end of "망고" or "당고".
_DEED = (r"(?:(?<![망당])고|서|며|는데|지만|니까|다가|더니|자마자|함|[했었았였렸쳤졌탔갔왔났냈샀](?:어요?|다|음|습니다))"
         r"(?![가-힣A-Za-z])")
_WORKOUT_OVER = rf"(?:(?:(?<![가-힣])전에?|[후뒤]에?|다음에?|완료|끝|뜀)(?![가-힣A-Za-z])|{_DEED})"
_WORKOUT_OVER_RE = re.compile(_WORKOUT_OVER)
_NAME_START_RE = re.compile(rf"{_QTY_PLAIN}{_UNIT_END}|{_WORKOUT_OVER}", re.IGNORECASE)
_OTHER_DEED_RE = re.compile(rf"{_DEED}|[가-힣]러(?![가-힣])")  # "닭가슴살 200g 사러 5km …", "… 200g 사왔어"
# What the parser leaves of "닭가슴살 먹은 뒤 5km" (먹) and "커피 마신 뒤", "먹기 전에" (a gap); "퇴근 후 5km" has neither.
_ATE_BEFORE_RE = re.compile(
    r"(?:\s{2,}|\s먹\s)(?:(?:전|[직이]?후|뒤|다음)에?(?![가-힣]))?|\s(?:먹으|마시)면서(?![가-힣])")
_THEN_RE = re.compile(r"\s*(?:전|후|뒤)에?(?![가-힣])")  # "닭가슴살 먹기 30분 전에"
# Quantities that a workout has as well: "힙힌지 8kg", "버피 20개", "볼링 3판", "박스점프 50cm".
_SHARED_QTY_RE = re.compile(rf"{_KG_QTY}|\d+(?:\.\d+)?\s*(?:판|장|cm|㎝|센[가-힣]+|(?P<piece>개))", re.IGNORECASE)
# Entries of the food tables that are a time, a place or a feeling next to a workout: "밤에 5km", "한라산 10km".
_ALSO_NO_FOOD = frozenset({"", "밤", "배", "감", "오전", "한라산", "새로", "시원"})
# Only clear verb/adjective conjugations; bare endings like 음/고 are also food
# words (제육볶음, 망고), so they are not treated as predicates.
_PREDICATE_END_RE = re.compile(
    r"(?:했다|었다|았다|였다|했어|었어|았어|였어|해요|했고|하고|해서|한다|된다|됐다|"
    r"했는데|었는데|았는데|는데|지만|니까|어서|아서|었음|았음|했음|힘들다|피곤함|좋다|싫다|없다|있다)$"
)


def _strip_particles(text: str) -> str:
    out = []
    for piece in _WORD_RE.findall(text):
        word = re.split(r"[\d.]", piece)[-1]  # the 은 of "2작은 술" is no particle either
        if piece.strip(" ,") and word not in _PARTICLE_PROTECTED_WORDS and piece not in _CHATTER_WORDS:
            stripped = _PARTICLE_RE.sub("", piece)
            piece = stripped if stripped else piece
        out.append(piece)
    return "".join(out)


def _strip_context_words(text: str) -> str:
    """Remove meal/time markers and particles so food regex starts at food names."""
    s = _MEAL_WORD_RE.sub(" ", text)
    s = _TIME_WORD_RE.sub(" ", s)
    s = _strip_particles(s)
    return re.sub(r"\s{2,}", " ", s).strip()


def _drop_chatter(part: str) -> str:
    """Keep only food-looking tokens from a free-text fragment."""
    kept = []
    for token in part.split():
        if token[0] in _ROLE_MARKS or token in _CHATTER_WORDS or token in _NON_FOOD_WORDS or _ORDER_TALK_RE.search(token):
            continue
        if token not in _PARTICLE_PROTECTED_WORDS and _PREDICATE_END_RE.search(token):
            continue
        kept.append(token)
    return " ".join(kept)


def _without_workout(segment: str) -> str:
    """`segment` without a workout or a body weight next to the food ("60kg 벤치 후 닭가슴살"); nothing to log is left
    when it is only that."""
    parts = _WORKOUT_CLAUSE_RE.split(segment)  # clause, separator, clause, ...
    for i in range(0, len(parts), 2):
        food = _food_beside_workout(parts[i], eaten=parts[i + 1:i + 2] == [_VERB_END])
        if food != parts[i]:  # the slash of "스쿼트 5회 / 김밥" is no part of the name
            parts[max(0, i - 1):i + 2] = [part.replace("/", " ") for part in [*parts[max(0, i - 1):i], food, *parts[i + 1:i + 2]]]
    rest = "".join(parts)
    return _WORKOUT_WORD_RE.sub(" ", rest) if _KG_QTY_RE.search(rest) else rest  # "닭가슴살 1kg 운동 후"


def _food_beside_workout(clause: str, eaten: bool) -> str:
    """What `clause` says about food. In front of a workout quantity stands the movement or its place, unless that was
    eaten or measured like food; behind it the food begins where the workout is over."""
    counts = list(_WORKOUT_QTY_RE.finditer(clause))
    loads = [kg for kg in _LOAD_RE.finditer(clause)
             if not any(count.start() <= kg.start() < count.end() for count in counts) and _is_load(clause, kg)]
    if not counts and not loads:
        return clause
    # Next to a weight and a known movement the other words are read as in any meal. A count ("힙힌지 10회") or a weight
    # with an unknown movement ("힙힌지 80kg") may be about those words: they need a sign that they are food.
    strict = bool(counts) or not _WORKOUT_WORD_RE.search(clause)
    foods, bare, maybe, end = [], [], "", 0
    for cut in sorted(counts + loads, key=lambda m: m.start()):
        piece = clause[end:cut.start()]
        if end:
            piece = _after_workout(piece, strict)
        ate = [gap for gap in _ATE_BEFORE_RE.finditer(piece)
               if gap.group().strip(" 먹") or not strict or (gap.end() == len(piece) and _THEN_RE.match(clause, cut.end()))]
        if ate:
            meal, piece = _WORKOUT_WORD_RE.sub(" ", piece[:ate[-1].start()]), piece[ate[-1].end():]
            if _named(meal):
                (foods if _QTY_RE.search(meal) else bare).append(meal)
        piece = _WORKOUT_WORD_RE.sub(" ", piece)
        measured, rest = _measured_foods(piece, strict)
        if strict and _does_something_else(rest):
            maybe = maybe or " ".join(measured)
        else:
            foods += measured
            maybe = maybe or (rest if _is_table_food(_named(rest)) else "")
        end = cut.end()
    tail = _after_workout(clause[end:], strict)
    over, tail = tail != clause[end:], _WORKOUT_WORD_RE.sub(" ", tail)
    if eaten or not strict:
        foods += [tail] if _named(tail) else []
    else:
        measured, rest = _measured_foods(tail, strict, over)
        if not _does_something_else(rest):
            foods += measured
            bare += [rest] if _is_table_food(_named(rest)) else []
    if eaten and counts and cut is counts[-1] and not clause[end:].strip() and _named(piece) not in _ALSO_NO_FOOD:
        maybe = maybe or piece  # "고사리파이 3회 먹었어": it was eaten that often, not trained
    if not foods and not bare and maybe and (eaten or not strict):
        bare = [maybe]  # "계란 10분 삶아서 먹었어": nothing else was eaten
    return _VERB_END.join(foods + bare)  # a food without an amount last, or it would join the name of the next one


def _is_load(clause: str, kg: re.Match) -> bool:
    """These kilograms were lifted or run: "벤치 60kg", "60kg 벤치", "5키로 뛰고". Right behind a food they are the food's
    ("닭가슴살 1kg 운동 후"), unless they are a run or too much to eat."""
    before = clause[max(0, kg.start() - 40):kg.start()]
    last = before.split()[-1:]
    if last and last[0][-1] not in "후뒤" and _WORKOUT_WORD_RE.match(last[0]):
        return True
    name = _named(before[max((m.end() for m in _NAME_START_RE.finditer(before)), default=0):])
    heavy = float(re.match(r"[\d.]+", kg.group())[0]) > _MAX_FOOD_KG
    if (heavy or not name) and _LIFTED_NEXT_RE.match(clause, kg.end()):
        return True
    if "로" in kg.group() and _RAN_NEXT_RE.match(clause, kg.end()):
        return True
    return bool(heavy or _OVER_NEXT_RE.match(clause, kg.end())) and not _is_known_food(name)


def _named(text: str) -> str:
    """The words of `text` that could name a food (or a movement)."""
    words = _drop_chatter(_QTY_RE.sub(" ", text.replace(_MEAL_START, " "))).split()
    return " ".join(word for word in (w.strip(_NAME_EDGES) for w in words) if word and not word[0].isdigit())


def _does_something_else(text: str) -> bool:
    """The food before `text` was not (yet) eaten: "닭가슴살 200g 사왔어". Ordered food counts as eaten, as elsewhere."""
    return any(_OTHER_DEED_RE.search(word) for word in text.split() if not _ORDER_TALK_RE.search(word))


def _is_table_food(name: str) -> bool:
    """A food by its name. `_is_known_food` also goes by the last syllable alone, which "수면" shares with noodles."""
    if name in _ALSO_NO_FOOD:
        return False
    return bool(_curated_table_key(name) or food_unit_overrides(name)
                or serving_grams(name) not in (None, serving_grams(name[-1])))


def _after_workout(text: str, strict: bool) -> str:
    """" 뛰고 집 와서 닭가슴살 200g" -> " 닭가슴살 200g"."""
    # "핫도그 12 쪄서": a bare number that was cooked is an amount too, and 쪄서 is not the end of the workout
    amounts, cut = [m.start() for m in (_QTY_RE.search(text), _PREPARED_COUNT_RE.search(text)) if m], 0
    for over in _WORKOUT_OVER_RE.finditer(text, 0, min(amounts, default=len(text))):
        told = text[cut:over.start()]
        if (told.endswith(("  ", " 먹 ", " 먹으면", " 마시면"))                    # "고사리파이 먹은 뒤", "… 먹으면서"
                or any(map(_is_table_food, _named(told).split()))                # "바나나 갈아서"
                or (cut and not strict and not text[over.end():].strip())):      # "고사리파이 데워서 (먹었어)"
            break
        cut = over.end()
    return text[cut:]


def _measured_foods(text: str, strict: bool, over: bool = False) -> tuple[list[str], str]:
    """The foods with an amount in `text`, and the text behind them. When `strict`, a quantity that a workout has as well
    needs a known food; pieces do not once the workout is `over` ("5km 뛰고 고사리파이 2개랑 …")."""
    foods, start = [], 0
    for qty in _QTY_RE.finditer(text):
        name = _named(text[start:qty.start()])
        if not name:
            continue  # "200g 닭가슴살"
        shared = _SHARED_QTY_RE.fullmatch(qty.group()) if strict else None
        if not shared or (over and shared["piece"]) or _is_known_food(name):
            foods.append(text[start:qty.end()])
        start = qty.end()
    if _QTY_RE.search(text, start) and _is_table_food(_named(text[start:])):
        foods.append(text[start:])
        start = len(text)
    return foods, text[start:]


# ---------- body and blood readings ----------
# "체중 72kg 체지방률 18%, 공복 혈당 98 나왔어": a metric and its value are no food, whatever the value's unit. Without
# its digits "체지방률 18%" would be left as a food without an amount.
_METRIC_PARTICLE = r"(?:은|는|이|가|도|을|를|의|만|에|이랑|랑|과|와|하고)"
_METRIC_NOUN = (r"(?:(?<!전)체중|몸무게|체지방|제지방|지방량|골격근|근육|체수분|(?:내장|복부|피하|중성)지방|대사량|혈당|혈압|혈색소"
                r"|콜레스테롤|간수치|수축기|이완기|심박|맥박|체온|포화도|체질량|둘레|나이|인바디)"
                r"(?:률|율|량|수|지수|수치|레벨|점수|비율)?")
_METRIC_LATIN = (r"(?:body\s?(?:fat|weight|water)|muscle\s?mass|blood\s?(?:sugar|glucose|pressure)|heart\s?rate"
                 r"|bmi|bmr|hdl|ldl|hba1c|cholesterol)")
# the whole word: "공복혈당은", but not "혈압약" or "근육맨"
_METRIC = (rf"(?<![가-힣A-Za-z0-9])(?:[가-힣]*{_METRIC_NOUN}{_METRIC_PARTICLE}?(?![가-힣A-Za-z])"
           rf"|{_METRIC_LATIN}(?:{_METRIC_PARTICLE}(?![가-힣]))?(?![A-Za-z])"
           r"|키(?:은|는|이|가)?(?=[\s:=]*1\d\d(?:\.\d+)?(?!\d|\s*(?:g|그))))")  # "키 175cm"
_METRIC_RE = re.compile(_METRIC, re.IGNORECASE)
_METRIC_SUBJECT_RE = re.compile(rf"{_METRIC}(?<=[은는이가])", re.IGNORECASE)  # "근육량은 그대로", not "혈당 관리 도시락"
_WEIGHT_METRIC_RE = re.compile(r"체중|몸무게|인바디|나이|^키|body\s?weight", re.IGNORECASE)

_READ_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_CONCENTRATION = r"(?:[munpkμµ]?(?:g|mol|eq|iu|u)\s?/\s?[dmuμµ]?[lℓ]|mmhg|bpm)(?![A-Za-z])"  # no portion has such a unit
_READ_SIGN = rf"(?:%|％|{_CONCENTRATION}|(?:kg|mg|g|cm|kcal|cal|l)(?![A-Za-z/])|㎏|㎝)"
_READ_WORD = (r"(?:퍼센트|프로(?!틴)|[킬키]로(?:그[램람]|칼로리)?|그[램람]|칼로리|리터|센[치티](?:미터)?|점|도|레벨|단계"
              r"|(?<=\d)[회세살])")  # only glued: "110 회 먹었어" is raw fish
_READ_SHARE = r"(?:%|％|퍼센트|프로(?!틴)|kg(?![A-Za-z])|㎏|[킬키]로(?:그[램람])?)"  # of the body: percent or kilograms
# what may be glued to a value: "18%로", "72kg에서", "110이었는데"
_READ_ENDING = (r"(?:대|당|정도|쯤|이?나|까지|밖에|보다|짜리)?(?:에서|으로|로|에|은|는|이|가|을|를|도|만)?"
                r"(?:이?(?:였|었)[가-힣]*|이?(?:야|에요|요|고|며|라서?|라고|네요?|니까?|지만|던데)|예요|인데[가-힣]*|입니다|임)?"
                r"(?![가-힣])")
# "118/76" is one value; the slash of "체지방 18 / 200g 닭가슴살" stands between two things
_READ_VALUE = (rf"{_READ_NUMBER}(?:[/~\-]{_READ_NUMBER}){{0,2}}(?:\s*{_READ_SIGN}(?:{_READ_ENDING})?"
               rf"|\s*{_READ_WORD}{_READ_ENDING}"
               # a bare number, unless it counts something: "콜레스테롤 약 1알"
               rf"|(?![.,]?\d|/\d)(?!\s*(?:{_UNIT_WORDS}){_UNIT_END}){_READ_ENDING})")
_READ_VALUE_RE = re.compile(_READ_VALUE, re.IGNORECASE)
# "75kg에서 73kg로", "20% → 18%", "혈압 120에 80"
_READ_NEXT = (rf"(?:(?:(?<=에서)\s+|\s*(?:→|->|=>|~|>)\s*){_READ_VALUE}"
              rf"|(?<=에)\s+{_READ_NUMBER}(?!\s*[가-힣A-Za-z%/]|[.,]?\d)){{0,3}}")
_ANY_CHATTER = "|".join(sorted(_CHATTER_WORDS, key=lambda word: (-len(word), word)))
_READ_BETWEEN = (r"(?:\s*\([^()\d\n]{0,20}\))?[\s:=~≒\-]*(?:(?:약|총|대략|거의|현재|평균|최고|최저|수치|지수|레벨|점수|비율"
                 rf"|측정값?|결과|공복|식[전후]|{_ANY_CHATTER})(?:은|는|이|가|에|도)?[\s:=]+){{0,3}}-?")

# What is said about a reading. Any past tense (a syllable closed by ㅆ) is a verdict, except of cooking, buying, eating.
_PAST_SYLLABLES = "".join(c for c in map(chr, range(0xAC00 + 20, 0xD7A4, 28)) if c not in "있겠")  # 맛있는, 먹겠다
_REPORT_NOUN = (r"(?:공복|식[전후]|측정|검사|검진|확인|결과|수치|기준|정상|표준|평균|목표|범위|상태|감소|증가|상승|하락|감량|증량"
                r"|유지|변화|변동|기록|달성|돌파|갱신|최고|최저|초과|미만|이상|이하|대비|비만|과체중|저체중)")
_REPORT_PREDICATE = (
    r"(?!먹|마[셨시심]|드[셨심]|섭취|시[켰켜]|사[왔서]|샀|주문|배달|구[웠워]|만들|볶|삶|끓)"
    rf"(?:[가-힣]*[{_PAST_SYLLABLES}][가-힣]*|나[오온옴와올][가-힣]*|(?:재[고니서보봄봐]|잰)[가-힣]*"
    r"|[높낮늘줄][아어고음지네다][가-힣]*|(?:오르|올라|떨어|빠[져지진짐]|찍[혀히힘고음])[가-힣]*"
    rf"|{_REPORT_NOUN}[하해되돼][가-힣]*)(?![가-힣A-Za-z])")
_REPORT_WORD = rf"(?:{_REPORT_PREDICATE}|{_REPORT_NOUN}[치중형권함됨]?{_READ_ENDING}|[가-힣]+보다(?![가-힣]))"  # "어제보다"
_REPORT_WORD_RE = re.compile(_REPORT_WORD)

_READING_RE = re.compile(
    rf"{_METRIC}{_READ_BETWEEN}{_READ_VALUE}{_READ_NEXT}"
    rf"|{_METRIC}\s+(?:(?:{_ANY_CHATTER}|[둘셋넷]다?|\d개|모두|전부)\s+){{0,3}}{_REPORT_PREDICATE}"  # "근육량 둘 다 늘었고"
    rf"|(?P<behind>(?<![\d.,/가-힣A-Za-z]){_READ_NUMBER}\s*{_READ_SHARE}\s*{_METRIC}(?!{_READ_BETWEEN}\d))"  # "18% 체지방"
    r"|(?<![가-힣A-Za-z0-9])(?P<analyte>[가-힣A-Za-z][가-힣A-Za-z0-9\-]*)[\s:=]*"                 # "페리틴 81 ng/mL"
    rf"{_READ_NUMBER}(?:\s*[/~\-]\s*{_READ_NUMBER})?\s*{_CONCENTRATION}(?:{_READ_ENDING})?",
    re.IGNORECASE)
_READING = "\x02"  # stands for a reading that was cut
# Food has these as well ("단백질 80% 크래커"): a part of the body only next to a reading, with no food behind the value.
_BODY_PART = r"(?<![가-힣A-Za-z0-9])(?:단백질|무기질|미네랄|수분|지방|[가-힣]*[률율])(?:은|는|이|가|도)?(?![가-힣])"
_BODY_PART_RE = re.compile(
    rf"{_BODY_PART}{_READ_BETWEEN}{_READ_NUMBER}\s*{_READ_SHARE}(?:{_READ_ENDING})?"
    rf"(?=\s*(?:$|[,;!?/()\n{_READING}]|\.(?!\d)|{_REPORT_WORD}|{_BODY_PART}[\s:=]*\d))", re.IGNORECASE)
# "AST 22", "TSH 2.1": a Latin code with a bare number, only next to a reading that is more than the weight
_BLOOD_CODE_RE = re.compile(rf"(?<![가-힣A-Za-z0-9])(?P<code>[A-Za-z][A-Za-z\-]{{1,5}})[\s:=]*{_READ_NUMBER}"
                            rf"(?=\s*(?:$|[,;!?()\n{_READING}]|\.(?!\d)))")
_ALL_READINGS_RE = re.compile(r"(?<!\S)(?:(?:[둘셋넷]|\d개)\s*다|모두|전부)(?!\S)")  # "체지방률 18% 근육량 34kg 둘 다 좋음"
_JUST_BEFORE_IT_RE = re.compile(r"(?:직[후전]|자마자|(?<![가-힣])[후뒤전때])에?\s*$")  # "샤워 후 (체중 71kg)"
_ELEMENT_END_RE = re.compile(r"([,;!?\n]|\.(?!\d))")
_BARE_VALUE_RE = re.compile(rf"{_READ_NUMBER}\s*{_READ_SIGN}?", re.IGNORECASE)
_NAME_EDGES = " \t\n:;.,!?~/()[]+-=→>·…%％"


def _names_beside_readings(text: str) -> list[str]:
    """What could be a food in `text`: no metric, value, chatter or word about a reading."""
    text = _normalize_number_words(_ALL_READINGS_RE.sub(" ", _METRIC_RE.sub(" ", text)))
    text = _BARE_VALUE_RE.sub(" ", _QTY_RE.sub(" ", text))
    names = (_drop_chatter(_strip_context_words(part)).strip(_NAME_EDGES) for part in _CONNECTOR_RE.split(text))
    return [name for name in names if name and not all(
        _REPORT_WORD_RE.match(word) for word in (w.strip(_NAME_EDGES) for w in name.split()) if word)]


def _is_known_food(name: str) -> bool:
    return bool(_curated_table_key(name) or serving_grams(name) or food_unit_overrides(name))


def _cut_reading(m: re.Match) -> str:
    if m["analyte"] and _is_known_food(m["analyte"]):
        return m.group()
    if m["behind"]:  # "닭가슴살 1kg 체중 …": the value is the food's
        clause = _FILLER_RE.split(_ELEMENT_END_RE.split(m.string[:m.start()])[-1])[-1]
        if _names_beside_readings(clause):
            return m.group()
    return _READING


def _after_the_verdict(piece: str) -> str:
    """`piece` without the words about the reading before it: "로 조금 줄어서 닭가슴살", "측정 후 닭가슴살"."""
    all_readings, cut = _ALL_READINGS_RE.search(piece), 0
    if all_readings and not piece[:all_readings.start()].strip():
        piece = piece[all_readings.end():]
    for word in re.finditer(r"\S+", piece):
        bare = word.group().strip(_NAME_EDGES)
        if bare and _REPORT_WORD_RE.fullmatch(bare):
            cut = word.end()
        elif bare and bare not in _CHATTER_WORDS and bare not in _NON_FOOD_WORDS and not _READ_VALUE_RE.fullmatch(bare):
            break
    return re.sub(r"^\s*[/~·→>=:\-]+(?=\s)", "", piece[cut:])  # the slash of "18% / 200g 닭가슴살"


def _food_beside_reading(piece: str, *, after: bool, before: bool, listed: bool, weight_only: bool) -> str:
    """The part of `piece` (the text up to the next reading) that is about food. Next to a reading a name needs a sign
    that it is food: it was eaten, has an amount, is named for a meal, or is a known dish. A body weight alone
    is often written before the food ("몸무게 70kg 마라샹궈"), so there any name will do."""
    if after:
        piece = _after_the_verdict(piece)
    ate = next(reversed(list(_FILLER_RE.finditer(piece))), None)
    rest = piece[ate.end():] if ate else piece
    names = _names_beside_readings(rest)
    eaten = listed if ate is None else not before or _BEFORE_NOUN_RE.search(ate.group())
    any_name = weight_only and not (before and _JUST_BEFORE_IT_RE.search(rest))
    counted = _QTY_RE.search(_normalize_number_words(_ALL_READINGS_RE.sub(" ", rest)))
    if names and (eaten or any_name or counted or (not before and _MEAL_WORD_RE.search(rest))
                  or any(map(_is_known_food, names))):
        return piece
    if ate and not before and counted:
        return piece  # "피자 먹었어 2조각"
    return piece[:ate.end()] if ate else ""


def _without_measurements(text: str) -> str:
    """`text` without body and blood readings and what is said about them. A log without a metric stays as it is."""
    readings: list[str] = []

    def cut(m: re.Match) -> str:
        out = _cut_reading(m)
        if out == _READING:
            readings.append(m.group())
        return out

    marked = _READING_RE.sub(cut, text)
    if readings:
        marked, body_parts = _BODY_PART_RE.subn(_READING, marked)
        weight_only = not body_parts and all(map(_WEIGHT_METRIC_RE.search, readings))
        if not weight_only:
            marked = _BLOOD_CODE_RE.sub(lambda m: m.group() if _is_known_food(m["code"]) else _READING, marked)
    elif not _METRIC_RE.search(text):
        return text
    parts = _ELEMENT_END_RE.split(marked)  # element, separator, element, ...
    for i in range(0, len(parts), 2):
        element = parts[i]
        if _READING in element:
            pieces = element.split(_READING)
            last = len(pieces) - 1
            parts[i] = ", ".join(_food_beside_reading(
                piece, after=n > 0, before=n < last, listed=n == last and _list_was_eaten(parts, i),
                weight_only=weight_only) for n, piece in enumerate(pieces))
        elif _FILLER_RE.search(element):
            continue
        elif _METRIC_SUBJECT_RE.search(element) or (readings and _METRIC_RE.search(element)):
            parts[i] = _food_beside_reading(element, after=False, before=False, listed=_list_was_eaten(parts, i),
                                            weight_only=False)  # "근육량은 그대로"
        elif (readings or _METRIC_RE.search(element)) and not _names_beside_readings(element):
            parts[i] = ""  # "체지방률", or the "정상" after a reading
    return "".join(parts)


def _list_was_eaten(parts: list[str], i: int) -> bool:
    """"체지방률 18% 두유, 바나나 먹었어": the list that begins in element `i` goes on to its verb."""
    for j in range(i + 2, len(parts), 2):
        if parts[j - 1] != ",":
            return False
        if _FILLER_RE.search(parts[j].split(_READING)[0]):
            return True
        if _READING in parts[j]:
            return False
    return False


_CLAUSE_END_RE = re.compile(rf"{_VERB_END}|[.!?\n](?!\d)")
# "우유 1L 마시고 저녁에 우유 200ml": a kg or L is no unit in front of another word, so the end of its clause has to stay visible
_MEASURE_ENDS_CLAUSE_RE = re.compile(
    rf"(?P<qty>(?<![A-Za-z\d.])\d+(?:\.\d+)?\s*(?:kg|㎏|[킬키]로(?:그램|그람)?|l|ℓ|리터))"
    rf"(?=\s*(?:(?:[둘셋넷]이서?|혼자|같이|다)\s*)?{_VERB_END})", re.IGNORECASE)
_BEFORE_NOUN_RE = re.compile(r"^(?:먹(?:은|을|기|으려)|마(?:신|실|시려))|[던한]$")  # "먹은 피자", "먹었던 피자"
_NOT_A_NAME_RE = re.compile(r"(?:더|추가로?|남은|정도|넘게|이상)(?![가-힣])")


def _food_clauses(segment: str) -> list[str]:
    """`segment` in one piece, unless a quantity stands before its food in one of its clauses: "500ml 맥주 마시고
    치킨" must not become 500 ml of "맥주 치킨". "피자 먹었어 2조각" and "김밥 점심에 2줄" stay together."""
    clauses = []
    for clause in _CLAUSE_END_RE.split(segment):
        said = ""
        for part in clause.split(_MEAL_START):
            if said and _QTY_RE.search(said):  # a food without a count may get it after the meal word
                clauses.append(said)
                said = ""
            said = f"{said} {part}".strip(" :;.!?~")
        clauses.append(said)
    for clause in clauses:
        foods = _foods_after_quantities(clause)
        if foods and not any(_NOT_A_NAME_RE.match(name) for name, _amount, _unit in foods):
            return clauses
    segment = _MEASURE_ENDS_CLAUSE_RE.sub(r"\g<qty>.", segment)
    return [re.sub(f"[{_VERB_END}{_MEAL_START}]", " ", segment).strip(" :;.!?~")]


def _foods_after_quantities(segment: str) -> list[tuple[str, float, str]] | None:
    """"200g 닭가슴살 1공기 밥": every quantity stands before its food. None for any other order, so
    the usual "닭가슴살 200g" reading is untouched."""
    quantities = list(_QTY_RE.finditer(segment))
    if not quantities or _drop_chatter(segment[:quantities[0].start()]):
        return None
    out = []
    for qty, following in zip(quantities, [*quantities[1:], None]):
        name = segment[qty.end():following.start() if following else len(segment)]
        # A leftover belongs to the previous dish, even if stripping the verb
        # would make the next sentence look like a quantity-first food.
        if _LEFT_AFTER_RE.match(name) and _CLAUSE_END_RE.search(name):
            return None
        name = _drop_chatter(_COOKED_WORD_RE.sub(" ", re.sub(r"^(?:의|짜리)(?=\s)", "", name)).strip(" :;.!?~"))
        if not name or re.search(r"\d", name):
            return None
        out.append((name, float(qty["n"]), "g" if qty["unit"] == "그램" else qty["unit"]))
    return out


# ---------- what was done with a dish, not another dish ----------
# "나눴고", "냉장고에 넣었어" and "나머지는" are a verb, a place and a word for the dish named before. Without its particle the
# place looks like a food, so these roles are read from the whole clause, before `_strip_context_words`. A word is taken out for
# its role only, never because it is unknown: "콜라는 냉장고에 넣고" loses the place and keeps 콜라.
_NOT_EATING = r"(?:(?!먹|마[시셨셔신심])[가-힣])*"  # the end of a verb, up to a glued "먹었어"
_SHARED_OUT_RE = re.compile(
    r"(?<![가-힣A-Za-z0-9])(?:(?:(?:반|절반|\d+\s?등분)으로|[가-힣]{1,4}하게|똑같이|사이좋게|골고루)\s+)*"
    rf"(?:나(?:눠|눴|누[어었고며면]){_NOT_EATING}|나[눈눌]\s+(?:뒤|다음|후)에?|노나서?|노났{_NOT_EATING}|쪼개[서고]?|쪼갰{_NOT_EATING}"
    rf"|갈라서|갈랐{_NOT_EATING}|덜(?:어서?|고)|덜었{_NOT_EATING}|(?:공유|분배|배분|[셰쉐]어)(?:하고|해서?|했[가-힣]*|함))"
    r"(?:\s+(?:가[졌져][가-힣]*|가지고|담(?:아서?|고|았[가-힣]*)|[줬뒀놨][가-힣]*|[주두놓]고))?"
    r"(?:(?![가-힣A-Za-z])|(?=먹[었음고어은]|마(?:셨|신|심|시고)))")
_STOWED = (
    rf"(?:(?:넣[어었고음]|담[아았고]|옮(?:겨|겼|기고|김)|놔|놨|놓[아았고]|뒀|두[고었]|둠|얼(?:려|렸|리고|림)|치(?:워|웠|우고)|챙(?:겨|겼|기고)"
    rf"|싸[서고]|쌌){_NOT_EATING}|(?:(?:냉장|냉동|상온|실온)\s*)?보관(?:하고|[해했][가-힣]*|함|\s?중)?|(?:냉장|냉동)(?:하고|해서?|했[가-힣]*|함))"
    r"(?:\s+(?:두(?:고|었[가-힣]*)|[뒀놔놨][가-힣]*|놓(?:고|았[가-힣]*)|둠))?"
    r"(?<![둔은던린긴는])(?![가-힣A-Za-z])")  # not "냉장고에 넣어둔 (피자)"
_LEFT_OR_GIVEN = rf"(?:버(?:려|렸|리고|림)|남(?:겨|겼|기고)|줬|주고|줌|드렸|드리고){_NOT_EATING}(?![가-힣A-Za-z])"
_IN_CLAUSE = r"(?!\S*(?:랑|하고|과|와|,)\s)(?!\S*(?:먹(?!으려|을)|마[셨신심]))[^\s,.!?~]+\s+"  # a word that joins no food and ends no meal
_STOWED_RE = re.compile(rf"(?<![가-힣A-Za-z]){_STOWED}")
_REST_STOWED_RE = re.compile(  # "나머지는 (회사 냉장고에) 넣었어"
    r"(?<![가-힣])(?:나머지|나머진|남은\s*[거것건걸게])(?:는|은|를|을|도|만)?\s+"
    rf"(?P<lead>(?:{_IN_CLAUSE}){{0,6}}?)(?P<verb>{_STOWED}|{_LEFT_OR_GIVEN})")
_PLACE_RE = re.compile(  # "냉동실에 (교자 7개) 넣고": the last place before the verb
    r"(?<![가-힣A-Za-z])(?P<place>[가-힣A-Za-z]+)(?P<to>에(?:다가?)?|으?로)\s+"
    rf"(?P<between>(?:(?!\S*에(?:다가?)?\s){_IN_CLAUSE}){{0,3}}?)(?P<verb>{_STOWED}|버(?:려|렸|리고|림){_NOT_EATING}(?![가-힣A-Za-z]))")
_PART_OF_A_PLACE = frozenset({"안", "속", "위", "밑", "아래", "옆", "칸", "한쪽"})  # "냉장고 안에"
_PUT_IN_AND_EATEN_RE = re.compile(r"넣(?:어서?|고)\s+(?:(?:같이|함께|다|잘|[가-힣]+게)\s+)?(?:먹|마[시셨셔신심])")  # "라면에 넣어 먹었어"
_CLAUSE_WORD_RE = re.compile(r"[^\s,.!?~]+")
_WORDS_AHEAD_RE = re.compile(r"(?<![가-힣A-Za-z\d])(?:[가-힣A-Za-z]+\s+){0,3}[가-힣A-Za-z]+\s*$")
_COUNT_AHEAD_RE = re.compile(  # "7개 ", "7개는 (회사) "
    rf"{_QTY_PLAIN}(?:만|정도|쯤)?(?:(?:은|는|을|를|도)\s+(?:(?!\S*(?:먹|마[시셨신심]))[가-힣A-Za-z]+(?<![고서데])\s+){{0,2}}|\s+)$", re.IGNORECASE)


def _mark_role_words(text: str) -> str:
    """`text` with a mark in front of every word that only tells where a dish went; every verb of sharing becomes 나눠서, which
    is known to be no food."""
    text = _SHARED_OUT_RE.sub(" 나눠서 ", text)
    words: list[tuple[int, int]] = []
    verbs: list[tuple[int, int]] = []
    for rest in _REST_STOWED_RE.finditer(text):
        place = re.search(r"([가-힣A-Za-z]+)에(?:다가?)?\s+$", rest["lead"][-40:])
        if not (place and _is_known_food(place[1])) and not _PUT_IN_AND_EATEN_RE.match(text, rest.start("verb")):
            words.append((rest.start(), rest.start("verb")))
            verbs.append(rest.span("verb"))
    for m in _PLACE_RE.finditer(text):
        begin, place = m.start(), m["place"]
        if place in _PART_OF_A_PLACE and (inside := re.search(r"([가-힣A-Za-z]+)\s+$", text[max(0, begin - 20):begin])):
            begin, place = begin - len(inside.group()), inside[1]
        if (_is_known_food(place) or place in _CHATTER_WORDS or _MEAL_WORD_RE.fullmatch(place) or _PUT_IN_AND_EATEN_RE.match(text, m.start("verb"))
                or m["to"].endswith("로") and not m["verb"].startswith("옮")):
            continue  # it may be a dish, or a time
        words += [(_same_dish_ahead(text, 0, begin), m.end("to")),
                  (_same_dish_ahead(text, m.start("between"), m.end("between")), m.end("between"))]
        verbs.append(m.span("verb"))
    for m in _STOWED_RE.finditer(text):  # "7개는 얼렸어"
        begin = _same_dish_ahead(text, 0, m.start())
        if begin < m.start() and not _PUT_IN_AND_EATEN_RE.match(text, m.start()):
            words.append((begin, m.start()))
            verbs.append(m.span())
    marks = {word.start(): mark for spans, mark in ((words, _ROLE), (verbs, _PUT_AWAY)) for start, end in spans
             for word in _CLAUSE_WORD_RE.finditer(text, start, end)}
    out, last = [], 0
    for at in sorted(marks):
        out += [text[last:at], marks[at]]
        last = at
    return "".join([*out, text[last:]])


def _same_dish_ahead(text: str, floor: int, end: int) -> int:
    """Where the words right before `end` begin that name a dish of the log again ("남은 교자 7개는 ") or only count it ("7개는 ").
    `end` when there are none or when they may be another food."""
    floor = max(floor, end - 60)
    count = _COUNT_AHEAD_RE.search(text, floor, end)
    stop = count.start() if count else end
    ahead = _WORDS_AHEAD_RE.search(text, floor, stop)
    for word in _CLAUSE_WORD_RE.finditer(text, ahead.start(), stop) if ahead else ():
        name = re.sub(r"^(?:남은|나머지)\s+", "", text[word.start():stop].strip())
        for called in (name, re.sub(r"(?:은|는|을|를|도|만)$", "", name)):
            if (called and not _ATE_RE.search(called) and not _names_no_food(called)
                    and re.search(rf"(?<![가-힣A-Za-z]){re.escape(called)}", text[:word.start()])):
                return word.start()
    before = text[floor:stop].split()[-1:]
    return stop if count and (not before or _names_no_food(_ATE_RE.sub(" ", before[0])) or before[0].endswith("고")) else end


def _without_role_words(part: str) -> list[str]:
    """`part` without the marked words, cut where something was put away: no name goes on over that verb. A count behind it
    keeps a word in front that is no food, or its unit would be read as the beginning of the next name."""
    first, *others = re.split(rf"{_PUT_AWAY}[^\s,{_VERB_END}{_MEAL_START}]*", part)
    return [re.sub(rf"{_ROLE}[^\s,{_VERB_END}{_MEAL_START}]*", " ", piece) for piece in (first, *(f"또 {other}" for other in others))]


def _deterministic_diet_parse(user_text: str) -> ParsedDietLog:
    text = _write_amounts_in_digits((user_text or "").strip())  # before "3분의 1" of a bowl is cut as a share
    if not text:
        return ParsedDietLog(items=[])

    meal_type = _extract_meal_type(text)
    # "저녁은 굶고 9시에 야식으로 라면": the evening still tells which 9 it was
    time_of_day = _extract_time_of_day(text, "dinner" if meal_type in (None, "snack") and "저녁" in text else meal_type)

    # The items get their meals at the end. Until then a food named twice is matched in text order (`_TextView._owner`):
    # one label for all of them would tie "점심엔 콜라 안 마셨고 저녁에 콜라 1캔" to the wrong mention.
    items: list[DietParseItem] = []

    # "콜라는 안 마셨어", "라떼 말고", "콜라 X": cut the marker so the food keeps a clean name here;
    # `_drop_negated_items` below removes that food by reading the original text.
    clean = _UNEATEN_RE.sub(", ", text)
    clean = _EXCLUDING_WORD_RE.sub(", ", _LONE_NEGATION_MARK_RE.sub(", ", clean))
    clean = _PER_HEAD_RE.sub(" ", _HALF_WORD_RE.sub(" ", clean))
    clean = _without_measurements(clean)  # before "118/76 모" could be read as a fraction of a 모
    clean = _COPULA_AFTER_QTY_RE.sub(r"\g<qty> ", _normalize_number_words(clean))
    clean = _strip_context_words(_MEAL_WORD_RE.sub(f" {_MEAL_START} ", _mark_role_words(clean)))
    text_for_food = _FILLER_RE.sub(lambda m: " " if _BEFORE_NOUN_RE.search(m.group()) else _VERB_END, clean)
    text_for_food = re.sub(r"\([^)]*\)", " ", text_for_food)          # "(라떼는 안 마심)"
    for segment in (clause for part in _CONNECTOR_RE.split(text_for_food)
                    for piece in _without_role_words(_without_workout(part)) for clause in _food_clauses(piece)):
        if not segment:
            continue
        quantity_first = _foods_after_quantities(segment)
        if quantity_first is not None:
            items.extend(DietParseItem(food_name=name, amount=amount, unit=unit,
                                       time_of_day=time_of_day, **_macros_from_table(name, amount, unit))
                         for name, amount, unit in quantity_first)
            continue
        # Pass 1: food + amount (+ unit)
        rest, end = [], 0
        for m in _AMOUNT_UNIT_RE.finditer(segment):
            unit = m.group("unit")
            unread = None if unit else _UNREAD_UNIT_RE.match(segment, m.end("amount"))
            rest.append(segment[end:m.start()])
            end = (unread or m).end()
            # a measure between two names ends the first one: "닭가슴살 1kg 고구마 2개"
            # "교자 6개 구워서 4개": 구워서 is no food. Only names lose it: "12 미리 쪄서", "1kg 구워서 운동하고" are read with it
            names = [name for part in _SIZE_IN_NAME_RE.split(m.group("food"))
                     if (name := _drop_chatter(_COOKED_WORD_RE.sub(" ", part)))]
            rest.extend(names[:-1])
            if not names:
                continue
            food_name = names[-1]
            amount = None if unread else float(m.group("amount"))
            if unit and unit.lower() == "그램":
                unit = "g"
            macros = _macros_from_table(food_name, amount, unit)
            items.append(DietParseItem(
                food_name=food_name,
                amount=amount,
                unit=unit,
                time_of_day=time_of_day,
                **macros,
            ))
        # Pass 2: foods without an amount ("..., 아메리카노", "저녁엔 샐러드 먹음")
        food_name = _drop_chatter(_COOKED_WORD_RE.sub(" ", " ".join([*rest, segment[end:]])).strip(" :;.!?~"))
        # leftover tokens with digits are unparsed quantities, not foods
        food_name = " ".join(t for t in food_name.split() if not re.search(r"\d", t))
        if food_name.strip(_NAME_EDGES):  # the "%" of "18 %" is no name either
            macros = _macros_from_table(food_name, None, None)
            items.append(DietParseItem(
                food_name=food_name,
                time_of_day=time_of_day,
                **macros,
            ))

    return _label_meals(_drop_negated_items(ParsedDietLog(items=_without_left_items(items, text)), text), text)


def _deterministic_corrected_parse(user_text: str) -> tuple[ParsedDietLog, str]:
    """The regex parse of the text after spoken corrections, and that text."""
    measured = without_food_particle(spell_out_measures(user_text))
    user_text = restate_people(_restate_roles(spell_out_shares(without_unclear_counts(measured)[0])))
    first = restate_who_had(user_text, listed=True)
    parsed = _deterministic_diet_parse(first)
    names = [item.food_name for item in parsed.items]
    text = restate_people(restate_who_had(restate_measures(user_text, names), names), names)
    text = restate_portions(_corrected_text(text, names), names)
    foods = restate_who_had(text, names, listed=True)  # "아니 콜라는 내가 먹었어" is read below, but lists no second 콜라
    if foods != first:
        parsed = _deterministic_diet_parse(foods)
    # Match portions in mention order. Pin only repeated foods that span shared and solo meals.
    parsed = ParsedDietLog(items=[item.model_copy(update={"meal_type": None}) for item in parsed.items
                                  if not _REST_NAME_RE.fullmatch(item.food_name.strip(_NAME_EDGES))])  # "나머지" is no food
    _text, unclear = without_unclear_counts(measured, names)
    for item in parsed.items:
        if item.amount is None and _compact_name(item.food_name) in unclear:
            item._unwritten = "unclear"
    return keep_meals_apart(parsed, foods), text


# ---------- Macro enrichment ----------

_MAX_KCAL_PER_GRAM = 9.0  # 순수 지방 = 9 kcal/g. 이를 넘는 추정은 물리적으로 불가능.
# A weight taken from a generic unit or a head noun ("도시락 1개" = 100 g) is itself a guess: the food may
# weigh a few times that, so macros are only impossible when they do not fit such a portion either.
_GUESSED_WEIGHT_SPAN = 3.0


def _macro_kcal(protein, carbs, fat) -> float:
    return 4.0 * (protein or 0.0) + 4.0 * (carbs or 0.0) + 9.0 * (fat or 0.0)


def _sanity_check_llm_macros(item: DietParseItem) -> DietParseItem:
    """DB miss 시 LLM 매크로를 유지하되 섭취량 대비 kcal 밀도를 검증.

    >9 kcal/g (또는 매크로 질량 > 섭취량) 이면 per-100g 값을 portion 에 그대로
    쓴 것으로 보고 portion 으로 재환산한다. 재환산해도 불가능하면 매크로를 버린다.
    LLM 이 직접 적은 중량(`_weighed`)이 있으면 일반 단위 중량 대신 그 중량으로 검증한다.
    """
    if item.protein_g is None and item.carbs_g is None and item.fat_g is None and item.kcal is None:
        return item
    grams = item._weighed or _portion_grams(item.food_name, item.amount, item.unit)
    if not grams or grams <= 0:
        return item
    macro_mass = (item.protein_g or 0.0) + (item.carbs_g or 0.0) + (item.fat_g or 0.0)
    kcal = max(_macro_kcal(item.protein_g, item.carbs_g, item.fat_g), item.kcal or 0.0)
    known = item._weighed is not None or portion_confidence(
        item.food_name, item.amount, _lookup_unit(item.food_name, item.unit)) in {"explicit", "exact"}
    heaviest = grams if known else grams * _GUESSED_WEIGHT_SPAN
    if kcal / heaviest <= _MAX_KCAL_PER_GRAM and macro_mass <= heaviest * 1.0001:
        return item
    factor = grams / 100.0
    scaled = {
        key: (_r1(value * factor) if value is not None else None)
        for key, value in (
            ("protein_g", item.protein_g),
            ("carbs_g", item.carbs_g),
            ("fat_g", item.fat_g),
            ("kcal", item.kcal),
        )
    }
    scaled_mass = sum(scaled[k] or 0.0 for k in ("protein_g", "carbs_g", "fat_g"))
    scaled_kcal = max(_macro_kcal(scaled["protein_g"], scaled["carbs_g"], scaled["fat_g"]), scaled["kcal"] or 0.0)
    if factor < 1.0 and scaled_kcal / grams <= _MAX_KCAL_PER_GRAM and scaled_mass <= grams:
        logger.info("[diet macros] implausible LLM density rescaled as per-100g values")
        return item.model_copy(update=scaled)
    if item._weighed is not None:
        # the LLM's weight may be the wrong half of its estimate: judge the macros as a plain count
        item = item.model_copy()
        item._weighed = None
        return _sanity_check_llm_macros(item)
    logger.info("[diet macros] implausible LLM macros dropped")
    return item.model_copy(update={"protein_g": None, "carbs_g": None, "fat_g": None, "kcal": None})


# ---------- implausible LLM macros (DB miss) ----------
# Foods that really are (near) zero kcal: water, black coffee / plain tea, zero drinks, supplements.
# Anchored at the end of the name: a zero drink / vegetable head may follow any brand or shop word
# (스타벅스 아메리카노, 아이스 현미녹차) and take a trailing size word (콜드브루 라지). Short words
# (물, 김, 미역, 오이, 블랙) only as a whole word, so 귤튀김, 고사리나물, 해물, 블랙타이거새우 stay
# caloric; plain 커피 only as the whole name (믹스커피 is caloric).
_ZERO_SIZE_WORDS = r"(?:톨|그란데|벤티|라지|레귤러|스몰|아이스|핫|tall|grande|venti|large|regular|small|medium|ice|iced|hot)"
_ZERO_KCAL_NAME_RE = re.compile(
    r"(?:아메리카노|에스프레소|콜드\s*브루|cold\s*brew|americano|espresso|블랙\s*커피|원두\s*커피|드립\s*커피|"
    r"black\s*coffee|보리차|녹차|홍차|우롱차|둥굴레차|결명자차|옥수수차|허브티|무가당\s*차|탄산수|생수|정수기?\s*물|"
    r"water|곤약젤리|다시마|쌈채소|상추|양상추|샐러리|셀러리)"
    rf"(?:\s*{_ZERO_SIZE_WORDS})?$"
    rf"|(?:^|\s)(?:물|김|조미김|미역|오이|블랙)(?:\s*{_ZERO_SIZE_WORDS})?$"
    rf"|^(?:(?:{_ZERO_SIZE_WORDS}|디카페인|decaf|따뜻한|차가운)\s*)*커피(?:\s*{_ZERO_SIZE_WORDS})?$"
    r"|제로|zero|크레아틴|creatine|bcaa|eaa|비타민|vitamin|오메가|omega|유산균|영양제|전해질",
    re.IGNORECASE,
)
# a caloric dish head after the tea / coffee word: 녹차라떼, 제로슈거 아이스크림 are not zero
_ZERO_KCAL_CALORIC_HEAD_RE = re.compile(r"라떼|latte|아이스크림|케이크|튀김|빵|쿠키|모찌|떡|초콜릿|스무디|프라푸치노")
_MIN_LLM_KCAL = 5.0
_MIN_LLM_DENSITY = 15.0           # kcal per 100 g: below this only water-like foods
_MAX_DRINK_DENSITY = 150.0        # kcal per 100 ml for a non-alcoholic drink (shakes ~120)
# poured, but no drink: such a food may be denser than any drink when its volume was measured
_THICK_POURED_RE = re.compile(r"(?:소스|드레싱|시럽|오일|기름|조청)$")
_MILK_DRINK_RE = re.compile(r"우유|두유|요구르트|식혜|드링크|milk|drink", re.IGNORECASE)  # drinks _DRINK_NAME_RE leaves out
_ALCOHOL_RE = re.compile(r"소주|위스키|양주|보드카|데킬라|럼$|진$|리큐르|고량주|사케|청주|와인|하이볼|칵테일|whisk|vodka|liquor|wine")
_CONCENTRATE_RATIO = 10.0
_PACKAGE_COUNT_UNITS = frozenset({"개", "팩", "봉지", "봉", "통", "갑", "알", "piece"})
GRAM_LIKE_UNITS = frozenset({"g", "gram", "grams", "그램", "ml", "밀리리터", "cc", "kg", "l", "리터"})
_DRINK_CLASS_DENSITY = {"kcal": 45.0, "protein_g": 0.8, "carbs_g": 9.0, "fat_g": 0.6}  # per 100 ml


def _llm_macro_density(item: DietParseItem) -> tuple[float, float | None]:
    kcal = max(_macro_kcal(item.protein_g, item.carbs_g, item.fat_g), item.kcal or 0.0)
    grams = item._weighed or _deterministic_grams(item)
    return kcal, (kcal / grams * 100.0 if grams else None)


_MAX_PLAUSIBLE_PORTION_G = 3000.0  # "곤약밥 130팩": a misread amount, not 26 kg of food


def _deterministic_grams(item: DietParseItem) -> float | None:
    if item.amount is None:
        grams = serving_grams(item.food_name)
    else:
        grams = _portion_grams(item.food_name, item.amount, item.unit)
    return grams if grams and grams <= _MAX_PLAUSIBLE_PORTION_G else None


def _is_drink_item(item: DietParseItem) -> bool:
    """Counted in 잔 / 캔 / 병 or a volume in any spelling (미리 as well as ml), or named like a drink. 컵 also
    measures 닭강정 / 밥."""
    return preferred_basis_unit(item.unit) == "ml" or bool(_DRINK_NAME_RE.search(item.food_name or ""))


def _llm_macros_implausible(item: DietParseItem) -> bool:
    """0 kcal for a real food, a water-like density, or a drink denser than a milkshake."""
    name = item.food_name or ""
    if all(getattr(item, k) is None for k in ("protein_g", "carbs_g", "fat_g", "kcal")):
        return False  # nothing to judge (the caller keeps its own no-macro behaviour)
    kcal, density = _llm_macro_density(item)
    compact = name.strip()
    if _ZERO_KCAL_NAME_RE.search(compact) and not _ZERO_KCAL_CALORIC_HEAD_RE.search(compact):
        return False
    if kcal < _MIN_LLM_KCAL or (density is not None and density < _MIN_LLM_DENSITY):
        return True
    # a volume does not make a food a drink: oil, dressing and syrup are measured in ml too
    only_poured = (portion_confidence(name, item.amount, item.unit) == "explicit"
                   and not _DRINK_NAME_RE.search(name) and not _MILK_DRINK_RE.search(name))
    return (density is not None and density > _MAX_DRINK_DENSITY and _is_drink_item(item) and not only_poured
            and not _ALCOHOL_RE.search(name))


def _category_density_implausible(item: DietParseItem, category: dict) -> bool:
    grams = category.get("grams") or 0.0
    if grams <= 0 or category.get("kcal") is None:
        return False
    density = category["kcal"] / grams * 100.0
    name = (item.food_name or "").strip()
    # 30 ml of a dressing is no drink. Any other name stays refused by volume: 190 ml of "언스위트" may well be one
    thick = (portion_confidence(name, item.amount, item.unit) == "explicit" and bool(_THICK_POURED_RE.search(name))
             and not _DRINK_NAME_RE.search(name) and not _MILK_DRINK_RE.search(name))
    return density > _MAX_DRINK_DENSITY and _is_drink_item(item) and not thick and not _ALCOHOL_RE.search(name)


def _density_macros(per100: dict, grams: float) -> dict:
    f = grams / 100.0
    return {k: _r1(per100[k] * f) for k in ("protein_g", "carbs_g", "fat_g", "kcal")}


def _replace_implausible_llm_macros(item: DietParseItem) -> DietParseItem:
    """Implausible LLM macros -> a deterministic density x deterministic grams: the processed-
    product line that names the food (label medians), else a drink-class density. Otherwise the
    LLM numbers stay (nothing better is known)."""
    if not _llm_macros_implausible(item):
        return item
    family = product_family_density(item.food_name)
    unit = (item.unit or "").strip().lower()
    confidence = portion_confidence(item.food_name, item.amount, _lookup_unit(item.food_name, item.unit))
    det_grams = _deterministic_grams(item)
    count = float(item.amount if item.amount is not None else 1.0)
    grams = None
    per100 = None
    if family is not None and family["kcal_100"] >= _MIN_LLM_DENSITY:
        unit_g = family.get("unit_g")
        if confidence == "explicit" or (confidence != "default" and unit not in _PACKAGE_COUNT_UNITS):
            grams = det_grams  # a weight, or a known dish / drink serving (광어회 한 접시, 보쌈 1인분)
        elif unit_g:
            grams = count * unit_g  # one package / piece of that product line
        if not (unit_g and det_grams and det_grams > _CONCENTRATE_RATIO * unit_g and confidence != "explicit"):
            # (a 12 g freeze-dried soup block is not a bowl of soup)
            per100 = {"kcal": family["kcal_100"], "protein_g": family["protein_100"],
                      "carbs_g": family["carbs_100"], "fat_g": family["fat_100"]}
            # (one package of the line is no volume: 30 g of powder does make a glass)
            if grams and grams == det_grams and _is_dry_form_of(
                    item, _density_macros(per100, grams), grams, item.unit, "g"):
                return item  # a light shake is still nearer than its volume in powder
    elif (_is_drink_item(item) and not _ALCOHOL_RE.search(item.food_name or "")
          and (confidence != "default" or unit in {"잔", "컵", "캔"})):
        per100 = _DRINK_CLASS_DENSITY
        grams = det_grams
    if per100 is None or not grams:
        return item
    logger.info("[diet macros] implausible LLM macros replaced by a %s density",
                "product-line" if family is not None else "drink-class")
    update = {**_density_macros(per100, grams), "source": "db"}
    if item.amount is None:
        update.update({"amount": 1.0, "unit": item.unit or "인분"})
    return item.model_copy(update=update)


# When the portion is a blind guess (generic "개 = 100 g", or a head-noun suffix such as
# 잡채밥 -> 밥 = one rice bowl), the DB density x guessed grams can be several times off
# (약과 3개 = 1197 kcal, 잡채밥 = 315 kcal). The LLM estimated the whole portion it read; when
# the two disagree by more than this factor, keep the DB density but the LLM's portion size.
_PORTION_DISAGREEMENT = 2.0
_MIN_LLM_PORTION_KCAL = 30.0
_PIECE_COUNT_UNITS = frozenset({"", "개", "마리", "알", "piece", "pieces"})


def _reconcile_inferred_portion(item: DietParseItem, update: dict) -> dict:
    llm_kcal = _macro_kcal(item.protein_g, item.carbs_g, item.fat_g)
    db_kcal = update.get("kcal")
    if db_kcal is None:
        db_kcal = _macro_kcal(update.get("protein_g"), update.get("carbs_g"), update.get("fat_g"))
    if not db_kcal or llm_kcal < _MIN_LLM_PORTION_KCAL:
        return update
    amount = update.get("amount", item.amount)
    confidence = portion_confidence(item.food_name, amount, update.get("unit", item.unit))
    ratio = db_kcal / llm_kcal
    unit = (update.get("unit", item.unit) or "").strip().lower()
    if confidence == "default" and unit in _PIECE_COUNT_UNITS:
        # nothing known about this food's piece size ("약과 1개" is not 100 g): either direction.
        # Serving-like defaults (인분 200 g, 조각, 잔, 그릇) are kept: they are usually close.
        if 1 / _PORTION_DISAGREEMENT <= ratio <= _PORTION_DISAGREEMENT:
            return update
    else:
        return update
    factor = llm_kcal / db_kcal
    logger.info("[diet portion] inferred portion rescaled to the LLM portion (x%.2f)", factor)
    scaled = dict(update)
    for key in ("protein_g", "carbs_g", "fat_g", "kcal"):
        if scaled.get(key) is not None:
            scaled[key] = _r1(scaled[key] * factor)
    return scaled


def _enrich_with_trimmed_names(parsed: ParsedDietLog) -> ParsedDietLog:
    """Deterministic names can carry leading chatter ("부산 와서 대선", "더위사냥 반 갈라서"):
    when the full name matches nothing, retry with shorter word spans (last words first, then
    first words) and keep the first span that the DB / tables know."""
    enriched = _enrich_macros(parsed).items
    out = []
    for original, item in zip(parsed.items, enriched):
        words = (original.food_name or "").split()
        if _has_nutrition(item) or len(words) < 2:
            out.append(item)
            continue
        spans = [" ".join(words[i:]) for i in range(1, len(words))] + [" ".join(words[:j]) for j in range(len(words) - 1, 0, -1)]
        for span in spans:
            # only exact table / product hits: a vector-DB neighbour of a chatter word ("화이팅")
            # or a one-product line ("칼로리 …") is not a food the user logged
            if span.strip() not in _FOOD_PER_100G and product_nutrition(
                    span, original.amount, original.unit, allow_single_line=False) is None:
                continue
            retry = _enrich_macros(ParsedDietLog(items=[original.model_copy(update={"food_name": span})])).items[0]
            if _has_nutrition(retry):
                item = retry
                break
        out.append(item)
    return ParsedDietLog(items=out)


_JOINER_RE = re.compile(r"\d|이랑$|랑$|하고$|와$|과$|에$|에다$|및$|그리고$|먹고$|마시고$")


_SET_MENU_RE = re.compile(r"^(?P<main>.*(?:버거|와퍼|햄버거))\s*(?:세트|셋트|set|SET)$")
_HALF_HALF_CHICKEN_RE = re.compile(r"(후라이드|프라이드|양념|간장)\s*반\s*(양념|후라이드|프라이드|간장)\s*반|반반\s*치킨|치킨\s*반반")
_MEAL_SET_RE = re.compile(r"^(?P<main>.+?)\s*(?:정식|백반|한상|定食)$")
_SET_SIDE_WORDS = ("감자튀김", "후렌치", "프렌치", "프라이", "콜라", "사이다", "음료", "제로", "웨지")


# "두부김치 하나 시킴", "팔보채 시켜서", "간짜장 하나요": an ordered dish is one restaurant serving,
# not 100 g / one generic piece.
_ORDER_RE = re.compile(r"시켜|시킴|시켰|주문|배달|포장|하나요|1인분\s*(?:시|주)")
_COUNT_BEHIND_RE = re.compile(r"\s*(?:은|는|이|가|을|를|도|만)?\s*(?P<n>\d+(?:\.\d+)?)\s*개(?!월)")


def _apply_ordered_dish_serving(parsed: ParsedDietLog, user_text: str) -> ParsedDietLog:
    if not _ORDER_RE.search(user_text or ""):
        return parsed
    literal_hundred = bool(_PLACEHOLDER_AMOUNT_RE.search(user_text or ""))
    # "빅맥 1개" / "한 개" is the user's own count; a bare "하나" orders a serving as well ("두부김치 하나")
    view = _TextView(parsed.items, (user_text or "").replace("하나", "1인분"))
    one_piece = {view.owners[n] for n in range(len(view.mentions))
                 if (qty := _COUNT_BEHIND_RE.match(view.text, view.mentions[n][1])) and float(qty["n"]) == 1.0}
    out = []
    for index, item in enumerate(parsed.items):
        if item._settled == "count" or (index in one_piece and (item.unit or "").strip() == "개"):
            out.append(item)  # "시켜서 나는 1개": the eater's own count, not one serving
            continue
        unit = (item.unit or "").strip()
        # an amount the user wrote ("100g") always wins; only the LLM's placeholder 100 g is replaced
        placeholder = unit in ("g", "ml") and item.amount in (100, 100.0) and not literal_hundred
        bare = item.amount is None or placeholder or (unit in ("", "개") and item.amount in (1, 1.0))
        check_unit = "개" if (placeholder or not unit) else unit
        if bare and portion_confidence(item.food_name, 1, check_unit) == "default" and unit not in ("캔", "병", "봉"):
            item = item.model_copy(update={"amount": 1.0, "unit": "인분"})
        out.append(item)
    return ParsedDietLog(items=out)


def _apply_half_half_text(parsed: ParsedDietLog, user_text: str) -> ParsedDietLog:
    """"치킨 반반 시켜서" with the LLM item just "치킨 1인분": the order is one whole chicken."""
    if not _HALF_HALF_CHICKEN_RE.search(user_text or "") and "반반" not in (user_text or ""):
        return parsed
    out = []
    for item in parsed.items:
        name = item.food_name or ""
        if (item._settled != "count" and ("치킨" in name or _HALF_HALF_CHICKEN_RE.search(name))
                and (item.unit or "") != "마리"):
            item = item.model_copy(update={"food_name": "치킨", "amount": 1.0, "unit": "마리",
                                           "protein_g": None, "carbs_g": None, "fat_g": None, "kcal": None})
        out.append(item)
    return ParsedDietLog(items=out)


def _expand_set_menus(parsed: ParsedDietLog) -> ParsedDietLog:
    """"1955버거 세트": a fast-food set is the burger + a regular fries + a regular soft drink.
    A set with its own label row (빅맥 세트 in the curated table) stays as it is."""
    items = list(parsed.items)
    out = []
    has_side = any(any(w in (i.food_name or "") for w in _SET_SIDE_WORDS) for i in items)
    has_rice = any("밥" in (i.food_name or "") for i in items)
    for item in items:
        if _HALF_HALF_CHICKEN_RE.search(item.food_name or "") or (
                "반반" in (item.food_name or "") + " " + (item.unit or "") and "치킨" in (item.food_name or "")):
            if item._settled == "count":  # "반반 치킨 시켜서 나는 3조각": the eater's pieces, not the bird
                out.append(item.model_copy(update={"food_name": "치킨"}))
                continue
            # "후라이드 반 양념 반", "치킨 반반": one whole chicken, half of each flavour
            out.append(item.model_copy(update={"food_name": "치킨", "amount": item.amount if item.unit == "마리" and item.amount else 1.0,
                                               "unit": "마리", "protein_g": None, "carbs_g": None, "fat_g": None, "kcal": None}))
            continue
        count = item.amount if item.amount and item.unit not in _GRAM_UNITS and item.amount <= 5 else 1.0
        meal = _MEAL_SET_RE.match((item.food_name or "").strip())
        if meal and meal.group("main").strip():
            # "생선까스 정식", "삼치구이 백반": the main dish (its own serving) + one bowl of rice;
            # the main dish's density must not be applied to the whole tray
            base = {"meal_type": item.meal_type, "time_of_day": item.time_of_day,
                    "protein_g": None, "carbs_g": None, "fat_g": None, "kcal": None}
            main = meal.group("main").strip()
            out.append(item.model_copy(update={**base, "food_name": main, "amount": count, "unit": "인분"}))
            if not has_rice:
                out.append(_side_dish(main, food_name="쌀밥", amount=count, unit="공기", **base))
                has_rice = True
            continue
        m = _SET_MENU_RE.match((item.food_name or "").strip())
        if not m or product_nutrition(item.food_name, 1, "개", allow_single_line=False) is not None:
            out.append(item)
            continue
        base = {"meal_type": item.meal_type, "time_of_day": item.time_of_day,
                "protein_g": None, "carbs_g": None, "fat_g": None, "kcal": None}
        main = m.group("main").strip()
        out.append(item.model_copy(update={**base, "food_name": main, "amount": count, "unit": "개"}))
        if not has_side:
            out.append(_side_dish(main, food_name="감자튀김", amount=count, unit="인분", **base))
            out.append(_side_dish(main, food_name="콜라", amount=count, unit="잔", **base))
    return ParsedDietLog(items=out)


def _side_dish(main: str, **fields) -> DietParseItem:
    """An unnamed part of a set: eaten or shared in the same part as the dish it came with."""
    side = DietParseItem(**fields)
    side._side_of = main
    return side


# Spoken self-corrections: "스콘 하나랑 … 아 아니다 스콘 두 개", "율무죽 한 그릇 아 반 그릇만": the last
# amount said for the item after the correction marker is the one eaten.
_CORRECTION_RE = re.compile(
    r"(?:아\s*)?아니(?:다|야|지|고)?\b|(?<![가-힣])아\s+(?=반|\d|한|두|세|네)|정정|수정(?!과)")


def _apply_spoken_correction(parsed: ParsedDietLog, user_text: str) -> ParsedDietLog:
    text = user_text or ""
    m = _CORRECTION_RE.search(text)
    if not m:
        return parsed
    tail = _normalize_number_words(text[m.end():])
    # "아니 1줄 더", "아니 1줄에 4천원": such a count is no new amount
    tail = re.sub(_QTY_PLAIN, lambda qty: qty.group() if _NEW_COUNT_RE.match(tail, qty.start()) else " ", tail, flags=re.IGNORECASE)
    tail_items = _deterministic_diet_parse(tail).items
    out = []
    logged = [_compact_name(item.food_name) for item in parsed.items]
    for item, name in zip(parsed.items, logged):
        if logged.count(name) > 1:
            out.append(item)  # eaten at several meals: `_corrected_text` decides which one was meant
            continue
        hit = next((t for t in reversed(tail_items) if t.amount is not None and (
            name and ("".join(t.food_name.split()) in name or name in "".join(t.food_name.split())))), None)
        if hit is None and len(parsed.items) == 1:
            nums = list(_AMOUNT_UNIT_RE.finditer(tail)) or []
            half = re.search(r"반\s*(공기|그릇|접시|판|마리|인분|개|병|캔)", tail)
            if half:
                hit = DietParseItem(food_name=item.food_name, amount=0.5, unit=half.group(1))
            elif nums:
                last = nums[-1]
                hit = DietParseItem(food_name=item.food_name, amount=float(last.group("amount")), unit=last.group("unit"))
        if hit is not None and item._settled != "count" and (
                hit.amount != item.amount or (hit.unit or item.unit) != item.unit):
            item = _rescale_to(item, hit.amount, hit.unit or item.unit)
        out.append(item)
    return ParsedDietLog(items=out)


def _restore_brand_prefix(parsed: ParsedDietLog, user_text: str) -> ParsedDietLog:
    """The LLM often drops the brand word the user wrote ("설레임 밀크쉐이크" -> 밀크쉐이크,
    "새로 다래" -> 다래). When the words right before the item name in the text form a known
    product / curated entry together with it, log that fuller name."""
    words = re.findall(r"[가-힣A-Za-z0-9]+", user_text or "")
    fixed = []
    for item in parsed.items:
        name = "".join((item.food_name or "").split())
        best = None
        if name:
            for idx in range(len(words)):
                # “먹은 건 망고” ends the topic with 건 (= 것은). Only a separate modifier,
                # as in “먹은 건 건 망고”, may turn the food into a dried product.
                if idx and words[idx] == "건" and words[idx - 1].endswith(
                    ("먹은", "마신", "고른", "시킨", "주문한", "사온", "구입한", "섭취한", "준비한", "챙긴", "먹을")
                ):
                    continue
                joined = ""
                for end in range(idx, min(idx + 3, len(words))):
                    if end > idx and _JOINER_RE.search(words[end - 1]):
                        break  # "김밥 두 줄이랑 컵라면": another item, not a brand word
                    joined += words[end]
                    if joined == name or not joined.endswith(name) or len(joined) <= len(name):
                        continue
                    if end + 1 < len(words) and _EXCLUDING_WORD_RE.match(words[end + 1]):
                        continue  # "제로콜라 말고 콜라": the longer name is the one not eaten
                    phrase = " ".join(words[idx:end + 1])
                    product = find_processed_product(phrase, allow_single_line=False)
                    exact = phrase.strip() in _FOOD_PER_100G or (
                        product is not None and product.unit_g < 2000)  # not a catering pack
                    if exact and (best is None or len(phrase) > len(best)):
                        best = phrase
        fixed.append(item.model_copy(update={"food_name": best}) if best else item)
    # "서울우유 커피" restored from 서울우유 + 커피 split items: drop the parts that only occur inside it
    text = "".join((user_text or "").split())
    keys = ["".join((i.food_name or "").split()) for i in fixed]
    kept = []
    for i, key in zip(fixed, keys):
        longer = [k for k in keys if k != key and key and key in k]
        if longer and all(text.count(key) <= text.count(k) for k in longer):
            continue
        kept.append(i)
    return ParsedDietLog(items=kept)


# Fried-chicken franchise menus are not in the generic DB under their brand names
# ("bhc 고추바사삭", "BBQ 황올", "교촌 허니콤보"): their macros are a fried chicken's.
_CHICKEN_BRAND_RE = re.compile(
    r"(bhc|bbq|교촌|굽네|네네|처갓집|푸라닭|호식이|멕시카나|페리카나|노랑통닭|자담|60계|가마치|맘스터치\s*치킨|"
    r"뿌링클|고추바사삭|황금올리브|황올|허니콤보|레드콤보|볼케이노|맛초킹|양념반\s*후라이드반)",
    re.IGNORECASE,
)


def _lookup_name(food_name: str) -> str:
    name = food_name or ""
    # "zucchini jeon", "boiled eggs": look the food up (and size its portion) by its Korean name;
    # the user still sees their own words
    korean = translate_english_food_name(name) if name.lower() not in FOOD_SEARCH_ALIAS_RULES else None
    if korean:
        name = korean
    if _CHICKEN_BRAND_RE.search(name) and "버거" not in name:
        return "양념치킨" if "양념" in name or "레드" in name else "후라이드치킨"
    return name


# Food names the user marked as a small amount ("단호박찜 조금"): category serving upgrades
# (찜 home serving) must not apply to them. Set per request in parse_diet_log.
_SMALL_PORTION_NAMES: contextvars.ContextVar[frozenset] = contextvars.ContextVar("_SMALL_PORTION_NAMES", default=frozenset())
_SMALL_WORD_RE = r"\s*(?:은|는|을|를|도|이|가)?\s*(?:조금|약간|쪼금|쪼끔|조끔|살짝|몇\s*점|한\s*입)"


def _small_portion_names(parsed: ParsedDietLog, user_text: str) -> frozenset:
    text = user_text or ""
    names = set()
    for item in parsed.items:
        name = (item.food_name or "").strip()
        if item.amount is None and name and re.search(re.escape(name) + _SMALL_WORD_RE, text):
            names.add(name)
    return frozenset(names)


# Next to a measured food: a note, nutrition the user states, a state or step that its name does not tell, or
# another recipe ("200g(말린 것)", "200g 300kcal", "200g 튀긴 거", "200g 두부 빼고", "200g 건더기만").
_ANOTHER_FACT_RE = re.compile(
    r"[(（]|(?i:kcal)|칼로리|단백질|탄수화물|지방|(?:생|날)\s*(?:것|거|으로)|말[린려렸]|마른|튀[긴겨겼]|볶[은아았]|구[운워웠]|삶[은아았]|[찐쪄쪘]|데[친쳐쳤]|졸[인여였]|얼[린려렸]"
    r"|빼[고서]|뺀|없이|대신|추가|넣[은고어었]|섞[은고어었]|건더기|국물")
# Anywhere in the text: nutrition the user states or reads off a label (a total behind the last food is about every
# food), or a weight taken before cooking or of the dry grain. No published value of the cooked dish may stand for these.
_STATED_NUTRITION_RE = re.compile(
    r"kcal|㎉|칼로리|열량|영양\s*(?:성분|정보)|성분표|라벨|단백질|탄수화물|지방|protein|carb|calorie", re.IGNORECASE)
_WEIGHED_BEFORE_COOKING_RE = re.compile(
    r"조리\s*전|요리\s*전|밥\s*(?:하|짓)기\s*전|(?:익히|굽|불리|삶|찌|볶|튀기|끓이|데치)기\s*전|생쌀|불린|불려"
    r"|(?<![가-힣])쌀\s*(?:로|기준|무게|중량|양|만)|건조|마른|말린|(?:생|건)\s*중량")


def _measure(amount, unit: str | None) -> tuple[str, float] | None:
    """A weight or volume as (basis, g or ml): ("g", 200.0) for 0.2 kg. None for a count, a cup, a 근 (whose weight
    depends on the food), a length or a milligram, and for no or an impossible amount."""
    if not (is_measure_unit(unit) and _measures_portion(unit)):
        return None
    size = resolve_portion_grams(None, amount, unit)
    return (preferred_basis_unit(unit), round(size, 3)) if size else None


def _mark_measured(parsed: ParsedDietLog, user_text: str, original: str | None = None) -> ParsedDietLog:
    """`parsed` with the items marked whose weight or volume stands right behind their name in the text. Any doubt
    leaves an item unmarked, and so with the general search: a measure only the LLM gives, a second amount, a name the
    text says more about than the item does ("매운 콩수프 200g" logged as 콩수프), another state or recipe.
    `original`: what the user typed, where `user_text` is that text after corrections; it may have lost a word."""
    view, written = _TextView(parsed.items, user_text), _deterministic_diet_parse(user_text).items
    keys = [_compact_name(item.food_name).casefold() for item in parsed.items]
    typed = original or user_text or ""
    name_only = not (_STATED_NUTRITION_RE.search(typed) or _WEIGHED_BEFORE_COOKING_RE.search(typed))
    marked = []
    for index, item in enumerate(parsed.items):
        size, spots = _measure(item.amount, item.unit), [n for n, owner in enumerate(view.owners) if owner == index]
        said = [_measure(w.amount, w.unit) for w in written if _compact_name(w.food_name).casefold() == keys[index]]
        if (size and len(spots) == 1 and size in said and len(said) == keys.count(keys[index])
                and _stands_alone(view, spots[0], size) and _size_factor(item.food_name, user_text) == 1.0):
            item = item.model_copy()
            item._measured = (item.food_name, item.amount, item.unit)
            item._name_only = name_only and _is_typed_beside_a_measure(item.food_name, typed)
        elif size and size[0] == "g" and _has_estimate(item) and name_only and len(spots) == 1 and item._unwritten is None:
            # Measurements can survive a correction or a split even though the user's original
            # portion no longer equals the quantity logged. Demand a literal name and evidence
            # for both the unit and the share. Never infer a density from the other unit.
            literal = r"\s*".join(map(re.escape, _compact_name(item.food_name)))
            seen = list(re.finditer(rf"(?<![가-힣A-Za-z]){literal}(?:을|를|은|는|도|이|가)?\s*", typed))
            if len(seen) == 1:
                spot = seen[0]
                before = typed[:spot.start()].rstrip()
                after = typed[spot.end():]
                q = _QTY_RE.match(after)
                observed = _measure(float(q["n"]), q["unit"]) if q else None
                if (observed and observed[0] == "g" and (observed == size or
                        item._settled and size[1] <= observed[1])
                        and not _ANOTHER_FACT_RE.search(after[:q.end()+12])
                        and not re.search(r"(?:식당|브랜드|전문점|분식|카페|마른|건|생|기름|매운|저염|특제|무가당|냉동|수제|국물|말린|볶은|튀긴|구운|삶은|찐)$", before)):
                    item = item.model_copy()
                    item._measured = (item.food_name, item.amount, item.unit)
                    item._name_only = True
        marked.append(item)
    return ParsedDietLog(items=marked)


def _is_typed_beside_a_measure(name: str, typed: str) -> bool:
    """No word between the name and a weight or volume in the user's own text: "콩수프 건더기로 300g" is no 콩수프."""
    text, spelled = _normalize_number_words(typed), r"\s*".join(map(re.escape, _compact_name(name)))
    behind = {found.end() for found in re.finditer(
        rf"{spelled}(?:은|는|이|가|을|를|도)?\s*(?:약|대략|총|딱)?\s*", text, re.IGNORECASE)}
    before = re.compile(rf"\s*(?:짜리|의)?\s*{spelled}", re.IGNORECASE)
    return any(_measure(float(qty["n"]), qty["unit"]) and (qty.start() in behind or before.match(text, qty.end()))
               for qty in _QTY_RE.finditer(text))


def _stands_alone(view: "_TextView", n: int, size: tuple[str, float]) -> bool:
    """`size` stands right behind mention `n` or right before it ("300g 콩수프"), and nothing up to the foods beside
    it gives another amount or state."""
    qty, before = view.quantity_after(n), view.quantity_after(n - 1) if n else None
    start, tail = view.mentions[n][:2]
    begin = before.end() if before else view.mentions[n - 1][1] if n else 0
    end = view.mentions[n + 1][0] if n + 1 < len(view.mentions) else len(view.text)
    head = start
    if qty is not None:
        tail = qty.end()
    else:
        # an amount right behind the food before is that food's ("밥 200g 콩수프"): `begin` is past it
        qty = next((q for q in _QTY_RE.finditer(view.text, begin, start) if not view.text[q.end():start].strip()), None)
        if qty is None:
            return False
        head = qty.start()
    return _measure(float(qty["n"]), qty["unit"]) == size and not (
        _QTY_RE.search(view.text, begin, head) or _QTY_RE.search(view.text, tail, end)
        or _ANOTHER_FACT_RE.search(view.text, max(begin, view.clause_start(start)), start)
        or _ANOTHER_FACT_RE.search(view.text, tail, end))


def _name_table(engine):
    """The food engine's rows by name; None for an engine without the food CSV (test doubles, older engines)."""
    lookup = getattr(engine, "_csv_lookup", None)
    return lookup() if callable(lookup) else None


def _measured_hit(engine, item: DietParseItem, listed: bool = False):
    """The row of the basis the user measured in, for a food whose g and ml rows are different recipes, if the
    model's estimate bears that row out. `listed`: the rows that the table writes under the dish's category."""
    lookup = getattr(engine, "measured_nutrition", None)  # test doubles and older engines have none
    if not callable(lookup) or item._measured != (item.food_name, item.amount, item.unit):
        return None
    name = item.food_name
    if listed:
        listed_name = getattr(engine, "listed_name", None)
        name = listed_name(name) if callable(listed_name) else None
    if not name:
        return None
    return lookup(name, item.amount, item.unit, {key: getattr(item, key) for key in (*_MACRO_FIELDS, "kcal")})


def _is_unsupported_choice(engine, item: DietParseItem, db_hit: dict) -> bool:
    """The general search took one of two recipes by its basis alone, which `_measured_hit` did not find supported:
    the estimate stands. Without an estimate the row is better than nothing."""
    conflicting = getattr(engine, "has_conflicting_bases", None)
    return (callable(conflicting) and _has_estimate(item)
            and any(conflicting(name) for name in (item.food_name, db_hit.get("matched_name"))))


def _is_thin_like_its_rows(engine, item: DietParseItem) -> bool:
    """The estimate looks too thin for a food, but the table measured a dish of this very name that is no richer
    (미역국: 9 kcal per 100 ml). The estimate then says what it means, whichever of its recipes was eaten."""
    kcal, density = _llm_macro_density(item)
    if not kcal or density is None or density >= _MIN_LLM_DENSITY:
        return False
    table, key = _name_table(engine), _compact_name(item.food_name).casefold()
    rows = getattr(table, "exact", {}).get(key) or getattr(table, "variant", {}).get(key, ())
    measured = [min(row["kcal"], _macro_kcal(row["protein_g"], row["carb_g"], row["fat_g"])) * 100.0 / row["basis_value"]
                for row in (record.metadata for record in rows) if row.get("basis_value")
                and None not in map(row.get, ("kcal", "protein_g", "carb_g", "fat_g"))]
    return bool(measured) and density >= min(measured) * _MINOR_VARIATION


def _engine_search(engine, item: DietParseItem):
    if (item.food_name or "").strip() in _SMALL_PORTION_NAMES.get():
        try:
            return engine.search(item.food_name, item.amount, item.unit, small_portion=True)
        except TypeError:  # engines without the keyword (test doubles)
            pass
    return engine.search(item.food_name, item.amount, item.unit)


_MACRO_FIELDS = ("protein_g", "carbs_g", "fat_g")
_MINOR_VARIATION = 0.85  # the 15 % the food engine allows two measurements of one recipe
# The state a raw-ingredient row was measured in ("… 말린것을 삶은 것" -> 삶은), and one written before a food.
_ROW_STATE_RE = re.compile(r"(생|삶은|구운|찐|데친|볶은|튀긴|말린)\s*것(?=[\s(]|$)")
_STATE_FIRST_RE = re.compile(r"^(?:(삶은|구운|데친|볶은|튀긴|말린|마른)\s*|([생날군건찐])(\s*))(\S.*)$")
# Heat and water only: these weights are close. Raw, dried and oil-cooked ones are not interchangeable.
_STATE_KINDS = {**dict.fromkeys(("삶은", "구운", "군", "찐", "데친"), "cooked"), "날": "생", "건": "말린", "마른": "말린"}
# Every state a row went through, in order: 말린것을 데친것 -> 말린, 데친
_ROW_STEP_RE = re.compile(r"(생|삶은|구운|찐|데친|볶은|튀긴|말린)\s*것을?(?=[\s(]|$)")
_STATE_TAKEN_BACK_RE = re.compile(r"(?:말고|아니[고라])\s")  # 구운 감자 말고 감자; not 말고기
_STATE_SYLLABLES = frozenset("생날군건찐")


def _has_estimate(item: DietParseItem) -> bool:
    """The model's own macros say something. All 0 is its answer for "no data" (see the prompt), except
    for a food that really has none."""
    if any(getattr(item, key) for key in (*_MACRO_FIELDS, "kcal")):
        return True
    return _has_nutrition(item) and not _llm_macros_implausible(item)


def _in_other_basis(item: DietParseItem, unit: str | None, basis_unit: str | None) -> bool:
    """The user logged a weight and the row is per 100 ml, or the reverse, however the unit is spelled."""
    return (bool(basis_unit) and portion_confidence(item.food_name, item.amount, unit) == "explicit"
            and preferred_basis_unit(unit) != basis_unit)


# Protein + carbs per 100 g that only a nearly water-free food has: a powder, dry flakes.
_DRY_SOLIDS_PER_100G = 75.0


def _drunk_but_weighed(unit: str | None, basis_unit: str | None) -> bool:
    """A volume or a 잔 / 병 / 캔 of a drink against values per 100 g. 컵, 그릇 and 팩 also hold the dry food itself."""
    return basis_unit == "g" and preferred_basis_unit(unit) == "ml"


def _is_dry_form_of(item: DietParseItem, row: dict, grams: float | None, unit: str | None, basis_unit: str | None) -> bool:
    """`row` (its macros for `grams`) is a dry food per 100 g and the user logged a volume or a glass, bottle or can:
    that is what was made of it with water or milk, as `product_nutrition` has it for powders. Only a far lower
    estimate shows this (a syrup is as rich in carbs, but poured as it is); without one the row is still better than
    nothing."""
    if (not grams or not (_in_other_basis(item, unit, basis_unit) or _drunk_but_weighed(unit, basis_unit))
            or not _has_estimate(item)):
        return False
    protein, carbs, fat = (row.get(key) or 0.0 for key in _MACRO_FIELDS)
    estimated = max(_macro_kcal(item.protein_g, item.carbs_g, item.fat_g), item.kcal or 0.0)
    return ((protein + carbs) / grams * 100.0 >= _DRY_SOLIDS_PER_100G
            and _macro_kcal(protein, carbs, fat) > _PORTION_DISAGREEMENT * estimated)


def _state_reader(engine):
    """How the food engine itself reads the state in a name: the last step, corrections and notes included.
    None for an engine that cannot (no food CSV, another or an older engine)."""
    lookup = getattr(engine, "_csv_lookup", None)
    return getattr(lookup(), "read_state", None) if callable(lookup) else None


def _begins_with_syllable(text: str, food: str, row: str) -> bool:
    """`food` was read out of a word whose first syllable belongs to the name: 건강돌버섯 is no dried 강돌버섯.
    Compared by length, since the engine may spell the food like the table (쭈꾸미 -> 주꾸미)."""
    words = text.split()
    for i, word in enumerate(words):
        if (len(word) > 1 and word[0] in _STATE_SYLLABLES and word[1:] not in ("것", "거")
                and len("".join(words[i:])) == len(food) + 1):
            return len(food) < 2 or food not in row or word[0] + food in row
    return False


def _contradicts_row(food: str, states: set[str], text: str, matched_name: str) -> bool:
    """The states the food engine read in a name do not fit the row. Of several that contradict each other the
    row must have been in each one: 말린 토란대(데친것) is 말린것을 데친것, 구운 감자(생것) is no row."""
    row = re.sub(r"\([^()]*\)", " ", matched_name)
    if not _ROW_STATE_RE.search(row):
        row = matched_name  # only its note tells a state
    if _begins_with_syllable(text.casefold(), food, _compact_name(matched_name).casefold()):
        return False
    steps, last = _ROW_STEP_RE.findall(row), _ROW_STATE_RE.findall(row)[-1]
    if len(states) > 1:
        return not states.issubset(steps)
    (state,) = states
    if _STATE_KINDS.get(state, state) == _STATE_KINDS.get(last, last):
        return False
    return not (state in steps and food.startswith(last))  # 말린 데친 토란대 names both steps of the row


def _in_other_state(food_name: str, matched_name: str, read_state=None) -> bool:
    """The user named a state (raw, dried, cooked …) and the row was measured in another one. `read_state` is
    the food engine's reading; without it the first state word counts."""
    measured = _ROW_STATE_RE.findall(matched_name)
    text = re.sub(r"\([^()]*\)", " ", food_name).strip()
    if read_state is not None and measured:
        if _compact_name(food_name) == _compact_name(matched_name):
            return False
        if stated := read_state(food_name):
            return _contradicts_row(stated[0], set(stated[1].split("+")), text, matched_name)
        text = _STATE_TAKEN_BACK_RE.split(text)[-1].strip()  # what was taken back is not asked for
    named = _ROW_STATE_RE.findall(text)
    first = _STATE_FIRST_RE.match(text)
    if not measured or not (named or first):
        return False
    if named:
        state = named[-1]
    else:
        word, syllable, space, food = first.groups()
        row, food = _compact_name(matched_name), _compact_name(food)
        # one syllable may begin the food's own name: 생강, 군소, 건강…
        if syllable and not space and (len(food) < 2 or food not in row or _compact_name(text) in row):
            return False
        state = word or syllable
    return _STATE_KINDS.get(state, state) != _STATE_KINDS.get(measured[-1], measured[-1])


def _hit_is_dry_form_of(item: DietParseItem, db_hit: dict, unit: str | None) -> bool:
    grams = db_hit.get("resolved_grams") or _portion_grams(item.food_name, item.amount, unit)
    return _is_dry_form_of(item, db_hit, grams, unit, db_hit.get("basis_unit"))


def _estimate_fits_better(item: DietParseItem, db_hit: dict, unit: str | None, read_state=None) -> bool:
    """The matched row cannot stand for this portion while the model's estimate can. The estimate is then
    kept whole: a mix of both sources describes neither food."""
    matched = db_hit.get("matched_name")
    # An explicit cooking state remains a constraint during deterministic fallback too.
    if matched and _in_other_state(item.food_name, matched, read_state):
        return True
    if not _has_estimate(item):
        return False
    if (any(db_hit.get(key) is None for key in _MACRO_FIELDS)
            and all(getattr(item, key) is not None for key in _MACRO_FIELDS)):
        return True
    if _hit_is_dry_form_of(item, db_hit, unit):
        return True  # whatever its name
    # A differently named recipe measured by volume cannot establish the weight of this serving.
    return bool(matched and _in_other_basis(item, unit, db_hit.get("basis_unit"))
                and not _same_food_name(matched, item.food_name))


def _enrich_macros(parsed: ParsedDietLog) -> ParsedDietLog:
    shown = [item.food_name for item in parsed.items]
    looked_up = [item.model_copy(update={"food_name": _lookup_name(item.food_name)}) for item in parsed.items]
    enriched = _enrich_macros_by_name(ParsedDietLog(items=looked_up)).items
    for original, result in zip(parsed.items, enriched):
        if original.amount is None and result.amount is not None:
            result._assumed_portion = True
    return ParsedDietLog(items=[i.model_copy(update={"food_name": n}) for i, n in zip(enriched, shown)])


def _with_published_values(item: DietParseItem) -> DietParseItem | None:
    """Offer a published reference only for the written name and unit.
    A model estimate can yield only to the verified table, never to a guessed unit or product."""
    if (not item._name_only or item._measured != (item.food_name, item.amount, item.unit)
            or _deterministic_grams(item) is None):
        return None
    table = standard_table()
    if table is None:
        return None
    estimate = None
    if _has_estimate(item):
        estimate = dict(basis_value=_deterministic_grams(item), kcal=item.kcal, protein_g=item.protein_g,
                        carb_g=item.carbs_g, fat_g=item.fat_g)
    found = table.estimate(item.food_name, item.amount, item.unit, model_estimate=estimate)
    if found is None:
        return None
    item = item.model_copy(update={"kcal": found.kcal, "protein_g": found.protein_g, "carbs_g": found.carbs_g,
                                   "fat_g": found.fat_g, "source": found.source})
    item._nutrition_basis = "published"
    item._reference = found
    return item


def _enrich_macros_by_name(parsed: ParsedDietLog) -> ParsedDietLog:
    engine = get_food_engine() if get_food_engine is not None else None
    enriched = []
    for item in parsed.items:
        # Branded / packaged products (신라면, 바나나맛우유 …): per-unit label values first.
        product = product_nutrition(item.food_name, item.amount, item.unit)
        if product is not None:
            update = {k: product[k] for k in ("protein_g", "carbs_g", "fat_g", "kcal")}
            update["source"] = "db"
            if item.amount is None:
                update.update({"amount": 1.0, "unit": item.unit or "개"})
            enriched.append(item.model_copy(update=update))
            enriched[-1]._nutrition_basis = "product"
            continue
        # Curated plain staples (닭가슴살, 쌀밥, 계란 …) beat vector search, which can land on a
        # composite row such as "샐러드 닭가슴살" (14g protein per 100g instead of 31g).
        table_key = _curated_table_key(item.food_name)
        table_is_dry = False
        if table_key is not None:
            # Serving defaults can differ from the one weighed, plain ingredient in the catalog.
            if (table_key == item.food_name and item._name_only and engine is not None
                    and item._measured == (item.food_name, item.amount, item.unit)
                    and preferred_basis_unit(item.unit) == "g" and standard_table is not None):
                table = standard_table()
                if table is not None:
                    measured = table.measured_ingredient(table_key, _deterministic_grams(item))
                    if measured:
                        enriched.append(item.model_copy(update={**measured, "source": "db"}))
                        enriched[-1]._nutrition_basis = "catalog"
                        continue
            macros = _macros_from_table(table_key, item.amount, item.unit)
            table_is_dry = _is_dry_form_of(
                item, macros, _portion_grams(table_key, item.amount, item.unit), item.unit, "g")
            if macros["protein_g"] is not None and not table_is_dry:
                # a row without its own kcal must not keep the estimate's: it belongs to other macros
                update = {"kcal": None, **macros, "source": "db"}
                if item.amount is None:
                    update.update({"amount": 1.0, "unit": "인분"})
                enriched.append(item.model_copy(update=update))
                enriched[-1]._nutrition_basis = "table"
                continue
        db_hit = None
        lookup_unit = _lookup_unit(item.food_name, item.unit)
        if engine is not None and getattr(engine, "available", False):
            try:
                db_hit = _measured_hit(engine, item)
                if db_hit is None:
                    db_hit = _engine_search(engine, item.model_copy(update={"unit": lookup_unit}))
                    # two recipes under one name: with a vector index the search guesses one, without it finds none
                    if not db_hit or _is_unsupported_choice(engine, item, db_hit):
                        db_hit = _measured_hit(engine, item, listed=True)
            except Exception:
                db_hit = None
        made_from_dry = table_is_dry  # the estimate stands: nothing below may replace it by a guess
        if db_hit and _estimate_fits_better(item, db_hit, lookup_unit, _state_reader(engine)):
            made_from_dry = made_from_dry or _hit_is_dry_form_of(item, db_hit, lookup_unit)
            db_hit = None
        if db_hit is not None:
            update = {
                "protein_g": db_hit.get("protein_g"),
                "carbs_g": db_hit.get("carbs_g"),
                "fat_g": db_hit.get("fat_g"),
                "kcal": db_hit.get("kcal"),
                "source": "db",
            }
            # 수량 미기재 → DB 가 basis(예: 100g) 기준으로 계산했으므로 그 수량을 명시
            if item.amount is None and db_hit.get("resolved_amount") is not None:
                update["amount"] = db_hit.get("resolved_amount")
                update["unit"] = db_hit.get("resolved_unit")
            if os.getenv("DIET_LLM_PORTION_RESCALE", "0") == "1":
                update = _reconcile_inferred_portion(item, update)  # legacy: LLM-estimated portions
            enriched.append(item.model_copy(update=update))
            enriched[-1]._nutrition_basis = "catalog"
            continue
        # No row tells the recipe and there is no estimate to keep: what is published for a dish of this name
        published = (_with_published_values(item) if table_key is None
                     and (engine is not None or not _has_estimate(item)) else None)
        if published is not None:
            enriched.append(published)
            continue
        # No DB row for this exact food: the median density of its head-noun category
        # ("X볶음" -> 볶음 rows, "X라떼" -> 라떼 rows) x deterministic grams, before any LLM number.
        category = category_nutrition(item.food_name, item.amount, lookup_unit) if engine is not None else None
        if category is not None and _category_density_implausible(item, category):
            category = None  # "쏘굿 아몬드 언스위트" -> a 277 kcal/100 g "스위트" dessert median
        if category is not None and _has_estimate(item) and _in_other_basis(item, lookup_unit, category.get("basis")):
            category = None  # other dishes per 100 ml say even less about a weight
        if category is not None and made_from_dry and _drunk_but_weighed(lookup_unit, category.get("basis")):
            category = None  # nor do other solid dishes about a glass of the made drink
        if category is not None:
            update = {k: category[k] for k in ("protein_g", "carbs_g", "fat_g", "kcal")}
            update["source"] = "db"
            if item.amount is None:
                update.update({"amount": category["amount"], "unit": category["unit"]})
            enriched.append(item.model_copy(update=update))
            enriched[-1]._nutrition_basis = "category"
            continue
        food_key = item.food_name.strip()
        is_known = food_key in _FOOD_PER_100G and not table_is_dry
        all_null = item.protein_g is None and item.carbs_g is None and item.fat_g is None and not table_is_dry
        if is_known:
            macros = _macros_from_table(food_key, item.amount, item.unit)
            if macros["protein_g"] is not None:
                item = item.model_copy(update=macros)
            else:
                item = _sanity_check_llm_macros(item)
        elif all_null:
            macros = _macros_from_table(food_key, item.amount, item.unit)
            item = item.model_copy(update=macros)
        else:
            item = _sanity_check_llm_macros(item)
            # else 30 g of powder in a glass reads as "too dense for a drink", and a clear soup as no food
            if not made_from_dry and not _is_thin_like_its_rows(engine, item):
                item = _replace_implausible_llm_macros(item)
        enriched.append(item)
    return ParsedDietLog(items=enriched)


# A 작은술 is a third of a 큰술: there the size is part of the unit.
_SIZE_WORDS_RE = re.compile(r"^(?!(?:큰|작은)술$)(?:작은|큰|중간|큰거|작은거|라지|레귤러|톨|그란데|벤티|곱빼기|특대|점보|대자|중자|소자)\s*")
_UNIT_WITH_NUMBER_RE = re.compile(r"^(?P<n>\d+(?:\.\d+)?)\s*(?P<unit>[^\d\s][^\d]*)$")
_COUNT_UNITS = frozenset(_BASE_UNIT_WORDS.split("|")) - {"g", "그램", "ml"}


_DISH_SIZE_UNITS = frozenset({"곱빼기", "특대", "점보", "대자", "중자", "소자"})
_CUP_SIZE_UNITS = frozenset({"라지", "레귤러", "톨", "그란데", "벤티"})
_DRINK_NAME_RE = re.compile(
    r"(커피|라떼|아메리카노|티$|차$|에이드|주스|스무디|쉐이크|프라푸치노|아샷추|음료|콜드브루|모카|마끼아또|버블티|밀크티|콜라|사이다|맥주)"
)
_UNIT_TYPOS = {"조깍": "조각", "조각이": "조각", "그륵": "그릇", "그룻": "그릇", "공귀": "공기", "게": "개", "갸": "개",
               "봉다리": "봉지", "잔씩": "잔", "개씩": "개"}
_HALF_UNIT_RE = re.compile(r"^반\s*(근|공기|그릇|접시|판|마리|인분|병|캔|개|봉지|팩|컵|잔)$")
_ENGLISH_UNITS = {
    "slice": "조각", "slices": "조각", "piece": "개", "pieces": "개", "pc": "개", "pcs": "개",
    "cup": "컵", "cups": "컵", "can": "캔", "cans": "캔", "bottle": "병", "bottles": "병",
    "glass": "잔", "glasses": "잔", "bowl": "그릇", "bowls": "그릇", "pack": "팩", "packs": "팩",
    "plate": "접시", "plates": "접시", "serving": "인분", "servings": "인분", "portion": "인분",
}


# The LLM sometimes returns the whole clause as the food name ("훠궈 먹으러 갔다 마라탕보다 매움 🌶️",
# "라조기 처음"): keep the food words, drop verbs, comparisons, time words and emoji.
_NAME_NOISE_WORDS = frozenset({"단품", "처음", "다음날", "오늘", "어제", "진짜", "완전", "너무", "엄청", "그냥", "막", "또"})
_NAME_NOISE_RE = re.compile(r"^(?:먹|마시|마셨|갔|왔|시켜|시킴)|(?:갔다|왔다|었다|았다|했다|먹음|마심|매움|맛있|보다|으러|하러|는데|어서|아서)$")


def _clean_llm_food_name(name: str) -> str:
    words = [w for w in re.findall(r"[가-힣A-Za-z0-9]+", name or "")]
    if len(words) < 2:
        return name
    kept = [w for w in words if w not in _NAME_NOISE_WORDS and w not in _CHATTER_WORDS and not _NAME_NOISE_RE.search(w)]
    if not kept or kept == words:
        return name
    return " ".join(kept)


_NAME_COUNT_RE = re.compile(r"\s*(반|한|두|세|\d+)\s*(마리|판|그릇|접시|인분|개|조각)$")


def _normalize_llm_units(parsed: ParsedDietLog) -> ParsedDietLog:
    """LLM 이 수량을 단위 문자열에 넣은 경우("한 컵", "반공기", "두 조각", "30cm") 분리한다."""
    fixed = []
    for item in parsed.items:
        cleaned = _clean_llm_food_name(item.food_name or "")
        if cleaned != item.food_name:
            item = item.model_copy(update={"food_name": cleaned})
        m = _NAME_COUNT_RE.search(item.food_name or "")
        if m and m.start() > 0:
            item = item.model_copy(update={"food_name": item.food_name[: m.start()].strip()})
        unit = re.sub(r"(?<=큰|은)\s+술$", "술", (item.unit or "").strip())
        amount = item.amount
        if unit:
            # "곱빼기" / "라지" as the whole unit is a size of one serving (the size factor is
            # applied from the text later), not an unknown unit worth 100 g
            unit = _SIZE_WORDS_RE.sub("", unit).strip() or (
                "인분" if unit in _DISH_SIZE_UNITS
                else ("잔" if _DRINK_NAME_RE.search(item.food_name or "") else "인분") if unit in _CUP_SIZE_UNITS
                else unit)
            unit = _ENGLISH_UNITS.get(unit.lower(), unit)
            unit = _UNIT_TYPOS.get(unit, unit)
            half = _HALF_UNIT_RE.match(unit)
            if half and (amount is None or amount in (1, 1.0, 0.5)):
                # "반근", "반공기", "반그릇" as the unit (amount 0.5 + "반근" is the same half, once)
                amount, unit = 0.5, half.group(1)
            m = _UNIT_WITH_NUMBER_RE.match(_normalize_number_words(unit).replace(" ", ""))
            if m:
                amount, unit = float(m["n"]), m["unit"].strip()
            elif amount is None and unit in _COUNT_UNITS:
                amount = 1.0  # "쌀밥 공기", "녹차 잔": a unit without a number is one of it
        if amount != item.amount or unit != (item.unit or ""):
            item = item.model_copy(update={"amount": amount, "unit": unit or None})
        fixed.append(item)
    return ParsedDietLog(items=fixed)


# every spelling of g and ml: "백 cc" and "백 밀리리터" are amounts the user wrote, like "백 ml"
_PLACEHOLDER_AMOUNT_RE = re.compile(
    rf"(?<![\d.,])100(?!\d|\.\d|\s*(?:kg|㎏|[킬키]로|kcal|칼로리|원))|백\s*(?:{'|'.join(sorted(map(re.escape, _G_OR_ML_SPELLINGS), key=lambda u: (-len(u), u)))})(?![A-Za-z])",
    re.IGNORECASE)


def _is_placeholder_weight(item: DietParseItem) -> bool:
    """The 100 g / ml an LLM writes for a portion it did not weigh: its macros are per 100 g."""
    return item.amount == 100 and (item.unit or "").strip().lower() in _G_OR_ML_SPELLINGS


def _drop_placeholder_amounts(parsed: ParsedDietLog, user_text: str) -> ParsedDietLog:
    """LLM 이 수량 없는 입력("된장찌개 먹었어")에 100 g/ml 를 채운 경우 수량 미기재로 되돌린다.

    그래야 enrichment 가 1인분 기준으로 계산한다. LLM 매크로(100g 기준)는 1인분으로 재환산."""
    if _PLACEHOLDER_AMOUNT_RE.search(user_text or ""):
        return parsed
    fixed = []
    for item in parsed.items:
        if _is_placeholder_weight(item):
            serving = serving_grams(item.food_name)
            update: dict = {"amount": None, "unit": None}
            for key in ("protein_g", "carbs_g", "fat_g", "kcal"):
                value = getattr(item, key)
                update[key] = _r1(value * serving / 100.0) if (value is not None and serving) else value
            item = item.model_copy(update=update)
        fixed.append(item)
    return ParsedDietLog(items=fixed)


# One count said for several foods: "연어랑 두부 150g씩", "각 150g", "둘 다 150g".
_FOR_EACH_FOOD_RE = re.compile(r"씩|각각|각자|(?<![가-힣])각(?=\s*\d)|[둘셋넷]\s*다|\d개\s*다|모두|전부|똑같이|같은\s*양")
# What stands between a food and its weight and is no food itself: how much, how it was made, where, why.
_BESIDE_THE_WEIGHT_RE = re.compile(
    r"^(?:(?:총|합계|도합|전체|양|무게|중량|[가-힣]{0,2}량|거|것|건|걸|게|훈제|구이|볶음|조림|튀김|무침|숙성|냉동|생|날)(?:은|는|이|가|을|를|도|만)?"
    r"|[가-힣]{1,3}(?:운|린|힌|긴|친|한|던)|삶은|볶은|마른|찐|썬|먹은|마신|남은)$"
    r"|(?:에서|에다가?|에|으?로|대로|[가-힣](?<![꽃대홍털돌])게|[가-힣]히|서|(?<![망당])고|며|다가|니까|는데|은데|지만|용)(?:는|은|도|만)?$")
# "엄마가 해줘서 (320g)": what follows is no longer about 엄마
_CLAUSE_OVER_RE = re.compile(r"(?:(?<!에)서|고|는데|은데|니까|지만)$")


def _may_be_food(word: str) -> bool:
    if _OTHER_PERSON_RE.search(word):
        return not re.search(r"(?:랑|하고|와|과)$", word)  # "남편이랑" is company; "남편이" had it
    return _is_known_food(word) or not (_BESIDE_THE_WEIGHT_RE.search(word) or _names_no_food(word))


def _only_describes(word: str) -> bool:
    """The word says how or where, and nothing that another rule reads: who ate, a share, a meal, a correction."""
    return not (_OTHER_PERSON_RE.search(word) or _may_be_food(word) or _names_no_food(word))


def _names_of_others(said: str, logged: list[str], read: list[str]) -> list[str]:
    """The names `read` by the regex parser that may be foods the LLM left out, so that a count behind them is theirs.

    That parser takes any words before a count for a name: "소고기 무게", "구운 거", "소고기 집" of "소고기 집에서 230g". So the words that are no food
    are cut from its end, and a name around a logged food that the text has nowhere else ("소고기 스테이크" for 소고기) is that food. What
    another person had and a drink after a solid food are not."""
    bodies, others = _food_bodies(logged), []
    for key, body in _food_bodies(read).items():
        spot = re.search(body, said, re.IGNORECASE)
        if key in bodies or spot is None:
            continue
        words = said[spot.start():re.compile(r"[가-힣]*").match(said, spot.end()).end()].split()  # with its particle
        theirs = clause_over = False
        while words:
            person = _OTHER_PERSON_RE.search(words[-1])
            theirs = bool(person and not clause_over and _PERSON_AS_SUBJECT_RE.search(words[-1]))
            if theirs or not person and _may_be_food(words[-1]):
                break
            clause_over = bool(_CLAUSE_OVER_RE.search(words.pop())) or clause_over
        name = _compact_name(" ".join(words))
        end, food = max(((name.rfind(food) + len(food), food) for food in bodies if food in name), default=(0, None))
        rest = re.sub(r"^(?:은|는|이|가|을|를|도|만)$", "", name[end:])
        if food is not None:
            around = _food_bodies([name])[name]
            alone = len(re.findall(bodies[food], re.sub(around, " ", said, flags=re.IGNORECASE), re.IGNORECASE))
            if not rest or not (alone or theirs or (_is_poured(rest) and not _is_poured(food))):
                continue
        if name:
            others.append(name)
    return others


# What may follow a food's name: a particle or the end of the word. "김치찌개" is no 김치.
_NAME_END = rf"(?=(?:이랑|랑|하고|과|와|에다가?|에는?|을|를|은|는|이|가|도|만|의|까지|{_COPULA})?(?![가-힣A-Za-z]))"
# "80g의 (매콤한 / 구운 / 국내산) 두부": a word that describes the food behind it.
_DESCRIBING = rf"(?:[가-힣]*[{''.join(map(chr, range(0xAC00 + 4, 0xD7A4, 28)))}]|[가-힣]+산|냉동|훈제|수제|생)\s+"
_ABOUT_RE = re.compile(r"(?<![가-힣])(?:약|대략|거의|딱|총|한)\s*$")
_NEXT_FOOD_BEGINS_RE = re.compile(r"(?:랑|고|와|과|에|에다가?|[,.!?\n])\s*$")
_NAME_PARTICLE_RE = re.compile(r"(?:은|는|이|가|을|를|도|만)\s*")


def _amounts_behind_foods(text: str, names) -> str:
    """"현미밥에 80g의 오이무침" -> "현미밥에 오이무침 80g", for the readers that give a weight or volume to the food before it.

    An amount stays in front when it may be about something else: the food right before it ("두부 120g의 샐러드"), a nutrient, or each
    of several foods ("각 100g의 …"). Counts move along ("2공기의 현미밥에 80g의 …"), or they would be read as the next food's. The text
    stays as it is when a food has an amount on both sides ("80g의 오이무침 2접시"), and without 의 also when every weight and volume
    is given to the right food anyway."""
    said, bodies = _normalize_number_words(text or ""), _food_bodies(names)
    if not bodies:
        return text
    foods = "|".join(sorted(bodies.values(), key=len, reverse=True))
    behind = re.compile(rf"\s*(?:(?P<of>의|짜리)\s*(?P<how>(?:{_DESCRIBING}){{0,2}}?))?(?P<food>{foods}){_NAME_END}", re.IGNORECASE)
    own = re.compile(rf"\s*(?:{_NAME_PARTICLE_RE.pattern})?{_QTY_PLAIN}", re.IGNORECASE)
    named = [hit.span() for hit in re.finditer(foods, said, re.IGNORECASE)]
    owners = {qty.start(): food for qty, food in _counted_foods(said, bodies)}
    out, end, taken, misread = [], 0, None, False  # `taken`: the last food with its amount in front

    def is_of_the_food_behind(start: int, ahead: re.Match) -> bool:
        lead = _ABOUT_RE.sub("", said[:start])
        if re.search(r"각(?:각|자)?\s*$", lead) or is_nutrient_count(said, start, None):
            return False
        if any(_is_known_food(re.sub(r"[은는]$", "", word)) for word in (ahead["how"] or "").split()):
            return False
        before = max((span for span in named if span[1] <= start), default=None)
        gap = lead[before[1]:] if before else lead
        if not gap.strip():
            return before is None or before[0] == taken
        if _NEXT_FOOD_BEGINS_RE.search(gap):
            return True
        return bool(ahead["of"] or before is None) and bool(
            (before and _NAME_PARTICLE_RE.fullmatch(gap)) or not _may_be_food(lead.split()[-1]))

    for qty in re.finditer(_QTY_PLAIN, said, re.IGNORECASE):
        ahead = behind.match(said, qty.end())
        if qty.start() < end or ahead is None or not is_of_the_food_behind(qty.start(), ahead):
            continue
        again = own.match(said, ahead.end())
        if again and not behind.match(said, again.end()):
            return text
        taken = ahead.start("food")
        if _measure(float(re.match(r"[\d.]+", qty.group())[0]), _unit_of(qty.group())):
            misread = misread or ahead["of"] == "의" or owners[qty.start()] != _compact_name(ahead["food"])
        out += [said[end:qty.start()], said[ahead.start("how" if ahead["of"] else "food"):ahead.end()], " ", qty.group()]
        end = ahead.end()
    return "".join([*out, said[end:]]) if misread else text


def _mark_unwritten(parsed: ParsedDietLog, user_text: str, text: str, unclear: set[str]) -> ParsedDietLog:
    """Mark the items whose amount the text does not bear out, for `_drop_unwritten_amounts`. `text` is `user_text` with its
    measures spelled out and without the `unclear` counts.

    An item without a written count of its own is marked when the text gives it no single amount, or when the LLM's weight
    or volume is written there for other foods only, or for a nutrient ("닭가슴살 150g이랑 샐러드" logged as 150 g of both). A weight
    that the text has nowhere is the LLM's own estimate, as before."""
    names = [item.food_name for item in parsed.items]
    text = restate_measures(_amounts_behind_foods(text, names), names)
    said, raw = _normalize_number_words(text), _normalize_number_words(_measures_in_digits(user_text))
    # a count of "국내산 두부" or "연어 총" is the logged 두부's or 연어's, one of "김치찌개" is not 김치's
    counts = _counted_foods(said, _food_bodies(
        names + _names_of_others(said, names, [item.food_name for item in _deterministic_diet_parse(text).items])))
    counts = [(qty, food) for qty, food in counts if not is_nutrient_count(said, qty.start(), food)]
    owners: dict[tuple, set] = {}
    for qty, food in counts:
        owners.setdefault(_measure(float(re.match(r"[\d.]+", qty.group())[0]), _unit_of(qty.group())), set()).add(food)
    counted, packed = {food for _qty, food in counts}, _compact_name(said)
    elsewhere = {_measure(float(m["n"]), m["unit"]) for m in _QTY_RE.finditer(raw)}
    pieces = weighed_pieces(user_text)
    marked = []
    for item in parsed.items:
        key, size = _compact_name(item.food_name), _measure(item.amount, item.unit)
        if key in counted or not key or key not in packed:
            written = next((qty for qty, food in counts if food == key), None) if item.amount == 1 and pieces else None
            if written is not None and size is None and _compact_name(written.group()) in pieces:
                # "1팩(200g)" logged as one pack: the LLM read its weight too
                number = re.match(r"[\d.]+", written.group())[0]
                item = _rescale_to(item, float(number), _unit_of(written.group()), same_portion=True)
            marked.append(item)
            continue
        others = owners.get(size, set()) if size else set()
        borrowed = size is not None and not _FOR_EACH_FOOD_RE.search(said) and (
            None not in others if others else size in elsewhere)
        if key in unclear or borrowed:
            item = item.model_copy()
            item._unwritten, item._consumed = "unclear" if key in unclear else "borrowed", None
        marked.append(item)
    return ParsedDietLog(items=marked)


def _drop_unwritten_amounts(parsed: ParsedDietLog) -> ParsedDietLog:
    """The marked items as foods without an amount. What the eater said they had of them ("나는 200g") has settled by now. The
    macros of a borrowed weight are converted to one serving, like those of a placeholder."""
    items = []
    for item in parsed.items:
        if item._unwritten and item._settled != "count" and item.amount is not None:
            serving = serving_grams(item.food_name) if item._unwritten == "borrowed" else None
            grams = _portion_grams(item.food_name, item.amount, item.unit)
            if serving and grams:
                item = _scale_item(item, serving / grams)
            item = item.model_copy(update={"amount": None, "unit": None})
        items.append(item)
    return ParsedDietLog(items=items)


# "영수증 … / 나는 국수 1그릇", "그중 내가 먹은 건": what follows is the eater's own portion.
_EATER_MARKER_RE = re.compile(r"(?:나는|내가|내꺼|내\s*꺼|내\s*몫|그\s*중(?:에)?|먹은\s*건|저는)\s")
# The text before the marker must read as an order / receipt / shared table, not an earlier meal.
_ORDER_CUE_RE = re.compile(
    r"영수증|결제|주문|계산|시킴|시켰|시킨|시켜(?!서?\s*(?:먹|마시|마셨)[가-힣]*고)|세트|나눠|[둘셋넷]이(?:서)?|\d+\s*명|[두세네]\s*명|다\s*같이|같이\s*먹")
# The later clause adds to the earlier eating ("우유 1잔 더", "또 커피") or is another meal / time.
_ADDITIVE_RE = re.compile(r"더|또|추가|한\s*번\s*더")
_MEAL_TIME_RE = re.compile(r"아침|점심|저녁|밤|새벽|오전|오후|야식|간식|자기\s*전|자기전|후식|디저트|다음")


def _same_food_name(a: str | None, b: str | None) -> bool:
    """"잔치국수" / "잔치국수", "해물파전" / "파전": one names the other (Korean head-final)."""
    a, b = "".join((a or "").split()), "".join((b or "").split())
    if not a or not b:
        return False
    return a == b or (len(b) >= 2 and a.endswith(b)) or (len(a) >= 2 and b.endswith(a))


def _names_ordered_food(ordered: str | None, eaten: str | None) -> bool:
    """The eaten mention names the ordered food: the same name or its head noun ("잔치국수" ->
    "국수"), never a longer variant ("커피" -> "아이스커피" is another drink)."""
    a, b = "".join((ordered or "").split()), "".join((eaten or "").split())
    return bool(a and b) and (a == b or (len(b) >= 2 and a.endswith(b)))


def _mentions_food(text: str, food_name: str | None) -> bool:
    """The text names the food, or its head noun ("잔치국수" is mentioned by "국수 1그릇")."""
    compact_text = "".join((text or "").split())
    name = "".join((food_name or "").split())
    if not name or not compact_text:
        return False
    return any(name[i:] in compact_text for i in range(max(1, len(name) - 1)))


def _not_more_than(ordered: DietParseItem, eaten: DietParseItem) -> bool:
    """An eaten portion of an order is at most the ordered amount (same unit)."""
    if (ordered.unit or "").strip() != (eaten.unit or "").strip():
        return True
    try:
        return float(eaten.amount if eaten.amount is not None else 1.0) <= float(
            ordered.amount if ordered.amount is not None else 1.0)
    except (TypeError, ValueError):
        return True


def _reconcile_amounts_with_text(parsed: ParsedDietLog, user_text: str) -> ParsedDietLog:
    """Receipt / order list followed by the eater's own portion ("잔치국수 2그릇 / 막걸리 1병 /
    나는 국수 1그릇이랑 막걸리 반병"): a food listed again after the eater marker was eaten in the
    later amount, so its earlier (ordered) mentions are dropped and the kept mention is checked
    against the text after the marker only. This applies only when the text before the marker is
    an order (receipt / 시킴 / shared-table cue) and the later clause neither adds to it (더, 또)
    nor names another meal or time ("아침 우유 1잔 … 자기 전에 나는 우유 1잔" keeps both), and the
    eaten amount is not larger than the ordered one. Everything else: `_reconcile_with_literal_amounts`."""
    text = user_text or ""
    marker = _EATER_MARKER_RE.search(text)
    items = list(parsed.items)
    if marker is None:
        return _reconcile_with_literal_amounts(parsed, text)
    ordered_text, eaten_text = text[:marker.start()], text[marker.start():]
    # "점심에 둘이서 만두 6개 먹고 저녁에 나는 …": the meal may stand before the marker
    clause = max((ate.end() for ate in _ATE_RE.finditer(ordered_text)), default=marker.start())
    if (not _ORDER_CUE_RE.search(ordered_text) or _ADDITIVE_RE.search(eaten_text)
            or _MEAL_TIME_RE.search(text, clause)):
        return _reconcile_with_literal_amounts(parsed, text)
    # an item settled as the eater's own count ("점심에 둘이서 5개씩") is no order
    repeated = [item._settled != "count" and _mentions_food(ordered_text, item.food_name) and any(
        _names_ordered_food(item.food_name, later.food_name) and _mentions_food(eaten_text, later.food_name)
        and _not_more_than(item, later) and (item.meal_type or later.meal_type) == (later.meal_type or item.meal_type)
        for later in items[i + 1:]) for i, item in enumerate(items)]
    if not any(repeated):
        return _reconcile_with_literal_amounts(parsed, text)
    fixed = []
    for i, item in enumerate(items):
        if repeated[i]:
            continue  # the ordered amount; the eaten mention follows
        listed_before = any(repeated[j] and _names_ordered_food(items[j].food_name, item.food_name)
                            for j in range(i))
        scope = eaten_text if listed_before else text
        fixed.extend(_reconcile_with_literal_amounts(ParsedDietLog(items=[item]), scope).items)
    return ParsedDietLog(items=fixed)


def _sized_pieces(text: str) -> list[tuple[str, re.Match]]:
    """Every size with a count behind it ("500 mg 2알") and the compact words in front of it, which end in its food."""
    text = _normalize_number_words(text)
    return [(_compact_name(_drop_chatter(_strip_particles(text[max(0, pieces.start() - 40):pieces.start()]))), pieces)
            for pieces in _SIZED_PIECES_RE.finditer(text) if not is_measure_unit(pieces["unit"])]


def _counted_pieces(item: DietParseItem, source: DietParseItem, sized: list[tuple[str, re.Match]]) -> DietParseItem:
    """What the text writes for `item`: `source`, unless that is one half of a size and a count ("500 mg 2알"). Then a
    count of the LLM is measured by the written count, and a weight of the LLM stays when it is the size or the
    weight of all pieces (2 x 200 ml = 400 ml). "600g 3인분" is one weight and how many it serves, no size."""
    name, counts = _compact_name(item.food_name), []
    for before, pieces in sized:
        if not before.endswith(name):
            continue
        count, unit = float(pieces["n"]), pieces["unit"]
        size = _portion_grams(name, float(pieces["size"]), pieces["measure"])
        servings = unit in _ALIKE_SERVINGS or unit == "공기"
        if is_measure_unit(item.unit):
            logged = _portion_grams(name, item.amount, item.unit)
            if logged and any(abs(logged - grams) <= 0.05 * grams for grams in ([size] if servings else [size, count * size])):
                return item
        elif not servings:
            if item.amount == count and _same_unit(item.unit, unit):
                return item
            counts.append(source.model_copy(update={"amount": count, "unit": unit}))
    return counts[0] if counts else source


def _reconcile_with_literal_amounts(parsed: ParsedDietLog, user_text: str) -> ParsedDietLog:
    """LLM 이 "계란 2개" 를 200 g 처럼 임의 환산한 경우 사용자가 쓴 수량/단위로 되돌린다."""
    literal: dict[str, list[DietParseItem]] = {}
    written = [item for item in _deterministic_diet_parse(user_text).items if item.amount]
    for item in written:
        literal.setdefault("".join(item.food_name.split()), []).append(item)
    if not literal:
        return parsed
    logged = {_compact_name(item.food_name) for item in parsed.items}
    sized = _sized_pieces(user_text)
    fixed = []
    seen: dict[str, int] = {}
    for item in parsed.items:
        name_key = "".join(item.food_name.split())
        sources = literal.get(name_key)
        if sources is None and len(name_key) >= 2:
            # "중국집 고량주 세 잔": the deterministic name keeps leading words
            sources = next((v for k, v in literal.items() if k.endswith(name_key) and k not in logged), None)
        elif len(name_key) >= 2:
            # "김밥 2줄 … 내가 싼 김밥 1줄": the second one is 김밥 too, unless the longer name is logged itself
            sources = [s for s in written if (key := _compact_name(s.food_name)) == name_key
                       or (key.endswith(name_key) and key not in logged)]
        nth = seen.get(name_key, 0)
        seen[name_key] = nth + 1
        # the same food written twice (two meals): an item matching either amount is right as it is
        if sources and item._settled != "count" and not any(
                item.amount == s.amount and (item.unit or None) == (s.unit or None) for s in sources) and not (
                _is_the_newer_amount(item, user_text, logged) or _is_the_corrected_kind(item, parsed.items, user_text)):
            source = _counted_pieces(item, sources[min(nth, len(sources) - 1)], sized)
            if source is not item:
                item = _restate_amount(item, source.amount, source.unit)
        fixed.append(item)
    return ParsedDietLog(items=fixed)


def _is_the_newer_amount(item: DietParseItem, user_text: str, names) -> bool:
    """The text contradicts its own first count of the item, and the LLM's amount is the later reading: the count
    behind a correction that `_corrected_text` could not place, or the sum with "1줄 더". The first count is then
    no evidence against the LLM."""
    text, key, bodies = _normalize_number_words(user_text or ""), _compact_name(item.food_name), _food_bodies(names)
    mine = [qty.group() for qty, food in _counted_foods(text, bodies) if food == key]
    if len(mine) > 1 and _ONE_MORE_RE.search(text) and len({_unit_of(count) for count in mine}) == 1:
        total = sum(float(re.match(r"[\d.]+", count)[0]) for count in mine)
        if _reads_count(key, item.amount, item.unit, f"{_fmt_number(total)}{_unit_of(mine[0])}"):
            return True
    for marker in _RETRACTION_RE.finditer(text):
        behind = text[marker.end():]
        if any(food == key for _qty, food in _counted_foods(text[:marker.start()], bodies)) and any(
                food in (None, key) and _NEW_COUNT_RE.match(behind, qty.start())
                and _reads_count(key, item.amount, item.unit, qty.group()) for qty, food in _counted_foods(behind, bodies)):
            return True
    return False


_KIND_CORRECTED_RE = re.compile(
    rf"(?<![가-힣])(?:(?P<drink>음료수?|마실\s*[거것]|마신\s*[거것건])|음식)\s*(?:은|는|을|를|이|가|만)?\s*"
    rf"(?P<qty>{_QTY_PLAIN})\s*(?:으로|로)\s*{_CHANGE_REQUEST}", re.IGNORECASE)


def _is_the_corrected_kind(item: DietParseItem, items: list[DietParseItem], user_text: str) -> bool:
    """"음료는 250ml로 수정해 줘" beside a single drink corrects that drink, though it names only its kind, and the LLM
    already logged the new amount. With two drinks the text does not say which one is meant."""
    text = _normalize_number_words(user_text or "")
    for hit in _KIND_CORRECTED_RE.finditer(text):
        kind = [other for other in items if _is_drink_item(other) == bool(hit["drink"])]
        if (len(kind) == 1 and kind[0] is item and not _FROM_NOW_ON_RE.search(re.split(r"[.!?\n]", text[:hit.start()])[-1])
                and _reads_count(_compact_name(item.food_name), item.amount, item.unit, hit["qty"])):
            return True
    return False


def _same_unit(a: str | None, b: str | None) -> bool:
    return (a or "").strip().lower() == (b or "").strip().lower()


def _measures_portion(unit: str | None) -> bool:
    """`unit` is a weight or volume of the food in any spelling (키로, 그람, 미리, 근). A milligram is not: next to a
    food it is the size or the content of a piece ("500 mg 2알")."""
    return portion_confidence(None, 1.0, unit) == "explicit" and (resolve_portion_grams(None, 1.0, unit) or 0.0) >= 1.0


_SCOOP_UNITS = frozenset({"스쿱", "scoop", "scoops"})  # as food_units spells them


def _restate_amount(item: DietParseItem, amount: float, unit: str | None) -> DietParseItem:
    """The same portion in the user's own words. The LLM read that text too, so when it only turned a
    count into grams (or back) its macros already describe the portion. A per-food weight (계란 1개 =
    50 g) is evidence that they are for another size; a generic serving weight is not."""
    if not unit and item.unit == "개" and (
            _portion_grams(item.food_name, amount, None) == _portion_grams(item.food_name, amount, "개")):
        unit = item.unit  # "핫도그 12" is twelve pieces, which is what the LLM says
    old, new = ((u or "개").strip().lower() for u in (item.unit, unit))
    if old in _SCOOP_UNITS and _drunk_but_weighed(new, "g"):
        # a scoop weighs the powder: "1잔" is the drink made from it, not as many scoops as fill a glass
        return _rescale_to(item, amount, unit, same_portion=True)
    if _measures_portion(old) != _measures_portion(new):
        count_unit = new if _measures_portion(old) else old
        if count_unit not in food_unit_overrides(item.food_name):
            return _rescale_to(item, amount, unit, same_portion=True)
    return _rescale_to(item, amount, unit)


def _rescale_to(item: DietParseItem, amount: float, unit: str | None, *, of_order: bool = False,
                same_portion: bool = False) -> DietParseItem:
    """`item` in another amount/unit. LLM 매크로는 LLM 이 쓴 수량 기준 → 새 수량 기준으로 재환산 (불가 시 비움).

    `of_order`: the new amount is a part of the old one, so it never has more nutrition than the
    whole, whatever the generic unit weights say (케이크 1개 = 100 g, 2조각 = 200 g).
    `same_portion`: the new amount only renames the portion the LLM weighed (410 g = "1그릇"), so the
    macros stay. Its placeholder 100 g is no portion: those macros are still converted by weight.

    A weight the LLM gave goes along with its macros (`_weighed`), so that the later plausibility
    checks do not measure them against a generic weight of the user's unit."""
    update: dict = {"amount": amount, "unit": unit}
    placeholder = _is_placeholder_weight(item)
    factor = None
    if same_portion and not placeholder:
        factor = 1.0
    elif item.amount and amount and _same_unit(item.unit, unit):
        factor = amount / item.amount
    elif item.amount is not None:
        old_grams = _portion_grams(item.food_name, item.amount, item.unit)
        new_grams = _portion_grams(item.food_name, amount, unit)
        factor = new_grams / old_grams if old_grams and new_grams else None
        if of_order and factor is not None:
            factor = min(factor, 1.0)
    for key in ("protein_g", "carbs_g", "fat_g", "kcal"):
        value = getattr(item, key)
        if item.amount is None:
            # LLM 이 수량 없이 준 매크로 = 사용자가 쓴 portion 기준으로 간주
            update[key] = value
        else:
            update[key] = _r1(value * factor) if value is not None and factor else None
    rescaled = item.model_copy(update=update)
    weight = item._weighed
    if weight is None and not placeholder and _measures_portion(item.unit):
        weight = _portion_grams(item.food_name, item.amount, item.unit)
    counted = not _measures_portion(unit)
    rescaled._weighed = weight * factor if weight and factor and counted else None
    return rescaled


# ---------- LLM path ----------

def _build_diet_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([
        (
            "system",
            """You are a Korean diet log parser. Extract food items ONLY (no exercise).
Return JSON only. No markdown fences. No explanations.
Korean meal keywords: 아침/조식=breakfast, 점심/중식=lunch, 저녁/석식=dinner, 간식/야식=snack.
For time_of_day: extract ONLY if the user explicitly states a time (e.g. "7시", "19:00", "오후 7시"). Do NOT guess or infer.
Ignore non-food chatter (feelings, workouts, weather) but still extract every food mentioned anywhere in the text (e.g. "오늘 너무 피곤했다 그래도 저녁엔 샐러드 먹음" → one item 샐러드, meal_type dinner).
Keep amount and unit exactly as the user wrote them. Do NOT convert counts to grams (계란 2개 → amount 2.0, unit "개"; 콜라 1캔 → amount 1.0, unit "캔"). If no amount is given, use amount null and unit null.
For an ordered or shared dish, amount and unit are the WHOLE order, not the user's part (피자 1판 시켜서 나는 2조각 먹음 → amount 1.0, unit "판").
Macros (protein_g, carbs_g, fat_g) MUST be estimated floats with 1 decimal place for the WHOLE PORTION written in amount × unit, not per 100 g and never reduced for sharing or leftovers (e.g. 닭가슴살 200g → protein_g 62.0, carbs_g 0.0, fat_g 7.2; 계란 2개 → protein_g 12.6, carbs_g 0.4, fat_g 9.5). NEVER return null — use 0.0 for water / zero-calorie drinks or if you have absolutely no data for the food.
consumed_amount and consumed_unit: ONLY the count the user says they personally ate out of a larger amount (나는 2조각 → 2.0, "조각"); otherwise null.
consumed_fraction: ONLY a fraction of amount the user says they ate (1/4만 먹음 → 0.25, 1/4 남김 → 0.75, 반만 먹음 → 0.5); otherwise null.
Do NOT work out shares yourself: for "셋이서 나눠 먹음" leave consumed_amount, consumed_unit and consumed_fraction null.
eaten: false for a food that was NOT consumed: refused (안/못 먹음, "콜라 X"), excluded (말고, 대신, 빼고, 없이), planned or only wanted (먹을 예정, 먹고 싶다, 먹으려다 참음). Otherwise true, including water and zero-calorie drinks. Judge each mention on its own (점심엔 콜라 안 마심, 저녁에 콜라 1캔 → only the dinner one is true).
If the user ate nothing (e.g. 굶음), return an empty items list. Never add a food the text does not mention.
Do NOT include an estimated_calories field.
Use this exact JSON shape:
{{"items":[{{"food_name":"string","eaten":true,"amount":200.0,"unit":"g","protein_g":62.0,"carbs_g":0.0,"fat_g":7.2,"consumed_amount":null,"consumed_unit":null,"consumed_fraction":null,"meal_type":"breakfast","time_of_day":null}}]}}
meal_type must be one of: breakfast, lunch, dinner, snack, or null.
time_of_day must be "HH:mm" (24-hour) or null.""",
        ),
        ("human", "Diet log: {text}"),
    ])


def _local_raw_json_enabled() -> bool:
    return os.getenv("ENABLE_LOCAL_RAW_JSON_INVOKE", "").strip().lower() in _TRUE_VALUES


# Local models sometimes emit raw byte tokens for rare Hangul syllables ("미고<0xEB><0xA0><0x9D>"
# = 미고렝): decode each run of byte tokens as UTF-8.
_BYTE_TOKEN_RUN_RE = re.compile(r"(?:<0x[0-9A-Fa-f]{2}>)+")


def _decode_byte_tokens(value: str | None) -> str | None:
    if not value or "<0x" not in value:
        return value

    def _decode(match: re.Match) -> str:
        raw = bytes(int(h, 16) for h in re.findall(r"<0x([0-9A-Fa-f]{2})>", match.group(0)))
        return raw.decode("utf-8", errors="ignore")

    return _BYTE_TOKEN_RUN_RE.sub(_decode, value).strip() or value


def _decode_parsed_byte_tokens(parsed: ParsedDietLog) -> ParsedDietLog:
    if not any("<0x" in (i.food_name or "") + (i.unit or "") for i in parsed.items):
        return parsed
    return ParsedDietLog(items=[
        i.model_copy(update={"food_name": _decode_byte_tokens(i.food_name), "unit": _decode_byte_tokens(i.unit)})
        for i in parsed.items
    ])


def _parse_payload(payload) -> ParsedDietLog:
    return _decode_parsed_byte_tokens(_validate_payload(payload))


def _validate_payload(payload) -> ParsedDietLog:
    if isinstance(payload, ParsedDietLog):
        return payload
    if isinstance(payload, LLMDietLog):
        return _from_llm_data(payload.model_dump())
    if isinstance(payload, dict):
        return _from_llm_data(payload)
    if isinstance(payload, str):
        return _from_llm_data(_parse_json_content(payload))
    content = getattr(payload, "content", None)
    if isinstance(content, str):
        return _from_llm_data(_parse_json_content(content))
    return ParsedDietLog.model_validate(payload)


def _positive(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if 0 < number < float("inf") else None


def _from_llm_data(data) -> ParsedDietLog:
    """Raw LLM JSON -> public items; the internal consumption fields (absent in the legacy shape)
    become private pipeline state."""
    parsed = ParsedDietLog.model_validate(data)
    raw_items = data.get("items") if isinstance(data, dict) else None
    for item, raw in zip(parsed.items, raw_items or []):
        if not isinstance(raw, dict):
            continue
        item._order_total = "consumed_amount" in raw or "consumed_fraction" in raw
        item._not_eaten = raw.get("eaten") is False
        amount, fraction = _positive(raw.get("consumed_amount")), _positive(raw.get("consumed_fraction"))
        if amount is not None:
            unit = str(raw.get("consumed_unit") or item.unit or "").strip()
            item._consumed = (amount, _ENGLISH_UNITS.get(unit.lower(), unit) or None)
        if fraction is not None and fraction < 1:
            item._fraction = fraction
    return parsed


# ---------- Public API ----------

def _food_engine_available() -> bool:
    engine = get_food_engine() if get_food_engine is not None else None
    return bool(engine is not None and getattr(engine, "available", False))


# "둘이서 / 셋이서 / 반띵 / 나눠 먹음": the logged amount was shared.
_SHARE_RE = re.compile(
    r"(?<![가-힣0-9])(둘|두\s*명|2\s*명|셋|세\s*명|3\s*명|넷|네\s*명|4\s*명|다섯\s*명|5\s*명|여섯\s*명|6\s*명"
    r"|일곱\s*명|7\s*명|여덟\s*명|8\s*명|아홉\s*명|9\s*명|열\s*명|10\s*명)이(?:서)?(?:\s*(?:나눠|노나|같이|먹))?"
    r"|반띵|반반\s*나눠|반씩\s*나눠"
    r"|(?:와이프|아내|남편|친구|동생|언니|오빠|누나|형|엄마|아빠|애인|여친|남친)(?:랑|하고|와|과)\s*(?:같이\s*)?나눠"
)
_SHARE_DIVISOR = {"둘": 2, "두": 2, "2": 2, "셋": 3, "세": 3, "3": 3, "넷": 4, "네": 4, "4": 4,
                  "다": 5, "5": 5, "여": 6, "6": 6, "일": 7, "7": 7, "8": 8, "아": 9, "9": 9, "열": 10, "10": 10}
# Units of a portion one person eats by themself: with a shared dish in the same log ("갈치조림
# 2인분 3명이서 / 밥 2/3공기") the rice bowl / glass / can is not divided. A 병 (소주 2병, 콜라
# 1.25L 1병) is poured for the table and stays shared.
_PERSONAL_UNITS = frozenset({"공기", "잔", "컵", "캔", "팩"})
_PERSONAL_SERVING_UNITS = frozenset({"그릇"})  # a 인분 is often ordered for the table
# Size words right next to a food ("짜장면 곱빼기", "라지 감자튀김", "바닐라라떼 그란데").
_SIZE_FACTORS = {
    "곱빼기": 1.5, "특대": 1.5, "특": 1.3, "라지": 1.4, "large": 1.4, "점보": 1.6,
    "그란데": 473 / 355, "벤티": 591 / 355, "스몰": 0.75, "숏": 0.67, "큰사이즈": 1.4, "빅사이즈": 1.4,
    "큰거": 1.4, "큰것": 1.4, "작은거": 0.75, "작은것": 0.75,
    # 족발·보쌈·찜·탕 포장 크기 (1인분 대비)
    "대자": 3.5, "중자": 2.5, "소자": 1.8, "小자": 1.8, "大자": 3.5, "中자": 2.5,
}
_SIZE_WORDS = "|".join(sorted(_SIZE_FACTORS, key=len, reverse=True))


# "친구 3명이랑", "친구 둘이랑": the companions are counted without the user.
_COMPANIONS_RE = re.compile(
    r"(?<![가-힣0-9])(?:(둘|셋|넷)이랑"
    r"|((?:\d{1,2}|두|세|네|다섯|여섯|일곱|여덟|아홉|열)\s*명)\s*(?:이랑|랑|하고|과|와))")
_SHARE_VERB_RE = re.compile(r"나눠|나누|나눴|나눔|나눈|노나|같이|함께|반띵")


def _people_count(word: str) -> int:
    word = word.replace(" ", "")
    digits = re.match(r"\d+", word)
    if digits:
        return int(digits.group())
    return _SHARE_DIVISOR.get("8" if word.startswith("여덟") else word[0], 1)


def _share_divisor(user_text: str) -> float:
    text = user_text or ""
    m = _SHARE_RE.search(text)
    company = _COMPANIONS_RE.search(text)
    if company and (m or _SHARE_VERB_RE.search(text)):
        return float(_people_count(company.group(1) or company.group(2)) + 1)
    if not m:
        return 1.0
    if m.group(1) is None:
        return 2.0  # 반띵 / 반씩 나눠 / 와이프랑 나눠: two people
    return float(_people_count(m.group(1)))


def _size_factor(food_name: str, user_text: str) -> float:
    name = re.escape("".join((food_name or "").split()))
    text = "".join((user_text or "").split())
    if not name or not text:
        return 1.0
    m = re.search(rf"{name}(?:으로|로)?({_SIZE_WORDS})|({_SIZE_WORDS})(?:사이즈)?{name}", text, re.IGNORECASE)
    if not m:
        return 1.0
    word = (m.group(1) or m.group(2) or "").lower()
    return _SIZE_FACTORS.get(word, 1.0)


def _scale_item(item: DietParseItem, factor: float) -> DietParseItem:
    if abs(factor - 1.0) < 1e-9:
        return item
    update = {k: _r1(getattr(item, k) * factor) for k in ("protein_g", "carbs_g", "fat_g", "kcal")
              if getattr(item, k) is not None}
    return item.model_copy(update=update)


# "반은 남김", "반만 먹음", "1/4만 먹었어", "3분의 1은 남겼어": the part of the dish that was eaten / left.
_FRACTION_PHRASE_RE = re.compile(
    r"(?:(?<![\d./])(?P<a>\d{1,2})\s*/\s*(?P<b>\d{1,2})(?![\d/])|(?P<d>\d{1,2})\s*분의\s*(?P<n>\d{1,2})"
    r"|(?P<half>절반|반))"
    r"\s*(?P<p>(?:이상|정도|넘게|쯤|이나|만|은|는|을|를)(?:만|은|는)?)?"
    r"\s*(?P<verb>남[기김겼긴]|버[리림렸]|먹(?!을|으려)|마시|마셨|마심|드셨)?")
_EATER_JUST_BEFORE_RE = re.compile(r"(?:나는|난|내가|저는|제가)\s*$")
# "우유 500ml 중에 절반 마셨어": behind 중에 a bare half is no flavour
_HALF_OF_TOTAL_RE = re.compile(r"(?:(?<=중\s)|(?<=중에\s)|(?<=중에서\s))(?:절반|반)(?=\s*(?:먹(?!을|으려)|마[시셨신심]))")
_HALF_WORD_RE = re.compile(
    r"(?<![가-힣])(?:(?:절반|반)\s*(?:정도만|정도|쯤|만|은)(?![가-힣])|(?:절반|반)(?=\s*(?:남[기김겼긴]|버[리림렸])))"
    rf"|{_HALF_OF_TOTAL_RE.pattern}")
# "반만 먹은 피자", "반 남긴 라면": the food stands after its fraction.
_ADNOMINAL_RE = re.compile(r"(?:(?<=긴)|은|던|었던|겼던)\s+")
# "3개 남겼어", "2개 빼고 다 먹었어", "2개는 못 먹었어"
_LEFT_AFTER_RE = re.compile(
    r"\s*(?:만|정도|쯤|을|를|은|는)?\s*(?:남[기김겼긴]|버[리림렸]|빼고|(?:안|못)\s*(?:먹|마[시셨신심]))")
_WHILE_EATING_RE = re.compile(r"\s*(?:을|를)?\s*(?:먹|마시)다가?\s*$")
_GAVE_ONE_AWAY_RE = re.compile(r"(?:하나|한\s*개|1\s*개)는\s*(?:\S+\s*){0,2}?(?:줌|줬|주고|줘|드림|드렸)")
_OTHER_ATE_HALF_RE = re.compile(
    r"반(?:은|이나)?\s*(?:동생|형|언니|오빠|누나|남편|아내|와이프|친구|엄마|아빠|애|아이|딸|아들)\S{0,2}\s*(?:이|가)?\s*(?:먹|줬|주)")
# "라면 끓이려다 그냥 굶음", "치킨 시키려다 참음": nothing (or only what follows) was eaten.
_NOTHING_EATEN_RE = re.compile(r"굶|안\s*먹었|안\s*먹음|못\s*먹었|참았|참음|패스했|스킵")


def _text_fractions(view: "_TextView") -> dict[int, tuple[float, bool]]:
    """Item index -> (eaten fraction, stated as eaten). A phrase is about the food named last before
    it. "stated as eaten" ("1/4만 먹음") is the eater's own part; a leftover ("1/4 남김") is not."""
    found: dict[int, tuple[float, bool]] = {}
    for m in _FRACTION_PHRASE_RE.finditer(view.text):
        particle, verb = m["p"] or "", m["verb"] or ""
        left = verb[:1] in ("남", "버")
        if m["half"]:
            # a bare "반 먹음" may be a flavour ("후라이드 반 양념 반 먹음")
            if not left and not _HALF_OF_TOTAL_RE.match(view.text, m.start()) and not (
                    verb and (particle or _EATER_JUST_BEFORE_RE.search(view.text[:m.start()]))):
                continue
            value = 0.5
        else:
            a, b = (int(m["a"]), int(m["b"])) if m["a"] else (int(m["n"]), int(m["d"]))
            stated = "만" in particle or (verb and not view.text.startswith("은", m.end()))  # "1/4 먹은 것" is a date
            if not 0 < a < b <= 12 or not stated:
                continue
            value = a / b
        before = [n for n, (_start, end, _key) in enumerate(view.mentions) if end <= m.start()]
        ahead = _ADNOMINAL_RE.match(view.text, m.end()) if verb else None
        after = view.mention_at(ahead.end()) if ahead else None
        if after is not None:
            index = view.owners[after]
        elif before:
            index = view.owners[before[-1]]
        elif len(view.items) == 1:
            index = 0
        else:
            continue
        found.setdefault(index, (1.0 - value if left else value, not left))
    for qty in _QTY_RE.finditer(view.text):  # "만두 10개 시켜서 3개 남겼어": 7 of the 10 were eaten
        before = [n for n, (_start, end, _key) in enumerate(view.mentions) if end <= qty.start()]
        if not before or not _LEFT_AFTER_RE.match(view.text, qty.end()):
            continue
        n = before[-1]
        ordered = view.quantity_after(n)
        if ordered is not None and ordered.start() == qty.start():  # "만두 10개랑 김밥 2줄 …, 만두는 3개 남겼어"
            earlier = _order_named_before(view, n, qty)
            if earlier is None or _PERSON_JUST_BEFORE_RE.search(view.text[:view.mentions[n][0]]):
                continue  # "동생은 만두 3개 남겼어"
            n, ordered = earlier
            ate = next((m for m in view.ate if ordered.end() <= m.start() < qty.start()), None)
            already_eaten = ate is not None and ate.group().endswith("고")
        else:
            # "10개 먹다가 3개 남겼어": not all of the 10
            while_eating = ordered and _WHILE_EATING_RE.match(view.text, ordered.end(), max(ordered.end(), qty.start()))
            already_eaten = not while_eating and (
                ordered is None or ordered.end() > qty.start()
                or not _names_no_food(_FILLER_RE.sub(" ", view.text[ordered.end():qty.start()]))
                or _ATE_AFTER_RE.match(view.text, ordered.end()))
        # "3개 먹고 1개 남김": 3 were eaten
        if (already_eaten or not _same_unit(ordered["unit"], qty["unit"])
                or not 0 < float(qty["n"]) < float(ordered["n"])):
            continue
        found.setdefault(view.owners[n], (1.0 - float(qty["n"]) / float(ordered["n"]), False))
    return found


def _order_named_before(view: "_TextView", n: int, left: re.Match) -> tuple[int, re.Match] | None:
    """(mention, count) of the larger count the same meal gave the food of mention `n` before."""
    for earlier in range(n - 1, -1, -1):
        qty = view.quantity_after(earlier)
        if (view.mentions[earlier][2] == view.mentions[n][2] and view.meals[earlier] == view.meals[n]
                and qty and _same_unit(qty["unit"], left["unit"]) and float(qty["n"]) > float(left["n"])):
            return earlier, qty
    return None


def _without_left_items(items: list[DietParseItem], user_text: str) -> list[DietParseItem]:
    """The regex parse reads "만두 10개랑 김밥 2줄 …, 만두는 3개 남겼어" as 13 pieces: the 3 left are no food. Nor is there a second
    김밥 in "… 김밥은 반만 먹었어", or in "김밥이랑 만두, … 김밥은 2줄"."""
    view = _TextView(items, user_text)
    left = set()
    for n, owner in enumerate(view.owners):
        qty, topic = view.quantity_after(n), re.compile(r"\s*[은는]\s*").match(view.text, view.mentions[n][1])
        if qty and topic:
            left.update(view.owners[k] for k in range(n) if view.mentions[k][2] == view.mentions[n][2] and view.meals[k] == view.meals[n]
                        and view.owners[k] != owner and items[view.owners[k]].amount is None)
        if items[owner].amount is None and topic:
            part = _FRACTION_PHRASE_RE.match(view.text, topic.end())
            if part and part["verb"] and any(
                    view.mentions[k][2] == view.mentions[n][2] and view.meals[k] == view.meals[n]
                    and view.owners[k] != owner and view.quantity_after(k) for k in range(n)):
                left.add(owner)
        if qty and _LEFT_AFTER_RE.match(view.text, qty.end()):
            earlier = _order_named_before(view, n, qty)
            if earlier is not None and view.owners[earlier[0]] != owner:
                left.add(owner)
    return [item for index, item in enumerate(items) if index not in left]


def _eaten_fractions(items: list[DietParseItem], user_text: str) -> dict[int, tuple[float, bool]]:
    """The fractions written in the text; the LLM's `consumed_fraction` only where the text has none."""
    found = _text_fractions(_TextView(items, user_text))
    for index, item in enumerate(items):
        if item._fraction is not None:
            found.setdefault(index, (item._fraction, True))
    return found


def _leftover_factor(item: DietParseItem, items: list[DietParseItem], user_text: str,
                     fractions: dict[int, tuple[float, bool]] | None = None) -> float:
    text = user_text or ""
    index = next((n for n, other in enumerate(items) if other is item), -1)
    # An empty map also means the entire log has already been read.
    if fractions is None:
        fractions = _eaten_fractions(items, text)
    fraction = fractions.get(index)
    if fraction is not None:
        value = fraction[0]
        if item.amount is not None and (abs(item.amount - value) <= 0.02 or (value == 0.5 and item.amount < 1.0)):
            return 1.0  # the parser already logged the part ("반 그릇", 0.25 판)
        return value
    if len(items) == 1:
        if item.amount is not None and item.amount >= 2 and _GAVE_ONE_AWAY_RE.search(text):
            return (item.amount - 1) / item.amount  # "2개 끓여서 하나는 남편 줌"
        if _OTHER_ATE_HALF_RE.search(text):
            return 0.5  # "반은 동생이 먹음"
    return 1.0


# "안주는 셋이서", "음식은 둘이 나눠": every food item (not the drinks) was shared.
_SHARE_TOPIC_ALL_FOOD = frozenset({"안주", "음식", "요리", "메뉴"})
_TOPIC_BEFORE_SHARE_RE = re.compile(r"([가-힣A-Za-z]+?)(?:은|는)\s*$")
# With whom, where and how, in front of the number of people: "어제 회사에서 친구 (둘이랑)", "친구랑 (셋이서)".
_COMPANION = (r"(?:와이프|아내|남편|친구|동생|언니|오빠|누나|형|엄마|아빠|부모님?|애인|여친|남친|동료|가족|식구|지인|선배|후배"
              r"|아들|딸|아이|애)들?")
_BEFORE_SHARE = (rf"(?:(?:(?:내|제)(?=\s+{_COMPANION})|{_COMPANION}|[가-힣]+(?:에서?|네|끼리|게|히)|다|모두|전부|그냥|똑같이|같이|함께"
                 r"|어제|오늘|우리|저희)\s+)*(?:[가-힣]+(?:이랑|랑|하고|과|와)\s*)?")
# "떡볶이 2인분은 (친구랑) 셋이서", "불고기 450g만 셋이": the topic may carry its quantity and the company.
_TOPIC_GAP_RE = re.compile(rf"\s*(?:{_QTY_PLAIN})?\s*(?:은|는|만)\s*{_BEFORE_SHARE}", re.IGNORECASE)
# "만두 480g을 셋이서": the dish right before the sharing, whatever was said of the food in front of it.
_SHARED_GAP_RE = re.compile(rf"\s*(?:{_QTY_PLAIN})?\s*(?:은|는|만|을|를|도)?\s*{_BEFORE_SHARE}", re.IGNORECASE)
# "콜라 1500ml도 나눠 마셨어": divided as well. "같이 마셨어" may only mean with the meal.
_DIVIDED_TOO_RE = re.compile(
    rf"\s*(?:{_QTY_PLAIN})?\s*(?:은|는|도|을|를|까지)?\s*(?:(?:다|같이|함께)\s*)*(?:나눠|나누어|노나)", re.IGNORECASE)
# The eater's own plate, place or finished part; a food first named behind it is theirs: "내 접시에는 오이 90g",
# "제 몫은 다 먹었고 물 250ml도". Without a space only as one word ("내몫", not "제육 접시").
_MY_PART_RE = re.compile(
    rf"(?<![가-힣])(?:내|제|나의|저의)(?:(?:\s*|\s+(?!{_COMPANION})[가-힣]{{1,3}}\s?)"
    r"(?:접시|그릇|식판|쟁반|도시락|컵|잔|앞|자리|쪽|몫)(?:에서|에|엔|으로|로)?(?:은|는|도|만|을|를)?(?![가-힣])"
    rf"|(?:\s*(?=[거건것꺼])|\s+(?!{_COMPANION}))[가-힣]{{1,5}}\s*(?:(?:다|모두|전부|싹|깨끗이|남김없이)\s*)+(?:먹|마[시셨신심]|비[우웠]))")
# Said of the food in front: "쌀밥 130g은 내 밥이고", "콜라는 제 거, …", "김치는 내가 먹었고". Not who made, gave or likes it.
_IS_MINE_RE = re.compile(
    rf"\s*(?:{_QTY_PLAIN})?\s*(?:은|는|이|가|도|만)?\s*(?:(?:다|모두|전부|그냥|원래)\s+)?"
    rf"(?:(?:내|제|나의|저의)(?:\s*(?=[거것꺼몫])|\s+(?!{_COMPANION}|선물|생일|취향|최애|담당|추천|솜씨|작품|요리))[가-힣]{{1,6}}?"
    rf"(?:(?:{_COPULA}|이?(?:라서?|니까|지만|며))(?![가-힣])|(?<![로서에게고데])(?=\s*(?:[,.;!?)/\n]|$)))"
    r"|(?:내|제)\s*(?:개인\s*)?[가-힣]{0,2}(?:접시|그릇|식판|쟁반|도시락|컵|잔|앞|자리|쪽)에(?:만|는|서만)?\s*(?:있|놓|담|덜|받)"
    r"|(?:내가|제가|[나저]만|[나저]\s*혼자서?|혼자서?)\s*(?:(?:다|모두|전부)\s*)?(?:먹|마[시셨신심]))", re.IGNORECASE)
_MY_FOOD_AHEAD_RE = re.compile(  # "제 (밥 200g도 다 먹었어)", "나만 먹은 (샐러드 100g)"
    r"(?<![가-힣])(?:내|제|나의|저의|(?:내가|제가|[나저]만|(?:[나저]\s*)?혼자서?)\s*(?:먹은|마신))\s+$")
# "오이 90g도 따로 먹었음": beside what was shared. "따로 시켜서" is an order, no portion.
_APART_RE = re.compile(
    rf"\s*(?:{_QTY_PLAIN})?\s*(?:은|는|이|가|을|를|도|만)?\s*따로\s*(?:먹|마[시셨신심]|드[시셨]|있|챙|담|덜)", re.IGNORECASE)
_ITEM_SEGMENT_SPLIT_RE = re.compile(r"[/,·\n]")


def _share_phrases(view: "_TextView") -> list[tuple[int, float, Optional[str]]]:
    """(position, people, meal) of every sharing phrase. "둘이서 (시켜서) 반씩 나눠" is one phrase."""
    out = []
    last_end = None
    for m in _SHARE_RE.finditer(view.text):
        repeated = last_end is not None and not (
            any(last_end <= start < m.start() for start, _end, _key in view.mentions)
            or any(last_end <= ate.end() <= m.start() for ate in view.ate))
        last_end = m.end()
        if not repeated:
            out.append((m.start(), _share_divisor(view.text[m.start():m.end() + 2]), _meal_before(view.text, m.start())))
    # "동생 1명이랑 족발 나눴어"; "친구 둘이랑" is "2개이랑" once number words are digits
    if not out and (company := _COMPANIONS_RE.search(view.text) or re.search(r"(?<!\d)\d개이랑", view.text)):
        out.append((company.start(), _share_divisor(view.source), _meal_before(view.text, company.start())))
    return out


def _listed_up_to(view: "_TextView", last: int) -> list[int]:
    """Mention `last` and those joined to it from the front ("떡볶이랑 순대")."""
    named = [last]
    while last > 0 and _AND_GAP_RE.fullmatch(view.text[view.mentions[last - 1][1]:view.mentions[last][0]]):
        last -= 1
        named.append(last)
    return named


def _share_targets(view: "_TextView", position: int) -> list[int] | None:
    """Indexes of the items the sharing phrase at `position` names; None = it names none.

    - a topic-marked food right before the phrase: "막걸리는 셋이 나눠 마심", "피자 1판은 둘이서", "불고기 450g만 셋이",
      "떡볶이랑 순대는 둘이서" ("안주는 / 음식은" -> every non-drink item);
    - a parenthesised phrase right after an item: "로제떡볶이 1인분 (둘이서 나눠 먹음)" -> that item.
    """
    items, before = view.items, view.text[:position]
    last = max((n for n, mention in enumerate(view.mentions) if mention[1] <= position), default=None)
    if last is not None and _TOPIC_GAP_RE.fullmatch(before[view.mentions[last][1]:]):
        return [view.owners[n] for n in _listed_up_to(view, last)]
    topic = _TOPIC_BEFORE_SHARE_RE.search(before)
    if topic:
        word = topic.group(1)
        if word in _SHARE_TOPIC_ALL_FOOD:
            # the shared dishes, not a personal 공기밥 / 짜장면 1그릇 next to them (same guard as
            # the whole-log rule); a table of only personal portions is all shared
            food = [n for n, i in enumerate(items) if not _is_drink_item(i)]
            return [n for n in food if _has_nutrition(items[n]) and not _is_personal_portion(items[n])] or food
        named = [n for n, i in enumerate(items) if _same_food_name(i.food_name, word)]
        if named:
            return named
    paren = before.rfind("(")
    if paren >= 0 and ")" not in before[paren:]:
        segment = "".join(_ITEM_SEGMENT_SPLIT_RE.split(before[:paren])[-1].split())
        named = [n for n, i in enumerate(items) if _compact_name(i.food_name) and _compact_name(i.food_name) in segment]
        if named:
            return named
    return None


def _own_items(view: "_TextView", phrases: list, original: str | None = None) -> set[int]:
    """Indexes of the items the text gives to the eater alone, beside a shared dish: said of the food itself
    (`_IS_MINE_RE`, `_APART_RE`), or first named behind the eater's own plate, part or food (`_MY_PART_RE`, "제 밥")
    and before the next sharing. A dish right before a sharing, or divided itself, is shared all the same."""
    def said_behind(seen: "_TextView", pattern: re.Pattern) -> set[int]:
        return {seen.owners[k] for n, mention in enumerate(seen.mentions) if pattern.match(seen.text, mention[1])
                for k in _listed_up_to(seen, n)}

    own = said_behind(view, _IS_MINE_RE)
    if original and "따로" in original:  # the amounts are read from a text without this word
        own |= said_behind(_TextView(view.items, original), _APART_RE)
    first: dict[int, int] = {}
    for (start, _end, _key), owner in zip(view.mentions, view.owners):
        first.setdefault(owner, start)
    mine = [part.end() for part in _MY_PART_RE.finditer(view.text)]
    mine += [start for start, _end, _key in view.mentions if _MY_FOOD_AHEAD_RE.search(view.text[max(0, start - 14):start])]
    for begin in mine:
        until = min((phrase[0] for phrase in phrases if phrase[0] >= begin), default=len(view.text))
        own.update(owner for owner, start in first.items() if begin <= start < until)
    shared = {view.owners[n] for n, mention in enumerate(view.mentions) if _DIVIDED_TOO_RE.match(view.text, mention[1])}
    for position, _people, _meal in phrases:
        last = max((n for n, mention in enumerate(view.mentions) if mention[1] <= position), default=None)
        if last is not None and _SHARED_GAP_RE.fullmatch(view.text[view.mentions[last][1]:position]):
            shared.update(view.owners[n] for n in _listed_up_to(view, last))
    return own - shared


def _share_divisors(view: "_TextView", original: str | None = None) -> dict[int, float]:
    """Item index -> the number of people who shared it (absent: not shared). A phrase that names its
    food divides only that food; the others divide the rest of the log, meal by meal, except the
    eater's own food (`_own_items`)."""
    items = view.items
    default = _share_divisor(view.source)
    if default == 1.0:
        return {}
    shared: dict[int, float] = {}
    unnamed = []
    phrases = _share_phrases(view)
    for phrase in phrases:
        targets = _share_targets(view, phrase[0])
        if targets is None:
            unnamed.append(phrase)
        for index in targets or []:
            shared.setdefault(index, phrase[1])
    for (start, end, _key), owner in zip(view.mentions, view.owners):
        if shared and _DIVIDED_TOO_RE.match(view.text, end):  # "피자는 셋이서 먹고 콜라도 나눠 마셨어"
            shared.setdefault(owner, next((p[1] for p in reversed(phrases) if p[0] < start), default))
    if phrases and not unnamed:
        return shared
    rest = [n for n in range(len(items)) if n not in shared]
    own = _own_items(view, phrases, original)
    others = [n for n in rest if n not in own]
    if others or shared or not any(start < phrase[0] for start, _end, _key in view.mentions for phrase in phrases):
        rest = others
    # else "케이크는 내 케이크였고 셋이 나눠 먹었어": there is nothing else to share
    if any(_has_nutrition(items[n]) and not _is_personal_portion(items[n]) and not _is_drink_item(items[n]) for n in rest):
        rest = [n for n in rest if not _is_personal_portion(items[n])]
    # else only drinks were shared ("소주 1병 맥주 2캔 둘이"): every drink is divided
    shared.update({n: _people_sharing(view, n, unnamed, default) for n in rest})
    return shared


def _apply_portion_context(parsed: ParsedDietLog, user_text: str, original: str | None = None) -> ParsedDietLog:
    """Size words scale the item next to them; sharing ("둘이서") divides every item, or only the
    items the phrase is about (`_share_divisors`); "반은 남김" halves the item it follows.
    What the eater says they ate themself ("나는 2조각", "1/4만") is never divided again.
    The amount and the nutrition always change by the same part. `original` is the text as it was typed."""
    items = parsed.items
    divisors = _share_divisors(_TextView(items, user_text), original or user_text)
    fractions = _eaten_fractions(items, user_text)
    portions: dict[str, float] = {}
    out = []
    for n, item in enumerate(items):
        portion = 1.0 if item._settled == "count" else _leftover_factor(item, items, user_text, fractions)
        stated_as_eaten = n in fractions and fractions[n][1]
        if item._settled is None and not stated_as_eaten:
            portion /= divisors.get(n, 1.0)
        if item._side_of is not None:
            portion = portions.get(item._side_of, portion)
        portions.setdefault(item.food_name, portion)
        scaled = _scale_item(item, _size_factor(item.food_name, user_text) * portion)
        # A large drink is still one drink. Only a shared or uneaten part changes its quantity.
        if portion != 1.0:
            if item.amount is not None:
                scaled = scaled.model_copy(update={"amount": round(item.amount * portion, 4)})
            elif item._unwritten != "unclear":  # no amount = one serving, of which only a part was eaten
                scaled = scaled.model_copy(update={"amount": round(portion, 4), "unit": item.unit or "인분"})
        out.append(scaled)
    return ParsedDietLog(items=out)


# Units a table orders together; more than one serving is a table's order too.
_TABLE_UNITS = frozenset({"판", "마리", "병", "통", "모", "냄비", "근", "kg", "l", "리터"})
_SERVING_COUNT_UNITS = frozenset({"", "인분", "그릇", "접시", "대접", "사발", "뚝배기", "세트"})
_ONE_PERSON_MAX_G = 300.0
_ONE_PERSON_MAX_ML = 500.0  # a small bottle
_ALSO_AFTER_RE = re.compile(rf"\s*(?:{_QTY_PLAIN})?\s*도(?![가-힣])", re.IGNORECASE)


def _could_be_one_persons(item: DietParseItem) -> bool:
    unit = (item.unit or "").strip().lower()
    amount = item.amount if item.amount is not None else 1.0
    if unit in _TABLE_UNITS:
        return False
    if unit in GRAM_LIKE_UNITS:
        return amount <= (_ONE_PERSON_MAX_ML if preferred_basis_unit(unit) == "ml" else _ONE_PERSON_MAX_G)
    return unit not in _SERVING_COUNT_UNITS or amount <= 1.0


def _in_another_clause(view: "_TextView", position: int, mention: tuple[int, int, str]) -> bool:
    """The food was eaten in another clause than the sharing at `position`: "김밥 1줄 먹고 떡볶이
    2인분 셋이서 나눠 먹었어". A phrase whose clause names no food ("… 먹었어. 셋이서 나눠 먹음") is
    about everything, and "둘이서 피자 먹고 파스타도 먹었어" keeps its subject for what follows."""
    begin = max((ate.end() for ate in view.ate if ate.end() <= position), default=0)
    end = view.clause_end(position)
    start = mention[0]
    foods = [other for other, _end, _key in view.mentions if begin <= other < end]
    if begin <= start < end or not foods:
        return False
    if start < begin:
        return True
    item = view.items[view.owners[view.mentions.index(mention)]]
    glass = preferred_basis_unit(item.unit) == "ml" and _could_be_one_persons(item)  # "… 나눠 먹고 콜라 355ml도 마셨어"
    return (min(foods) < position and any(ate.start() > start for ate in view.ate)
            and (glass or not _ALSO_AFTER_RE.match(view.text, mention[1])))


def _people_sharing(view: "_TextView", index: int, phrases: list, default: float) -> float:
    """How many shared the item, from the phrases that name no food. A phrase said about one meal
    ("점심에 셋이서 피자") does not divide another meal's food, nor one person's portion eaten in
    another clause; with several phrases left the one next to the food counts."""
    spots = [(mention, meal) for mention, meal, owner in zip(view.mentions, view.meals, view.owners) if owner == index]
    if not phrases or not spots:
        return default
    meals = {meal for _mention, meal in spots}
    reaching = [p for p in phrases if p[2] in meals]
    if not reaching:
        reaching = phrases
        if None not in meals and all(p[2] is not None for p in phrases):
            # "피자 1판 점심에 셋이서": the food stands before its meal word
            reaching = [p for p in phrases
                        if any(view.clause_start(p[0]) <= mention[0] < p[0] for mention, _meal in spots)]
    near = [p for p in reaching if any(not _in_another_clause(view, p[0], mention) for mention, _meal in spots)]
    if near:
        reaching = near
    elif _could_be_one_persons(view.items[index]):
        return 1.0
    if not reaching:
        return 1.0
    start = spots[0][0][0]
    if phrases[0][0] < view.mentions[0][0]:  # "둘이서 피자, 셋이서 치킨"
        return next((p for p in reversed(reaching) if p[0] < start), reaching[0])[1]
    return next((p for p in reaching if p[0] > start), reaching[-1])[1]


def _is_personal_portion(item: DietParseItem) -> bool:
    unit = (item.unit or "").strip()
    if unit in _PERSONAL_UNITS:
        return True
    try:
        single = item.amount is not None and float(item.amount) <= 1.0
    except (TypeError, ValueError):
        single = False
    return unit in _PERSONAL_SERVING_UNITS and single  # "중식우동 한 그릇" next to a shared 깐풍새우


# "콜라 X", "피타 X", "방탄커피 ❌": the user marks a food as NOT eaten.
# An ASCII X/x followed by a count is a multiplier ("닭가슴살 x 2", "아메리카노 X 2잔"), not a mark.
_NEGATION_MARK = (r"(?:(?:X|x)(?!\s*(?:\d|[한두세네]\s*(?:개|잔|공기|그릇|장|조각|마리|병|캔|팩|봉지|인분)))"
                  r"|❌|✖️?|✗)(?=$|[\s,./)!→\-])")
_NEGATION_MARK_AFTER_RE = re.compile(r"\s*" + _NEGATION_MARK)
_LONE_NEGATION_MARK_RE = re.compile(r"(?<![A-Za-z0-9])" + _NEGATION_MARK)

# ---------- what was actually eaten ----------
# Read from the text, per mention of a food, so it works for the LLM's items and the regex fallback.

# Predicates saying a food was not eaten: refused, planned, wanted, held back.
#   keep: looks like one but is not ("안 마신 건 아니고", "안 먹으려다 결국", "안 먹을 수 없어서");
#   skip: a skipped meal ("아침은 굶고"), which says nothing about a named food.
_UNEATEN_RE = re.compile(
    r"(?P<keep>(?<![동미잘])(?:안|못)\s*(?:먹|마시|마신|마실)(?:은|을)?"
    r"(?:\s*(?:건|것은|것이|게)\s*아[니닌]|으?려(?:다가?|고)|\s*수\s*(?:가\s*)?없)[가-힣]*(?:\s*했[가-힣]*)?)"
    r"|(?P<skip>굶[가-힣]*|걸렀[가-힣]*)"
    r"|(?<![동미잘])(?:안|못)\s*(?:(?:사|시켜|해)\s*)?(?:먹|마시|마셨|마셔|마심|마신|시키|시켰|시켜|시킴|주문)[가-힣]*"
    r"|(?:먹|마시|시키|주문하)지(?:는|도|를)?\s*(?:않|못|말|안)[가-힣]*"
    r"|(?:(?:사|시켜|해|끓여)\s*)?(?:먹으|마시|시키|주문하|끓이|만들|사)려(?:다가?|고?\s*(?:했|한다|해|함|하는|하다))[가-힣]*"
    r"(?:\s*(?:그냥\s*|결국\s*)?(?:참았|참고|참음|굶|포기|말았|말고|말음|관뒀)[가-힣]*)?"
    r"|(?:(?:사|시켜|해)\s*)?(?:먹|마시)고\s*싶[가-힣]*"
    r"|(?:(?:사|시켜|해)\s*)?(?:먹을|마실|시킬|주문할)"
    r"(?:\s*(?:예정|계획|생각|거야|거임|거예요|거에요|거다|건데|겁니다|것\s*같|듯)[가-힣]*"
    r"|(?:게|래)요?(?![가-힣])|까[가-힣]*(?:\s*말까)?(?:\s*하다가?)?)"
    r"|(?:먹|마시|시키)기로\s*(?:했|함|하)[가-힣]*"
    r"|(?:먹어|마셔|시켜)야(?:지|겠|\s*(?:해|함|한다|돼|됨|되))[가-힣]*"
    r"|(?:참았|참음|스킵)[가-힣]*|패스(?:(?:했|함|하)[가-힣]*|(?![가-힣A-Za-z]))"
)
# "다 못 먹었어", "2조각밖에 안 먹었어", "더 안 먹었어": some of it was eaten.
_PARTLY_BEFORE_RE = re.compile(
    r"(?:(?<!둘 )(?<!\D2개 )(?<![가-힣])다|많이|별로|거의|얼마|밖에|조금|반도|제대로|(?<![가-힣])(?:더|더는|더\s*이상|잘))\s*$")
_ATE_RE = re.compile(
    r"(?:먹(?:었|엇|음|고|어|은|는|던|습)|마(?:셨|신|심|셔)|마시(?:고|며|는)|드셨|드심|섭취)[가-힣]*")
_EXCLUDING_WORD_RE = re.compile(
    r"말고(?!도)는?|대신에?|빼고|뺀(?=\s)|제외하고|제외한|(?<!김)없이|없는(?!데)|안\s*넣[가-힣]*")
_EXCLUDED_AFTER_RE = re.compile(
    rf"\s*(?:은|는|을|를|만)?\s*(?:\d+(?:\.\d+)?\s*(?:{_UNIT_WORDS})\s*)?(?:말고(?!도)|대신)"
    r"|\s*(?:은|는|을|를)?\s*(?:빼고|뺀|제외|없이|없는(?!데)|안\s*넣)", re.IGNORECASE)
_HARD_BREAK_RE = re.compile(r"[,\n;!?]|[./](?!\d)|(?<!\d)[./]")
_QTY = rf"(?<![A-Za-z\d.])(?P<n>\d+(?:\.\d+)?)\s*(?P<unit>{_UNIT_WORDS})"
_QTY_RE = re.compile(_QTY + _UNIT_END, re.IGNORECASE)
_AND_GAP_RE = re.compile(rf"\s*(?:{_QTY})?\s*(?:이랑|랑|하고|과|와|및|이나|나)\s*", re.IGNORECASE)
_ATE_AFTER = (r"\s*(?:(?:만|정도|쯤|씩|을|를|은|는|이나|나)\s*){0,2}(?:(?:다|모두|전부|혼자|딱)\s*)?"
              r"(?:먹(?!으려|을)|마셨|마시고|마심|마셔|드셨|섭취)|\s*밖에\s*(?:안|못)\s*(?:먹|마)")
_ATE_AFTER_RE = re.compile(_ATE_AFTER)
_GOT_AFTER_RE = re.compile(_ATE_AFTER + r"|\s*(?:을|를|만)?\s*(?:시켰|시켜|시킴)")
_LEADS_TO_EATING_RE = re.compile(r"(?:서|다가|(?<![었셨])는데)$")  # "먹고 싶어서 (먹었어)"
_OTHER_PERSON_RE = re.compile(
    r"친구|동생|언니|오빠|누나|남편|아내|와이프|엄마|아빠|부모|애인|여친|남친|동료|아들|딸(?!기)|형(?:이|은|님)|아이(?!스)|애(?:가|는|들)")
_PERSON_JUST_BEFORE_RE = re.compile(rf"(?:{_OTHER_PERSON_RE.pattern})[가-힣]*\s*$")
# "엄마가 (320g 먹고)", not "엄마네 (집에서 320g)" or "엄마랑 (320g)"
_PERSON_AS_SUBJECT_RE = re.compile(rf"(?:{_OTHER_PERSON_RE.pattern})(?:들|님)?(?:이|가|은|는|께서)?$")
_PLAIN_WORDS = frozenset({"은", "는", "이", "가", "을", "를", "도", "과", "와", "랑", "이랑", "하고", "중", "중에", "중에서",
                          "나만", "반", "반만", "절반", "까지", "짜리", "각자", "각각", "한"})
_NOT_A_FOOD_WORD_RE = re.compile(r"^\d+$|^(?:배달|포장)|(?:서|는데|은데|니까|지만|다가)$")


def _compact_name(name: str | None) -> str:
    return "".join((name or "").split())


def _names_no_food(fragment: str) -> bool:
    """Only quantities, particles, order verbs and chatter: nothing that could be another food (or
    another person's portion). Unknown words count as food, so the caller stays conservative."""
    if _OTHER_PERSON_RE.search(fragment):
        return False
    words = re.sub(r"[^가-힣A-Za-z0-9\s]+", " ", _QTY_RE.sub(" ", fragment))
    return all(word in _PLAIN_WORDS or _NOT_A_FOOD_WORD_RE.search(word)
               for word in _drop_chatter(_strip_context_words(words)).split())


def _meal_before(text: str, pos: int) -> str | None:
    meal = None
    for m in _MEAL_WORD_RE.finditer(text, 0, pos):
        meal = _extract_meal_type(m.group())
    return meal


class _TextView:
    """The log text (number words as digits) with every place an item is named in it.

    mentions: (start, end, compact name) in text order; owners: the item index each one is about.
    """

    def __init__(self, items: list[DietParseItem], user_text: str):
        text = re.sub(r"[^\S\n]+", " ", _normalize_number_words(user_text or ""))
        self.items = items
        self.source = user_text or ""
        self.text = text
        spans = []
        for key in dict.fromkeys(_compact_name(i.food_name) for i in items):
            if not key:
                continue
            body = r"\s*".join(re.escape(char) for char in key)
            found = (list(re.finditer(r"(?<![가-힣A-Za-z0-9])" + body, text, re.IGNORECASE))
                     or list(re.finditer(body, text, re.IGNORECASE)))
            spans.extend((m.start(), m.end(), key) for m in found)
        # "콜라" inside "제로 콜라" is not a mention of 콜라 when both are logged
        self.mentions = sorted(s for s in spans if not any(
            o[0] <= s[0] and s[1] <= o[1] and o[1] - o[0] > s[1] - s[0] for o in spans))
        self.meals = [_meal_before(text, start) for start, _end, _key in self.mentions]
        self.owners = [self._owner(n) for n in range(len(self.mentions))]
        self.uneaten = list(_UNEATEN_RE.finditer(text))
        self.ate = [m for m in _ATE_RE.finditer(text)
                    if not any(u.start() <= m.start() < u.end() for u in self.uneaten)]

    def _owner(self, n: int) -> int:
        """The same food logged twice: match by meal first, then by order of appearance."""
        key, meal = self.mentions[n][2], self.meals[n]
        same = [i for i, item in enumerate(self.items) if _compact_name(item.food_name) == key]
        earlier = [self.meals[k] for k in range(n) if self.mentions[k][2] == key]
        group = [i for i in same if self.items[i].meal_type == meal]
        if group:
            nth = earlier.count(meal)
        else:
            group, nth = same, len(earlier)
        return group[min(nth, len(group) - 1)]

    def clause_start(self, pos: int) -> int:
        """End of the last eating verb or punctuation before `pos`."""
        return max([m.end() for m in self.ate if m.end() <= pos]
                   + [m.end() for m in _HARD_BREAK_RE.finditer(self.text, 0, pos)], default=0)

    def clause_end(self, pos: int) -> int:
        return next((m.end() for m in self.ate if m.start() >= pos), len(self.text))

    def mention_at(self, pos: int) -> int | None:
        return next((n for n, mention in enumerate(self.mentions) if mention[0] == pos), None)

    def quantity_after(self, n: int) -> re.Match | None:
        """The quantity written right after mention `n` ("만두 10개", "만두는 10개")."""
        end = self.mentions[n][1]
        qty = _QTY_RE.search(self.text, end)
        return qty if qty and re.fullmatch(r"\s*(?:은|는|이|가|을|를|도)?\s*", self.text[end:qty.start()]) else None

    def ordered_quantity(self, index: int) -> tuple[float, str] | None:
        """The first quantity the text writes next to the item."""
        for n, owner in enumerate(self.owners):
            qty = self.quantity_after(n) if owner == index else None
            if qty:
                return float(qty["n"]), "g" if qty["unit"] == "그램" else qty["unit"]
        return None

    def writes(self, amount: float | None, unit: str | None) -> bool:
        return amount is not None and any(
            abs(float(qty["n"]) - amount) <= 0.01 and _same_unit(qty["unit"], unit) for qty in _QTY_RE.finditer(self.text))

    def states_own_part(self, index: int) -> bool:
        """After the item the text says what the eater had of it ("나는 두어 조각", "반", "30%")."""
        spots = [n for n, owner in enumerate(self.owners) if owner == index]
        if not spots:
            return False
        following = self.mentions[spots[-1] + 1:]
        about = self.text[self.mentions[spots[-1]][1]:following[0][0] if following else len(self.text)].rstrip()
        return bool(_EATER_RE.search(about) or _PART_STATED_RE.search(about))


def _eaten_after_all(view: _TextView, refusal: re.Match) -> bool:
    """"피자 먹으려고 했는데 배불러서 1조각만 먹었어", "치킨 먹고 싶어서 먹었어": the clause after the
    refusal / wish names no other food and says it was eaten."""
    text, end = view.text, refusal.end()
    limit = min([u.start() for u in view.uneaten if u.start() >= end]
                + [start for start, _end, _key in view.mentions if start >= end], default=len(text))
    qty = _QTY_RE.search(text, end)
    if qty and qty.start() < limit and _names_no_food(text[end:qty.start()]) and _GOT_AFTER_RE.match(text, qty.end()):
        return True
    if not _LEADS_TO_EATING_RE.search(refusal.group()):
        return False
    ate = next((m for m in view.ate if m.start() >= end), None)
    return ate is not None and ate.start() < limit and _names_no_food(text[end:ate.start()])


# Said of a food that was cancelled, turned down, left whole or taken out of the log (`undo`). Kept apart from
# `_UNEATEN_RE`, which the meal and storage rules read as well. Only what was done: not "취소하려다", "거절 못 하고",
# "포기하지 않고", "취소한 줄 알았는데", nor "뜯지도 않고 먹었어".
_WAS_DONE = r"(?:했|하고|해서|한(?=\s)|함|됐|돼서|되고|되어|되었|된(?=\s)|됨|당했|당하고|시켰)(?!\s*줄)[가-힣]*"
_NOT_THEN_EATEN = r"[가-힣]*(?![가-힣])(?!\s*(?:(?:다|그냥)\s*)?(?:먹|마[시셨셔]))"
_SET_ASIDE_RE = re.compile(
    r"(?P<undo>(?<![가-힣])(?:빼|지워|삭제해|제외해|취소해)\s*(?:줘|주세요|주라|달라)[가-힣]*"
    r"|(?:기록|추가|입력|저장)하지\s*(?:마|말)[가-힣]*)"
    rf"|(?:취소|환불|반품|거절|사양|생략|포기){_WAS_DONE}"
    r"|건너(?:뛰고|뛰었|뛰어서|뜀)[가-힣]*|(?<![가-힣])뺐[가-힣]*"
    r"|(?<![가-힣])(?:손|입)(?:도|은|을|에도|에)?\s*(?:(?:전혀|아예)\s*)?(?:안|못)\s*(?:댔|댐|대고|대서|댄|대었)" + _NOT_THEN_EATEN
    + r"|(?<![가-힣])(?:건드리|손대|입대|뜯|열|따|까|개봉하)지(?:도|는|를)?\s*(?:않(?!은)|못(?=[했함하]))" + _NOT_THEN_EATEN
    + r"|(?<![가-힣])(?:다|전부|모두|몽땅|통째로|그대로)\s*(?:남겼|남기고|남김|버렸|버리고|버림)[가-힣]*"
    r"|(?<![가-힣])그대로\s*(?:두고|뒀|놔두고|놔뒀)[가-힣]*"
    r"|(?:냄새|향)만\s*맡[가-힣]*|(?:구경|보기|쳐다보기)만\s*(?:했|하고|함|해)[가-힣]*")
_OFFERED_RE = re.compile(r"(?<![가-힣])(?:권|추천)[가-힣]*")  # "맥주 권하길래 거절했어"
_DID_NOT_RE = re.compile(
    r"(?:안|못)\s*(?:먹었|먹음|먹고|마셨|마시고|마심)(?!어야|\s*싶)|(?:먹|마시)지(?:는|도|를)?\s*(?:않|못)")
_ANOTHER_DAY_RE = re.compile(r"오늘|어제|그제|내일|지금|이번")


def _unconsumed_mentions(view: _TextView) -> set[int]:
    """Indexes of the mentions the text says were not eaten."""
    text, mentions = view.text, view.mentions
    out = {n for n, (_start, end, _key) in enumerate(mentions)
           if _EXCLUDED_AFTER_RE.match(text, end) or _NEGATION_MARK_AFTER_RE.match(text, end)}
    for m in sorted([*view.uneaten, *_SET_ASIDE_RE.finditer(text)], key=lambda found: found.start()):
        said, aside = m.groupdict(), m.re is _SET_ASIDE_RE
        if said.get("keep") or said.get("skip") or _PARTLY_BEFORE_RE.search(text[max(0, m.start() - 12):m.start()]):
            continue
        clause = view.clause_start(m.start())
        inside = [n for n, (start, end, _key) in enumerate(mentions) if start >= clause and end <= m.start()]
        if not inside:
            continue
        n = inside[-1]
        gap = text[mentions[n][1]:m.start()]
        counted = bool(_QTY_RE.search(gap) or _PART_STATED_RE.search(gap))
        if aside:
            if _PART_STATED_RE.search(gap) or (said["undo"] and counted):
                continue  # "반은 다 남겼어", "콜라 1캔은 빼줘": the rest of it was eaten
            gap = _OFFERED_RE.sub(" ", gap)
        if not _names_no_food(gap):
            continue  # "김밥 1줄 떡볶이는 안 먹었어": the refused food is one that is not logged
        if _MEAL_WORD_RE.search(gap) and not re.match(r"\s*(?:은|는|도|만)", gap):
            continue  # "김밥 1줄 저녁은 안 먹음": the refused thing is the meal
        if _eaten_after_all(view, m) or _refuses_only_a_part(view, n, m.start()):
            continue
        named = [n]
        while n - 1 in inside and _AND_GAP_RE.fullmatch(text[mentions[n - 1][1]:mentions[n][0]]):
            n -= 1  # "콜라랑 사이다는 안 마셨어"
            named.append(n)
        out.update(named)
        if not counted and (aside or _DID_NOT_RE.match(m.group())):
            for n in named:
                out.update(_only_ordered_before(view, n, undo=bool(said.get("undo"))))
    return out | _taken_back_mentions(view, out)


def _only_ordered_before(view: _TextView, n: int, *, undo: bool) -> list[int]:
    """The earlier mention of a food refused at mention `n`, when it only ordered or listed the food ("피자랑 콜라
    시켰는데 콜라는 안 마셨어"). With `undo` ("라면은 빼줘") also one that was said to be eaten."""
    start, _end, key = view.mentions[n]
    earlier = [k for k in range(n) if view.mentions[k][2] == key and view.meals[k] == view.meals[n]]
    if len(earlier) != 1:
        return []
    since = view.mentions[earlier[0]][1]
    between = view.text[since:start]
    if _OTHER_PERSON_RE.search(between) or _ANOTHER_DAY_RE.search(between):
        return []  # "콜라 2캔 시켰는데 동생은 콜라 안 마셨어"
    return earlier if undo or not any(since <= ate.start() < start for ate in view.ate) else []


def _refuses_only_a_part(view: _TextView, n: int, refusal: int) -> bool:
    """"만두 10개 시켜서 2개는 못 먹었어": two were left, the other eight were eaten ("1개도" = none was)."""
    ordered = view.quantity_after(n)
    part = next(reversed(list(_QTY_RE.finditer(view.text, view.mentions[n][1], refusal))), None)
    return (ordered is not None and part is not None and part.start() > ordered.start()
            and _same_unit(part["unit"], ordered["unit"]) and float(part["n"]) < float(ordered["n"])
            and not view.text.startswith("도", part.end()))


# No sentence end before the marker: "라면 1개. 아니 만두가 …" starts a new remark.
_TAKEN_BACK_AFTER_RE = re.compile(
    rf"\s*(?P<qty>{_QTY_PLAIN})?\s*(?:이|가|은|는)?[ ,~…ㅋㅎㅠ]*(?:{_RETRACTION}){_SPOKEN_SEP}", re.IGNORECASE)
_MARKER_JUST_BEFORE_RE = re.compile(rf"(?:{_RETRACTION}){_SPOKEN_SEP}$")
_ADDED_AFTER_RE = re.compile(rf"\s*(?:{_QTY_PLAIN})?\s*(?:(?:도|까지)(?![가-힣])|이?나(?![가-힣])|더|또|추가)", re.IGNORECASE)
# What did not happen, not a wish, complaint or regret ("라면은 못 먹겠다 / 먹지 말걸").
_NOT_EATEN_AFTER_RE = re.compile(
    r"\s*(?:은|는|을|를)?\s*(?:(?:안|못)\s*(?:먹었|먹음|먹은|마셨|마심|마신)(?!어야)"
    r"|(?:먹|마시)지(?:는|도)?\s*(?:않았|않음|못했|못함)|말고(?!도)|대신)")


def _taken_back_mentions(view: _TextView, refused: set[int]) -> set[int]:
    """Mentions a spoken correction takes back: a food swapped for a new one ("라면 1개 아니 우동 1그릇",
    "라면이 아니라 우동") and the earlier mention of a food refused right after the marker ("라면 1개 먹었어
    아니 라면은 안 먹었어"). A verb before the marker ("먹었어 아니 우동 …") may be mere chat: nothing is dropped."""
    text, mentions, out = view.text, view.mentions, set()
    for n, (start, end, key) in enumerate(mentions):
        before = [k for k in range(n) if mentions[k][2] == key]
        same_meal = [k for k in before if view.meals[k] == view.meals[n]]
        marker = _TAKEN_BACK_AFTER_RE.match(text, end)
        other = view.mention_at(marker.end()) if marker else None
        if (other is not None and all(mentions[k][2] != mentions[other][2] for k in range(other))
                and not _ADDED_AFTER_RE.match(text, mentions[other][1])):
            out.add(n)
            out.update(same_meal if marker["qty"] is None else ())
        elif n in refused and _MARKER_JUST_BEFORE_RE.search(text[:start]) and _NOT_EATEN_AFTER_RE.match(text, end):
            out.update(same_meal or (before if len(before) == 1 else ()))
    return out


_WATER_NAME_RE = re.compile(
    r"(?:따뜻한|시원한|차가운|뜨거운|미지근한|찬|얼음|정수기)?물|생수|냉수|온수|water", re.IGNORECASE)
# Water as a word of its own: not in 국물, 선물 or 물냉면, nor what a food was cooked, washed or mixed with ("물에 말아").
_WATER_SAID_RE = re.compile(
    r"(?<![국선건나해동식곡작괴인보사유폐눈콧빗닷약우그재고])물"
    r"(?=$|[^가-힣]|[은는을도이]|만(?!두)|과(?!일)|하고|까지|[한두세반잔컵병]|모금|마[시셨셔심신]|먹"
    r"|(?:에|로)(?!\s*(?:말|타|탄|풀|끓|삶|데[치친]|불[리려린]|넣|씻|헹)))"
    r"|생수|냉수|온수|수분|워터|water|삼다수|탄산수|정수|약수", re.IGNORECASE)
_BODY_WORDS = frozenset({"체중", "몸무게", "체지방", "체지방률", "골격근량", "인바디", "혈압", "혈당", "걸음수"})


def _is_made_up(name: str, view: _TextView) -> bool:
    """No food at all (a workout, a body value), or water next to other items when the text never has it. Other names
    are not checked: the LLM may rightly call a food something else than the text does."""
    if name in _NON_FOOD_WORDS or name in _BODY_WORDS:
        return True
    return len(view.items) > 1 and bool(_WATER_NAME_RE.fullmatch(name)) and not _WATER_SAID_RE.search(view.text)


def _drop_negated_items(parsed: ParsedDietLog, user_text: str) -> ParsedDietLog:
    """Drop every item whose mentions all say it was not eaten (안/못, X, 말고, 대신, 예정, 싶다, 참음, 취소, 거절,
    손도 안 댐, 빼줘) and what is no food. Decided by the text (or the LLM's `eaten: false`), never by calories."""
    if not parsed.items:
        return parsed
    view = _TextView(parsed.items, user_text)
    refused = _unconsumed_mentions(view)
    # "저녁은 굶었어": an item the text never names was made up by the LLM
    nothing_eaten = bool(view.uneaten) and not view.ate and _names_no_food(_UNEATEN_RE.sub(" ", view.text))
    kept = []
    for index, item in enumerate(parsed.items):
        key = _compact_name(item.food_name)
        own = ({n for n, owner in enumerate(view.owners) if owner == index}
               or {n for n, mention in enumerate(view.mentions) if mention[2] == key})
        if item._not_eaten or _is_made_up(key, view) or (own <= refused if own else nothing_eaten):
            continue
        kept.append(item)
    return ParsedDietLog(items=kept)


def _drop_retracted_items(parsed: ParsedDietLog, text: str) -> ParsedDietLog:
    """The LLM listed the amount taken back next to the final one ("김밥 2줄 … 아니 김밥 1줄" as two items).
    `text` is the log without the correction: a food it names once is logged once, in its written amount."""
    view = _TextView(parsed.items, text)
    items: list[DietParseItem | None] = list(parsed.items)
    for index in dict.fromkeys(view.owners):
        item = parsed.items[index]
        same = [n for n, other in enumerate(parsed.items) if other.meal_type == item.meal_type
                and _compact_name(other.food_name) == _compact_name(item.food_name)]
        if len(same) < 2 or any(n != index and n in view.owners for n in same):
            continue
        written = view.ordered_quantity(index)
        final = next((parsed.items[n] for n in same if written and parsed.items[n].amount == written[0]
                      and _same_unit(parsed.items[n].unit, written[1])), item)
        for n in same:
            items[n] = final if n == index else None
    return ParsedDietLog(items=[item for item in items if item is not None])


def _nothing_eaten(user_text: str) -> bool:
    """"그냥 굶음" with no other eating in the text ("아침은 굶고 점심에 김밥 1줄" has one)."""
    if not _NOTHING_EATEN_RE.search(user_text):
        return False
    view = _TextView([], user_text)
    return not view.ate and not _QTY_RE.search(_UNEATEN_RE.sub(" ", view.text))


# ---------- the eater's own amount out of an order ----------

_EATER_RE = re.compile(
    rf"(?<![가-힣])(?:나는|난|내가|저는|제가|나만|나\s*혼자|나(?=\s+{_QTY_PLAIN}{_UNIT_END})|혼자|각자"
    r"|내\s*(?:꺼|거|몫)(?:는|은)?|그\s*중(?:에서|에)?"
    r"|먹은\s*(?:건|거는?|것은))(?=\s)")
# "냉면은 내가 (다) 먹었어": the eater named after the dish.
_EATER_AFTER_DISH_RE = re.compile(
    r"(?:나는|난|내가|저는|제가|나만)\s*(?:(?:다|모두|전부)\s*)?(?:먹(?:었|엇|음|고|어)|마셨|마심|마시고|드셨)")
_PART_STATED_RE = re.compile(rf"{_PART_WORD}|%|퍼센트|프로(?!틴)")
# "둘이서 1개씩", "각자 1인분씩": a count per person, already the eater's own.
_EACH_AFTER_RE = re.compile(r"\s*씩")
_EACH_WORD_RE = re.compile(r"각자|각각|인당|명당|사람당")
_OUT_OF_RE = re.compile(rf"{_QTY_PLAIN}\s*중(?:에서?)?\s*$", re.IGNORECASE)  # "만두 10개 중 (4개)"
_EQUAL_SHARE_TOLERANCE = 0.02  # 0.33 for a third
_ORDER_VERB_RE = re.compile(r"(?:시키|시켜|시켰|시킨|시킴|주문|배달|포장|사서|사와|사왔|샀)[가-힣]*")
_TOGETHER_RE = re.compile(r"나눠|나누|노나|같이|함께|반띵|반씩|(?:둘|셋|넷|명)이")
_TRAILING_SHARE_RE = re.compile(
    r"\s*[,(]?\s*(?:둘|셋|넷|(?:\d{1,2}|[가-힣]{1,2})\s*명)이서?\s*(?=$|[).,!?~\n])")
_ORDER_CONTEXT_RE = re.compile("|".join(p.pattern for p in (_ORDER_VERB_RE, _ORDER_CUE_RE, _TOGETHER_RE)))
_ONE_MORE_RE = re.compile(r"(?<![가-힣])(?:더|또|추가로?)(?![가-힣])")
# A quantity that was ordered, left, given away or is the whole of a fraction: not the eaten amount.
_NOT_EATEN_QTY_RE = re.compile(
    r"\s*(?:만|정도|을|를|은|는|이랑|랑|하고)?\s*(?:시키|시켜|시켰|시킨|시킴|주문|배달|포장|사서|사와|사왔|샀"
    r"|남[기김겼긴]|버[리림렸]|줬|주고|줌|중(?:에|\s)|빼고|(?:안|못)\s*(?:먹|마))|의\s*(?:\d|절반|반)")
_EATEN_OR_JOINED_RE = re.compile(_ATE_AFTER + r"|\s*(?:만|정도|쯤)?\s*(?:이랑|랑|하고|과|와|,)")
_SHARED_JUST_AFTER_RE = re.compile(rf"\s*(?:은|는|을|를)?\s*(?:{_TOGETHER_RE.pattern})")
# "1인당", "셋이서 각각" ("김밥이랑 라면 각각 1개" counts the foods, not the people)
_EACH_HEAD_RE = re.compile(rf"{_PER_HEAD_RE.pattern}|(?:[둘셋넷]|명)이서?\s*각각(?![가-힣])")
_COMPANY_RE = re.compile(r"(?<![가-힣\d])[가-힣]{2,}?(?:이랑|랑)(?=\s)")  # "동생이랑", "지호랑"

# "7개는 내가 (다) 먹고", "6개는 제가, 4개는 …": the eater named after the count.
_EATER_AFTER_QTY_RE = re.compile(
    r"\s*(?:정도|쯤)?\s*(?:은|는|을|를)?\s*(?:(?:내가|제가|[나저]\s*혼자|혼자서?)\s*)+(?:(?:다|모두|전부)\s*)?"
    r"(?:먹(?:었|엇|음|고(?!\s*싶)|어(?!야))|마셨|마심|마시고(?!\s*싶)|드셨|(?=[,.]|$))")
# Somebody else, named by a word for a person, by "나머지 둘은" ("2개은" once number words are digits) or, where the
# sentence leaves no other reading, by any name.
_PERSON = (rf"[가-힣]{{0,3}}(?:{_OTHER_PERSON_RE.pattern})(?:님)?(?:들)?"
           r"(?:\s*(?:\d{1,2}|[두세네])\s*명|\s*[둘셋넷](?=이\s))?")
# Only with a particle: a bare "엄마 김밥 2줄" may be whose cooking it is.
_OTHER_SUBJECT_RE = re.compile(
    rf"(?<![가-힣])(?:(?P<known>(?:{_PERSON}|(?:나머지|다른)\s*(?:사람|분|애|친구)들?)(?:은|는|이|가|께서|도)?"
    r"(?<=[은는이가서도])|(?:나머지\s*)?\d개은)"
    r"|(?!사실|원래|보통|이번|처음|마지막)[가-힣]{2,4}(?<![있없하되먹에로때])(?<!에서)(?:은|는|이|가))(?=\s)")
_ALONE_SUBJECT_RE = re.compile(rf"(?<![가-힣])(?:{_PERSON}(?:은|는|이|가|께서|도)?|[가-힣]{{2,4}}(?:이|가))\s+$")
# "5개는 동생이 먹었어", "4개는 언니한테 줬어" (not "친구가 줬어": a present to the eater)
_ANOTHERS_AFTER_QTY_RE = re.compile(
    r"\s*(?:정도|쯤|만)?\s*(?:은|는|을|를)?\s*(?:(?:내|제|우리|저희)\s+)?(?P<who>"
    r"(?!(?:내가|제가|우리가|저희가|[둘셋넷]이|가까이|많이)(?![가-힣]))[가-힣]+?(?:이|가|께서)\s*(?:(?:다|모두|전부|혼자서?)\s*)*"
    r"(?:먹|마[시셨심]|드[시셨심])"
    rf"|(?:{_PERSON}|형)\s*(?:몫|거|꺼|차지)"
    rf"|(?:{_PERSON}|형|[가-힣]+(?:한테|에게|께(?!서)))(?:한테|에게)?(?<![이가은는])\s*(?:(?:다|모두|전부)\s*)?"
    r"(?:[가-힣]{1,3}\s*)?(?:줬|주고|주려|줌|줘|드[렸리림]))")
_GIVEN_AFTER_RE = re.compile(r"\s*씩?\s*(?:을|를|만)?\s*(?:[가-힣]{1,4}\s*)?(?:줘|줬|주[셔셨])")  # "엄마가 5개씩 구워줘서"
# What may stand between somebody and a count of theirs: counted foods, then the counted food itself (§). A verb
# ends the list ("친구가 사준 만두 5개", "친구가 피자 1판 시켜줘서 3조각").
_LISTED_RE = re.compile(
    r"\s*(?:(?:혼자서?|각각|각자|딱|다|무려|겨우)\s+)*"
    rf"(?:(?:§|[가-힣A-Za-z]+(?<![서데고])(?<!지만)(?<!니까))?\s*(?:은|는|을|를)?\s*{_QTY_PLAIN}\s*(?:씩|만|정도)?"
    r"\s*(?:이랑|랑|하고|과|와|및|,|에)?\s*)*"
    r"(?:§\s*(?:은|는|을|를|도|만)?\s*)?", re.IGNORECASE)
_OWN_ENTRY_END_RE = re.compile(r"[,고]\s*$")
_TOPIC_AFTER_RE = re.compile(rf"\s*(?:{_QTY_PLAIN}(?:\s*씩)?)?\s*(?:은|는)(?![가-힣])", re.IGNORECASE)
_REST_BEFORE_RE = re.compile(r"(?:남은|나머지)\s*$")
_REST_IS_MINE_RE = re.compile(
    r"(?:나머지|남은\s*(?:거|건|것))(?:은|는|을|를)?\s*(?:다\s*)?(?:내가|제가)\s*(?:(?:다|모두|전부)\s*)?"
    r"(?:먹(?:었|엇|음|고(?!\s*싶)|어(?!야))|마셨|마심|마시고(?!\s*싶))")
_TOTAL_BEFORE_RE = re.compile(r"(?:합쳐서?|합해서?|합계|총|통틀어서?|다\s*해서|모두|전부)\s*$")
_MORE_EATEN_RE = re.compile(r"\s*(?:을|를)?\s*[더또]\s*(?:먹(?!고\s*싶|을|으)|마셨|마심|마시고|드셨)")
_SAME_COUNT_UNITS = (frozenset({"인분", "그릇"}), frozenset({"개", "알"}))
# Cooking and serving. Verb forms only: 튀김, 볶음, 찜 and "구운 계란" are food.
_COOKED = (
    r"(?<![가-힣])(?:(?:구[웠워었]|굽[고기는다자]|튀[겼겨]|튀기[고기는]|[쪘쪄]|찌[고기]|삶[았아고기는]|볶[았아고기는]|끓[였여]|끓이[고기는]"
    r"|데[웠워쳤쳐]|데[우치][고기는]|부[쳤쳐]|부치[고기는]|지[졌져]|졸[였여]|무[쳤쳐]|비[볐벼]|만들[었어고기]|만드는|빚[었어고기]|[쌌깠]|[싸까]서"
    r"|말았|썰[었어고기]|잘[랐라]|자르[고기]|깎[았아고기]|돌[렸려]|차[렸려]|내[놨놓]|해동|(?:요리|조리|준비|손질)(?=[했해하]))"
    r"(?:(?!먹|마[시셨셔신])[가-힣])*"  # "구워먹었어"
    r"|(?:구움|끓임|데움|만[듦듬]|빚음)(?![가-힣])"
    r"|(?:구운|튀긴|찐|삶은|볶은|끓인|데운|부친|만든|빚은|썬)\s*(?:다음|뒤|후)에?(?![가-힣]))"
    r"(?:\s?(?:놓|놨|놔|두고|두었|뒀|둬|주고|주었|줬|줘|드렸|드리|냈|왔)[가-힣]*)?")
_COOKED_RE = re.compile(_COOKED)
# not the start of "구워먹는 치즈". 사서 is no chatter word: "1kg 사서 운동하고" would become a lifted weight.
_COOKED_WORD_RE = re.compile(rf"(?:{_COOKED}|(?<![가-힣])사(?:\s?와)?서)(?![가-힣])")
_COOKED_AFTER_RE = re.compile(  # "(6개)를 직접 구웠어", "(6개) 에어프라이어에 돌렸어"
    r"\s*(?:(?:만|정도|쯤|이나|나|을|를|은|는|도)\s*){0,2}(?:(?:다|모두|전부|직접|혼자서?|미리|먼저|잘|더|또|같이|함께|내가|제가"
    r"|[가-힣]{1,6}(?:에다?가?|에서|으?로|게))\s+){0,3}"
    rf"(?:{_COOKED}|(?:구운|튀긴|찐|삶은|볶은|끓인|데운|부친|만든|빚은|썬)\s*(?:거|것|건|게|걸))")
# "(6개 구워서) 친구가 / 지호가 먹었어", not "남김없이", "깨끗이"
_ANOTHER_ATE_RE = re.compile(rf"{_OTHER_PERSON_RE.pattern}|(?<![가-힣])[가-힣]{{2,4}}(?<![없끗많])(?:이|가)\s+$")
# "구웠어", "구워 줬어요", "구워주고": what is told next is no longer about eating that very count.
_COOKING_OVER_RE = re.compile(
    r"(?:[웠었겼쪘았였쳤졌볐쌌깠랐렸놨뒀줬했냈왔](?:어요?|다|음|습니다|지요?|네요?|죠)|구움|끓임|데움|만[듦듬]|빚음|(?:주|드리)고)$")
# "내가 구운 (교자 10개)": the subject of the cooking. "나는 구운 …" may open the eater's own list.
_WHO_COOKED_RE = re.compile(r"[내제]가\s+(?:직접\s*)?(?=(?:구운|튀긴|찐|삶은|볶은|끓인|데운|부친|만든|빚은|썬|요리한|준비한|차린)\s)")
# 미리 between a number and the cooking or buying of it: "in advance" ("핫도그 12 미리 쪄서") or a spoken ml ("우유 200 미리 데워서").
_PREPARED = (rf"(?:{_COOKED}|(?<![가-힣])(?:사서|사\s?[와왔]|샀|시[켜켰키킨]|주문|포장|배달)(?:(?!먹|마[시셨셔신])[가-힣])*)")
_PREPARED_COUNT_RE = re.compile(rf"(?<=[가-힣A-Za-z]\s)\d+(?:\.\d+)?(?=\s+{_PREPARED})")
_IN_ADVANCE_RE = re.compile(
    rf"(?<![A-Za-z\d.])(?P<n>\d+(?:\.\d+)?)(?P<unit>\s*{MEASURE_OR_SPOON_PATTERN})?(?P<gap>\s*)미리"
    r"(?=\s+(?:(?:다|모두|전부|직접|혼자서?|같이|함께|잘|[가-힣]{1,6}(?:에다?가?|에서|으?로))\s+){0,2}"
    rf"{_PREPARED}(?P<drunk>(?:\s+(?:{_PREPARED}|[가-힣]+[히게]|{_ANY_CHATTER}))*\s*마[시셨신심셔])?)")


def _read_in_advance(text: str) -> str:
    """"12 미리 쪄서" -> "12 쪄서", "200 미리 데워서 마셨어" -> "200 ml 데워서 마셨어". It is a volume when that very thing was drunk
    (after a space only for 10 and more, as in `logged_unit_words`: "커피 2 미리 사서 마셨어"), or when the food is a drink and
    so many of it would be read as a weight anyway. "핫도그 12미리 구워서" without the space stays as it is written."""
    def read(m: re.Match) -> str:
        if m["unit"]:
            return f"{m['n']}{m['unit']}"  # "200g 미리 구워서"
        number, spaced = float(m["n"]), bool(m["gap"])
        if m["drunk"]:
            measured = number >= 10 or not spaced
        else:
            before = _ATE_RE.sub(" ", _QTY_RE.sub(" ", text[max(0, m.start() - 40):m.start()]))
            food = (_drop_chatter(_strip_particles(before)).split() or [""])[-1]
            # the drink ends the name: 초코우유, not 우유식빵
            measured = _portion_grams(food, number, None) == number and any(
                hit.end() == len(food) for regex in (_DRINK_NAME_RE, _POURED_NAME_RE) for hit in regex.finditer(food))
        if measured:
            return f"{m['n']}{m['gap']}ml"
        return m["n"] if spaced else m.group()

    return _IN_ADVANCE_RE.sub(read, text)


def _only_cooked(view: "_TextView", end: int) -> bool:
    """The count or food that ends at `end` was cooked or served, and nothing says the eater had those: "6개 구웠어", "6개
    구워서 4개 먹었어", "6개 구워서 친구가 먹었어", but not "6개 구워(서 다) 먹었어"."""
    text = view.text
    for n, (start, stop, _key) in enumerate(view.mentions):  # "교자 6개랑 초밥 5개 만들었어": the verb ends the list
        if start < end:
            continue
        if not _AND_GAP_RE.fullmatch(text, end, start):
            break
        qty = view.quantity_after(n)
        end = qty.end() if qty else stop
    cooked = _COOKED_AFTER_RE.match(text, end)
    if cooked is None:
        return False
    begin = cooked.end()
    ate = next((m.start() for m in view.ate if m.start() >= begin), None)
    if ate is None or _COOKING_OVER_RE.search(cooked.group()):
        return True
    return (any(begin <= start < ate for start, _stop, _key in view.mentions) or any(
        regex.search(text, begin, ate) for regex in (_QTY_RE, _TOGETHER_RE, _ANOTHER_ATE_RE))
        or bool(re.search(r"[\n;!?.]", text[begin:ate])))


def _cooked_mentions(view: "_TextView") -> set[int]:
    """The mentions that, with their count, only tell what was cooked."""
    return {n for n, mention in enumerate(view.mentions)
            if _only_cooked(view, qty.end() if (qty := view.quantity_after(n)) else mention[1])}


def _eaten_beside_cooked(view: "_TextView", n: int, cooked: set[int]) -> list[int]:
    """The mentions of the same food at the same meal that do not only tell what was cooked."""
    return [k for k, mention in enumerate(view.mentions)
            if k not in cooked and mention[2] == view.mentions[n][2] and view.meals[k] == view.meals[n]]


def _anothers_count(view: "_TextView", markers: list[re.Match], qty: re.Match) -> bool:
    """Somebody else had `qty`: they are named after it ("5개는 동생이 먹었어") or are the subject of the list it
    stands in ("나는 만두 7개, 동생은 라면 1개랑 만두 5개"). A name that is no word for a person ("지호는") counts
    only next to the eater's own count of the same food."""
    text, pos = view.text, qty.start()
    after = _ANOTHERS_AFTER_QTY_RE.match(text, qty.end())
    if after and view.mention_at(after.start("who")) is None:
        return True
    begin = max((m.end() for m in [*view.ate, *markers] if m.end() <= pos), default=0)
    subject = next((m for m in reversed(list(_OTHER_SUBJECT_RE.finditer(text, begin, pos))) if m["known"] or not (
        _names_no_food(m.group()) or _MEAL_TIME_RE.search(m.group())
        or any(s < m.end() and m.start() < e for s, e, _key in view.mentions))), None)
    if subject is None or _GIVEN_AFTER_RE.match(text, qty.end()):
        return False
    listed, offset, foods = text[subject.end():pos], subject.end(), []
    for start, end, key in reversed(view.mentions):
        if offset <= start and end <= pos:
            listed = f"{listed[:start - offset]}§{listed[end - offset:]}"
            foods.append(key)
    if not _LISTED_RE.fullmatch(listed):
        return False
    if subject["known"]:
        return True
    # "나는 (약과) 9개, 지호는 약과 5개", but "나는 피자 2조각, 사이드는 교자 5개"
    if not foods or not listed.lstrip().startswith("§") or all(m.end() != begin for m in markers):
        return False
    eaters = {key for start, end, key in view.mentions if begin <= start and end <= subject.start()}
    return {foods[0], foods[-1]} <= eaters if eaters else any(
        _same_unit(own["unit"], qty["unit"]) for own in _QTY_RE.finditer(text, begin, subject.start()))


def _put_aside(view: "_TextView", qty: re.Match) -> bool:
    """"나는 5개, 7개는 냉동실에 넣었어": a count set apart as a topic and not said to be eaten."""
    if not _TOPIC_AFTER_RE.match(view.text, qty.end()):
        return False
    stops = [regex.search(view.text, qty.end()) for regex in (_HARD_BREAK_RE, _QTY_RE)]
    stop = min((m.start() for m in stops if m), default=len(view.text))
    return not any(qty.end() <= m.start() < stop for m in view.ate)


def _counted_per_head(view: "_TextView", markers: list[re.Match], qty: re.Match) -> bool:
    """`qty` belongs to the list a "1인당" opens ("1인당 피자 3조각이랑 콜라 1캔씩"). The list ends at 씩, at the
    eater's own count, at a verb or at anything that is no food ("1인당 5천원 내고 만두 9개"). Something a table
    orders together is only per head when it opens the list ("1인당 피자 1판")."""
    text, pos = view.text, qty.start()
    head = next(reversed(list(_EACH_HEAD_RE.finditer(text, 0, pos))), None)
    if head is None or _SHARED_JUST_AFTER_RE.match(text, qty.end()):
        return False
    listed = text[head.end():pos]
    if (qty["unit"] in _TABLE_UNITS and _QTY_RE.search(listed) or "씩" in listed or _ORDER_VERB_RE.search(listed)
            or any(head.end() <= m.start() < pos for m in markers)):
        return False
    for start, end, _key in view.mentions:
        if head.end() <= start and end <= pos:
            listed = listed.replace(text[start:end], " ")
    return _names_no_food(listed)


def _said_per_head(view: "_TextView", markers: list[re.Match], qty: re.Match) -> bool:
    """"N개씩", "1인당 N개", "각자 N개"."""
    marker = next((m for m in reversed(markers) if m.end() <= qty.start()), None)
    return bool(_EACH_AFTER_RE.match(view.text, qty.end()) or _counted_per_head(view, markers, qty)
                or (marker is not None and marker.group() == "각자"))


def _in_company(view: "_TextView") -> bool:
    """"동생이랑 만두 10개를 5개씩 나눠 먹었어": shared with somebody who is not counted ("둘이서")."""
    return bool(_SHARE_VERB_RE.search(view.text)) and any(
        not any(s < m.end() and m.start() < e for s, e, _key in view.mentions) for m in _COMPANY_RE.finditer(view.text))


def _adds_to(view: "_TextView", stated: re.Match, qty: re.Match) -> bool:
    """"나는 4개 먹고 2개 더 먹었어": `qty` comes on top of the eater's count `stated` before it."""
    between = view.text[stated.end():qty.start()]
    return (_same_unit(stated["unit"], qty["unit"]) and bool(_MORE_EATEN_RE.match(view.text, qty.end()))
            and _names_no_food(_ATE_RE.sub(" ", between)))


def _eaten_together(text: str, start: int, end: int) -> bool:
    return bool(_TOGETHER_RE.search(text, start, end) or _TRAILING_SHARE_RE.match(text, end))


def _own_list_end(view: "_TextView", marker: re.Match) -> int | None:
    """Where the list the eater opens ends; None when it is shared ("나는 친구랑 피자 1판 나눠 먹었어"). Another
    statement starts at a dish set apart as a topic ("나는 김밥 1줄, 떡볶이 2인분은 나눠 먹었어") or at other people
    with a count of their own ("나는 5개, 친구 둘이 7개 먹었어")."""
    text, begin, end = view.text, marker.end(), view.clause_end(marker.end())
    if not _eaten_together(text, marker.start(), end):
        return end
    breaks = [start for start, stop, _key in view.mentions if begin < start < end
              and _OWN_ENTRY_END_RE.search(text, begin, start) and _TOPIC_AFTER_RE.match(text, stop)]
    breaks += [m.start() for m in _OTHER_SUBJECT_RE.finditer(text, begin, end)
               if m["known"] and _QTY_RE.search(text, m.end(), end)]
    first = min([start for start, _stop, _key in view.mentions if start >= begin]
                + [m.start() for m in _QTY_RE.finditer(text, begin)], default=end)
    lead = text[begin:first]  # "내가 시킨 / 만든 만두 6개, …": who ordered or cooked, not who ate
    if _ORDER_VERB_RE.search(lead) or not _names_no_food(lead):
        return None
    return next((stop for stop in sorted(breaks) if _QTY_RE.search(text, begin, stop)
                 and not _eaten_together(text, marker.start(), stop)), None)


def _personal_target(view: _TextView, markers: list[re.Match], qty: re.Match) -> int | None:
    """The item whose ordered amount `qty` replaces, or None when `qty` is not the eater's own part.

    "피자 1판 시켜서 (나는) 2조각 먹었어" (unnamed) and "소주 2병 시켜서 나는 소주 3잔" (named again).
    """
    text, pos = view.text, qty.start()
    mine = _EATER_AFTER_QTY_RE.match(text, qty.end())
    says_me = mine is not None and re.search(r"[내제]가|[나저]\s*혼자", mine.group())  # not "형이 만두 5개 혼자 먹고"
    if _NOT_EATEN_QTY_RE.match(text, qty.end()) or (not says_me and (
            _anothers_count(view, markers, qty) or _only_cooked(view, qty.end()))):
        return None
    each = bool(_EACH_AFTER_RE.match(text, qty.end())) and (
        _share_divisor(view.source) != 1.0 or bool(_EACH_WORD_RE.search(text)) or _in_company(view))
    each = each or _counted_per_head(view, markers, qty)
    # "콜라 1캔이랑 2조각 피자": a quantity in front of the food the LLM read it for
    following = view.mention_at(re.compile(r"(?:씩|의|짜리|정도)?\s*").match(text, qty.end()).end())
    behind = any(view.quantity_after(n) and view.quantity_after(n).start() == pos for n in range(len(view.mentions)))
    if following is not None and not behind and view.owners.index(view.owners[following]) == following:
        item = view.items[view.owners[following]]
        if item.amount == float(qty["n"]) and _same_unit(item.unit, qty["unit"]):
            return view.owners[following] if each else None
    after_ate = max((m.end() for m in view.ate if m.end() <= pos), default=0)
    end = view.clause_end(qty.end())
    marker = next((m for m in reversed(markers) if after_ate <= m.end() <= pos), None)
    if marker is not None and qty.end() > (_own_list_end(view, marker) or 0):
        marker = None  # "나는 친구랑 피자 1판 나눠 먹었어"
    marker = mine or marker
    start = max([view.clause_start(pos)] + [m.end() for m in markers + view.uneaten if m.end() <= pos]
                + [m.end() for regex in (_ORDER_VERB_RE, _QTY_RE) for m in regex.finditer(text, 0, pos)])
    if marker is not None or _share_divisor(view.source) == 1.0:  # "내가 6개 굽고 4개 먹었어"; else the table may have had them
        start = max([start] + [m.end() for m in _COOKED_RE.finditer(text, 0, pos)])
    named =[n for n, mention in enumerate(view.mentions) if mention[0] >= start and mention[1] <= pos]
    prefix = _PER_HEAD_RE.sub(" ", text[start:pos])
    if mine:
        prefix = _REST_BEFORE_RE.sub("", prefix)  # "언니가 12개 먹고 남은 8개는 내가 먹었어"

    if named or not _names_no_food(prefix):
        if named:
            if not _names_no_food(text[view.mentions[named[-1]][1]:pos]):
                return None
            owner = view.owners[named[-1]]
        else:  # the head noun of an ordered dish: "비빔국수 3그릇 … 나는 국수 1그릇"
            words = _drop_chatter(_strip_context_words(re.sub(r"[^가-힣A-Za-z0-9\s]+", " ", prefix))).split()
            phrase = "".join(w for w in words if w not in _PLAIN_WORDS)
            matches = [i for i, item in enumerate(view.items) if _names_ordered_food(item.food_name, phrase)]
            if len(matches) != 1:
                return None
            owner = matches[0]
        if each:
            return owner
        ordered = [n for n, o in enumerate(view.owners) if o == owner and view.mentions[n][1] <= start]
        if marker is None or not ordered:
            return None
        if not _ORDER_CONTEXT_RE.search(text, 0, marker.start()):
            theirs = view.quantity_after(ordered[-1])  # "언니는 만두 5개, 나는 만두 8개", "만두 8개 구웠어 나는 만두 5개"
            if theirs is None or not (_anothers_count(view, markers, theirs) or _only_cooked(view, theirs.end())):
                return None
        since_order = text[view.mentions[ordered[-1]][1]:end]
        return None if _ONE_MORE_RE.search(since_order) or _MEAL_TIME_RE.search(since_order) else owner

    before = [n for n, mention in enumerate(view.mentions) if mention[1] <= pos]
    if not before:
        return None
    unit = qty["unit"].lower()
    fitting = {view.mentions[n][2] for n in before
               if unit in food_unit_overrides(view.items[view.owners[n]].food_name)
               or unit == (view.items[view.owners[n]].unit or "").strip().lower()}
    names = {view.mentions[n][2] for n in before}
    if len(names) > 1:
        names = fitting  # "피자 1판이랑 콜라 1병 시켜서 나는 2조각": the one sold by that unit
    if len(names) != 1:
        return None
    last = next(n for n in reversed(before) if view.mentions[n][2] in names)
    owner, named_end = view.owners[last], view.mentions[last][1]
    if _ONE_MORE_RE.search(text[named_end:end]):
        return None
    if each:
        return owner
    if (_OUT_OF_RE.search(text, named_end, pos) and _EATEN_OR_JOINED_RE.match(text, qty.end())
            and (marker is not None or _share_divisor(view.source) == 1.0)  # else what the whole table ate
            and not _OTHER_PERSON_RE.search(text, qty.end(), end)):
        return owner
    if marker is not None:
        return owner if fitting & names or _ORDER_CONTEXT_RE.search(text, 0, pos) else None
    if not _ATE_AFTER_RE.match(text, qty.end()):
        return None
    between = text[named_end:pos]
    orders = list(_ORDER_VERB_RE.finditer(between))
    if _TOGETHER_RE.search(between[orders[-1].end():] if orders else between):
        return None  # "케이크를 둘이서 1조각 먹었어"
    if orders or view.items[owner].amount is None:
        return owner
    if _share_divisor(view.source) == 1.0 and any(
            named_end <= plan.start() < pos and not (plan["keep"] or plan["skip"]) for plan in view.uneaten):
        return owner  # "연어 150g 먹으려다 100g만 먹었어"
    made = view.quantity_after(last)  # "교자 6개 구워서 4개 먹었어"
    return owner if (made is not None and _share_divisor(view.source) == 1.0 and not _QTY_RE.search(text, made.end(), pos)
                     and _only_cooked(view, made.end())) else None


def _settle(item: DietParseItem, how: str) -> DietParseItem:
    item = item.model_copy()
    item._settled = how
    return item


def _settle_llm_part(view: _TextView, markers: list[re.Match], index: int, item: DietParseItem) -> DietParseItem:
    """The eaten part only the LLM reports. `consumed_amount` and `consumed_fraction` describe the same
    part, so at most one of them is used; and a part the LLM worked out from the sharing phrase
    (nothing in the text states it) is left to the sharing rules, which know whose dish it is."""
    part = None
    if item._consumed is not None:
        amount, unit = item._consumed
        part = _normalize_llm_units(ParsedDietLog(items=[
            DietParseItem(food_name=item.food_name, amount=amount, unit=unit)])).items[0]
    people = _share_divisor(view.source)
    if people != 1.0 and part is not None:  # "내가 6개 구웠어": the LLM took the cook for the eater
        written = [qty for qty in _QTY_RE.finditer(view.text) if float(qty["n"]) == part.amount and _same_unit(qty["unit"], part.unit)]
        if written and all(_only_cooked(view, qty.end()) for qty in written):
            part = None
    if people != 1.0 and not view.states_own_part(index):
        if (part is not None and not view.writes(part.amount, part.unit)
                and not confirms_part(view, markers, index, part.amount, part.unit)):
            part = None
        if item._fraction is not None and any(
                abs(item._fraction - 1.0 / count) <= _EQUAL_SHARE_TOLERANCE
                for count in {people, *(count for _position, count, _meal in _share_phrases(view))}):
            item = item.model_copy()
            item._fraction = None
    if part is None:
        return item
    if item.amount == part.amount and _same_unit(item.unit, part.unit):
        # amount == consumed_amount: the whole order, unless the text counts a different order
        # ("만두 10개 중 4개" logged as 4개): then the eaten part is already in the amount
        ordered = view.ordered_quantity(index)
        already_eaten = (ordered is not None and view.writes(part.amount, part.unit)
                         and not (ordered[0] == part.amount and _same_unit(ordered[1], part.unit)))
        return _settle(item, "count") if already_eaten else item
    if item.amount is not None and not _not_more_than(item, part):
        return item
    return _settle(_rescale_to(item, part.amount, part.unit, of_order=True), "count")


def _is_the_part(item: DietParseItem, amount: float, unit: str, ordered: tuple[float, str] | None) -> bool:
    """The LLM already logged the eater's part (`amount` `unit`) of the order, in another measure: the same count
    ("1인분" for "1그릇"), or a weight it reports as eaten that is nearer to the part than to the whole order."""
    if ordered is None or ordered[0] <= amount or not _same_unit(ordered[1], unit) or _same_unit(item.unit, unit):
        return False
    weights = food_unit_overrides(item.food_name)
    if (item.unit or "").strip().lower() not in GRAM_LIKE_UNITS:
        return item.amount == amount and (any({item.unit, unit} <= units for units in _SAME_COUNT_UNITS) or (
            item.unit in weights and weights[item.unit] == weights.get(unit)))
    if item._consumed is None or item._consumed[0] != item.amount or not _same_unit(item._consumed[1], item.unit):
        return False
    if unit not in weights and serving_grams(item.food_name) is None:
        return False  # a generic weight is no evidence
    logged, part, whole = (_portion_grams(item.food_name, *measure) for measure in (
        (item.amount, item.unit), (amount, unit), ordered))
    return bool(logged and part and whole) and logged * logged <= part * whole


def _settle_shares(view: _TextView, markers: list[re.Match], own: set[int], items: list[DietParseItem]) -> None:
    """Mark the items that already are the eater's share by the text alone, so that they are not divided again: "점심에
    둘이서 만두 6개, 저녁에 혼자 만두 3개" logged as 3 and 3 or once as 6, "셋이서 3인분" logged as the 200 g of one. The share is
    every count of the food divided by the people who shared it there, without what other people had."""
    text, counts = view.text, [view.quantity_after(n) for n in range(len(view.mentions))]
    keys = [key for _start, _end, key in view.mentions]
    if _share_divisor(view.source) == 1.0 and len(set(keys)) == len(keys):
        return
    said = [view.items[owner].model_copy(update={
        "amount": float(qty["n"]) if qty else None, "unit": qty["unit"] if qty else None, "meal_type": meal})
        for owner, qty, meal in zip(view.owners, counts, view.meals)]  # one item for every mention
    people = _share_divisors(_TextView(said, view.source))
    for index, item in enumerate(items):
        spots = [n for n, owner in enumerate(view.owners) if owner == index
                 and not (counts[n] and _anothers_count(view, markers, counts[n]))]
        units = {counts[n]["unit"] if counts[n] and not _NOT_EATEN_QTY_RE.match(text, counts[n].end()) else None for n in spots}
        if (len(spots) == 1 and counts[spots[0]] is None and people.get(spots[0], 1.0) > 1.0 and item.amount is not None
                and abs(item.amount - 1.0 / people[spots[0]]) <= _EQUAL_SHARE_TOLERANCE
                and not view.writes(item.amount, item.unit) and not view.states_own_part(index)):
            items[index] = _settle(item, "count")  # "둘이서 피자 먹었어" logged as 0.5: only the sharing gives that number
        if len(units) != 1 or None in units or len({view.meals[n] for n in spots}) < len(spots):
            continue  # a mention without a count, or the order and a part of it at one meal
        parts = {n: 1.0 if index in own or _said_per_head(view, markers, counts[n]) else people.get(n, 1.0) for n in spots}
        amount, unit = sum(float(counts[n]["n"]) / count for n, count in parts.items()), units.pop()
        if len(spots) == 1 and parts[spots[0]] == 1.0:
            continue
        if (item.amount is not None and _same_unit(item.unit, unit) and abs(item.amount - amount) <= 0.01
                and keys.count(keys[spots[0]]) > 1):  # named once, the written count decides
            items[index] = _settle(item, "count")
        elif len(spots) == 1 and _is_the_part(item, amount, unit, view.ordered_quantity(index)):
            items[index] = _settle(_rescale_to(item, amount, unit, same_portion=True), "count")


def _rest_of_the_order(view: _TextView, rest: re.Match) -> tuple[int, float, str] | None:
    """(item, amount, unit) of "초밥 21개 시켜서 언니가 12개 먹고 나머지는 내가 먹었어": what the other counts leave.
    None unless every count since the order is of that one food, in its unit."""
    before = [n for n, mention in enumerate(view.mentions) if mention[1] <= rest.start()]
    if not before:
        return None
    first = view.owners.index(view.owners[before[-1]])
    ordered = view.quantity_after(first)
    if ordered is None or any(view.mentions[n][2] != view.mentions[first][2] for n in range(first, before[-1])):
        return None
    taken = list(_QTY_RE.finditer(view.text, ordered.end(), rest.start()))
    left = float(ordered["n"]) - sum(float(qty["n"]) for qty in taken)
    if not taken or left <= 0 or any(not _same_unit(qty["unit"], ordered["unit"])
                                     or _EACH_AFTER_RE.match(view.text, qty.end()) for qty in taken):
        return None
    return view.owners[first], left, "g" if ordered["unit"] == "그램" else ordered["unit"]


def _settle_personal_amounts(parsed: ParsedDietLog, user_text: str) -> ParsedDietLog:
    """Replace an ordered amount by the count the eater states, and mark the eater's own dishes, so
    that sharing and fractions are not applied on top. An item that already carries the eaten count
    is only marked. Runs before the literal-amount reconciliation and the nutrition lookup."""
    if not parsed.items:
        return parsed
    items = list(parsed.items)
    view = _TextView(parsed.items, user_text)
    text, mentions, owners = view.text, view.mentions, view.owners
    # "난 2장" may be the bread
    markers = [m for m in _EATER_RE.finditer(text) if not any(s < m.end() and m.start() < e for s, e, _ in mentions)]
    markers = [m for m in markers if m.group() != "혼자" or not (  # "형이 혼자 8개 먹고"
        (alone := _ALONE_SUBJECT_RE.search(text, 0, m.start())) and view.mention_at(alone.start()) is None)]

    cooked = _cooked_mentions(view)
    # "교자 10개 먹었는데 내가 교자 6개 구웠어" logged as 10 and 6: the cooked ones are no second portion
    twice = {owners[n] for n in cooked if any(owners[k] != owners[n] for k in _eaten_beside_cooked(view, n, cooked))}
    twice -= {owner for n, owner in enumerate(owners) if n not in cooked}
    if twice:
        return _settle_personal_amounts(
            ParsedDietLog(items=[item for index, item in enumerate(items) if index not in twice]), user_text)
    for n in cooked:  # ... or logged as the 6 alone
        made, item = view.quantity_after(n), items[owners[n]]
        whole = next((qty for k in _eaten_beside_cooked(view, n, cooked) if (qty := view.quantity_after(k))), None)
        if made and whole and item.amount == float(made["n"]) != float(whole["n"]) and _same_unit(item.unit, made["unit"]):
            items[owners[n]] = _restate_amount(item, float(whole["n"]), "g" if whole["unit"] == "그램" else whole["unit"])

    own = set()
    for m in markers:
        cook = _WHO_COOKED_RE.match(text, m.start())
        end = _own_list_end(view, m) if cook is None or view.mention_at(cook.end()) is not None else None
        if end is not None:
            own.update(owners[n] for n, (s, e, _) in enumerate(mentions)
                       if m.end() <= s and e <= end and owners[n] not in owners[:n] and n not in cooked)
    for m in [*re.finditer("혼자서?", text), *(m for m in markers if _EATER_AFTER_DISH_RE.match(text, m.start()))]:
        if _only_cooked(view, m.end()):
            continue  # "교자 10개 혼자 구워서 둘이서 먹었어"
        clause = view.clause_start(m.start())
        inside = [n for n, (s, e, _) in enumerate(mentions) if s >= clause and e <= m.start()]
        if inside and _names_no_food(text[mentions[inside[-1]][1]:m.start()]):
            own.add(owners[inside[-1]])

    portions: dict[int, list[tuple[float, str]]] = {}
    per_person: dict[int, int] = {}  # item -> where its last count per head ends
    last: tuple[int, re.Match] | None = None
    for qty in _QTY_RE.finditer(text):
        target = _personal_target(view, markers, qty)
        if target is None:
            if last is None or not _adds_to(view, last[1], qty):
                continue
            target = last[0]
        elif target in portions and (_TOTAL_BEFORE_RE.search(text, 0, qty.start()) or _put_aside(view, qty)):
            continue  # "각자 5개씩 합쳐서 15개": the sum, not one more count
        elif _said_per_head(view, markers, qty):
            per_person[target] = qty.end()
        elif target in per_person and not _MEAL_TIME_RE.search(text, per_person[target], qty.start()) and any(
                per_person[target] <= m.start() < qty.start() for m in markers):
            # "5조각씩 나눴는데 나는 3조각만": instead of the count per head, not on top
            del portions[target], per_person[target]
        portions.setdefault(target, []).append((float(qty["n"]), "g" if qty["unit"] == "그램" else qty["unit"]))
        last = target, qty
    for m in _REST_IS_MINE_RE.finditer(text):
        rest = _rest_of_the_order(view, m)
        if rest is not None and rest[0] not in portions:
            portions[rest[0]] = [rest[1:]]

    fractions = _text_fractions(view)
    if not fractions:
        _settle_shares(view, markers, own, items)
    dropped: set[int] = set()
    for target, eaten in portions.items():
        if items[target]._settled is not None:
            continue  # it already is all of what the eater had
        # an item the text names only once but the LLM listed twice: the order and the eaten part
        spare = [i for i, item in enumerate(items) if i not in owners
                 and _compact_name(item.food_name) == _compact_name(items[target].food_name)]
        if len(eaten) > 1 and not spare:
            if _CORRECTION_RE.search(text):
                eaten = eaten[-1:]  # "나는 2조각 아니 3조각"
            elif len({unit for _amount, unit in eaten}) == 1:
                eaten = [(sum(amount for amount, _unit in eaten), eaten[0][1])]  # one item for two meals
        for slot, (amount, unit) in zip([target] + spare, eaten):
            if (items[slot].amount, items[slot].unit) != (amount, unit):
                item = items[slot]
                if (not item._order_total and item.unit in {"g", "그램", "ml"} and unit == "인분"
                        and unit not in food_unit_overrides(item.food_name)):
                    # Older providers estimated grams for the eater. The generic serving size
                    # is not evidence of the actual weight, so preserve the personal macros.
                    items[slot] = _rescale_to(item, amount, unit, same_portion=True)
                elif _is_the_part(item, amount, unit, ordered := view.ordered_quantity(target)):
                    items[slot] = _rescale_to(item, amount, unit, same_portion=True)
                else:
                    if (item._order_total and ordered is not None and ordered[0] > amount
                            and _same_unit(ordered[1], unit) and not _same_unit(item.unit, unit)):
                        # the order is counted in the eaten unit ("3인분 … 난 1인분"): the LLM's macros
                        # are for that order, so no weight of a serving is needed
                        item = _rescale_to(item, ordered[0], unit, same_portion=True)
                    items[slot] = _rescale_to(item, amount, unit, of_order=True)
            items[slot] = _settle(items[slot], "count")
        dropped.update(spare[len(eaten) - 1:])

    for index, item in enumerate(items):
        if item._settled is None and confirms_part(view, markers, index, item.amount, item.unit):
            items[index] = item = _settle(item, "count")  # the LLM logged the part, not the order
        if item._settled is None and index not in fractions:
            items[index] = _settle_llm_part(view, markers, index, item)
        if index in own and items[index]._settled is None:
            items[index] = _settle(items[index], "own")
    return ParsedDietLog(items=[item for index, item in enumerate(items) if index not in dropped])


# ---------- who had the rest, who left some, what was never touched ----------
# Only for the parse without a model (`_deterministic_corrected_parse`). It is read before the foods are, because "나머지",
# "언니 약과" and "손 대고" would be logged as foods. Each rule says what the eater had in the words the later rules know
# ("내가 7개 먹었어") and leaves the text as it is when a count, a person or a dish is not clear.

_TOLD = r"(?:어요?|다|고|는데|지만|습니다|네요?|음|거든요?|지요?|죠)"  # no question, wish or guess
_HAD = rf"(?:(?:먹었|마셨|드셨){_TOLD}|(?:먹|마시|드시)고(?!\s*(?:싶|나서))|먹음|마심|드심)(?![가-힣])"
_LEFT_SOME = rf"(?:(?:남겼|버렸){_TOLD}|(?:남기|버리)고|남김|버림)(?![가-힣])"
_GAVE_SOME = rf"(?:(?:줬|드렸){_TOLD}|(?:주|드리)고|줌|드림)(?![가-힣])(?!\s*싶)"
_I = r"(?<![가-힣])(?:나는|난|내가|저는|제가|나|저)(?![가-힣])"
_NAME_WORD = r"[가-힣A-Za-z]+"
_ALL_OR_WHEN = rf"(?:(?:다|모두|전부|몽땅|싹|마저|혼자서?|오늘|이따가?|나중에|{_MEAL_WORD_RE.pattern})\s*)*"
_REST = (rf"(?<![가-힣])(?:나머진|(?:나머지|남은)(?:\s*(?:거|건|것|걸|게)(?![가-힣])|\s+(?P<again>{_NAME_WORD}?))??(?:는|은|를|을|도)?"
         rf"(?:\s*(?P<count>{_QTY_PLAIN})(?:은|는|을|를|도)?)?)(?![가-힣])")
_HAD_OR_LEFT = (rf"(?P<had>(?:먹다가?|마시다가?|{_HAD})\s*(?:{_I}\s*)?(?P<left>{_QTY_PLAIN})\s*(?:만|정도|쯤)?\s*(?:을|를|은|는)?\s*{_LEFT_SOME}"
                rf"|{_HAD})")
_MY_REST_RES = (  # "나머지는 내가 먹었어", "내가 나머지를 먹었어"; without a subject only behind what the eater gave away
    re.compile(rf"{_REST}\s*{_ALL_OR_WHEN}{_I}\s*(?P<when>{_ALL_OR_WHEN}){_HAD_OR_LEFT}", re.IGNORECASE),
    re.compile(rf"{_I}\s*{_ALL_OR_WHEN}{_REST}\s*(?P<when>{_ALL_OR_WHEN}){_HAD_OR_LEFT}", re.IGNORECASE),
    re.compile(rf"{_REST}\s*(?P<when>{_ALL_OR_WHEN}){_HAD_OR_LEFT}", re.IGNORECASE),
)
_KNOWN_SUBJECT = rf"{_PERSON}(?:은|는|이|가|께서|도)"
_NAMED_SUBJECT = r"(?!내가|제가|우리가|저희가|모두가|각자가|다같이|똑같이|[가-힣]*(?:명|끼리)이)[가-힣]{2,4}(?<![있없하되먹에로때])(?:이|가)"
_SOMEONE = rf"(?<![가-힣])(?:{_KNOWN_SUBJECT}|{_NAMED_SUBJECT})\s+(?:(?:혼자서?|먼저|벌써|이미|딱|겨우|무려)\s+)*"
_THEIR_PART = rf"(?:(?P<qty>{_QTY_PLAIN})|(?P<part>{_PART_WORD}))\s*(?:만|정도|쯤)?\s*(?:은|는|을|를)?\s*"
_TOOK_RES = (
    re.compile(  # "(약과는) 언니가 (약과) 5개 먹고", "언니가 약과 12개 중 5개 먹고", "언니가 5개, (나머지는)"
        rf"(?:(?<![가-힣A-Za-z])(?P<topic>{_NAME_WORD})(?:은|는)\s+)?{_SOMEONE}"
        rf"(?:(?P<food>{_NAME_WORD}(?:\s{_NAME_WORD})?)\s*(?:(?P<of>{_QTY_PLAIN})\s*중(?:에서?)?\s*)?)??"
        rf"{_THEIR_PART}(?:{_HAD}|(?=,|{_KNOWN_SUBJECT}\s|나머지))", re.IGNORECASE),
    re.compile(rf"(?:(?<![가-힣A-Za-z])(?P<food>{_NAME_WORD})\s*)?{_THEIR_PART}{_SOMEONE}(?:(?:다|모두|전부)\s*)?{_HAD}", re.IGNORECASE),
    re.compile(rf"(?:(?<![가-힣A-Za-z])(?P<food>{_NAME_WORD})\s*)?{_THEIR_PART}(?:{_PERSON}(?:한테|에게)?|[가-힣]{{2,4}}(?:한테|에게))\s*"
               rf"(?:(?:다|모두|전부)\s*)?(?P<gave>{_GAVE_SOME})", re.IGNORECASE),
    re.compile(rf"(?<![가-힣])(?:{_PERSON}|[가-힣]{{2,4}}?)(?:한테|에게)\s*(?:(?P<food>{_NAME_WORD})\s*)??{_THEIR_PART}(?P<gave>{_GAVE_SOME})", re.IGNORECASE),
)
_NOTHING_BETWEEN_RE = re.compile(r"[\s,.]*(?:(?:그리고|근데|그래서)\s*)?")
_THEIR_REST_RES = (
    re.compile(rf"{_REST}\s*{_SOMEONE}{_ALL_OR_WHEN}{_HAD}", re.IGNORECASE), re.compile(rf"{_SOMEONE}{_REST}\s*{_ALL_OR_WHEN}{_HAD}", re.IGNORECASE))
_REST_NAME_RE = re.compile(r"나머지|나머진|남은\s*(?:거|건|것|걸|게)")

_MINE = r"(?<![가-힣])(?:나는|난|내가|저는|제가|나만|저만|(?:내|제)\s*(?:거|것|꺼|몫)(?:은|는|이|에서)?)(?![가-힣])\s*(?:(?:[가-힣]+서|결국|그\s?중(?:에서?)?|중(?:에서?)?)\s+){0,2}"
_LEFT_COUNT = rf"(?P<left>{_QTY_PLAIN})\s*(?:만|정도|쯤)?\s*(?:을|를|은|는)?\s*(?P<verb>{_LEFT_SOME})"
_LEFT_OF_MY_PART_RE = re.compile(  # "나는 6개 받아서 2개 남겼어", "내 몫 6개 중 2개 남겼어"
    rf"{_MINE}(?:(?P<food>{_NAME_WORD})\s*)??(?P<got>{_QTY_PLAIN})(?:\s*(?:을|를|은|는|만)?\s*(?:(?:받|가져|챙|덜|담|집|얻)[가-힣]*(?:서|는데|고|지만)"
    rf"|중(?:에서?)?)|(?:이었|였)는데)\s*{_LEFT_COUNT}", re.IGNORECASE)
_I_LEFT_RE = re.compile(rf"{_MINE}(?:(?P<food>{_NAME_WORD})\s*)??{_LEFT_COUNT}", re.IGNORECASE)

_COUNTED_DISH = rf"(?!{_I}|{_KNOWN_SUBJECT}\s)(?:{_NAME_WORD}\s+)??{_NAME_WORD}\s*{_QTY_PLAIN}"
_THEIR_DISH_RE = re.compile(  # "언니는 약과 7개(랑 콜라 1캔) 먹고", "언니는 약과 7개, (나는 …)"
    rf"(?<![가-힣])(?:(?P<known>{_KNOWN_SUBJECT})|(?P<name>(?!(?:나|저|우리|저희|사실|원래|보통|이번|처음|마지막)(?:은|는|이|가))"
    rf"[가-힣]{{2,4}}(?<![있없하되먹에로때])(?<!에서)(?:은|는|이|가)))\s+(?P<list>{_COUNTED_DISH}(?:\s*(?:이?랑|하고|과|와|,)\s*{_COUNTED_DISH})*)"
    rf"\s*(?:만|정도|쯤|을|를)?\s*(?:(?:다|모두|전부)\s*)?(?:{_HAD}|[,\s]\s*(?={_I}|{_KNOWN_SUBJECT}\s))", re.IGNORECASE)
_LISTED_DISH_RE = re.compile(rf"(?P<food>{_NAME_WORD}(?:\s+{_NAME_WORD})?)\s*(?P<qty>{_QTY_PLAIN})", re.IGNORECASE)
_MY_UNNAMED_COUNT_RE = re.compile(rf"\s*(?:나는|난|내가|저는|제가|나도|저도)\s+(?={_QTY_PLAIN})", re.IGNORECASE)

# "내일 먹으려고", "손도 안 대고", "뜯지도 않고", "그대로" and then put away. Plain storing without such words: `_without_stored`.
_UNTOUCHED_RE = re.compile(
    r"(?:(?<![가-힣])(?:먹으|마시)려고|(?<![가-힣])그대로|(?<![가-힣])(?:손|입|뚜껑|포장|봉지)도\s*안\s*(?:대고|댄\s*채로?|열고|뜯고|따고|까고)"
    r"|(?<![가-힣])(?:뜯|따|까|열|건드리|손대|개봉하)지도?\s*(?:않고|않은\s*채로?)|(?<![가-힣])안\s*(?:뜯고|따고|까고|열고|건드리고))\s+"
    rf"(?:{_IN_CLAUSE}){{0,4}}?(?P<verb>{_STOWED})")
_BEFORE_UNTOUCHED_RE = re.compile(  # between the dish and those words: "(콜라) 1캔은 (내일 아침에)", "(약과) 12개 사서 "
    rf"\s*(?P<qty>{_QTY_PLAIN})?\s*(?:은|는|을|를|도)?\s+(?:(?:사서|사와서|사왔는데|샀는데|시켜서|시켰는데)\s+)?(?:{_IN_CLAUSE}){{0,3}}", re.IGNORECASE)
_COUNT_UNTOUCHED_RE = re.compile(rf"(?P<qty>{_QTY_PLAIN})(?:은|는)\s+(?:{_IN_CLAUSE}){{0,3}}$", re.IGNORECASE)
_WITH_GAP_RE = re.compile(rf"\s*(?:{_QTY_PLAIN})?(?:이?랑|과|와)\s+", re.IGNORECASE)


def _count_of(quantity: str) -> float:
    return float(re.match(r"[\d.]+", quantity.strip())[0])


def _part_value(part: str) -> float:
    """"1/4", "4분의 1", "절반"."""
    numbers = [int(number) for number in re.findall(r"\d+", part)] or [1, 2]
    a, b = reversed(numbers) if "분" in part else numbers
    return a / b if b else 0.0


def _i_ate(food: str, amount: float, unit: str, verb: str, when: str = "") -> str:
    return " ".join(filter(None, ["내가", when.strip(), food, f"{_fmt_number(amount)}{unit}", "먹고" if verb.endswith("고") else "먹었어"]))


_COUNTED_COMPANY_RE = re.compile(rf"(?P<who>(?:{_OTHER_PERSON_RE.pattern})(?:님)?(?:들)?\s*)(?P<n>[둘셋넷])(?=이랑(?![가-힣]))")


def _restate_roles(user_text: str) -> str:
    """The log with the eater's own part in place of the parts of the others, the leftovers and what was put away untouched.
    A log with a spoken correction is left to the rules for those, which need its own words."""
    said = _normalize_number_words(_COUNTED_COMPANY_RE.sub(  # "친구 둘이랑" are two people, not "친구 2개"
        lambda m: f"{m['who']}{_fmt_number(_KOREAN_NUMBERS[m['n']])}명", user_text or ""))
    if _RETRACTION_RE.search(said) or _CORRECTION_RE.search(said):
        # "콜라 1캔은 냉장고에 넣고 약과 5개 아니 3개 먹었어": a count said right after a count takes back nothing about the storing
        plain = _RETRACTED_RES[0].sub("", said)
        if _RETRACTION_RE.search(plain) or _CORRECTION_RE.search(plain) or (now := _without_stored(plain)) == plain:
            return user_text
        return now
    now = said
    for restate in (_restate_rest, _restate_leftover, _without_others_dishes, _without_untouched, _without_stored):
        now = restate(now)
    return user_text if now == said else now


def _dish_names(text: str) -> list[str]:
    """The foods of `text` without somebody in front ("언니가 약과") and without words for the rest."""
    names = [re.sub(rf"^{_SOMEONE}", "", item.food_name) for item in _deterministic_diet_parse(text).items]
    return [name for name in names if name and not _REST_NAME_RE.search(name) and not _OTHER_PERSON_RE.search(name)]


def _restate_rest(text: str) -> str:
    """"약과 12개 시켜서 언니가 5개 먹고 내가 나머지 먹었어" -> "약과 12개 시켜서 내가 7개 먹었어"; what somebody else had of the rest goes."""
    if not _REST_NAME_RE.search(text) and "남은" not in text:
        return text
    names = _dish_names(text)
    for regex in _MY_REST_RES:
        for rest in regex.finditer(text):
            if (now := _my_rest(text, rest, names, only_given=regex is _MY_REST_RES[-1])) is not None:
                return now
    for regex in _THEIR_REST_RES:
        for rest in regex.finditer(text):
            before = text[:rest.start()]
            if re.search(rf"{_I}\s*(?:{_NAME_WORD}\s*)?{_QTY_PLAIN}", before) or (
                    not _OTHER_PERSON_RE.search(before) and any(_ATE_AFTER_RE.match(before, qty.end()) for qty in _QTY_RE.finditer(before))):
                return before + text[rest.end():]
    return text


def _my_rest(text: str, rest: re.Match, names: list[str], only_given: bool) -> str | None:
    """`text` with the count that the others left to the eater. None unless every count between the one order and the rest is
    somebody else's, all in the unit of the order."""
    bodies, stop, run = _food_bodies(names), rest.start(), []
    took = {}
    for regex in _TOOK_RES:
        for m in regex.finditer(text, 0, rest.start()):
            took.setdefault(m.start("qty") if m["qty"] else m.start("part"), m)
    for _at, m in sorted(took.items(), reverse=True):
        said = m.groupdict()
        food, start = _compact_name(said.get("food") or ""), m.start()
        if food and food not in bodies:
            if said["food"] and m.start("food") == m.start():
                food, start = "", m.start("qty") if m["qty"] else m.start("part")  # "시켜서 5개는 언니가 …"
            else:
                return None
        topic = _compact_name(said.get("topic") or "")
        if topic and topic not in bodies:
            return None
        if m.end() > stop or not _NOTHING_BETWEEN_RE.fullmatch(text, m.end(), stop):
            break
        run.append((m, food or topic))
        stop = start
    if not run or only_given and not all(m.groupdict().get("gave") for m, _food in run):
        return None
    dishes = {food for _m, food in run if food} | ({_compact_name(rest["again"])} if rest["again"] else set())
    units = {_unit_of(m["qty"]) for m, _food in run if m["qty"]}
    counted = [(qty.group(), key) for qty, key in _counted_foods(text, bodies) if qty.end() <= stop]
    counted += [(m["of"], food) for m, food in run if m.groupdict().get("of")]
    orders = [(qty, key) for qty, key in counted if key and dishes <= {key} and units <= {_unit_of(qty)}]
    if len(orders) != 1:
        return None
    (order, key), whole = orders[0], _count_of(orders[0][0])
    left = whole - sum(_count_of(m["qty"]) if m["qty"] else _part_value(m["part"]) * whole for m, _food in run)
    if rest["count"] and (_unit_of(rest["count"]) != _unit_of(order) or abs(_count_of(rest["count"]) - left) > 0.01):
        return None
    if rest["left"]:
        if _unit_of(rest["left"]) != _unit_of(order):
            return None
        left -= _count_of(rest["left"])
    if left < 0.001:
        return None
    unit = re.sub(r"^[\d.\s]+", "", order)
    name = next(name for name in names if _compact_name(name) == key)
    named = name if len({food for _qty, food in counted}) > 1 or any(m.groupdict().get("of") for m, _food in run) else ""
    when = " ".join(_MEAL_WORD_RE.findall(rest["when"]))
    return f"{text[:stop]} {_i_ate(named, left, unit, rest['had'], when)}{text[rest.end():]}"


def _restate_leftover(text: str) -> str:
    """"셋이서 약과 12개 나눴고 나는 1개 남겼어" -> "… 나는 3개 먹었어": the eater left it of their own part. "2개 남겼어" without an
    eater stays what the whole table left."""
    if part := _LEFT_OF_MY_PART_RE.search(text):
        got, left = part["got"], part["left"]
        if _unit_of(got) == _unit_of(left) and _count_of(got) > _count_of(left):
            eaten = _i_ate(part["food"] or "", _count_of(got) - _count_of(left), re.sub(r"^[\d.\s]+", "", got), part["verb"])
            return f"{text[:part.start()]}{eaten}{text[part.end():]}"
        return text
    mine = _I_LEFT_RE.search(text)
    people = _share_divisor(text)
    if mine is None or people == 1.0 and not _EACH_WORD_RE.search(text) and not _TOGETHER_RE.search(text):
        return text
    counted = [(qty, key) for qty, key in _counted_foods(text, _food_bodies(_dish_names(text)))
               if qty.end() <= mine.start() and _unit_of(qty.group()) == _unit_of(mine["left"])]
    if mine["food"]:
        counted = [(qty, key) for qty, key in counted if key == _compact_name(mine["food"])]
    each = [qty for qty, _key in counted if _EACH_AFTER_RE.match(text, qty.end())]
    orders = [qty for qty, _key in counted if qty not in each]
    if len(each) > 1 or len(orders) > 1 or not counted:
        return text
    if each:
        part = _count_of(each[0].group())
    else:
        shares = list(_SHARE_RE.finditer(text, 0, mine.start()))
        if (people == 1.0 or not shares or len({_share_divisor(share.group()) for share in shares}) > 1
                or _ATE_RE.search(text, shares[0].end(), max(shares[0].end(), orders[0].start()))):
            return text  # "둘이서 피자 먹고 약과 6개 사서 나는 2개 남겼어"
        part = _count_of(orders[0].group()) / people
    left = _count_of(mine["left"])
    if part - left < 0.001:
        return text
    before = text[:mine.start()]
    if each and orders:  # "약과 12개 6개씩 나눴는데": the order is enough, its parts are said now
        before = before[:each[0].start()] + before[_EACH_AFTER_RE.match(text, each[0].end()).end():]
    unit = re.sub(r"^[\d.\s]+", "", mine["left"])
    return f"{before}{_i_ate(mine['food'] or '', part - left, unit, mine['verb'])}{text[mine.end():]}"


def _without_others_dishes(text: str) -> str:
    """"언니는 약과 7개 먹고 나는 약과 5개 먹었어" -> "나는 약과 5개 먹었어". Any name that is no word for a person counts only next to
    the eater's own count of that dish. A log that is only about somebody else stays as it is."""
    out, end = [], 0
    for theirs in _THEIR_DISH_RE.finditer(text):
        before, after = "".join([*out, text[end:theirs.start()]]), text[theirs.end():]
        dishes = [(dish["food"], dish["qty"]) for dish in _LISTED_DISH_RE.finditer(theirs["list"])]
        first, name = [food.split()[0] for food, _qty in dishes if " " in food], theirs["name"]
        if (_MEAL_WORD_RE.search(theirs["list"]) or re.match(r"\s*(?:남[긴은]|나머지|\?)", after) or not _ATE_RE.search(before + after)
                # "친구가 사준 만두 5개 먹었어": the eater had those
                or any((ord(word[-1]) - 0xAC00) % 28 in (4, 8) and word not in _PARTICLE_PROTECTED_WORDS for word in first)):
            continue
        food, qty = dishes[0]
        body = r"\s*".join(map(re.escape, _compact_name(food)))
        mine = any(_unit_of(m["qty"]) == _unit_of(qty) for m in re.finditer(
            rf"(?<![가-힣])(?:나는|난|내가|저는|제가|나도|저도)\s+(?:{body}\s*)?(?P<qty>{_QTY_PLAIN})", f"{before} {after}", re.IGNORECASE))
        if name and (not mine or len(dishes) > 1 or _MEAL_TIME_RE.search(name) or _is_known_food(name[:-1]) or _names_no_food(name)):
            continue
        ordered = re.search(body, before, re.IGNORECASE) and _ORDER_CONTEXT_RE.search(before)
        if ordered and not mine:
            continue  # a part of the order: what is left is not said to be the eater's
        unnamed, count = _MY_UNNAMED_COUNT_RE.match(after), _QTY_RE.search(after)
        if count and _names_no_food(after[:count.start()]) and not re.search(body, before, re.IGNORECASE):
            # "언니는 약과 7개 먹고 나는 5개 먹었어": the dish is only named with the count that goes, so it has to go on
            unit, behind = _unit_of(count.group()), after[count.end():].split()[:1]
            if (unnamed is None or len(dishes) > 1 or unit != _unit_of(qty) and unit not in food_unit_overrides(food)
                    or behind and not _ATE_RE.match(behind[0]) and not _names_no_food(behind[0])):
                continue  # whose count, or a count of what ("나는 2조각 피자")
        else:
            unnamed = None
        out += [text[end:theirs.start()], f"{unnamed.group()}{food} " if unnamed else ""]
        end = theirs.end() + (unnamed.end() if unnamed else 0)
    return "".join([*out, text[end:]])


def _without_untouched(text: str) -> str:
    """"콜라 1캔은 내일 마시려고 냉장고에 넣었어" is no intake. It stays when the log may tell that it was eaten after all."""
    for kept in reversed(list(_UNTOUCHED_RE.finditer(text))):
        # Negating a stored food can keep it out of the intake parser altogether. Look
        # for its name in the preceding clause, before "untouched", so it is removed
        # with the count instead of being left behind as a new default portion.
        view = _TextView(_deterministic_diet_parse(text[:kept.start()].rstrip()).items, text)
        if view.text != text:  # the places below are places in `text`
            return text
        n = max((n for n, mention in enumerate(view.mentions) if mention[1] <= kept.start()), default=None)
        gap = _BEFORE_UNTOUCHED_RE.fullmatch(text, view.mentions[n][1], kept.start()) if n is not None else None
        if gap:
            start = view.mentions[n][0]
            again = [k for k, mention in enumerate(view.mentions) if k != n and mention[2] == view.mentions[n][2]]
            if again and not gap["qty"]:
                continue  # "콜라 2캔 사서 … 콜라는 그대로 뒀어": how many
            while n > 0 and _WITH_GAP_RE.fullmatch(text, view.mentions[n - 1][1], start):
                n -= 1
                start = view.mentions[n][0]
        elif count := _COUNT_UNTOUCHED_RE.search(text, max(0, kept.start() - 60), kept.start()):
            start = count.start()
        else:
            continue
        end, last = kept.end(), kept.end()
        eaten = kept["verb"].endswith("다가")
        for ate in _ATE_RE.finditer(text, end):
            between = text[last:ate.start()]
            if _names_no_food(between) and not (_QTY_RE.search(between) and _QTY_RE.search(text, 0, start)):
                eaten = True  # "… 넣었는데 저녁에 마셨어"
            last = ate.end()
        if not eaten:
            text = f"{text[:start]} {text[end:]}"
    return text


# "콜라 1캔은 냉장고에 넣었어", "교자 12개 사서 얼렸어": where the food is, not that it was eaten. Read word by word from the storing verb to
# the dish it is about, on either side of the place. Any word on the way that may tell of eating or of a part of the dish ("마시고",
# "따서", "절반은", "먹다 남은") leaves the log as it is.
_STORE_PLACE_RE = re.compile(
    r"(?:[가-힣]{0,4}(?:냉장고|냉동고|냉장실|냉동실|냉장칸|냉동칸)|찬장|팬트리|반찬통|밀폐용기|보관용기|상온|실온)(?:안|속)?(?P<to>에(?:다가?)?|으?로)?")
_INSIDE_RE = re.compile(r"(?:안|속|위|칸|구석|한쪽)(?:쪽)?(?:에(?:다가?)?|으?로)")
_STORED_RE = re.compile(rf"(?<![가-힣A-Za-z])(?:집어|밀어|쑤셔)?(?!챙|싸|쌌){_STOWED}")
_STORED_ANYWHERE_RE = re.compile(r"얼|냉동|냉장|보관|상온|실온")  # verbs that need no place
_STORING_LEADS_ON_RE = re.compile(r"(?:(?<![었았였렸겼웠했놨뒀])어|[아려겨워해]|서|다가)$")  # "얼려서 (먹었어)", not "얼렸어"
_NOT_STORED_YET_RE = re.compile(r"(?:면|야|야지|야겠[가-힣]*|(?<!니)까)$")
_LOG_WORD_RE = re.compile(rf"(?:{_QTY_PLAIN}{_UNIT_END}|\d+\.\d+|[^\s,.!?~;()])+", re.IGNORECASE)
_WORD_COUNT_RE = re.compile(rf"{_QTY_PLAIN}|(?<![\d.])\d+(?:\.\d+)?$", re.IGNORECASE)
_EATING_WORD_RE = re.compile(  # the whole word: not 나눠먹는치즈, 마시멜로
    r"(?:[가-힣]{1,3}[어아여려워와]|다|잘|또|더)?(?:먹(?:[었엇][가-힣]{0,5}|[음고어은는던다자지]|어서|어요|고서|고는|는데|다가|자마자|으며|으면서|습니다)"
    r"|마(?:셨[가-힣]{0,5}|[신심셔]|셔서|셔요|시(?:[고며는던다자지]|고는|는데|다가|면서|자마자)))|드(?:셨[가-힣]{0,4}|심)|섭취[가-힣]{0,4}")
_EATEN_BEFORE_NOUN_RE = re.compile(r".*(?:먹[은는던다]|먹다가|마(?:신|시는|시던|시다|시다가))")  # "먹다 (남은 피자)", "마시던 (콜라)"
_FOR_LATER_RE = re.compile(r"(?:먹으|마시)려고?|(?:먹을|마실)(?:려고?)?|먹게|마시게|(?:내일|모레|이따가?|나중에?|다음날)[가-힣]{0,2}"
                           r"|(?:아침|점심|저녁|간식|야식|비상)용(?:으로)?")
_PART_OF_IT_RE = re.compile(r"(?:절반|반|반쯤|일부|조금|약간|나머지|나머진|몇|중|중에|중에서|빼고|말고|[거건것걸])(?:은|는|을|를|만|도)?")
_ACTED = r"(?:하고|해서?|했[가-힣]*|함)"
_GOT_WORD_RE = re.compile(  # bought, brought, cooked: the dish stands before it
    rf"사|사서|사고|사다가?|사와서?|사왔[가-힣]*|샀[가-힣]*|와서|왔[가-힣]*|시켜서?|시켰[가-힣]*|시키고|(?:주문|구매|구입|포장|배달|소분|손질|해동){_ACTED}"
    rf"|받(?:아서?|고|았[가-힣]*)|얻(?:어서?|었[가-힣]*)|가져(?:와서?|왔[가-힣]*)|씻(?:어서?|고|었[가-힣]*)|나눠서?|{_COOKED}")
_WENT_RE = re.compile(r"가서|들러서|들렀다가|갔다가|갔는데|다녀와서")  # "마트 가서"
_JOINING_RE = re.compile(
    r"(?:이?랑|(?<!운동)(?<!주문)(?<!포장)(?<!요리)(?<!조리)(?<!준비)(?<!정리)(?<!샤워)(?<!청소)(?<!퇴근)(?<!공부)하고|(?<![약한유사모다정강])과|(?<!사)와)$")
_HOLDS_THE_FRIDGE = frozenset({"회사", "집", "우리집", "사무실", "학교", "기숙사", "탕비실", "공용", "본가", "숙소", "김치"})  # "김치 냉장고에"
_STORING_ASIDE_RE = re.compile(
    rf"{_MEAL_WORD_RE.pattern}|\d{{1,2}}시[가-힣]{{0,3}}|\d+\s*(?:시간|분|일)[가-힣]{{0,3}}|(?:집|회사|학교|사무실|숙소|본가)에|[가-힣]+에서"
    r"|전부|모두|몽땅|싹|통째로|그대로|바로|곧바로|곧장|일단|우선|얼른|잠깐|잠시|따로|잔뜩|가득|아직|저[는도]|나[는도]|[그이]거|[그이]건|[그이]걸|그것"
    r"|(?:오전|오후|밤|새벽|주말|다음날)에?|[가-힣]*(?:하게|럽게|갑게|겁게|있게|르게|늦게)")
# "꺼내 (마셨어)", "시원하게 (마셨어)": no food, but the parser would log them as one
_TAKEN_OUT_RE = re.compile(r"(?:꺼[내냈낸]|녹[여였])[가-힣]*|[가-힣]*(?:하게|럽게|갑게|겁게|있게|르게)")
# Who was there and what came before the eating: no dish, whatever the noun is. Not a bare 전, which is a dish ("김치 전 먹었어").
_THEN_WORD_RE = re.compile(r"(?:직?후|뒤|다음|때)(?:에는?|엔)?|직?전(?:에는?|엔)")
_THEN_AT_END_RE = re.compile(rf"[가-힣]*(?:{_THEN_WORD_RE.pattern})")
_BESIDE_RE = re.compile(rf"함께|(?:단?둘|셋|넷|(?:\d+|[가-힣]{{1,2}})?명)이서?|[두세네]|{_THEN_AT_END_RE.pattern}")
_COMPANION_RE = re.compile(rf"(?:{_PERSON}|\d+명)(?:이?랑|하고|과|와)")
_BARE_PERSON_RE = re.compile(rf"{_PERSON}(?<![이가은는])")  # "친구 (지호랑)", "친구 (집에서)"
_NO_DISH_PLACES = _HOLDS_THE_FRIDGE - {"김치"}  # "회사 (동료랑)"
_SPLIT_RE = re.compile(r"나눠|나누|노나|반띵|반씩|[둘셋넷]이|\d명|명이")  # tells how much of it: "친구랑 나눠", "친구 둘이랑"
_FULL_WORDS = frozenset({"잘", "배부르게", "배불리", "든든하게", "든든히"})


class _LogWord:
    """A word of the log for `_without_stored`: its span, what it is, and the sentence end or comma behind it."""

    def __init__(self, text: str, word: re.Match, following: int):
        self.start, self.end, self.text = word.start(), word.end(), word.group()
        behind = text[self.end:following]
        self.stop, self.comma = bool(re.search(r"[.!?~;\n()]", behind)), "," in behind
        self.count = _WORD_COUNT_RE.search(self.text)
        self.kind = self._kind()

    def _kind(self) -> str:
        said = self.text
        if self.count:
            return "name" if self.count.start() else "count"  # "교자12개"
        if said in ("안", "못"):
            return "not"
        if place := _STORE_PLACE_RE.fullmatch(said):
            return "place" if place["to"] else "name"  # "냉장고 모양 쿠키"
        for kind, regex in (("ate", _EATING_WORD_RE), ("later", _FOR_LATER_RE), ("part", _PART_OF_IT_RE), ("got", _GOT_WORD_RE),
                            ("went", _WENT_RE), ("aside", _STORING_ASIDE_RE)):
            if regex.fullmatch(said):
                return kind
        if said in _CHATTER_WORDS:
            return "aside"
        if said in ("그리고", "및", "랑", "이랑", "하고"):
            return "and"
        if re.search(rf"{_DEED}$", said) and not said.endswith("표고") and not _JOINING_RE.search(said):
            return "deed"
        return "name"

    @property
    def joins(self) -> bool:
        return bool(_JOINING_RE.search(self.text))

    @property
    def topic(self) -> bool:
        return self.text.endswith(("은", "는")) and self.text not in _PARTICLE_PROTECTED_WORDS

    @property
    def name(self) -> str:
        said = _JOINING_RE.sub("", self.text[:self.count.start()] if self.count else self.text)
        return re.sub(r"(?<=[가-힣]{2})만$", "", _strip_particles(said))


def _log_words(text: str) -> list[_LogWord]:
    words = list(_LOG_WORD_RE.finditer(text))
    return [_LogWord(text, word, following.start() if following else len(text)) for word, following in zip(words, [*words[1:], None])]


def _without_stored(text: str) -> str:
    """"약과 5개 먹고 콜라 1캔은 냉장고에 넣었어" -> "약과 5개 먹고". What was eaten after all stays, without the words for taking it out."""
    limit = len(text)
    while _STORED_RE.search(text, 0, limit):
        words, verbs = _log_words(text), []
        for n, word in enumerate(words):
            if word.start < limit and (not verbs or word.start >= verbs[-1][1].end()) and (verb := _STORED_RE.match(text, word.start)):
                verbs.append((n, verb))
        if not verbs:
            break
        n, verb = verbs[-1]
        limit = verb.start()
        stored = _stored_dishes(text, words, n, verb)
        if stored is None:
            continue
        first, named_from, last, dishes = stored
        fate, until, taken_out = _fate_of_the_stored(text, words, verb)
        if fate == "counted" and (len(dishes) > 1 or any(word.kind == "name" for word in words[:first])):
            unit = next(_unit_of(word.count.group()) for word in words if word.count and word.start >= verb.end())
            units = {_unit_of(count) for _dish, count in dishes if count}
            if unit not in units and any(word.count and _unit_of(word.count.group()) == unit for word in words[:first]):
                fate = "stored"  # "교자 12개 시켜서 콜라 1캔은 냉장고에 넣고 5개 먹었어": of the 교자
            elif len(dishes) > 1 or units != {unit} or dishes[0][0] in _compact_name(text[:words[first].start]):
                continue  # a count of which dish
        if fate in ("eaten", "counted"):
            side = None  # "콜라 냉장고에 넣고 지호랑 마셨어" -> "지호랑 콜라 마셨어", not a "콜라 지호"
            if fate == "counted" or not any(count for _dish, count in dishes):
                side = next((word for word in words if word.start >= verb.end() and word not in taken_out and (
                    word.kind == "ate" or word.kind == "name" and word.joins and not word.count)), None)
                side = side if side is not None and side.kind == "name" else None
            for word in sorted([*taken_out, *([side] if side else [])], key=lambda w: -w.start):
                text = f"{text[:word.start]}{text[word.end:].lstrip()}"
            dish = text[words[named_from].start:words[last].end]
            if fate == "counted":  # "콜라 2캔 냉장고에 넣고 1캔 마셨어" -> "콜라 1캔 마셨어"
                dish = " ".join(word.name for word in words[named_from:last + 1] if word.kind == "name")
            dish = f"{side.text} {dish}" if side else dish
            text, limit = f"{text[:words[first].start]}{dish} {text[verb.end():].lstrip()}", words[first].start
        elif fate == "stored":
            begin = _storing_begins(words, first)
            before = text[:words[begin].start]
            for start, end in reversed(_ordered_and_stored(words, begin, dishes)):
                before = f"{before[:start]} {before[end:]}"
            text, limit = f"{before} {text[until:]}", len(before)
    return text


def _stored_dishes(text: str, words: list[_LogWord], n: int, verb: re.Match) -> tuple[int, int, int, list[tuple[str, str]]] | None:
    """What the storing verb at word `n` is about: the word where its clause begins, the first and the last word of the dishes, and the
    dishes with their counts. None when the text names no dish there or when it may have been eaten, or only a part of it stored."""
    if _NOT_STORED_YET_RE.search(verb.group()) or n and words[n - 1].kind == "not":
        return None  # "냉장고에 안 넣었어"
    place = inside = None
    for k in range(n - 1, max(-1, n - 14), -1):
        word = words[k]
        if word.stop or word.kind in ("ate", "got", "went", "deed", "part", "not"):
            break
        found = _STORE_PLACE_RE.fullmatch(word.text)
        if found and (found["to"] or k == n - 1 or inside == k + 1):
            place = k
            break
        inside = k if _INSIDE_RE.fullmatch(word.text) else None
    if place is None and not _STORED_ANYWHERE_RE.match(verb.group()):
        return None
    begin = n if place is None else (inside if inside == place + 1 else place) + 1
    frame = words[begin:n]
    if any(word.kind == "name" for word in frame):  # "냉장고에 콜라 1캔 넣었어"
        if re.fullmatch("있[는던]|남아있[는던]", frame[0].text) or frame[0].text == "남은" and _COOKED_RE.search(text, verb.end()):
            return None  # "냉장고에 있던 두부 넣고 찌개 끓여 먹었어": put into the stew
        first, dishes = place, _dishes_of(frame)
        while first and words[first - 1].text in _HOLDS_THE_FRIDGE and not words[first - 1].stop:
            first -= 1
        return (first, begin, n - 1, dishes) if dishes else None
    counted = any(word.kind == "count" for word in frame)

    k = (n if place is None else place) - 1
    while k >= 0:  # "(교자 12개) 사서 내일 먹으려고 회사 (냉장고에)"
        word = words[k]
        if word.kind == "got" and not counted:
            k -= 1
        elif word.stop:
            return None
        elif word.kind in ("aside", "later", "place") or word.text in _HOLDS_THE_FRIDGE or re.fullmatch("(?:담아|넣어)서?", word.text):
            k -= 1
        else:
            break
    if k < 0 or words[k].kind not in ("name", "count"):
        return None
    last, topic, named, has_count = k, words[k].topic, False, False
    first = None  # the first word of the dishes that are complete
    while k >= 0:
        word = words[k]
        if k < last and word.stop:
            break
        if word.kind == "part" or word.kind == "not":
            return None  # "콜라 2캔 중 1캔은"
        if word.kind == "and" and named:
            first, named, has_count = k + 1, False, False
        elif word.kind in ("name", "count"):
            apart = k < last and named and (word.joins or word.comma or word.kind == "count" and k > 0 and words[k - 1].kind == "name"
                                            and not words[k - 1].joins and not words[k - 1].comma)
            if apart:
                if topic and not word.joins:
                    break  # "김밥 1줄, 콜라는 냉장고에 넣었어"
                named = has_count = False
            if word.kind == "count" and has_count and named:
                break  # but "(콜라) 1.5L 1병"
            named, has_count = named or word.kind == "name", has_count or bool(word.count)
            first = k if named else first
        elif word.kind != "aside" or named:
            break
        k -= 1
    if first is None or first and not words[first - 1].stop and _EATEN_BEFORE_NOUN_RE.fullmatch(words[first - 1].text):
        return None  # "먹다 남은 피자"
    dishes = _dishes_of(words[first:last + 1])
    if not dishes or counted and (len(dishes) > 1 or dishes[0][1]):
        return None  # "교자 12개는 냉장고에 7개 넣었어"
    return first, first, last, dishes


def _dishes_of(words: list[_LogWord]) -> list[tuple[str, str]]:
    """The compact names in `words`, each with its count ("" for none)."""
    dishes, name, count = [], "", ""
    for k, word in enumerate(words):
        if word.kind in ("name", "count"):
            if word.kind == "name" and name and count:
                dishes, name, count = [*dishes, (name, count)], "", ""
            name += _compact_name(word.name) if word.kind == "name" and word.text != "남은" else ""
            count = _compact_name(word.count.group()) if word.count else count
        if word.kind == "and" or word.joins or word.comma or k == len(words) - 1:
            dishes, name, count = [*dishes, (name, count)] if name else dishes, "", ""
    return dishes


def _fate_of_the_stored(text: str, words: list[_LogWord], verb: re.Match) -> tuple[str, int, list[_LogWord]]:
    """What the text behind the storing tells of the dish: "eaten", "counted" (a count of it was eaten), "stored", or "open" when other
    food stands in between and the log is best left as it is; where the storing ends, with a "안 마셨어" or "동생이 마셨어" about the
    same dish; the words for taking it out."""
    refusals = [m for m in _UNEATEN_RE.finditer(text, verb.end()) if not m["keep"] and not m["skip"]]
    until, clause, other, over = verb.end(), [], "", False
    leads_on = bool(_STORING_LEADS_ON_RE.search(verb.group()))
    for n, word in enumerate(words):
        if word.start < verb.end():
            over = word.start >= verb.start() and word.stop
            continue
        refusal = next((m for m in refusals if m.start() <= word.start < m.end()), None)
        before_noun = word.kind == "ate" and _EATEN_BEFORE_NOUN_RE.fullmatch(word.text)
        then = before_noun and not word.stop and n + 1 < len(words) and _THEN_WORD_RE.fullmatch(words[n + 1].text)
        if refusal:
            if not other and not _foods_and_company(clause)[0]:
                until = max(until, refusal.end())
            clause = []
        elif then:  # "약과 먹은 뒤에 (마셨어)": a meal of its own
            other = other or ("drink" if "마" in word.text else "eat") if _foods_and_company(clause)[0] else other
            clause = []
        elif word.kind == "ate" and not before_noun:
            verb_of = "drink" if "마" in word.text else "eat"
            foods, beside, no_dish = _foods_and_company(clause)
            counted = any(w.count and not w.joins for w in clause)
            taken_out = [w for w in clause if _TAKEN_OUT_RE.fullmatch(w.text)]
            others = [w for w in foods if _OTHER_PERSON_RE.search(w.text) and w.text.endswith(("이", "가", "은", "는", "께서"))]
            if others and len(foods) == len(others):
                until = until if other else word.end
            elif leads_on and foods:
                return "open", until, []  # "얼려서 우유랑 갈아 먹었어"
            elif foods or beside and over and verb_of == "eat" and (word.text.startswith("잘") or clause[-1].text in _FULL_WORDS):
                other = verb_of  # also "넣었어. 친구랑 잘 먹었다", which is about the meal
            elif not other:
                return ("counted" if counted else "eaten"), until, sorted({*taken_out, *no_dish}, key=lambda w: w.start)
            elif not counted and (verb_of != other or taken_out or any(
                    w.text == "결국" or _MEAL_WORD_RE.fullmatch(w.text) or _THEN_WORD_RE.fullmatch(w.text) for w in clause)):
                return "open", until, []  # "콜라 냉장고에 넣고 약과 먹고 저녁에 마셨어", not "약과 먹었어. 잘 먹었다"
            clause = []
        elif word.kind == "deed":  # "티비 보면서": the noun is of that verb
            clause = [w for w in clause if w.kind != "name" or w.count or _is_known_food(w.name)]
            clause += [word] if _TAKEN_OUT_RE.fullmatch(word.text) else []
        else:
            clause.append(word)
        leads_on, over = leads_on and not word.stop, over or word.stop
    return "stored", until, []


def _foods_and_company(clause: list[_LogWord]) -> tuple[list[_LogWord], bool, list[_LogWord]]:
    """The names in front of an eating verb that may be what was eaten; whether others only tell who was there or what came before;
    the words of those that can go. One name with "랑" and no other behind it is company, a person or a side dish: "지호랑 마셨어" is
    about the dish named before. "약과랑 김밥이랑 먹었어" is a list, and in "약과 산책 후에 먹었어" the 약과 stays."""
    foods, beside, no_dish = [], False, []
    alone, company = True, False  # nothing but asides behind the word; the word behind it is company
    shared = any(_SPLIT_RE.search(w.text) for w in clause)
    for k in range(len(clause) - 1, -1, -1):
        word, behind = clause[k], clause[k + 1] if k + 1 < len(clause) else None
        if word.kind != "name":
            alone = alone and (word.kind in ("aside", "count", "and", "went") or bool(_TOGETHER_RE.search(word.text)))
            continue
        if _TAKEN_OUT_RE.fullmatch(word.text):
            continue
        person = bool(_COMPANION_RE.fullmatch(word.text))
        joined = word.joins or behind is not None and behind.kind in ("count", "and") and (behind.joins or behind.kind == "and")
        after = behind is not None and not word.count and (behind.kind == "went" or bool(_THEN_WORD_RE.fullmatch(behind.text)))
        whose = not word.count and not word.joins and (word.text in _NO_DISH_PLACES or bool(
            _BARE_PERSON_RE.fullmatch(word.text)) and (company or behind is not None and behind.text.endswith("에서")))
        if after:  # "산책 후에", "산책 다녀와서"
            no_dish += [word, behind]
        elif person or whose:
            no_dish += [] if shared else [word]  # "친구랑 나눠 (마셨어)" tells how much
        elif _BESIDE_RE.fullmatch(word.text):  # "함께", "둘이서", "퇴근후에"
            no_dish += [word] if _THEN_AT_END_RE.fullmatch(word.text) or word.text == "함께" and not shared else []
        elif joined and alone:
            no_dish += [word] if _DATED_BY_MEAL_RE.match(word.text) else []  # "산책하고"
            alone = False
        else:
            foods.append(word)
            alone = company = False
            continue
        beside, company = True, person or joined and not after
    return foods[::-1], beside, no_dish


def _storing_begins(words: list[_LogWord], first: int) -> int:
    """The word where the clause of the stored dish begins: with "내일 아침에 먹을", "편의점에서" and "마트 가서", which would be read as a
    meal or a food without it. "저녁에" stays for what was eaten."""
    k = first
    while k and words[k - 1].kind in ("aside", "later") and not words[k - 1].stop:
        k -= 1
    if any(word.kind == "later" for word in words[k:first]):
        first = k
    while first and not words[first - 1].stop and (
            words[first - 1].text.endswith("에서") or words[first - 1].kind == "place"):  # "냉장고에 있던 (콜라는 냉동실로 옮겼어)"
        first -= 1
    if first > 1 and words[first - 1].kind == "went" and not words[first - 1].stop and words[first - 2].kind in ("name", "aside"):
        first -= 2
    return first


def _ordered_and_stored(words: list[_LogWord], end: int, dishes: list[tuple[str, str]]) -> list[tuple[int, int]]:
    """Where the stored dishes were ordered before: "(치킨이랑) 콜라 1캔 (시켜서 치킨 먹고 콜라는 냉장고에 넣었어)". Not when only a part
    was stored or something without a name was eaten in between."""
    spans = []
    for dish, count in dishes:
        for n in range(end):
            name, last = "", n
            while last < min(end, n + 4) and words[last].kind == "name" and dish.startswith(name + _compact_name(words[last].name)):
                name += _compact_name(words[last].name)
                last += 1
                if name == dish:
                    break
            if name != dish:
                continue
            counts = [word for word in words[last - 1:last + 1] if word.count and word.start < words[end].start]
            if counts and count and _compact_name(counts[0].count.group()) != count:
                continue
            verb = next((k for k in range(last, end) if words[k].kind not in ("name", "count", "and", "aside")), None)
            if verb is None or words[verb].kind != "got":
                continue
            clause, eaten = [], False
            for word in words[verb + 1:end]:
                if word.kind == "ate":
                    names = _compact_name("".join(w.name for w in clause if w.kind == "name"))
                    eaten = eaten or not names or dish in names
                clause = [] if word.kind in ("ate", "got", "deed") else [*clause, word]
            if not eaten:
                spans.append((words[n].start, counts[0].end if counts else words[last - 1].end))
    return sorted(set(spans))


# ---------- the meal each food was eaten at ----------
# A meal word labels a food only when something was eaten at that meal. It does not when the meal was skipped ("아침은
# 굶고"), was taken back ("아침 말고 점심에"), only dates something else ("아침에 운동하고 점심에"), or when 중식 is
# Chinese food ("저녁에 중식 먹었어"). The amount rules keep reading the nearest meal word (`_meal_before`).

_MEAL_MARK_RE = re.compile(
    # not inside 아침햇살 (a drink), 건조식품, 보조식품, 즉석식품, 대중식당, 야간식당
    r"(?P<word>아침(?!햇살)|(?<![건보])조식(?!품)|점심|(?<![대집])중식(?!품)|저녁|(?<!즉)석식(?!품)|(?<!야)간식(?![단당])|야식)"
    r"(?:밥|\s?식사|끼니|시간|때)?"
    r"(?P<particle>으로는|에는|에도|으론|부터|까지|엔|에|은|는|으로|로|을|를|도(?!시락)|만|[이가](?=\s))?")

# "아침은 (바빠서) 못 먹고", "아침: X". Another word in between may be the food that was refused ("아침에 빵 안 먹고").
_BEFORE_SKIPPING = (rf"(?:(?:{_ANY_CHATTER}|아직|계속|늦게|늦잠|시간이?|입맛이?|배가|속이|둘|모두|전부|[가-힣]+(?<!에)서|[가-힣]+느라"
                    r"|[가-힣]+\s?때문에)\s+){0,4}")
_SKIPPED_RE = re.compile(
    rf"[\s:：\-=]*{_BEFORE_SKIPPING}(?:"
    r"(?<!안)(?<!안 )(?:굶(?:고(?!\s*싶)|었(?!어야)|음|은|어(?!야)|다가|네)|거르고|거른|거름|걸러(?!야)|걸렀"
    r"|건너\s?(?:뛰(?:고|었|어(?!야)|다가|네)|뛴|뜀)|(?:빼먹|놓치)(?:고|었|음|어서)|놓[쳤친]|놓쳐서"
    r"|(?:스킵|skip|패스|생략|금식|단식)(?=$|[\s,.!?~/)]|했|하고|함|해서))"
    r"|(?P<no>안|못)\s*(?:(?:챙겨|차려|해)\s?)?"
    r"(?:먹(?:고(?!\s*싶)|었(?!어야)|음|어(?!야)|은(?!\s*(?:건|것은|게)\s*아)|네|다가)|드[셨심])"
    r"|먹지(?:는|도|를)?\s?(?:않(?!을)|못(?!할)|안)"
    rf"|없이\s(?!못)|(?:없음|공복)(?=\s*(?:$|[,./!\n)]))|{_NEGATION_MARK})", re.IGNORECASE)

_TAKEN_BACK_MEAL_RE = re.compile(  # "아침이 아니라 (점심에)", "점심에 먹은 게 아니라 (저녁에)", "아침 대신 (점심에)"
    r"[\s,.~…]*(?:먹은\s*(?:게|건|것이|거)\s*)?(?:말고(?![도는])|아니(?:고|라|구|야|다|요)?(?![가-힣])|아닌(?=\s)|아님|아냐|대신에?(?=\s))"
    rf"{_SPOKEN_SEP}(?:(?:그냥|사실은?|다시|참|음|어|아|오늘)\s+){{0,2}}")
_NOT_THIS_MEAL_RE = re.compile(r"\s*(?:말고(?![도는])|아니고|아니야|아니다|아니었[가-힣]*|아님|아냐)\s*(?:$|[)\],.!?\n])")
_MOVED_TO_MEAL_RE = re.compile(rf"\s*(?!수정과){_CHANGE_REQUEST}")  # "점심으로 수정해줘"

_CUISINE_NOUN_RE = re.compile(r"[당집풍]|\s?(?:요리|음식|레스토랑|식당|뷔페|부페|코스|맛집|전문점|스타일|체인)")
_CUISINE_EATEN_RE = re.compile(
    r"\s*(?:(?:좀|많이|잔뜩|같이|배달|포장)\s*)*(?:먹(?!기)|시[켜키켰킴]|주문|땡[겨기]|당[겨기]|좋아|생각나|끌[려리]|고르|골[라랐])")
_DISH_GOES_ON_RE = re.compile(r"(?!도시락|비(?!빔)|대)[가-힣]")  # "중식짬뽕", not "중식비"
_CANTEEN_BEFORE_RE = re.compile(r"(?:회사|사내|학교|부대|기숙사|구내식당|급식)\s?$")  # "회사 중식 먹었어"
_NOT_CUISINE_PARTICLES = frozenset({"에", "엔", "에는", "은", "는", "부터", "까지"})  # "중식에", "중식은": the meal

_FOOD_FROM_EARLIER_RE = re.compile(  # "아침에 사둔 김밥 점심에 먹었어"
    r"\s*(?:먹다가?\s*)?(?:남은|남긴|남았던|먹던|먹을|먹으려던|산|만든|시킨|끓인|포장한"
    r"|(?:사|해|싸|만들어|시켜|끓여|포장해)\s?(?:둔|놓은|온))(?=\s)")
_DATED_BY_MEAL_RE = re.compile(rf"{_WORKOUT_WORD}|출근|퇴근|등교|하교|일어[나났]|기상|샤워|회의|수업|공부|일하|병원|약속"
                               r"|배고[프파팠]|배가|속이|바[빠쁘빴]|늦잠|늦게|참[다았]")
_WORKOUT_LAST_RE = re.compile(rf"\s*(?:\S+\s+){{0,2}}?\S*{_WORKOUT_WORD}\S*(?:\s+\S+){{0,3}}\s*")  # "저녁에 운동했어"
_LEADS_ON_RE = re.compile(r"(?:서|고|후|뒤|전|다음)에?[\s.!~]*$")  # "(먹었어) 저녁에 운동하고"
_ON_TO_THE_NEXT_RE = re.compile(  # "아침에 지각해서 점심에", not "아침에 집에서 …"
    r"(?:[가-힣](?:(?<!에)서|느라|다가|는데|니까|지만|면서)|[하했았었]고)[\s,]*(?:(?:오늘|그냥|결국|바로)은?\s+)?$")
_MEAL_JOINER_RE = re.compile(r"[^\S\n]*(?:이?랑|하고|과|와|및|겸|이?나|또는|혹은|아니면|인지|이?든|[/·&+,])?[^\S\n]*")
_BEFORE_A_MEAL_RE = re.compile(r"\s*(?:먹기\s*)?(?:직)?전(?:에|까지)?(?![가-힣])")
_WHO_AND_WHERE_RE = re.compile(rf"(?:{_OTHER_PERSON_RE.pattern}|가족|선배|후배|팀원)[가-힣]*"
                               r"|(?<![가-힣])(?:[가-힣]+에서|메뉴[는로가]?|회식(?:으로|은|이)?)(?=\s|$)")
_AT_ANOTHER_TIME_RE = re.compile(r"\d{1,2}\s*시(?!간)|\d{1,2}:\d{2}|밤(?=에|\s*늦)|새벽|오전|오후|자기\s*전|나중|이따")
_IT_WAS_RE = re.compile(rf"^\s*(?:{_COPULA}|맞[가-힣]*)(?![가-힣])")
_IT_WAS_EATEN_THEN_RE = re.compile(r"\s*(?:거|것)\s?(?:야|임|이야|이었|였|예요|이에요|입니다)")  # "점심에 먹은 거야"
_ATE_BEFORE_NOUN_RE = re.compile(r"(?:은|(?<!고)는|던|신)$")  # "먹은 (김밥)" ends no clause
_VERB_LEADS_ON_RE = re.compile(r"(?:고|서|데|며|가|니|만|면)$")


class _MealMark:
    """A meal word in the text. `meal` is None where the text leaves it open ("아침 겸 점심"); `said` is the word's own.
    `state`: "eaten"; "skipped"; "other" for a word that means no meal here or was taken back; "passing" for a meal
    that is only mentioned, with no food of its own."""

    def __init__(self, hit: re.Match):
        self.start, self.end, self.word_end = hit.start(), hit.end(), hit.end("word")
        self.word, self.particle = hit["word"], hit["particle"] or ""
        self.said = _MEAL_OF_WORD[self.word]
        self.meal: Optional[str] = self.said
        self.state = "eaten"


class _MealScopes:
    """Which meal words of `text` label food, and the meal of the food at a given place. `foods`: the (start, end) of
    every eaten food; without them only counts show where a food is."""

    def __init__(self, text: str, foods=()):
        self.text, self.foods = text, list(foods)
        self.marks = [_MealMark(hit) for hit in _MEAL_MARK_RE.finditer(text)]
        if not self.marks:
            return
        uneaten = list(_UNEATEN_RE.finditer(text))
        self.refusals = [m for m in uneaten if not m["keep"]]
        self.ate = [m for m in _ATE_RE.finditer(text) if not any(u.start() <= m.start() < u.end() for u in uneaten)]
        verbs = [m for m in self.ate if not _ATE_BEFORE_NOUN_RE.search(m.group())]
        self.sentence_verbs = {m.end() for m in verbs if not _VERB_LEADS_ON_RE.search(m.group())}
        self.breaks = [m.end() for m in _HARD_BREAK_RE.finditer(text)]
        self.clauses = [m.end() for m in verbs] + [m.end() for m in re.finditer(r"[.!?;\n](?!\d)", text)]
        self.entries = self.clauses + self.breaks
        self._read_skipped_and_taken_back()
        self._read_cuisine()
        self._read_corrections()
        self._read_passing()
        self._read_open()

    # --- what stands around a meal word ---

    def _around(self, ends: list[int], start: int, end: int) -> tuple[int, int]:
        return max((at for at in ends if at <= start), default=0), min((at for at in ends if at >= end), default=len(self.text))

    def _no_food(self, start: int, end: int) -> bool:
        return not any(s < end and e > start for s, e in self.foods) and not _QTY_RE.search(self.text, start, end)

    def _verb_before(self, mark: _MealMark) -> int | None:
        """"김밥 1줄 먹었어 점심에, …": the end of the sentence whose meal is said last."""
        verb = max((at for at in self.sentence_verbs if at <= mark.start), default=None)
        if verb is None or not re.fullmatch(r"[\s,.!~(ㅋㅎ]*", self.text[verb:mark.start]):
            return None
        return verb if re.match(r"\s*(?:$|[),.!?~\n])", self.text[mark.end:]) else None

    def _behind_food(self, mark: _MealMark) -> bool:
        """"김밥 1줄 점심에": the food before the word in the same entry."""
        begin = max([self._around(self.entries, mark.start, mark.start)[0]]
                    + [m.end for m in self.marks if m.end <= mark.start])
        return self._verb_before(mark) is not None or not self._no_food(begin, mark.start)

    def _adds_nothing(self, fragment: str) -> bool:
        """Only who, where, how much and chatter: "친구랑 회사에서 둘이", "이었어"."""
        rest = _IT_WAS_RE.sub(" ", _WHO_AND_WHERE_RE.sub(" ", fragment))
        return not (_ONE_MORE_RE.search(rest) or _DATED_BY_MEAL_RE.search(rest)
                    or any(_PREDICATE_END_RE.search(word) for word in rest.split())) and _names_no_food(rest)

    def _closes(self, mark: _MealMark) -> bool:
        """No food follows, so the word is about what was named before it: "(김밥 1줄) 점심에 먹었어", "(김밥 1줄) 점심,"."""
        verb = next((m for m in self.ate if m.start() >= mark.end), None)
        stop = min([at for at in self.breaks if at > mark.end] + [m.start for m in self.marks if m.start >= mark.end]
                   + ([verb.start()] if verb else []), default=len(self.text))
        if verb and stop == verb.start() and _ATE_BEFORE_NOUN_RE.search(verb.group()) and not (
                _IT_WAS_EATEN_THEN_RE.match(self.text, verb.end())):
            return False  # "점심에 먹은 라면"
        return (mark.particle not in ("도", "에도") and not any(s < stop and e > mark.end for s, e in self.foods)
                and self._adds_nothing(self.text[mark.end:stop]))

    def _joined(self, first: _MealMark, second: _MealMark) -> bool:
        """"아침 점심", "아침이랑 점심", "아침 겸 점심"; not "김밥 1줄 아침, 점심은 …"."""
        gap = self.text[first.end:second.start]
        return bool(_MEAL_JOINER_RE.fullmatch(gap)) and not (
            (first.particle or re.search(r"[,/]", gap)) and self._behind_food(first))

    # --- which words label food ---

    def _read_skipped_and_taken_back(self) -> None:
        text = self.text
        for mark, following in zip(self.marks, [*self.marks[1:], None]):
            skipped = _SKIPPED_RE.match(text, mark.end)
            back = _TAKEN_BACK_MEAL_RE.match(text, mark.end)
            if skipped and not (skipped["no"] and _PARTLY_BEFORE_RE.search(
                    text[max(0, skipped.start("no") - 12):skipped.start("no")])):  # "저녁은 많이 안 먹었어"
                mark.state = "skipped"
            elif (back and following and back.end() == following.start) or _NOT_THIS_MEAL_RE.match(text, mark.end):
                mark.state = "other"
        for first, second in reversed(list(zip(self.marks, self.marks[1:]))):  # "아침 점심 다 굶고"
            if first.state == "eaten" != second.state and self._joined(first, second):
                first.state = second.state

    def _read_cuisine(self) -> None:
        """중식 is lunch in the words of a canteen (next to 조식 / 석식, "중식:", "중식에") and else often Chinese food."""
        text, canteen = self.text, any(mark.word in ("조식", "석식") for mark in self.marks)
        for n, mark in enumerate(self.marks):
            if mark.word != "중식" or mark.state != "eaten":
                continue
            if _CUISINE_NOUN_RE.match(text, mark.word_end) or any(s <= mark.start and mark.word_end < e for s, e in self.foods):
                mark.state = "other"  # "중식당", "중식 요리", a dish named 중식우동
                continue
            if (canteen or _CANTEEN_BEFORE_RE.search(text[:mark.start]) or mark.particle in _NOT_CUISINE_PARTICLES
                    or re.match(r"\s*[:：]", text[mark.end:])):
                continue
            begin, stop = self._around(self.clauses, mark.start, mark.end)
            before = self.marks[n - 1] if n and self.marks[n - 1].start >= begin else None
            if _DISH_GOES_ON_RE.match(text, mark.end) or (
                    _CUISINE_EATEN_RE.match(text, mark.end) and not self._behind_food(mark)):
                mark.state = "other"  # "중식짬뽕", "중식 먹었어"
            elif before and before.state == "eaten" and self._no_food(before.end, mark.start):
                if self._adds_nothing(text[before.end:mark.start]):
                    mark.state = "other"  # "저녁에 친구랑 중식으로 짜장면"
                else:
                    mark.meal = None  # "저녁에 회식해서 중식 짜장면", "아침에 운동하고 중식 김밥"
            elif any(later.start < stop and later.state == "eaten" and later.word != "중식" and self._closes(later)
                     and not self._no_food(mark.end, later.start) for later in self.marks[n + 1:]):
                mark.state = "other"  # "중식 짜장면 1그릇 저녁에 먹었어"

    def _read_corrections(self) -> None:
        """"아침에 김밥 1줄 먹었어 아니 점심에 (먹었어)": the new word names no food, so it moves the one before."""
        text = self.text
        for n, mark in enumerate(self.marks[1:], 1):
            before = self.marks[n - 1]
            moved = (mark.particle in ("으로", "로") and _MOVED_TO_MEAL_RE.match(text, mark.end)
                     and not _FROM_NOW_ON_RE.search(text))
            if mark.state != "eaten" or not (moved or self._closes(mark)):
                continue
            wrong: list[_MealMark] = []
            if before.state == "other" and _TAKEN_BACK_MEAL_RE.match(text, before.end) or (
                    moved and not text[before.end:mark.start].strip()):
                # "아침이 아니라 점심이었어", "아침을 점심으로 바꿔줘": the meal is said again to correct it
                wrong = [m for m in self.marks[:n] if m.state == "eaten" and m.said == before.said]
            elif before.state == "eaten" and (moved or _MARKER_JUST_BEFORE_RE.search(text, before.end, mark.start)):
                wrong = [before]
            for m in wrong:
                m.meal = mark.meal

    def _read_passing(self) -> None:
        """A meal word that only dates something else, or stands in a list with nothing behind it."""
        text = self.text
        for mark in self.marks:
            begin, stop = self._around(self.clauses, mark.start, mark.end)
            if mark.state == "eaten" and _FOOD_FROM_EARLIER_RE.match(text, mark.end) and any(
                    m is not mark and m.state == "eaten" and begin <= m.start < stop
                    and (self._closes(m) if m.start > mark.start else self._no_food(m.end, mark.start)) for m in self.marks):
                mark.state = "passing"  # "저녁에 먹다 남은 치킨을 아침에 먹었어"
        meals = [mark for mark in self.marks if mark.state in ("eaten", "skipped")]  # "저녁: 중식 짜장면" names one
        for n, (mark, following) in enumerate(zip(meals, [*meals[1:], None])):
            stop = following.start if following else len(text)
            if mark.state != "eaten" or self._behind_food(mark) or not self._no_food(mark.end, stop):
                continue
            between = text[mark.end:stop]
            verb = next((m for m in self.ate if mark.end <= m.start() < stop), None)
            refused = any(mark.end <= m.start() < stop for m in self.refusals)
            if verb is not None:
                # "아침 먹고 점심에 김밥 1줄"; in "토스트 1개, 아침에 먹고 …" the meal has its food
                passing = (following is not None and following.state == "eaten" and mark.particle in ("", "을", "은", "도")
                           and self._no_food(meals[n - 1].end if n else 0, mark.start)
                           and self._adds_nothing(text[mark.end:verb.start()]))
            elif re.fullmatch(r"[\s:：\-]*", between) and re.search(r"[:：]|\n" if following else r"[:：]", between):
                passing = True  # "아침:\n점심: 김밥 1줄"
            elif following is None:
                # "김밥 1줄 먹고 저녁에 운동했어", "김밥 1줄 먹었고 저녁은 안 먹을 예정"
                passing = refused or bool(_WORKOUT_LAST_RE.fullmatch(between) and not _LEADS_ON_RE.search(between))
            else:
                passing = following.state == "eaten" and bool(
                    refused or mark.particle == "부터" or _DATED_BY_MEAL_RE.search(between) or _ON_TO_THE_NEXT_RE.search(between)
                    or (following.said == "snack" != mark.said and not between.strip()
                        and mark.particle in ("", "에", "엔")))  # "저녁에 야식으로"
            if passing:
                mark.state = "passing"

    def _read_open(self) -> None:
        """Two meals named for the same food, or "before" one of several meals: the text does not say which."""
        eaten = [mark for mark in self.marks if mark.state == "eaten"]
        for first, second in zip(eaten, eaten[1:]):
            if first.meal != second.meal and self._joined(first, second):
                first.meal = second.meal = None
        if len({mark.said for mark in eaten}) > 1:
            for mark in eaten:
                if _BEFORE_A_MEAL_RE.match(self.text, mark.end):  # "점심에 … 먹고 저녁 전에 우유"
                    mark.meal = None

    # --- the meal of one food ---

    def eaten_meals(self) -> set[str]:
        return {mark.meal or mark.said for mark in self.marks if mark.state == "eaten"}

    def meal_of(self, start: int, end: int) -> str | None:
        """The meal of the food at `start`:`end`, or None when the text does not say."""
        marks = [mark for mark in self.marks if mark.state in ("eaten", "skipped")]
        meals = self.eaten_meals()
        if not meals:
            return None
        if len(meals) == 1 and all(mark.state == "eaten" for mark in marks):
            return next(iter(meals))
        earlier = [mark for mark in marks if mark.start < end]
        after = next((mark for mark in marks if mark.start >= end), None)
        if after is not None and not (after.state == "eaten" and self._closes(after)):
            after = None  # it is about the next food
        for ends in (self.entries, self.clauses):  # first between two commas, then in the whole clause
            begin, stop = self._around(ends, start, end)
            own = earlier[-1] if earlier and earlier[-1].start >= begin and earlier[-1].state == "eaten" else None
            behind = after if after is not None and after.start < stop else None
            if own and behind and own.meal != behind.meal:
                return None if own.particle else behind.meal  # "점심 도시락 1개 아침에 먹었어"
            if own or behind:
                return (own or behind).meal
        if after is not None and self._verb_before(after) == stop:
            return after.meal
        if not earlier or earlier[-1].state != "eaten" or _AT_ANOTHER_TIME_RE.search(self.text, earlier[-1].end, start):
            return None  # "아침에 계란 2개 먹었어. 3시에 라면 1개 먹었어. 저녁에 …"
        return earlier[-1].meal


def _name_in_text(name: str | None, packed_text: str) -> str:
    """The name without leading words the text has elsewhere: the regex parser joins what stood around a meal word."""
    words = (name or "").split()
    spans = [" ".join(words[n:]) for n in range(len(words))]
    # one syllable ("전") is too short to tell from other words
    return next((span for n, span in enumerate(spans) if (n == 0 or len(_compact_name(span)) > 1)
                 and _compact_name(span).lower() in packed_text), name or "")


def _is_leftover_word(name: str) -> bool:
    """What the regex parser may log although it is no food: "메뉴", "배고파서", "예정이야"."""
    return _names_no_food(re.sub(r"(?<!\S)(?:예정|계획)[가-힣]*", " ", _WHO_AND_WHERE_RE.sub(" ", name)))


def _label_meals(parsed: ParsedDietLog, user_text: str, *, from_llm: bool = False) -> ParsedDietLog:
    """Every food with the meal the text gives it, None when it gives none. `from_llm`: the labels are the LLM's, and
    only one whose meal word labels no food in the text is read again. Runs after the amount rules, so it changes
    nothing else."""
    if not parsed.items or not _MEAL_WORD_RE.search(user_text or ""):
        return parsed
    packed = _compact_name(_normalize_number_words(user_text)).lower()
    named = [item.model_copy(update={"food_name": _name_in_text(item._side_of or item.food_name, packed)}) for item in parsed.items]
    view = _TextView(named, user_text)
    refused = _unconsumed_mentions(view)
    foods = [mention for n, mention in enumerate(view.mentions) if n not in refused]
    scopes = _MealScopes(view.text, [(start, end) for start, end, _key in foods if not _is_leftover_word(view.text[start:end])])
    eaten = scopes.eaten_meals()
    wrong = {_MEAL_OF_WORD[word] for word in re.findall("|".join(_MEAL_OF_WORD), view.text)} - eaten
    passing = {mark.said for mark in scopes.marks if mark.state == "passing"}
    keys = [_compact_name(item.food_name) for item in named]
    # Only fill an omitted label when the other labels and every explicit meal cue agree.
    labelled = {item.meal_type for item in parsed.items if item.meal_type}
    one_list = len(eaten) == 1 and labelled == eaten and not wrong
    items = []
    for n, item in enumerate(parsed.items):
        meals = [scopes.meal_of(start, end) for start, end, key in foods if key == keys[n]]
        # A food the text has under another name may be what was eaten at a meal that seems only mentioned.
        fill_missing = one_list and item.meal_type is None and set(meals) == eaten
        if from_llm and not fill_missing and (item.meal_type not in wrong or (not meals and item.meal_type in passing)):
            items.append(item)
            continue
        same = [k for k, key in enumerate(keys) if key == keys[n]]
        if not meals:
            meals = list(eaten)
        meal = meals[same.index(n)] if len(meals) == len(same) else meals[0] if len(set(meals)) == 1 else None
        items.append(item.model_copy(update={"meal_type": meal}))
    return ParsedDietLog(items=items)


def _has_nutrition(item: DietParseItem) -> bool:
    return item.source is not None or any(
        getattr(item, key) is not None for key in ("protein_g", "carbs_g", "fat_g", "kcal")
    )


# ---------- Energy the user read off the package ----------

# "프로틴바 1개 210kcal", "개당 150kcal인데 3개", "100g당 380kcal인데 40g", "500kcal짜리 과자 0.5봉지": the label beats an estimate,
# but only where the text says which amount the number is for. "과자 2봉지 600kcal" (each or both?) stays as it was, and so
# does a weight beside the number ("300g 420kcal"): `_mark_measured` already treats that one as no plain measure.
_STATED_ENERGY_RE = re.compile(
    r"(?<![\d.,~\-A-Za-z])(?P<kcal>\d{1,4}(?:\.\d+)?)\s*(?:kcal|㎉|킬로칼로리|칼로리)(?![A-Za-z])(?P<each>\s*짜리)?", re.IGNORECASE)
# From the name of the food to the number: its written amount, then what the number is for ("개당", "100g당", "총").
_ENERGY_LEAD_RE = re.compile(
    rf"\s*(?:은|는|이|가|을|를)?\s*(?:(?<![A-Za-z\d.])(?P<count>\d+(?:\.\d+)?)\s*(?P<unit>{_UNIT_WORDS})(?:씩|을|를|은|는)?"
    r"(?:\s*(?:먹|마[시셨신])[가-힣]*)?)?[\s,(:]*"
    r"(?:(?:(?P<size>\d+(?:\.\d+)?)\s*)?(?P<per>[A-Za-z가-힣]{1,4}?)(?:당|에)\s*)?"
    r"(?P<total>(?:총|합쳐서?|합계|전부|모두)\s*)?(?:약|대략)?\s*", re.IGNORECASE)
_ENERGY_CLAUSE_END_RE = re.compile(r"[!?\n;]|\.(?!\d)")
# burnt, a limit or a target: no energy of the eaten food
_ENERGY_NOT_EATEN_RE = re.compile(r"\s*(?:을|를|이나|정도|쯤|씩)?\s*(?:소모|태[웠우움워]|뺐|빼[고서]|이하|미만|이상|넘|초과|목표|제한|남[았음]|대신|아님|,?\s*아니|말고|에서|부터|먹을\s*예정|[~–—-])")
# Someone else had a part, or a part was left: only `_apply_portion_context` knows what the item stands for then.
_ENERGY_PART_CUES = (re.compile(_PEOPLE_WORD), _SHARED_OUT_RE, re.compile(rf"(?<![가-힣A-Za-z]){_LEFT_OR_GIVEN}"),
                     _HALF_WORD_RE, _PER_HEAD_RE)
_ENERGY_GRAMS = {"g": 1.0, "ml": 1.0, "cc": 1.0, "밀리리터": 1.0, "kg": 1000.0, "l": 1000.0, "리터": 1000.0}
_LABELLED_UNITS = _PACKAGE_COUNT_UNITS | _PIECE_COUNT_UNITS | {"캔", "병"}  # one of these carries one label
_ONE_PIECE_WORDS = frozenset({"하나", "개"})


def _energy_unit(unit) -> str:
    unit = str(unit or "").strip().lower()
    return "g" if unit in ("그램", "gram", "grams") else _UNIT_LOOKUP_ALIASES.get(unit, unit)


def _energy_ratio(source: str, target: str) -> float | None:
    if source == target:
        return 1.0
    if source not in _ENERGY_GRAMS or target not in _ENERGY_GRAMS:
        return None
    if (source in {"g", "kg"}) != (target in {"g", "kg"}):
        return None
    return _ENERGY_GRAMS[source] / _ENERGY_GRAMS[target]


def _energy_eaten(item: dict, value: float, lead: re.Match | None, *, each: bool, alone: bool) -> float | None:
    """kcal of the logged amount of `item`, or None where the text does not say what `value` is the energy of."""
    amount, unit = item.get("amount"), _energy_unit(item.get("unit"))
    counted = isinstance(amount, (int, float)) and not isinstance(amount, bool) and amount > 0
    per = _energy_unit(lead["per"]) if lead and lead["per"] else None
    if per or each:  # the energy of one piece, or of a written size: times what was eaten
        size = float(lead["size"]) if per and lead["size"] else 1.0
        if per is None or per in _ONE_PIECE_WORDS:
            factor = 1.0 if unit in _LABELLED_UNITS else None
        else:
            factor = _energy_ratio(unit, per)
        if not counted or not factor or size <= 0:
            return None
        eaten = value * amount * factor / size
        grams = amount * _ENERGY_GRAMS[unit] if unit in _ENERGY_GRAMS else None
        return None if grams and eaten > grams * _MAX_KCAL_PER_GRAM else eaten
    if not alone or unit in _ENERGY_GRAMS:
        return None
    if lead and lead["count"] and not (
            counted and abs(float(lead["count"]) - amount) < 1e-6 and _energy_unit(lead["unit"]) == unit):
        return None  # the amount in front of the number is not the logged one
    if (lead and lead["total"] and counted) or amount is None or (counted and abs(amount - 1.0) < 1e-6):
        return value
    return None


def _stated_energies(items: list[dict], user_text: str) -> dict[int, float]:
    """Item index -> kcal the user stated for what that item logs. Empty wherever the text leaves a doubt."""
    raw = user_text or ""
    if (not _STATED_ENERGY_RE.search(raw) or any(cue.search(raw) for cue in _ENERGY_PART_CUES)
            or any(part["p"] or part["verb"] for part in _FRACTION_PHRASE_RE.finditer(raw))):
        return {}
    names = [re.sub(r"\s+", "", str(item.get("food_name") or "")).lower() for item in items]
    if any(not a or (i != j and a in b) for i, a in enumerate(names) for j, b in enumerate(names)):
        return {}  # a name twice, or inside another one: a mention would not tell the items apart
    patterns = [re.compile(r"(?<![가-힣A-Za-z0-9])" + r"\s*".join(map(re.escape, name)), re.IGNORECASE) for name in names]
    text = _normalize_number_words(_write_amounts_in_digits(raw))
    found: dict[int, float] = {}
    twice: set[int] = set()
    floor = 0
    for m in _STATED_ENERGY_RE.finditer(text):
        start = max([floor, *(end.end() for end in _ENERGY_CLAUSE_END_RE.finditer(text, floor, m.start()))])
        floor = m.end()
        if _ENERGY_NOT_EATEN_RE.match(text, m.end()):
            continue
        mentions = sorted((hit.end(), n) for n, pattern in enumerate(patterns) for hit in pattern.finditer(text, start, m.start()))
        ahead = m.end() + len(text[m.end():]) - len(text[m.end():].lstrip())
        behind = [n for n, pattern in enumerate(patterns) if pattern.match(text, ahead)] if m["each"] else []
        if len(behind) == 1:  # "500kcal짜리 과자"
            n, lead = behind[0], None
        elif mentions:
            n = mentions[-1][1]
            lead = _ENERGY_LEAD_RE.fullmatch(text, mentions[-1][0], m.start())
            if lead is None:
                continue
        else:
            continue
        eaten = _energy_eaten(items[n], float(m["kcal"]), lead, each=bool(m["each"]), alone={k for _end, k in mentions} <= {n})
        if eaten is None or not 0 <= eaten <= 5000:
            continue
        if lead and lead["per"] and not lead["count"]:
            # A label alone ("100g당 380kcal") says nothing about the quantity eaten.
            rest = _ENERGY_CLAUSE_END_RE.split(text[m.end():], 1)[0]
            qty = re.search(rf"(\d+(?:\.\d+)?)\s*({_UNIT_WORDS})", rest, re.IGNORECASE)
            if not qty or any(pattern.search(rest[:qty.start()]) for pattern in patterns):
                continue
            factor = _energy_ratio(_energy_unit(qty[2]), _energy_unit(items[n].get("unit")))
            if not factor or abs(float(qty[1]) * factor - items[n]["amount"]) > 1e-6:
                continue
        if n in found:
            twice.add(n)
        found[n] = eaten
    return {n: kcal for n, kcal in found.items() if n not in twice}


def _with_stated_energy(logged: str, user_text: str) -> str:
    """`logged` (ParsedDietLog JSON) with the kcal the user read off a label; macros remain independent."""
    if not _STATED_ENERGY_RE.search(user_text or ""):
        return logged
    import json

    try:
        log = json.loads(logged)
        items = log.get("items") or []
        energies = _stated_energies(items, user_text)
        for n, eaten in energies.items():
            item = items[n]
            # Both the quick log and the backend ignore explicit kcal on "ai".
            # An entered energy value is not evidence for a different macro split.
            item.update(source="manual", kcal=_r1(eaten))
            for field in ("nutrition_basis", "reference", "assumed_portion"):
                item.pop(field, None)
        return json.dumps(log, ensure_ascii=False, separators=(",", ":")) if energies else logged
    except Exception as exc:  # a label must never break the log
        logger.warning("[diet stated energy skipped] %s", sanitize_exception_for_log(exc))
        return logged


def parse_diet_log(user_text: str) -> str:
    """Parse natural-language diet input into a JSON string (ParsedDietLog).

    Never logs raw user input. No estimated_calories in output.
    Falls back to deterministic regex parse if LLM is unavailable.
    """
    return _with_stated_energy(_parse_diet_log(user_text), user_text)


def _parse_diet_log(user_text: str) -> str:
    if not (user_text or "").strip():
        return ParsedDietLog(items=[]).model_dump_json()

    try:
        llm = get_llm("diet", temperature=0.1)
        logger.info("[LLM diet parsing start] %s", summarize_text_for_log(user_text))

        if resolve_llm_provider().effective_provider == "local" and _local_raw_json_enabled():
            parsed = _parse_payload((_build_diet_prompt() | llm).invoke({"text": user_text}))
        else:
            structured_llm = llm.with_structured_output(LLMDietLog)
            if hasattr(structured_llm, "__ror__"):
                result = (_build_diet_prompt() | structured_llm).invoke({"text": user_text})
            else:
                result = structured_llm.invoke({"text": user_text})
            # A successful strict extraction may deliberately contain no consumed items.
            # Legacy unstructured providers still need the recovery path below.
            if isinstance(result, LLMDietLog) and not result.items:
                return ParsedDietLog(items=[]).model_dump_json()
            parsed = _parse_payload(result)

        if not parsed.items and _nothing_eaten(user_text):
            return ParsedDietLog(items=[]).model_dump_json()  # "그냥 굶음": nothing to log
        if not parsed.items:
            # LLM 이 잡담 섞인 입력에서 음식을 놓친 경우 → 결정론 추출로 보강하되, DB/식품표에
            # 실제로 매칭되는 항목만 남긴다 ("점심 굶음", "ㅋㅋㅋ" 가 음식으로 기록되지 않도록).
            parsed, text = _deterministic_corrected_parse(user_text)
            enriched = _apply_portion_context(_enrich_with_trimmed_names(_mark_measured(
                _reconcile_amounts_with_text(_settle_personal_amounts(parsed, text), text), text, user_text)), text, user_text)
            enriched = _label_meals(enriched, text)
            if not _food_engine_available():
                return enriched.model_dump_json()  # nothing to verify against: keep old behaviour
            return ParsedDietLog(items=[i for i in enriched.items if _has_nutrition(i)]).model_dump_json()
        parsed = _normalize_llm_units(parsed)
        # the LLM's spoons are one word now ("큰술"), so the text is read that way too: one log, one spelling
        names = [item.food_name for item in parsed.items]
        measured = without_food_particle(spell_out_measures(user_text, add_up=len(set(names)) == len(names)), names)
        said, unclear = without_unclear_counts(measured, names)
        parsed = _mark_unwritten(parsed, user_text, said, unclear)
        written = restate_people(spell_out_shares(_SPACED_SPOON_RE.sub(r"\g<n>\g<size>술", said)))
        written = restate_measures(written, names)
        written = restate_people(restate_who_had(written, names), names)  # as without an LLM: "아니 만두 4개는 내 거였어"
        text = _corrected_text(written, names, parsed.items)
        parsed = _drop_negated_items(parsed, text)
        if text != written:
            parsed = _drop_retracted_items(parsed, text)
        if not parsed.items:
            return parsed.model_dump_json()  # every food was refused / planned: not a missed food
        parsed = _drop_placeholder_amounts(parsed, user_text)
        text = restate_portions(text, names)
        parsed = _settle_personal_amounts(parsed, text)
        parsed = _reconcile_amounts_with_text(parsed, _amounts_behind_foods(text, names))
        # "아니 피자는 셋이서 먹고": who had a dish is no new amount of it
        parsed = _drop_unwritten_amounts(_apply_spoken_correction(parsed, restate_who_had(text, names, listed=True)))
        parsed = drop_others_items(parsed, user_text)  # only now: until here a count next to such a dish is its own
        parsed = _restore_brand_prefix(parsed, text)
        parsed = _apply_ordered_dish_serving(parsed, text)
        parsed = _apply_half_half_text(parsed, text)
        parsed = _expand_set_menus(parsed)
        parsed = _drop_negated_items(parsed, text)
        token = _SMALL_PORTION_NAMES.set(_small_portion_names(parsed, user_text))
        try:
            enriched = _enrich_macros(_mark_measured(parsed, text, user_text))
        finally:
            _SMALL_PORTION_NAMES.reset(token)
        return _label_meals(_apply_portion_context(enriched, text, user_text), text, from_llm=True).model_dump_json()
    except Exception as exc:
        logger.warning("[LLM diet parsing fallback] %s", sanitize_exception_for_log(exc))
    # LLM down: deterministic parse still gets DB / curated macros and the same consumption rules.
    parsed, text = _deterministic_corrected_parse(user_text)
    try:
        parsed = _apply_portion_context(
            _enrich_macros(_mark_measured(
                _reconcile_amounts_with_text(_settle_personal_amounts(parsed, text), text), text, user_text)), text, user_text)
    except Exception as exc:  # enrichment must never break the fallback
        logger.warning("[diet fallback enrich failed] %s", sanitize_exception_for_log(exc))
    return _label_meals(parsed, text).model_dump_json()
