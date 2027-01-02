"""식품 DB 벡터 검색 엔진 (ChromaDB + BGE-m3-ko).

배치 위치: engines/food/food_engine.py

- 오프라인 스크립트(scripts/build_food_db.py)가 만든 인덱스를 로드
- search(food_name, amount, unit) → DB 기반 매크로 dict 또는 None
- 벡터 인덱스/모델/의존성이 없거나 고장이면 food_db_clean.csv 의 이름 일치만으로 매칭
- CSV 도 없으면 available=False (예외를 밖으로 던지지 않음)

무거운 의존성(langchain/chroma/torch)은 전부 함수 내부에서 지역 import 한다.
=> diet_parser 가 이 모듈을 import 해도 로딩이 즉시 발생하지 않고, 환경이 깨져도
   import 자체가 실패하지 않는다.
"""
from __future__ import annotations

import logging
import functools
from collections import Counter
import csv
import math
import re
import os
import threading
from pathlib import Path
from typing import NamedTuple, Optional

from engines.food.catalog import CATALOG
from engines.log_redaction import sanitize_exception_for_log
from engines.food.food_canonical_index import (
    FoodCanonicalIndex,
    FoodCanonicalRecord,
    _EATEN_RAW_CATEGORIES,
    _VARIETY_QUALIFIER_RE,
    clean_food_index_key,
    load_food_canonical_index,
)
from engines.food.food_query_normalization import analyze_food_query_for_search
from engines.food.food_query_normalization import build_food_search_queries
from engines.food.food_units import (
    FOOD_UNIT_GRAMS,
    SERVING_GRAMS_BY_SUFFIX,
    GRAM_UNITS,
    UNIT_DEFAULT_GRAMS,
    category_portion_grams,
    is_measure_unit,
    preferred_basis_unit,
    resolve_portion_grams,
    serving_grams,
    portion_confidence,
    unit_to_grams,
)
from engines.food.food_reranker import (
    FoodSearchCandidate,
    _CATEGORY_REP_NAMES,
    _COOKING_SUFFIXES,
    _DISH_HEADS,
    _DRINK_WORDS,
    _food_name_vocab,
    _is_drink_text,
    _name_words,
    _vowel_spelling_variant,
    build_food_candidate_dedupe_key,
    get_food_candidate_name,
    rerank_food_candidates,
    has_lexical_relation,
)

logger = logging.getLogger(__name__)

# engines/food/food_engine.py → parents[2] = 프로젝트 루트
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ── build 스크립트와 공유하는 설정 (반드시 일치해야 함) ──────────────────────
EMBEDDING_MODEL_ID = os.getenv("FOOD_EMBEDDING_MODEL", "dragonkue/BGE-m3-ko")
FOOD_DB_DIR = PROJECT_ROOT / "data" / "food_chroma_db"
FOOD_COLLECTION_NAME = "food_db"
FOOD_CSV_PATH = CATALOG
# Below this similarity a top hit must also share wording with the query.
LEXICAL_GUARD_SIMILARITY = 0.9
LITERAL_HIT_SIMILARITY = 0.45
_DISH_SERVING_G = 300.0
_REORDERED_SOURCE_INDEX = -10
_LEXICAL_SOURCE_INDEX = 99  # lexical-index rows rank after every vector / canonical hit on ties


def _compact_name(candidate) -> str:
    return "".join(str((candidate.document.metadata or {}).get("name") or "").split())
_DRIED_WORDS_RE = re.compile(r"말린|말랭이|건조|마른|육포|dried|dry|건면")


def _protein_dense(meta: dict) -> bool:
    """Grilled meat / fish / cutlet rows (장어구이, 대창, 오겹살): a 1인분 is the ~200 g meat portion."""
    try:
        kcal = float(meta.get("kcal") or 0)
        protein = float(meta.get("protein_g") or 0)
        fat = float(meta.get("fat_g") or 0)
    except (TypeError, ValueError):
        return False
    return kcal > 0 and (protein * 4 + fat * 9) / kcal > 0.6

# 코사인 유사도 임계값. 이 값 미만이면 매칭 실패로 간주(오탐 방지). 캘리브레이션 필요.
SIMILARITY_THRESHOLD = float(os.getenv("FOOD_SIM_THRESHOLD", "0.55"))
# 검색 후보 수
FOOD_SEARCH_FINAL_K = int(os.getenv("FOOD_SEARCH_FINAL_K", os.getenv("FOOD_TOP_K", "3")))
TOP_K = FOOD_SEARCH_FINAL_K
FOOD_SEARCH_FETCH_K = max(
    int(os.getenv("FOOD_SEARCH_FETCH_K", "10")),
    FOOD_SEARCH_FINAL_K,
)

# ── 단위 → 그램 변환: engines/food/food_units.py 가 단일 출처 ──────────────
_GRAM_UNITS = GRAM_UNITS
_UNIT_DEFAULT_GRAMS = UNIT_DEFAULT_GRAMS
_FOOD_UNIT_GRAMS = FOOD_UNIT_GRAMS


def resolve_device() -> str:
    # AI_EMBEDDING_DEVICE=cpu keeps embeddings off a small GPU that the local LLM (Ollama) needs;
    # on 8GB cards sharing it made gemma4 swap out and requests hang for minutes.
    forced = (os.getenv("AI_EMBEDDING_DEVICE") or "").strip().lower()
    if forced in {"cpu", "cuda", "mps"}:
        return forced
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def build_embeddings():
    """build 스크립트/엔진이 공유하는 임베딩 로더. 정규화 ON.

    - FOOD_EMBEDDING_PATH 로 로컬 경로를 직접 지정 가능
    - FOOD_EMBEDDING_LOCAL_ONLY=0 으로 하면 네트워크 다운로드 허용 (기본 오프라인)
    """
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except Exception:  # 구버전 폴백
        from langchain_community.embeddings import HuggingFaceEmbeddings

    model_ref = os.getenv("FOOD_EMBEDDING_PATH", EMBEDDING_MODEL_ID)
    local_only = os.getenv("FOOD_EMBEDDING_LOCAL_ONLY", "1").strip().lower() in {
        "1", "true", "yes", "on",
    }
    return HuggingFaceEmbeddings(
        model_name=model_ref,
        model_kwargs={"device": resolve_device(), "local_files_only": local_only},
        encode_kwargs={"normalize_embeddings": True},
    )



# Same dish, very different densities: "식혜" rows are 40-47 kcal/100 except one at 87, "샐러드"
# rows ~125-145 except a bare 15. When the matched dish row is far from the median of the rows
# that name the same food (same rep_name, query in the name), use the median row instead.
_MEDIAN_MIN_ROWS = 3
_MEDIAN_MAX_DEVIATION = 0.4


@functools.lru_cache(maxsize=1)
def _dish_rows_by_rep() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    try:
        with FOOD_CSV_PATH.open(encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                if row.get("data_type") != "음식" or not row.get("kcal"):
                    continue
                out.setdefault(row.get("rep_name") or "", []).append(row)
    except OSError:
        return {}
    return out


_CATEGORY_MIN_ROWS = 5
_DRINK_SUFFIX_RE = re.compile(r"(라떼|커피|차|티|에이드|주스|스무디|쉐이크|음료|우유|하이볼|맥주|소주|와인|막걸리)$")


@functools.lru_cache(maxsize=1)
def _dish_rows_by_suffix() -> dict[str, list[dict]]:
    """Dish rows grouped by the last 2-4 syllables of their name words (볶음, 버거, 치킨, 하이볼)."""
    out: dict[str, list[dict]] = {}
    words_of: list[tuple[dict, set[str]]] = []
    vocabulary: set[str] = set()
    for rows in _dish_rows_by_rep().values():
        for row in rows:
            words = {w for w in re.sub(r"\([^)]*\)", " ", row.get("name") or "").split() if len(w) >= 2}
            words_of.append((row, words))
            vocabulary |= words
    for row, words in words_of:
        # a row is one dish, however many of its words end alike (덮밥 참치덮밥)
        for suffix in {word[-size:] for word in words for size in (2, 3, 4) if len(word) >= size}:
            # only head nouns that are food words themselves (볶음, 치킨, 하이볼), not "이볼"
            if suffix in vocabulary:
                out.setdefault(suffix, []).append(row)
    return out


_CATEGORY_VARIANT_SHARE = 0.8


def _is_head_noun_bucket(suffix: str, rows: list[dict]) -> bool:
    """A suffix bucket names a dish category (볶음, 버거) unless it is a variant word inside one
    dish family: "골드" is 239 "피자 … 골드 (L)" crust rows, so "화이트골드" is not a pizza.
    Rejected when >= 80 % of its rows share one rep_name that does not itself end with the suffix,
    unless the portion tables know the suffix as a dish word ("파스타" rows are rep 스파게티)."""
    if suffix in SERVING_GRAMS_BY_SUFFIX or suffix in FOOD_UNIT_GRAMS:
        return True
    reps = Counter("".join((r.get("rep_name") or "").split()) for r in rows)
    rep, count = reps.most_common(1)[0]
    return not (count / len(rows) >= _CATEGORY_VARIANT_SHARE and not rep.endswith(suffix))


def _rows_of_category(head: str, rows: list[dict], said: str) -> list[dict]:
    """The rows whose dish is a `head`, the word that `said` ends with, not one with it inside or on top: 피자
    더블치즈 is no 치즈, 케이크 딸기 no 딸기. The rep_name tells what a row is, in another word for some dishes
    (햄버거: 버거) and drinks (커피 카푸치노)."""
    def kinds(rep: str) -> list[str]:
        return [kind for kind in re.split(r"[/()]", rep) if kind] + list(_REP_HEAD_WORDS.get(rep, ()))

    def names_it(rep: str) -> bool:
        return (any(kind.endswith(head) or head.endswith(kind) for kind in kinds(rep))
                or (rep in _CATEGORY_REP_NAMES and _is_drink_text(head)))
    reps = ["".join((row.get("rep_name") or "").split()) for row in rows]
    own = [row for row, rep in zip(rows, reps) if names_it(rep)]
    if own:
        rep, count = Counter(filter(names_it, reps)).most_common(1)[0]
        longer = tuple(kind for kind in kinds(rep) if kind != head and kind.endswith(head))
        if (longer and head not in kinds(rep) and count / len(own) >= _CATEGORY_VARIANT_SHARE
                and not said.endswith(longer) and not _is_drink_text(head)):
            return []  # the end of one dish's name (아이스크림, 건새우볶음) is not what 생크림 or 새우볶음 is
        return own
    if head not in FOOD_UNIT_GRAMS:
        return []
    # A pastry or burger sold by the piece may be filed under one wider dish only: 휘낭시에 under 머핀, 와퍼 under
    # 버거. An ingredient may as well be on one dish only (아보카도 on 피자), which does not make it that dish.
    vocab = _food_name_vocab()
    if vocab is None or head in vocab.raw_rep_names:
        return []
    _, count = Counter(_REP_HEAD_WORDS.get(rep, (rep,))[0] for rep in reps).most_common(1)[0]
    return rows if count / len(rows) >= _CATEGORY_VARIANT_SHARE else []


# A name that says the food has more or less of a nutrient than usual: the usual dish is the one thing it is not.
_OTHER_NUTRIENTS_RE = re.compile(
    r"제로|무가당|무설탕|노\s?슈[거가]|슈[거가]\s?프리|무지방|저지방|저칼로리|저열량|저탄수|고단백|단백질|프로틴"
    r"|[무논]\s?알[코콜]|(?<![가-힣])(?:[무저]당|라이트|다이어트)"
    r"|(?<![a-z])(?:zero|diet|lite|light|protein|(?:sugar|fat|alcohol)[ -]?free|(?:low|non|no)[ -]?(?:fat|sugar|carb|alcohol))",
    re.IGNORECASE)


def category_nutrition(food_name: str, amount=None, unit=None) -> dict | None:
    """Deterministic fallback when no DB row names the food: the median kcal/macros per 100 of the
    dish rows whose representative name is the query's head noun (longest rep_name the name ends
    with, at least two syllables and three rows), times the deterministic portion grams.

    None, so that the caller's own estimate stands, when the rows are no evidence for this food: too few
    are that dish themselves and state every value, or the name says that its nutrients differ."""
    compact = "".join((food_name or "").split())
    if len(compact) < 3 or _OTHER_NUTRIENTS_RE.search(food_name):
        return None
    by_suffix = _dish_rows_by_suffix()
    best = ""
    for size in (4, 3, 2):
        suffix = compact[-size:]
        if len(compact) > size and len(by_suffix.get(suffix, ())) >= _CATEGORY_MIN_ROWS:
            best = suffix
            break
    if best and not _is_head_noun_bucket(best, by_suffix[best]):
        return None
    rows = by_suffix.get(best) if best else None
    if not rows:
        return None
    known = _searchable_names(FOOD_CSV_PATH)
    if any(not known.isdisjoint(_query_keys(query)) for query in build_food_search_queries(food_name)):
        # The CSV names this very food, so its rows were refused: they conflict, lack a macro or do not
        # fit the logged unit. The median of other dishes cannot settle that; the estimate stands.
        return None
    # one basis only: g rows, or ml rows for drinks (a soup's ml row and a dish's g row differ)
    basis = "ml" if _DRINK_SUFFIX_RE.search(compact) else "g"
    # and complete rows only: the energy of some and the carbs of others describe no food (37 kcal, 3 g of
    # carbs), and a macro that no row states would be logged as a blank over the caller's estimate
    rows = [r for r in _rows_of_category(best, rows, compact) if (r.get("basis_unit") or "g") == basis
            and all(r.get(key) not in (None, "") for key in ("kcal", *_MACRO_KEYS))]
    if len(rows) < _CATEGORY_MIN_ROWS:
        return None

    def med(key):
        return sorted(float(r[key]) for r in rows)[len(rows) // 2]
    kcal, protein, carbs, fat = med("kcal"), med("protein_g"), med("carb_g"), med("fat_g")
    grams = resolve_portion_grams(food_name, amount, unit)
    out_amount, out_unit = amount, unit
    if grams is None:
        grams = serving_grams(food_name) or serving_grams(best) or 200.0
        out_amount, out_unit = 1.0, "인분"
    factor = grams / 100.0
    r1 = lambda v: round(v * factor, 1) if v is not None else None  # noqa: E731
    logger.info("[food_engine] category fallback '%s' (%s rows, basis %s, median %s kcal/100)",
                best, len(rows), basis, kcal)
    return {"kcal": r1(kcal), "protein_g": r1(protein), "carbs_g": r1(carbs), "fat_g": r1(fat),
            "amount": out_amount, "unit": out_unit, "category": best, "category_rows": len(rows),
            "basis": basis, "grams": grams}


@functools.lru_cache(maxsize=1)
def _searchable_names(csv_path: Path) -> frozenset[str]:
    """Every whole name under which the CSV search looks a row up, whether or not it accepts the row."""
    lookup = _CsvNameLookup(load_food_canonical_index(csv_path))
    in_state = (f"{food}{state}것" for food in lookup.ingredients for state in _STATES)
    return frozenset(in_state).union(lookup.exact, lookup.plain, lookup.variant, lookup.produce, lookup.refused,
                                     lookup.spellings, map(_name_key, lookup.index.reordered), lookup.by_words)


def _median_density_row(meta_top: dict, query: str) -> dict | None:
    if (meta_top.get("data_type") or "") != "음식":
        return None
    rep = meta_top.get("rep_name") or ""
    q = "".join((query or "").split())
    if not rep or len(q) < 2:
        return None
    basis = meta_top.get("basis_unit") or "g"
    # same basis only: a dish's g row and ml row are measured differently (soup with broth)
    rows = [r for r in _dish_rows_by_rep().get(rep, [])
            if q in "".join((r.get("name") or "").split()) and (r.get("basis_unit") or "g") == basis]
    if len(rows) < _MEDIAN_MIN_ROWS:
        return None
    try:
        top_kcal = float(meta_top.get("kcal"))
        kcals = sorted(float(r["kcal"]) for r in rows)
    except (TypeError, ValueError):
        return None
    median = kcals[len(kcals) // 2]
    if top_kcal < 10:
        return None  # black coffee / plain tea rows are legitimately ~0 kcal; flavoured variants are not them
    if median <= 0 or abs(top_kcal - median) / median <= _MEDIAN_MAX_DEVIATION:
        return None

    def _num(v):
        try:
            return float(v) if v not in (None, "") else None
        except ValueError:
            return None
    # a row with a blank macro must not replace the matched row's measured ones
    complete = [r for r in rows if all(_num(r.get(key)) is not None for key in _MACRO_KEYS)
                and abs(float(r["kcal"]) - median) / median <= _MEDIAN_MAX_DEVIATION]
    if not complete:
        return None
    best = min(complete, key=lambda r: abs(float(r["kcal"]) - median))
    logger.info("[food_engine] outlier row replaced by median-density row (%s -> %s)", top_kcal, best["kcal"])
    return {**meta_top, "name": best.get("name"), "kcal": _num(best.get("kcal")),
            "protein_g": _num(best.get("protein_g")), "carb_g": _num(best.get("carb_g")),
            "fat_g": _num(best.get("fat_g")), "sugar_g": _num(best.get("sugar_g")),
            "fiber_g": _num(best.get("fiber_g")), "sodium_mg": _num(best.get("sodium_mg")),
            "basis_value": _num(best.get("basis_value")) or 100.0, "basis_unit": best.get("basis_unit") or basis,
            "food_id": best.get("food_id")}


# ── CSV-only matching (no usable vector index) ───────────────────────────────
# Without embeddings no similarity score can reject a look-alike row, so a row is used only when the
# query is the whole of one of its names, never a part of one. Anything else is None: the caller
# keeps the LLM's own estimate instead of another food's macros.

_PAREN_RE = re.compile(r"\(([^()]*)\)")
# "삶은 감자", "군고구마" and "감자 삶은것" name a food and its state ("감자 삶은것" in the table)
_STATES = ("생", "삶은", "구운", "찐", "볶은", "튀긴", "말린", "데친")
_PLAIN_COOKING = frozenset({"삶은", "구운", "찐", "데친"})  # heat and water only, no batter or oil
# In water or steam. Roasting also dries the food: 밤 구운것 has 188 kcal per 100 g, 밤 삶은것 155.
_MOIST_COOKING = frozenset({"삶은", "찐", "데친"})
_SPOKEN_STATES = {"날": "생", "군": "구운", "건조": "말린", "건": "말린", "마른": "말린"}  # 건조 before 건
# Single syllables that also begin other foods' names: 생강, 날치, 군소, 건빵. 찐 is a verb form.
_WEAK_PREFIXES = ("생", "날", "군", "건")
_ANY_STATE = "|".join((*_STATES, *_SPOKEN_STATES))
# What was weighed in that state: 감자(구운 후 200g), 감자 생것 기준
_WEIGHED = r"(?:\s*(?:기준|무게|중량|\d+(?:\.\d+)?\s*(?:kg|g|ml|그램|개)))*"
# Only remove an appliance when the cooking verb is explicit. "오븐" on
# its own does not tell us the method and "버터에 구운" is a different recipe.
_METHOD_PREFIX = re.compile(
    r"^(?:(?:오븐|에어\s*프라이어|석쇠)(?:에|에서|로)\s+|기름\s*없이\s+)(?=구운(?:\s|것|거))"
    r"|^물에\s+(?=(?:삶은|데친)(?:\s|것|거))")
_WEIGH_IN = re.compile(
    rf"^(삶|굽|찌|데치|볶|튀기|말리)고\s*나서{_WEIGHED}$"
    rf"|^(삶아|구워|쪄|데쳐|볶아|튀겨|말려)(?:서)?\s*잰{_WEIGHED}$"
    rf"|^({'|'.join(_STATES)})\s*다음{_WEIGHED}$", re.IGNORECASE)
_COOKED = {
    "삶": "삶은", "삶아": "삶은", "굽": "구운", "구워": "구운", "찌": "찐", "쪄": "찐",
    "데치": "데친", "데쳐": "데친", "볶": "볶은", "볶아": "볶은", "튀기": "튀긴", "튀겨": "튀긴",
    "말리": "말린", "말려": "말린",
}

_STATE_FIRST_RE = re.compile(rf"^({_ANY_STATE})\s*(\S.*)$")
_STATE_LAST_RE = re.compile(  # 거 is the spoken 것
    rf"^(\S.*?)\s*({'|'.join(_STATES)})\s*(?:[것거]|[것거]?\s*[후뒤]){_WEIGHED}$", re.IGNORECASE)
_STATE_NOTE_RE = re.compile(  # 감자(삶은 것), 표고버섯(건)
    rf"^({_ANY_STATE})\s*[것거]?(?:\s*[후뒤])?{_WEIGHED}$", re.IGNORECASE)
_BEFORE_COOKING_RE = re.compile(  # raw: 감자(굽기 전 200g)
    r"(?:^|(?<=\s))(?:조리|요리|익히기|굽기|삶기|찌기|볶기|튀기기|데치기)\s*전(?=\s|$)")
# A step that another one followed: 삶아서 구운, 말린것을 데친, 삶은 뒤 구운. One syllable is a state only by itself.
_EARLIER_STEP_RE = re.compile(
    rf"^((?:삶아|구워|쪄|볶아|튀겨|말려|데쳐)서?|(?:{_ANY_STATE})\s*(?:[것거]을|[것거]?\s*(?:뒤|후|다음)에?))\s+"
    r"(?=삶|구[운워]|찐|쪄|볶[은아]|튀[긴겨]|말[린려]|데[친쳐]|건조|마른|[생날군건](?:[것거\s]|$))")
_TAKEN_BACK_RE = re.compile(r"^(\S.*?)(?:\s*말고|(?:[이가]|\s)\s*아니[고라])\s+(\S.*)$")  # 생것 말고 구운 감자
_STATES_AND = "+"  # joins the states of a query that names several, none of them as the last: 삶은 감자(구운것)
_SOAKED_STATE_RE = re.compile(r"\s말린것을\s*삶은\s*것$")
# Seafood rows: "고등어류 고등어 육 구운것 수입 평균" = group, species, flesh or whole, state, origin, period
_SEAFOOD_CATEGORY = "어패류 및 기타 수산물"
_SEAFOOD_NAME_RE = re.compile(
    rf"^(?:\S+류 )?(\S+) (육|전체) (?:말린것을 ?(?=삶은))?({'|'.join(_STATES)}) ?것(?=[ (]|$)")
# Other ingredients: "<food> <variety> <state>"; a dried one may be boiled again
_INGREDIENT_STATE_RE = re.compile(
    rf"^(?:(.+?) )??(?:(?:삶아서 )?말린것을 ?(?=삶은))?({'|'.join(_STATES)}) ?것$")
_PREPARED_FIRST_RE = re.compile(r"(?:[아어여워]서|절여|넣고|[가-힣]{2,}[을를]|반정도)$")  # 소금에 절여 말린것
# Every state in a row name of any form, and whether something else was made of it: 말린것을 데친것 is blanched and
# no longer dried, 삶은것에 소금을 가한것 is still boiled
_ROW_STATE_RE = re.compile(rf"(?<!\S)({'|'.join(_STATES)}) ?것(을?)")
_ROW_FOOD_RE = re.compile(r"^(?:\S+류 )?(\S+)")  # 미역류 미역 전체 생것 완도 평균, 토란대 줄기 말린것을 데친것
_NOT_A_NAME_RE = re.compile(r"[^가-힣]|(?:용|산|등급|제거|포함)$")  # (수육용), (미국산), (껍질 제거)
# Words that leave the food what it is: where it was grown, or that all of it was measured (표고버섯 전체)
_SAME_FOOD_WORDS = frozenset({"수입산", "국내산", "국산", "수입", "자연산", "양식산", "전체"})
_SAME_STATE_WORDS = frozenset({"팬", "오븐", "석쇠", "반숙", "완숙"})  # on what, or how far, it was cooked
_GROWN_WORDS = frozenset({"재배", "유기재배", "하우스", "노지", "야생"})  # how it was grown: no part and no variety
_SHOOT_WORDS = frozenset({"잎", "어린잎", "순", "싹", "줄기", "잎줄기", "꽃"})
# A variety that ends like this is a part of the plant: 무 순 is not 순무, 더덕 뿌리 no kind of 더덕
_PLANT_PART_RE = re.compile(r"(?:잎|순|싹|줄기|꽃|껍질|과육|뿌리|열매|씨|구근)$")
# What was left on the fruit that was measured, not which fruit it is: 아오리 껍질 포함, 캠벨얼리 껍질+씨포함
_PEEL_AND_SEED_RE = re.compile(r"(?:(?:껍질|씨)\+?)+(?:제거|포함)$")
_PULSE_CATEGORY = "두류"
_PLANT_CATEGORIES = _EATEN_RAW_CATEGORIES | {"곡류", _PULSE_CATEGORY, "감자 및 전분류", "버섯류", "견과 및 종실류"}
# Common spellings of one word. Both the table and the user may write either.
_SPELLINGS = (("까스", "가스"), ("까쓰", "가스"), ("쥬스", "주스"), ("찌게", "찌개"), ("볶기", "볶이"),
              ("쭈꾸미", "주꾸미"), ("아구", "아귀"), ("쏘세지", "소시지"), ("소세지", "소시지"), ("자장", "짜장"),
              ("도너츠", "도넛"), ("케익", "케이크"), ("라테", "라떼"), ("오뎅", "어묵"))
_LINKING_S_RE = re.compile(r"[가-힣](?=국)")  # 북엇국 = 북어국, 만둣국 = 만두국
# Dried / fried rows do not stand for the bare food name (고추 말린것 is not 고추), except nuts,
# which are eaten roasted or dried.
_ALTERED_STATES = frozenset({"말린것", "튀긴것", "볶은것", "후라이"})
_NUT_CATEGORY = "견과 및 종실류"
_MIN_VARIETY_LEN = 2
# Category words a dish name may end with when its rep_name spells the category differently.
_REP_HEAD_WORDS = {"햄버거": ("버거",), "닭튀김": ("치킨",), "스파게티": ("파스타",)}
_MEAT_WORD_RE = re.compile(r"^(?:소|돼지|닭|오리|양)고기$")
_MACRO_KEYS = ("protein_g", "carb_g", "fat_g")
_NEAR_ZERO_KCAL = 10.0  # per 100: black coffee at 3 and at 8 kcal is the same drink
# Part of the energy that may come from another macro in one recipe: 15 g of protein instead of 3 g in
# a 150 kcal dish moves a third of it.
_RECIPE_MAX_MACRO_SHIFT = 0.15
_SMALL_MACRO_KCAL = 5.0  # per 100: about 1 g of protein or carbs, normal variation in a light soup


def _name_key(value: str | None) -> str:
    return "".join(clean_food_index_key(value).split()).casefold()


def _spelling_key(key: str) -> str:
    """The key shared by the spellings of one name: 북엇국 / 북어국, 치즈돈까스 / 치즈돈가스."""
    for variant, standard in _SPELLINGS:
        key = key.replace(variant, standard)
    # drop a final ㅅ (jongseong 19 of 28) before 국
    return _LINKING_S_RE.sub(lambda m: chr(ord(m[0]) - 19) if (ord(m[0]) - 0xAC00) % 28 == 19 else m[0], key)


def _notes(query: str | None) -> list[str]:
    """What a query says in parentheses: 달걀(난백, 삶은것) -> [난백, 삶은것]."""
    return [note.strip() for part in _PAREN_RE.findall(query or "") for note in re.split(r"[/,·]+", part)]


def _without_earlier_steps(text: str) -> tuple[tuple[str, ...], str]:
    """The steps before the last one, and the rest: 말린 것을 데친 토란대 -> (말린것을,), 데친 토란대."""
    steps = []
    while match := _EARLIER_STEP_RE.match(text):
        steps.append("".join(match[1].split()))
        text = text[match.end():]
    return tuple(steps), text


def _read_note(note: str) -> tuple[str | None, tuple[str, ...]]:
    """The state a note in parentheses names, and its words that are no state: 삶은 뒤 구운것 -> 구운, (삶은뒤,)."""
    note = _METHOD_PREFIX.sub("", note)
    if measured := _WEIGH_IN.fullmatch(note):
        return measured[3] or _COOKED[measured[1] or measured[2]], ()
    text = _BEFORE_COOKING_RE.sub("생", note)
    if back := _TAKEN_BACK_RE.match(text):
        text = back[2]
    steps, text = _without_earlier_steps(text)
    match = _STATE_NOTE_RE.match(text)
    return (_SPOKEN_STATES.get(match[1], match[1]), steps) if match else (None, tuple(_name_words(note)))


def _read_text(query: str | None, is_food=lambda _key: False) -> tuple[str, str | None, tuple[str, ...]]:
    """The food the words outside the parentheses name, its state (None: not told) and the steps before that."""
    text = _METHOD_PREFIX.sub("", _PAREN_RE.sub(" ", query or "").strip())
    text = _BEFORE_COOKING_RE.sub(lambda m: "생것" if m.start() else "생", text)
    if back := _TAKEN_BACK_RE.match(text):
        text = back[2]
        if match := _STATE_NOTE_RE.match(text):  # 감자 생것 말고 구운것: the food was named before
            return _read_text(back[1], is_food)[0], _SPOKEN_STATES.get(match[1], match[1]), ()
    if match := _STATE_LAST_RE.match(text):
        return match[1], match[2], ()
    steps, text = _without_earlier_steps(text)
    whole_name = text.startswith(_WEAK_PREFIXES) and is_food(_name_key(text))
    if not whole_name and (match := _STATE_FIRST_RE.match(text)):
        return match[2], _SPOKEN_STATES.get(match[1], match[1]), steps
    return text, None, steps


def _read_state(query: str | None, is_food=lambda _key: False) -> tuple[str, str] | None:
    """The food key and the state a query names: 삶은 감자, 삶은감자, 감자 삶은것, 감자(삶은 것) -> (감자, 삶은). The
    last step counts (삶은 뒤 구운 감자), a state taken back does not (생것 말고 구운 감자). States that contradict
    each other are all returned: 삶은 감자(구운것) -> (감자, 구운+삶은). None when no state is named. `is_food`
    knows the foods that only begin like a state (생강)."""
    food, state, _ = _read_text(query, is_food)
    states = {noted for noted, _ in map(_read_note, _notes(query)) if noted} | ({state} if state else set())
    return (_name_key(food), _STATES_AND.join(sorted(states))) if food and states else None


def _split_state(query: str | None, is_food=lambda _key: False) -> tuple[str, str] | None:
    """`_read_state` for a lookup by food and state: None too when the query names contradicting states."""
    stated = _read_state(query, is_food)
    return stated if stated and _STATES_AND not in stated[1] else None


def _qualifiers(query: str) -> tuple[str, ...]:
    """The words in parentheses, without a state or an amount. They may name another food than the words
    outside: a part, cut or variety (삶은 달걀(난백)), a recipe or a brand. The steps before the last one
    count too: 삶아서 구운 감자 is not the row 감자 구운것."""
    return (*_read_text(query)[2], *(word for note in _notes(query) for word in _read_note(note)[1]))


def _is_named_with(record: FoodCanonicalRecord, words: tuple[str, ...]) -> bool:
    """Whether the row name has all of the words, but for those that do not make it another food."""
    name_words = re.split(r"[\s()/,&·+]+", record.metadata["name"])
    return not set(words).difference(name_words, _SAME_FOOD_WORDS, _SAME_STATE_WORDS)


def _query_keys(query: str) -> set[str]:
    """Every key under which the CSV search may look the query up."""
    key, stated, words = _name_key(query), _split_state(query), _words_key(query)
    return {key, _spelling_key(key), *([f"{stated[0]}{stated[1]}것"] if stated else []), *([words] if words else [])}


class _Ingredient(NamedTuple):
    """A raw-ingredient row name taken apart."""
    foods: tuple[str, ...]  # the food and its other listed name: 렌즈콩(렌틸콩)
    varieties: tuple[str, ...]  # what follows it, as one word: 찰옥수수, 한우등심; () for the food itself
    words: frozenset[str]  # the single words of the varieties
    state: str
    whole: bool = False  # seafood: the whole animal or plant, not its flesh


def _food_names(text: str) -> tuple[str, ...]:
    other = [note for note in _PAREN_RE.findall(text) if not _NOT_A_NAME_RE.search(note)]
    return tuple(dict.fromkeys(filter(None, map(_name_key, [_PAREN_RE.sub("", text), *other]))))


def _parse_ingredient(meta: dict) -> _Ingredient | None:
    """None for a dish, and for an ingredient whose name does not end in a plain state."""
    if not (meta.get("data_type") or "").startswith("원재료"):
        return None
    name, rep, category = clean_food_index_key(meta.get("name")), meta.get("rep_name") or "", meta.get("major_category")
    if category == _SEAFOOD_CATEGORY:
        match = _SEAFOOD_NAME_RE.match(name)
        return match and _Ingredient(_food_names(match[1]), (), frozenset(), match[3], match[2] == "전체")

    def named(note_wins):
        # "삼겹살(갈매기살)" is the cut 갈매기살; "안심(안심살)" is known by both names
        def pick(m):
            note_is_name = not (m[1].endswith("것") or _NOT_A_NAME_RE.search(m[2]))
            return m[2] if note_is_name and (note_wins or not m[2].startswith(m[1])) else m[1]
        return re.sub(r"([^\s()]+)\(([^()]*)\)", pick, tail)
    tail = name[len(rep):].strip() if rep and name.startswith(rep) else name
    varieties, words, state = [], set(), None
    for text in (named(False), named(True)):
        match = _INGREDIENT_STATE_RE.match(" ".join(text.split()))
        if not match or _PREPARED_FIRST_RE.search(match[1] or ""):
            return None
        state = match[2]
        # 한우 and 수입산 beef differ; an imported pulse is the same pulse
        kept = [w for w in (match[1] or "").split() if category == "육류" or w not in _SAME_FOOD_WORDS]
        words.update(kept)
        if kept:
            varieties.append(_name_key("".join(kept)))
    return _Ingredient(_food_names(rep or name), tuple(dict.fromkeys(varieties)), frozenset(words), state)


def _fits_state(meta: dict, state: str, food_name: str) -> bool:
    """Whether nothing in the row name contradicts the state the user named. An ingredient whose name cannot be
    taken apart (토란대 줄기 말린것을 데친것, 연어 양식,육 구운것) still tells the state it ended in: that must be
    the user's, unless they named the steps of the row (말린것을 데친 토란대). A dish, or a name without a plain
    state (얼린것, 훈제), contradicts nothing. Of several states the row must have been in each one: 말린
    토란대(데친것) is that row, 삶은 감자(구운것) is neither the boiled nor the grilled one."""
    if not (meta.get("data_type") or "").startswith("원재료"):
        return True
    told = _ROW_STATE_RE.findall(_PAREN_RE.sub(" ", clean_food_index_key(meta.get("name"))))
    if _STATES_AND in state:
        return not told or set(state.split(_STATES_AND)) <= dict(told).keys()
    item = _parse_ingredient(meta)
    if item is not None:
        return item.state == state
    ended_in = {word for word, changed in told if not changed}
    # 말린 데친 토란대 names both steps in the order of the row; 데친 뒤 말린 토란대 is the reverse
    return (not told or state in ended_in
            or (state in dict(told) and _read_text(food_name)[0].startswith(tuple(ended_in))))


def _usable_nutrition(meta: dict) -> bool:
    present = [meta[key] for key in ("kcal", "basis_value", *_MACRO_KEYS) if meta.get(key) is not None]
    return (any(meta.get(key) is not None for key in _MACRO_KEYS)
            and all(math.isfinite(value) and value >= 0 for value in present))


def _has_all_macros(record: FoodCanonicalRecord) -> bool:
    return all(record.metadata.get(key) is not None for key in _MACRO_KEYS)


_SET_KEYS = (*_MACRO_KEYS, "kcal", "sugar_g", "fiber_g", "sodium_mg")  # what one row gives the log
_MAX_KCAL_PER_G = 9.0
_MAX_G_PER_BASIS_UNIT = {"g": 1.0, "ml": 1.5}  # honey weighs 1.4 g per ml


def _is_complete_and_possible(meta: dict) -> bool:
    """Whether a row can stand by itself, with no other row to confirm it: its energy and all macros are measured,
    no value is negative or no number, the macros are not more than the food itself and give about that energy (not
    kJ; a spirit, whose energy is in none of them, is left to the caller's estimate too)."""
    values = [meta[key] for key in _SET_KEYS if meta.get(key) is not None]
    if (any(meta.get(key) is None for key in ("kcal", "basis_value", *_MACRO_KEYS))
            or not all(math.isfinite(value) and value >= 0 for value in (*values, meta["basis_value"]))):
        return False
    grams = meta["basis_value"] * _MAX_G_PER_BASIS_UNIT[meta["basis_unit"]]
    if not 0 < grams >= sum(meta[key] for key in _MACRO_KEYS) or meta["kcal"] > grams * _MAX_KCAL_PER_G:
        return False
    total, *parts = _energy_profile(meta)
    return abs(total - sum(parts)) <= max(_NEAR_ZERO_KCAL, max(total, sum(parts)) * _MEDIAN_MAX_DEVIATION)


def _energy_profile(meta: dict) -> list[float | None]:
    """kcal per 100 of the basis: the total, then the part from protein, carbs and fat. None: unknown.
    A blank total is the sum of the parts, unless one is blank too or all are 0 (a spirit)."""
    scale = 100.0 / (meta.get("basis_value") or 100.0)
    parts = [None if meta.get(key) is None else meta[key] * factor * scale
             for key, factor in zip(_MACRO_KEYS, (4, 4, 9))]
    if meta.get("kcal") is not None:
        return [meta["kcal"] * scale, *parts]
    return [None if None in parts else sum(parts) or None, *parts]


def _carb_share(record: FoodCanonicalRecord) -> float | None:
    kcal, _, carbs, _ = _energy_profile(record.metadata)
    return carbs / kcal if kcal and carbs is not None else None


def _profile_gap(a: list[float | None], b: list[float | None]) -> float:
    return max((abs(x - y) for x, y in zip(a, b) if x is not None and y is not None), default=0.0)


def _rows_for_unit(records: list[FoodCanonicalRecord], unit) -> list[FoodCanonicalRecord]:
    """The rows of the basis the unit asks for, or every row when there are none. Rows of the other
    basis also stand in for incomplete ones, but only when both describe one recipe."""
    want = preferred_basis_unit(unit)
    rows = [r for r in records if (r.metadata.get("basis_unit") or "g") == want]
    if rows and (any(map(_has_all_macros, rows)) or _conflicting_recipes(records)):
        return rows
    return records


def _conflicting_recipes(rows: list[FoodCanonicalRecord]) -> bool:
    """A liquid and a solid row can refer to different preparations sharing one name.

    Compare values per 100 of each basis. Allow normal rounding and minor variation,
    but avoid treating a very different recipe as an exact nutritional match.
    """
    if len({row.metadata.get("basis_unit") for row in rows}) < 2:
        return False
    if all((_energy_profile(row.metadata)[0] or 0.0) <= _NEAR_ZERO_KCAL and row.metadata.get("kcal") is not None
           for row in rows):
        return False  # black coffee, plain tea
    return _values_differ([row.metadata for row in rows])


def _values_differ(metas: list[dict]) -> bool:
    """Whether the energy or a macro per 100 of the basis differs by more than rounding and minor variation."""
    for key in ("kcal", *_MACRO_KEYS):
        values = [meta[key] * 100.0 / (meta.get("basis_value") or 100.0) for meta in metas if meta.get(key) is not None]
        if values and max(values) - min(values) > max(1.0, max(values) * 0.15):
            return True
    return False


def _same_macros(a: list[float | None], b: list[float | None]) -> bool:
    """Whether two rows get their energy from the same macros, compared at equal energy: a dish with
    more water is still that dish, one with its protein swapped for carbs is not."""
    energy = max(a[0] or 0.0, b[0] or 0.0)
    if energy <= _NEAR_ZERO_KCAL:
        return True
    a_parts, b_parts = ([None if part is None else part * energy / (p[0] or energy) for part in p[1:]] for p in (a, b))
    return _profile_gap(a_parts, b_parts) <= max(_SMALL_MACRO_KCAL, energy * _RECIPE_MAX_MACRO_SHIFT)


def _bases_conflict(rows: list[FoodCanonicalRecord]) -> bool:
    """Whether the rows of one name per 100 g and per 100 ml get their energy from different macros, or
    are further apart than two rows of one basis may be. This compares shares of the energy, so it finds
    the thin soup whose fat became protein within 1 g. It does not replace `_conflicting_recipes`: in an
    energy-rich dish a third less protein is a small share."""
    by_basis: dict[str, list[list[float | None]]] = {}
    for row in rows:
        by_basis.setdefault(row.metadata.get("basis_unit") or "g", []).append(_energy_profile(row.metadata))
    return not all(_may_be_one_dish(a, b) for a in by_basis.get("g", ()) for b in by_basis.get("ml", ()))


def _may_be_one_dish(a: list[float | None], b: list[float | None]) -> bool:
    """Whether two profiles are no further apart than two rows of one dish may be, and made of the same macros."""
    energy = max(a[0] or 0.0, b[0] or 0.0)
    return _profile_gap(a, b) <= max(_NEAR_ZERO_KCAL, energy * _MEDIAN_MAX_DEVIATION) and _same_macros(a, b)


# Two light soups can be another dish to an estimate and still lie almost as near as the right one.
_CLEARLY_NEARER = 2.0


def _bears_out(estimate: dict, measured: dict, other: dict) -> bool:
    """Whether an estimate made without the table supports `measured` against `other`, the recipe of the same name
    on the other basis. It must agree with every value of `measured` as closely as the g and ml rows of one recipe
    do (the strict limit), while `other` is another dish to it even by the loose one, and at least twice as far.
    An estimate with a blank or impossible value, or of 0 only (how the model says "no data"), supports nothing."""
    macros = [estimate.get(key) for key in _MACRO_KEYS]
    if None in macros or not any(macros) or not _usable_nutrition(estimate) or _values_differ([estimate, measured]):
        return False
    profile, near, far = map(_energy_profile, (estimate, measured, other))
    return (_may_be_one_dish(profile, near) and not _may_be_one_dish(profile, far)
            and _profile_gap(profile, far) >= _CLEARLY_NEARER * _profile_gap(profile, near))


# Eaten in dry pieces with air between and inside them, so 100 ml of a fried dish weigh less than 100 g.
_FRIED_CATEGORY = "튀김류"


def _is_one_fried_dish(by_weight: dict, by_volume: dict) -> bool:
    """Whether the g and ml rows of a fried dish are one recipe, of which a volume only holds less: the same macros
    give its energy, and 100 ml have no more of it than 100 g. Both rows must be complete. A stew of the same macros
    may be another one with more water, so this says nothing about other categories."""
    if not by_weight.get("major_category") == by_volume.get("major_category") == _FRIED_CATEGORY:
        return False
    weighed, poured = _energy_profile(by_weight), _energy_profile(by_volume)
    return poured[0] <= weighed[0] and _same_macros(weighed, poured)


def _agreeing_rows(records: list[FoodCanonicalRecord]) -> list[tuple[list[float | None], FoodCanonicalRecord]]:
    """The rows (with their profiles) that more rows confirm than contradict; none when the name does
    not say which recipe was eaten (국수 생것 / 국수 삶은것, a lean and a starchy one of equal kcal).

    A row contradicts when it is far from the medians or made of other macros. The medians alone
    would not do: taken per macro, they can describe a mix of two recipes that no row has. A row
    that is silent on a macro the other one states neither confirms nor contradicts it."""
    profiles = [_energy_profile(r.metadata) for r in records]
    columns = [sorted(v for v in column if v is not None) for column in zip(*profiles)]
    center = [column[len(column) // 2] if column else None for column in columns]
    tolerance = max(_NEAR_ZERO_KCAL, (center[0] or 0.0) * _MEDIAN_MAX_DEVIATION)
    near = [(p, r) for p, r in zip(profiles, records) if _profile_gap(p, center) <= tolerance]

    def confirmed(profile):
        same = [other for other, _ in near if _same_macros(profile, other)]
        confirming = [other for other in same if all(o is not None for p, o in zip(profile, other) if p is not None)]
        return len(confirming) > len(records) - len(same)
    return [(p, r) for p, r in near if confirmed(p)]


def _consensus_row(records: list[FoodCanonicalRecord]) -> FoodCanonicalRecord | None:
    """One measured row for several that share a name: the raw row, else the one closest to the
    others. None when they conflict. A row with a blank macro can contradict the others but is never
    the answer: the caller would log the blank over its own estimate."""
    agreeing = _agreeing_rows(records)
    complete = [(p, r) for p, r in agreeing if _has_all_macros(r)]
    if not complete:
        return None
    return min(complete, key=lambda pair: (
        "생것" not in pair[1].metadata["name"].split(),
        pair[1].metadata.get("kcal") is None,
        sum(_profile_gap(pair[0], other) for other, _ in agreeing)))[1]


def _names_the_same_food(meta: dict, key: str) -> bool:
    """Whether a lexical-index row is the food `key` itself. A raw variety row is (귤 한라봉 생것). A
    dish's parenthetical lists either its other names (완자전(동그랑땡/육원전)) or an ingredient
    (김치찌개(참치)); names are recognised by one that ends like the dish (육원전 ~ 완자전)."""
    if (meta.get("data_type") or "").startswith("원재료"):
        return True
    name = meta.get("name") or ""
    head = _name_key(meta.get("rep_name") or _PAREN_RE.sub(" ", name))[-1:]
    aliases = [_name_key(a) for part in _PAREN_RE.findall(name) for a in re.split(r"[/,·]+", part)]
    return bool(head) and not _MEAT_WORD_RE.match(key) and any(
        a.endswith(head) and not _MEAT_WORD_RE.match(a) for a in aliases)


# How a product was packed, measured or served, written like a label: 모카빵(소), 호떡(3개입), 홍차(Tall)
_PACK_WORD_RE = re.compile(
    r"^(?:소|중|대|특대?|미니|조각|낱개|봉|[a-z]|tall|grande|venti|regular|half|large|medium|small"
    r"|(?:중량)?[\d./]+(?:kg|g|ml|l|개|개?입|호|인분?|인용|조각|장|p)?)$", re.IGNORECASE)


def _labels(name: str | None) -> list[tuple[str, ...]]:
    """The product labels of a name, one per note in parentheses: 두유(검은콩, 200ml) -> [(검은콩,)]. A state, a
    package or an origin tells no product apart."""
    labels = (tuple(_spelling_key(word.casefold()) for word in words if not (
        _PACK_WORD_RE.match(word) or word in _SAME_FOOD_WORDS or word in _SAME_STATE_WORDS))
        for state, words in map(_read_note, _notes(name)) if state is None)
    return [label for label in labels if label]


def _unlabelled_key(name: str | None) -> str:
    """The name without its notes, state and size words."""
    return _spelling_key(_name_key("".join(_name_words(name or ""))))


def _says(name: str, label: tuple[str, ...]) -> bool:
    """Whether a name has every word of a label; in parentheses only as a whole word: 무가당 is not 가당."""
    outside, noted = _unlabelled_key(name), {word for other in _labels(name) for word in other}
    return all(word in noted or word in outside for word in label)


def _is_sibling_product(meta: dict, query: str) -> bool:
    """Whether a dish row and the query are labelled as two products of one family, 두유(아몬드) for 두유(검은콩):
    neither has a label of the other. A label in the rep_name is another name of the whole family
    (닭볶음(닭갈비)). Ingredients are told apart by their state and variety instead."""
    if (meta.get("data_type") or "").startswith("원재료"):
        return False
    name, family = meta.get("name") or "", _labels(meta.get("rep_name"))
    theirs, asked = [label for label in _labels(name) if label not in family], _labels(query)
    return (bool(theirs and asked) and not any(_says(query, label) for label in theirs)
            and not any(_says(name, label) for label in asked))


# A descriptor may stand before or after a product name of several words (무가당 하늘솔 콩바 = 하늘솔 콩바 무가당).
# The words must be the same whole words: 무가당 is not 가당, and a word more or less is another product.
_WORD_SPLIT_RE = re.compile(r"[\s/,&·ㆍ+]+")
_MIN_MOVED_WORDS = 3  # a name of two words and its descriptor; "<rep> <word>" rows have FoodCanonicalIndex.reordered
_PREPARED_WORDS = frozenset(word + end for word in (*_STATES, *_SPOKEN_STATES) for end in ("", "것"))
# Words that deny the one before them (치즈 없는) or after them (안 매운), other words about the one before
# (치즈 추가), and those that deny a nutrient on either side (제로 슈거)
_LEFT_OUT_WORDS = frozenset({
    "없는", "없이", "없음", "뺀", "빼고", "빠진", "제외", "제외한", "제거", "무첨가", "말고", "아닌", "대신"})
_NOT_WORDS = frozenset({"안", "덜"})
_ABOUT_THE_LAST_WORD = _LEFT_OUT_WORDS | {"추가", "추가한", "첨가", "넣은", "든", "들어간", "함유"}
_ABOUT_THE_NEXT_WORD = _PREPARED_WORDS | _NOT_WORDS
_ZERO_WORDS = frozenset({"제로", "무", "노", "논", "저", "프리", "로우", "zero", "no", "non", "free", "low"})
_NUTRIENT_WORDS = frozenset({
    "당", "당류", "설탕", "슈거", "슈가", "칼로리", "카페인", "지방", "트랜스지방", "나트륨", "소금", "알코올", "알콜",
    "글루텐", "락토스", "유당", "콜레스테롤", "탄수화물", "단백질",
    "sugar", "calorie", "calories", "caffeine", "fat", "sodium", "alcohol", "gluten", "lactose"})
_DISH_WORDS = frozenset({*_DISH_HEADS, *_DRINK_WORDS})
# Their compounds are dishes too: 식빵, 딸기우유. One syllable also ends other words (설탕, 미국), but for these.
_DISH_END_RE = re.compile(rf"(?:{'|'.join(sorted({w for w in _DISH_WORDS if len(w) > 1} | {'빵', '밥', '떡'}))})$")


def _whole_words(name: str | None) -> tuple[str, ...]:
    """The words of a name outside its notes, in order and in one spelling; sizes and states are words too."""
    text = _PAREN_RE.sub(" ", clean_food_index_key(name))
    return tuple(_spelling_key(word.casefold()) for word in _WORD_SPLIT_RE.split(text) if word)


def _words_key(name: str | None) -> str:
    """One key for a name's words in any order; "" for a name too short to have a moved descriptor, and for one
    whose notes say more than a package: those are compared as labels (`_is_sibling_product`)."""
    words = set(_whole_words(name))
    if len(words) < _MIN_MOVED_WORDS or _labels(name) or any(_read_note(note)[0] for note in _notes(name)):
        return ""
    return " ".join(sorted(words))


def _bound_words(words: tuple[str, ...]) -> set[tuple[str, str]]:
    """The word pairs an order must keep: 구운 with what was grilled, 없는 with what is left out, 제로 with 카페인."""
    pairs = set()
    for before, word in zip(("", *words), (*words, "")):
        if before in _ABOUT_THE_NEXT_WORD or word in _ABOUT_THE_LAST_WORD or (
                (before in _ZERO_WORDS and word in _NUTRIENT_WORDS) or (word in _ZERO_WORDS and before in _NUTRIENT_WORDS)):
            pairs.add((before, word))
    return pairs


def _denied_words(words: tuple[str, ...]) -> set[str]:
    """The words a name says the product does not have or is not: 설탕 of 설탕 없는, 슈거 of 제로 슈거, 매운 of 안 매운."""
    return {before if word in _LEFT_OUT_WORDS or word in _ZERO_WORDS else word for before, word in _bound_words(words)
            if word in _LEFT_OUT_WORDS or before in _NOT_WORDS or before in _ZERO_WORDS or word in _ZERO_WORDS} - {""}


def _is_reworded(asked: tuple[str, ...], words: tuple[str, ...], is_dish) -> bool:
    """Whether two orders of the same words name one product: at most one run of words has moved, the words that
    are dishes keep their order (딸기 식빵 우유 is a milk, 우유 딸기 식빵 a bread) and no bound pair is split."""
    if sorted(asked) != sorted(words):
        return False
    moved = [i for i, pair in enumerate(zip(asked, words)) if pair[0] != pair[1]]
    if not moved:
        return True
    ours, theirs = asked[moved[0]:moved[-1] + 1], words[moved[0]:moved[-1] + 1]
    if all(theirs[i:] + theirs[:i] != ours for i in range(1, len(ours))):
        return False
    if asked[0] != words[0] and is_dish(asked[0]):
        return False  # the table begins with the category too: 식빵 딸기 우유 may be a bread
    return (list(filter(is_dish, asked)) == list(filter(is_dish, words))
            and _bound_words(asked) == _bound_words(words))


def _telling_words(name: str | None) -> tuple[str, ...]:
    """The words outside the notes that may tell a product apart: no size, package, state or origin."""
    return tuple(_spelling_key(word.casefold()) for word in _name_words(clean_food_index_key(name)) if not (
        _PACK_WORD_RE.match(word) or word in _PREPARED_WORDS or word in _SAME_FOOD_WORDS or word in _SAME_STATE_WORDS))


def _tells(words: tuple[str, ...], word: str) -> bool:
    """Whether the words say `word`, also inside a compound (통밀 in 통밀빵) or with another vowel (쇠고기, 소고기),
    but not where it is denied: 가당 in 무가당, 카페인 in 디카페인."""
    return (any(_vowel_spelling_variant(word, other) for other in words)
            or re.search(rf"(?<![무저비노논디])(?<!제로){re.escape(word)}", "".join(words)) is not None)


def _is_sibling_by_words(meta: dict, query: str) -> bool:
    """`_is_sibling_product` for descriptors written without parentheses, 하늘솔 콩바 가당 for 무가당 하늘솔 콩바:
    a dish row and the query share a name of two or more words, and each has a descriptor the other does not
    say, or one denies a word of the other (설탕 없는 하늘솔 콩바, 하늘솔 콩바 설탕). The rep_name in front of a row is
    its category, no descriptor."""
    if (meta.get("data_type") or "").startswith("원재료"):
        return False
    name = meta.get("name") or ""
    asked, theirs = _telling_words(query), _telling_words(name)
    shared = set(asked) & set(theirs)
    if len(shared) < _MIN_MOVED_WORDS - 1:
        return False
    if shared & (_denied_words(asked) ^ _denied_words(theirs)):
        return True
    ours = [word for word in asked if word not in shared]
    added = [word for word in theirs if word not in shared and word not in _telling_words(meta.get("rep_name"))]
    noted, asked_notes = ([word for label in _labels(text) for word in label] for text in (name, query))
    return (bool(ours and added) and not any(_tells((*asked, *asked_notes), word) for word in added)
            and not any(_tells((*theirs, *noted), word) for word in ours))


class _CsvNameLookup:
    """Whole-name tables over the canonical CSV rows (values keep the CSV order).

    exact:   the row name, ignoring spaces
    named:   the same with the rows that have no usable nutrition: they show that a name is ambiguous
    plain:   the name without parentheticals, cooking state and size words (바나나 생것 -> 바나나)
    variant: "<rep> <dish>" rows whose second part is a dish of that category by itself
             (떡볶이 치즈떡볶이 -> 치즈떡볶이); 햄버거 치킨 is not 치킨, 주스 오렌지 is not 오렌지
    produce: variety rows by their food, in the state it is eaten (사과 부사 생것 -> 사과), and by the variety
             said before the food (복숭아 천도 생것 -> 천도복숭아)

    Ingredients in a named state, by (food, state):
    in_state: the food itself (감자 삶은것, 고등어류 고등어 육 구운것 -> 고등어), a plant's variety in either order
    pooled:   its varieties (감자 수미 삶은것 -> 감자)
    variety:  the variety or cut by itself (돼지고기 삼겹살 구운것 -> 삼겹살)

    spellings: every name above by its spelling key
    refused:   names the table has, but not for what the bare name means
    by_words:  dish rows of three or more words, with those words, by the words in any order
    """

    def __init__(self, index: FoodCanonicalIndex):
        self.index = index
        self.exact: dict[str, list[FoodCanonicalRecord]] = {}
        self.named: dict[str, list[FoodCanonicalRecord]] = {}
        self.plain: dict[str, list[FoodCanonicalRecord]] = {}
        self.variant: dict[str, list[FoodCanonicalRecord]] = {}
        self.produce: dict[str, list[FoodCanonicalRecord]] = {}
        self.in_state: dict[tuple[str, str], list[FoodCanonicalRecord]] = {}
        self.complex_states: dict[tuple[str, str], list[FoodCanonicalRecord]] = {}
        self.pooled: dict[tuple[str, str], list[FoodCanonicalRecord]] = {}
        self.variety: dict[tuple[str, str], list[FoodCanonicalRecord]] = {}
        self.reps: set[str] = set()
        self.refused: set[str] = set()
        self.by_words: dict[str, list[tuple[tuple[str, ...], FoodCanonicalRecord]]] = {}
        self._dish_words: set[str] = set(_DISH_WORDS)  # words that are a dish or a drink by themselves
        rows = [(record, _parse_ingredient(record.metadata)) for name in index.by_name
                for record in index.lookup(name, limit=None) if record.metadata.get("name") == name]
        self._foods: set[str] = set()
        self._foods_of: dict[str, set[str]] = {}  # variety word -> foods that have it: 등심 of pork and beef
        self._own_categories: dict[str, set[str]] = {}  # categories of the plant food itself, not of its shoots
        self._dried_whole: set[str] = set()  # seafood sold dried whole as well as fresh: 멸치, 김, 미역
        self.unparsed_foods: set[str] = set()  # ingredients by rows that no state is looked up in: 미역, 토란대
        for record, item in rows:
            if item is None:
                if (record.metadata.get("data_type") or "").startswith("원재료"):
                    name = record.metadata["name"]
                    foods = _food_names(_ROW_FOOD_RE.match(name)[1])
                    self.unparsed_foods.update(foods)
                    # The state a preparation ended in is known, even when its variety is not.
                    # These rows can validate retrieval, but cannot stand in for a plain CSV lookup.
                    for state, changed in _ROW_STATE_RE.findall(_PAREN_RE.sub(" ", name)):
                        if not changed:
                            for food in foods:
                                self._put(self.complex_states, (food, state), record)
                continue
            self._foods.update(item.foods)
            for word in (*item.words, *item.varieties):
                self._foods_of.setdefault(_name_key(word), set()).add(item.foods[0])
            if not item.words & _SHOOT_WORDS:
                for food in item.foods:
                    self._own_categories.setdefault(food, set()).add(record.metadata.get("major_category") or "")
            if item.whole and item.state == "말린":
                self._dried_whole.update(item.foods)
        self.ingredients = self._foods | self._foods_of.keys()
        for record, item in rows:
            self._add(record, item)
        self.spellings: dict[str, set[str]] = {}
        for key in (*self.exact, *self.plain, *self.variant, *map(_name_key, index.reordered)):
            self.spellings.setdefault(_spelling_key(key), set()).add(key)

    @staticmethod
    def _put(table: dict, key, record: FoodCanonicalRecord):
        rows = table.setdefault(key, [])
        if not rows or rows[-1] is not record:  # one record counts once under a key
            rows.append(record)

    def _add_ingredient(self, record: FoodCanonicalRecord, item: _Ingredient):
        category = record.metadata.get("major_category") or ""
        names = [food + variety for food in item.foods for variety in item.varieties or ("",)]
        for name in names:
            self._put(self.in_state, (name, item.state), record)
        for variety in item.varieties:
            if (len(variety) >= _MIN_VARIETY_LEN and variety not in self._foods
                    and not _VARIETY_QUALIFIER_RE.match(variety)):
                self._put(self.variety, (variety, item.state), record)
        eaten_as_named = f"{item.state}것" not in _ALTERED_STATES or category == _NUT_CATEGORY
        if category == _SEAFOOD_CATEGORY:
            if self._dried_whole.intersection(item.foods):
                self.refused.update(item.foods)
                eaten_as_named = False
        if eaten_as_named:
            for name in names:
                self._put(self.plain, name, record)
        if category not in _PLANT_CATEGORIES:
            return
        shoot = bool(item.words & _SHOOT_WORDS)
        eaten_raw = category in _EATEN_RAW_CATEGORIES or category.startswith("감자")
        as_eaten = item.state == ("생" if eaten_raw else "삶은" if category == _PULSE_CATEGORY else None)
        for name in self._variety_first_names(item):
            self._put(self.in_state, (name, item.state), record)
            if as_eaten:
                self._put(self.produce, name, record)
        for food in item.foods:
            own = self._own_categories.get(food, set())
            if not (shoot and own):
                self._put(self.pooled, (food, item.state), record)
            if as_eaten:
                if shoot and own - {category}:
                    self.refused.add(food)  # 옥수수 순 is not 옥수수, a grain
                else:
                    self._put(self.produce, food, record)

    def _variety_first_names(self, item: _Ingredient) -> list[str]:
        """A plant row by the compound users say: 키위 골드 -> 골드키위. Never a part of the plant (무 순 is not
        순무), nor a name that is another food of the table, in whatever state that one was measured."""
        if item.words & _SHOOT_WORDS:
            return []
        kinds = dict.fromkeys(_PEEL_AND_SEED_RE.sub("", variety) for variety in item.varieties)
        names = [kind + food for kind in kinds for food in item.foods
                 if len(kind) >= _MIN_VARIETY_LEN and not _PLANT_PART_RE.search(kind)]
        return [name for name in names if name not in self._foods and name not in self.unparsed_foods]

    def split_state(self, query: str) -> tuple[str, str] | None:
        """The food and the one state a query names, to look a row up by; see `read_state`."""
        stated = self.read_state(query)
        return stated if stated and _STATES_AND not in stated[1] else None

    def read_state(self, query: str) -> tuple[str, str] | None:
        """The food and the state (or the contradicting ones) a query names; the whole name of a food that only
        begins like a state is no state (군소 is not grilled 소), even if no row answers for that food."""
        stated = _read_state(query, lambda key: (
            key in self.reps or key in self._foods or key in self.unparsed_foods
            or _spelling_key(key) in self.spellings))
        if stated is None or stated[0] in self.ingredients:
            return stated
        return _spelling_key(stated[0]), stated[1]  # 생 쭈꾸미 = 생 주꾸미

    def rows_in_state(self, food: str, state: str,
                      qualifiers: tuple[str, ...] = ()) -> list[FoodCanonicalRecord] | None:
        """The rows of a food in a state; [] when the name fits several foods (구운 등심) or no row is
        that plain food, None when no row has the name. With qualifiers only rows named by them too:
        감자(수미) is 감자 수미, 광어(넙치) is 넙치(광어); [] when there is none (고등어(양념))."""
        if qualifiers:
            words = "".join(qualifiers)
            kind = (words,) if words.endswith(food) else ()  # 장어(민물장어)
            for name in (*kind, food + words, words + food):
                if rows := self.rows_in_state(name, state):
                    return rows
            rows = self.rows_in_state(food, state)
            return rows and [r for r in rows if _is_named_with(r, qualifiers)]
        rows = self.in_state.get((food, state))
        if rows and rows[0].metadata.get("major_category") == _SEAFOOD_CATEGORY and state in _PLAIN_COOKING:
            # heat adds no carbohydrate: a grilled fish with a third of its energy from it was coated
            raw = [_carb_share(r) for r in self.in_state.get((food, "생"), ())]
            limit = max((share for share in raw if share is not None), default=1.0) + _RECIPE_MAX_MACRO_SHIFT
            return [r for r in rows if (_carb_share(r) or 0.0) <= limit]
        rows = rows or self.pooled.get((food, state))
        if rows:
            return rows
        rows = self.variety.get((food, state))
        return [] if rows and len(self._foods_of[food]) > 1 else rows

    def moist_cooked_rows(self, food: str, state: str, qualifiers: tuple[str, ...] = ()) -> list[FoodCanonicalRecord]:
        """The rows that may stand for a boiled, steamed or blanched food the table did not measure that way:
        those of the very food in the only state it was measured in, when that is another of the three
        (찐 돌버섯 -> 돌버섯 재배 삶은것). [] when the table tells states of the food apart, has only a part or
        a variety the query does not name, dried the food first, or contradicts itself."""
        measured = {s: rows for s in _STATES if (rows := self.rows_in_state(food, s, qualifiers))}
        if state not in _MOIST_COOKING or len(measured) != 1 or not _MOIST_COOKING.issuperset(measured):
            return []
        (only, rows), = measured.items()
        named = self.in_state.get((food, only), ())
        rows = [r for r in rows if "말린것" not in r.metadata["name"]
                and (r in named or _parse_ingredient(r.metadata).words <= _GROWN_WORDS.union(qualifiers))]
        if not rows or _bases_conflict(rows) or _conflicting_recipes(rows):
            return []
        return [r for _, r in _agreeing_rows(rows)]

    def _add(self, record: FoodCanonicalRecord, item: _Ingredient | None):
        meta = record.metadata
        rep_words = _name_words(meta.get("rep_name") or "")
        rep = "".join(rep_words)
        is_dish = not (meta.get("data_type") or "").startswith("원재료")
        if rep:
            self.reps.add(_name_key(rep))
            if is_dish:
                self._dish_words.add(_spelling_key(_name_key(rep)))
        self.named.setdefault(_name_key(meta.get("name")), []).append(record)
        if not _usable_nutrition(meta):
            return
        name = clean_food_index_key(meta["name"])
        self.exact.setdefault(_name_key(name), []).append(record)
        if is_dish:
            self._add_words(name, record)
        if item is not None:
            self._add_ingredient(record, item)
            if meta.get("major_category") == _SEAFOOD_CATEGORY:
                return  # origin and season are not part of the food's name

        spoken = _PAREN_RE.sub(" ", _SOAKED_STATE_RE.sub(" 삶은것", name)).strip()
        words = _name_words(spoken)
        category = meta.get("major_category") or ""
        if not words or not spoken.startswith(words[0]):
            return  # a leading 아이스 / 핫 is part of the name: 아이스 홍시 is not 홍시
        if _ALTERED_STATES.intersection(spoken.split()) and category != _NUT_CATEGORY:
            return
        plain = self.plain.setdefault(_name_key("".join(words)), [])
        if all(known is not record for known in plain[-1:]):
            plain.append(record)
        if (meta.get("data_type") or "").startswith("원재료"):
            return
        dish = "".join(words[len(rep_words):])
        if rep and dish and words[:len(rep_words)] == rep_words and (
                dish.endswith((rep, *_REP_HEAD_WORDS.get(rep, ())))
                or (rep in _CATEGORY_REP_NAMES and _is_drink_text(dish))):
            self.variant.setdefault(_name_key(dish), []).append(record)
            if name.startswith(meta["rep_name"] + " "):
                self._add_words(name[len(meta["rep_name"]):], record)

    def _add_words(self, name: str, record: FoodCanonicalRecord):
        words, rep = _whole_words(name), _whole_words(record.metadata.get("rep_name"))
        if key := _words_key(name):
            if words[:len(rep)] == rep and set(rep) <= set(words[len(rep):]):
                words = words[len(rep):]  # 피자 하와이안 피자 오리지널: the category is said twice
            rows = self.by_words.setdefault(key, [])
            if not rows or rows[-1][1] is not record:  # one record counts once under a key
                rows.append((words, record))

    def _is_dish_word(self, word: str) -> bool:
        return word in self._dish_words or _DISH_END_RE.search(word) is not None

    def reworded_rows(self, queries) -> list[FoodCanonicalRecord] | None:
        """The rows whose name has the words of a query in another order; None when there is no such row, [] when
        the words also name another product (in a third order, or of another category). "<rep> <words>" may be
        spoken with the category last (콩바 하늘솔 검은콩 -> 하늘솔 검은콩 콩바). A note on the package or
        temperature must not contradict the row's."""
        for query in queries:
            asked, noted = _whole_words(query), {note.casefold() for note in _notes(query)}
            found, products = [], set()
            for words, record in self.by_words.get(_words_key(query), ()):
                rep = _whole_words(record.metadata.get("rep_name"))
                products.add((words, rep))
                orders = [words, words[len(rep):] + rep] if words[:len(rep)] == rep else [words]
                notes = {note.casefold() for note in _notes(record.metadata["name"])}
                if (not noted or not notes or noted == notes) and any(
                        _is_reworded(asked, order, self._is_dish_word) for order in orders):
                    found.append(record)
            if found:
                return found if len(products) == 1 else []
        return None


class FoodSearchEngine:
    """식품 DB 검색 싱글톤. 인스턴스는 항상 생성되며, 사용 불가 시 available=False."""

    def __init__(self):
        self.available = False
        self._vector_store = None
        self._canonical_index = None
        self._csv_names = None
        self._lock = threading.Lock()  # 임베딩/검색 직렬화 (모델 스레드안전 보장 X)
        self._load()

    def _load(self):
        try:
            self._vector_store = self._open_vector_store()
        except Exception as exc:
            logger.warning("[food_engine] 벡터 인덱스 로드 실패: %s", sanitize_exception_for_log(exc))
            self._vector_store = None
        self._load_canonical_index()
        if self._vector_store is not None:
            self.available = True
            return
        lookup = self._csv_lookup()
        self.available = lookup is not None and bool(lookup.exact)
        if self.available:
            logger.info("[food_engine] 벡터 인덱스 없이 CSV 이름 매칭 모드 (names=%s)", len(lookup.exact))
        else:
            logger.warning("[food_engine] 벡터 인덱스와 식품 CSV 모두 없음 → 폴백 모드")

    @staticmethod
    def _open_vector_store():
        """The Chroma store, or None when its directory or collection is missing / empty. Raises when
        it cannot be opened (dependency, model or index error)."""
        if not FOOD_DB_DIR.is_dir() or not any(FOOD_DB_DIR.iterdir()):
            logger.warning("[food_engine] 벡터 인덱스 없음: %s", FOOD_DB_DIR)
            return None
        try:
            from langchain_chroma import Chroma
        except Exception:
            from langchain_community.vectorstores import Chroma

        store = Chroma(
            collection_name=FOOD_COLLECTION_NAME,
            embedding_function=build_embeddings(),
            persist_directory=str(FOOD_DB_DIR),
            collection_metadata={"hnsw:space": "cosine"},
        )
        # 헬스체크: 컬렉션에 문서가 실제로 있는지
        try:
            cnt = store._collection.count()
        except Exception:
            cnt = None
        if cnt == 0:
            logger.warning("[food_engine] 벡터 인덱스가 비어있음")
            return None
        logger.info(
            "[food_engine] 로드 완료 (docs=%s, model=%s, device=%s, thr=%.2f)",
            cnt, EMBEDDING_MODEL_ID, resolve_device(), SIMILARITY_THRESHOLD,
        )
        return store

    def _load_canonical_index(self):
        try:
            self._canonical_index = load_food_canonical_index(FOOD_CSV_PATH)
        except Exception as exc:
            logger.warning("[food_engine] canonical index 로드 실패: %s", sanitize_exception_for_log(exc))
            self._canonical_index = None

    # ── 단위 → 그램 ─────────────────────────────────────────────
    @staticmethod
    def _unit_to_grams(food_name, unit):
        return unit_to_grams(food_name, unit)

    def _resolve_grams(self, food_name, amount, unit):
        """섭취량을 g(ml≈g) 로 환산. amount 가 없으면 None (basis 기준값 사용).

        개/조각/캔/병/그릇/인분/봉지/팩/컵/장/모 등 개수 단위는 식품별 기본값,
        없으면 단위별 일반 기본값으로 환산한다 (더 이상 100g 고정 폴백 없음).
        단위 없는 숫자("계란 2")는 셀 수 있는 식품이면 개수로 본다.
        """
        return resolve_portion_grams(food_name, amount, unit)

    @staticmethod
    def _prefer_basis_unit(candidates, unit):
        """같은 이름의 g/ml 중복 행 중 단위 성격에 맞는 행을 선택."""
        if not candidates:
            return candidates
        top_name = get_food_candidate_name(candidates[0].document)
        want = preferred_basis_unit(unit)
        for index, candidate in enumerate(candidates):
            if get_food_candidate_name(candidate.document) != top_name:
                break
            meta = candidate.document.metadata or {}
            if (meta.get("basis_unit") or "g") == want:
                if index:
                    return [candidate] + candidates[:index] + candidates[index + 1:]
                return candidates
        return candidates

    # ── 메인 검색 ───────────────────────────────────────────────
    @staticmethod
    def _dedupe_result_key(doc):
        return build_food_candidate_dedupe_key(doc)

    @staticmethod
    def _collect_candidates(result_groups, search_queries):
        seen = set()
        candidates = []
        for source_query_index, results in enumerate(result_groups):
            source_query = search_queries[source_query_index]
            for original_rank, (doc, distance) in enumerate(results):
                dedupe_key = build_food_candidate_dedupe_key(doc)
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                candidates.append(
                    FoodSearchCandidate(
                        document=doc,
                        vector_score=float(distance),
                        source_query=source_query,
                        source_query_index=source_query_index,
                        original_rank=original_rank,
                        dedupe_key=dedupe_key,
                    )
                )
        return candidates

    @staticmethod
    def _dedupe_candidates(candidates):
        seen = set()
        deduped = []
        for candidate in candidates:
            if candidate.dedupe_key in seen:
                continue
            seen.add(candidate.dedupe_key)
            deduped.append(candidate)
        return deduped

    @staticmethod
    def _canonical_lookup_queries(analysis):
        if not analysis.cleaned_query:
            return []
        if analysis.protected:
            return [analysis.cleaned_query]
        queries = []
        for query in (analysis.normalized_query, analysis.cleaned_query):
            if query and query not in queries:
                queries.append(query)
        return queries

    def _lookup_canonical_candidates(self, analysis):
        index = getattr(self, "_canonical_index", None)
        if index is None:
            return []
        candidates = []
        reordered = index.lookup_reordered(analysis.normalized_query) if hasattr(index, "lookup_reordered") else None
        if reordered is not None:
            # "고구마돈가스" = DB row "돈가스 고구마" (grams still follow the user's name)
            doc = reordered.to_document()
            candidates.append(FoodSearchCandidate(
                document=doc, vector_score=0.0, source_query=analysis.normalized_query,
                source_query_index=_REORDERED_SOURCE_INDEX, original_rank=0, dedupe_key=build_food_candidate_dedupe_key(doc)))
        for lookup_index, query in enumerate(self._canonical_lookup_queries(analysis)):
            for original_rank, record in enumerate(index.lookup(query, limit=TOP_K)):
                doc = record.to_document()
                dedupe_key = build_food_candidate_dedupe_key(doc)
                candidates.append(
                    FoodSearchCandidate(
                        document=doc,
                        vector_score=0.0,
                        source_query=query,
                        source_query_index=-1 + lookup_index,
                        original_rank=original_rank,
                        dedupe_key=dedupe_key,
                    )
                )
        return self._dedupe_candidates(candidates)

    def _lookup_lexical_candidates(self, analysis):
        """Rows that name the query only as a parenthetical alias or a raw variety word, which the
        embedding search can miss. Appended last: a row already in the pool keeps its own rank.

        Each row carries its real embedding distance to the query (a vector search restricted to
        those rows), so a lexical hit still has to pass the similarity and lexical guards; when
        that distance is unavailable the rows are not offered at all."""
        index = getattr(self, "_canonical_index", None)
        store = getattr(self, "_vector_store", None)
        if index is None or store is None or not hasattr(index, "lookup_lexical") or analysis.protected:
            return []
        records = index.lookup_lexical(analysis.normalized_query, limit=TOP_K)
        ids = [r.metadata.get("food_id") for r in records if r.metadata.get("food_id")]
        if not ids:
            return []
        try:
            with self._lock:
                scored = store.similarity_search_with_score(
                    analysis.normalized_query, k=len(ids), filter={"food_id": {"$in": ids}})
        except Exception as exc:
            logger.debug("[food_engine] lexical rescoring failed: %s", sanitize_exception_for_log(exc))
            return []
        candidates = []
        for original_rank, (doc, distance) in enumerate(scored):
            candidates.append(FoodSearchCandidate(
                document=doc, vector_score=float(distance), source_query=analysis.normalized_query,
                source_query_index=_LEXICAL_SOURCE_INDEX, original_rank=original_rank,
                dedupe_key=build_food_candidate_dedupe_key(doc)))
        return candidates

    def _cooked_sibling(self, meta: dict, food_name: str) -> dict | None:
        """A dried pulse / pasta row ("병아리콩 ... 말린것") for a food the user ate cooked: its
        "말린것을 삶은 것" sibling row, unless the user said it was dried."""
        name = meta.get("name") or ""
        index = getattr(self, "_canonical_index", None)
        if (index is None or not hasattr(index, "lookup_name") or not name.endswith("말린것")
                or _DRIED_WORDS_RE.search(food_name or "")):
            return None
        # without the amount and in one spelling, as the row was found: 건병아리콩 100g, 건쭈꾸미
        food, state = _split_state(analyze_food_query_for_search(food_name).cleaned_query) or ("", "")
        if state == "말린" and _spelling_key(food) in _spelling_key(_name_key(name)):
            return None  # 건표고버섯 is dried 표고버섯; 건강콩 is not dried 강콩
        siblings = [index.lookup_name(name + suffix) for suffix in ("을 삶은 것", "을 삶은것")]
        # else the cooked row of a sibling variety (렌즈콩 … 갈색 말린것 -> 렌즈콩 … 빨간색 말린것을
        # 삶은 것): same first word and word count, one word different
        words = name.split()
        for record in index.lookup(meta.get("rep_name"), limit=200):
            m = re.match(r"^(.*말린것)을\s*삶은\s*것$", record.metadata.get("name") or "")
            other = m.group(1).split() if m else []
            if (len(other) == len(words) and other[0] == words[0]
                    and sum(a != b for a, b in zip(other, words)) <= 1):
                siblings.append(record)
        sibling = next((s for s in siblings if s is not None), None)
        if sibling is None:
            return None
        logger.info("[food_engine] dried row replaced by its cooked sibling")
        return dict(sibling.metadata)  # never the dried row's value where the cooked row has a blank

    @classmethod
    def _dedupe_results(cls, result_groups):
        candidates = cls._collect_candidates(
            result_groups,
            [str(index) for index, _ in enumerate(result_groups)],
        )
        return [
            (candidate.document, candidate.vector_score)
            for candidate in candidates[:TOP_K]
        ]

    def _csv_lookup(self) -> Optional[_CsvNameLookup]:
        index = getattr(self, "_canonical_index", None)
        if not isinstance(index, FoodCanonicalIndex):
            return None
        lookup = getattr(self, "_csv_names", None)
        if lookup is None or lookup.index is not index:
            lookup = self._csv_names = _CsvNameLookup(index)
        return lookup

    @staticmethod
    def _one_recipe(rows: list[FoodCanonicalRecord], unit) -> Optional[FoodCanonicalRecord]:
        """The row of one product name in the logged unit, None when its rows are different recipes."""
        if not rows or _bases_conflict(rows) or _conflicting_recipes(rows):
            return None  # each finds conflicts the other one lets through
        return _consensus_row(_rows_for_unit(rows, unit))

    def _reworded_rows(self, queries) -> Optional[list[FoodCanonicalRecord]]:
        """The rows of a product whose descriptor the user said in another place, for the vector search; None too
        when the table has a row of the very name, which the ranking finds."""
        lookup = self._csv_lookup()
        if lookup is None or any(_spelling_key(_name_key(query)) in lookup.spellings for query in queries):
            return None
        return lookup.reworded_rows(queries)

    @staticmethod
    def _rows_without_a_descriptor(queries, pool) -> list[FoodSearchCandidate]:
        """What may answer when a sibling told apart by its descriptor ranked first: the dishes of the shared
        name that say nothing the user did not."""
        def fits(meta, query):
            asked, theirs = set(_telling_words(query)), set(_telling_words(meta.get("name")))
            return (not (meta.get("data_type") or "").startswith("원재료")
                    and len(theirs & asked) >= _MIN_MOVED_WORDS - 1
                    and theirs - asked <= set(_telling_words(meta.get("rep_name")))
                    and not _is_sibling_product(meta, query) and not _is_sibling_by_words(meta, query))
        return [c for c in pool if any(fits(c.document.metadata or {}, query) for query in queries)]

    def _match_csv_row(self, analysis, queries, unit, respelled: bool = False) -> Optional[FoodCanonicalRecord]:
        """The CSV row that names the food, strongest evidence first: the exact name (of the alias
        target, then of the user's words, then in the DB's word order), the name without its state /
        size, the dish under its category, a raw variety, an ingredient in the state the user named, the
        name with a descriptor moved, a listed synonym, another spelling. A name that is known but
        ambiguous ends the search: weaker evidence must not decide it."""
        lookup = self._csv_lookup()
        if lookup is None:
            return None
        index = lookup.index
        keys = [_name_key(query) for query in queries]
        stated = [(*pair, _qualifiers(query)) for query in queries
                  if (pair := lookup.split_state(query)) is not None]
        reordered = [index.lookup_reordered(query) for query in queries]
        for key, qualifiers in [
            *((key, ()) for key in keys),
            # through the alias rules again: "구운닭가슴살" is their "닭가슴살 구운것"
            *((_name_key(analyze_food_query_for_search(f"{food} {state}것").normalized_query), qualifiers)
              for food, state, qualifiers in stated),
            *((_name_key(record.metadata.get("name")), ()) for record in reordered if record is not None),
        ]:
            if key in lookup.exact and _is_named_with(lookup.exact[key][0], qualifiers):
                return self._one_recipe(lookup.exact[key], unit)
        for table in (lookup.plain, lookup.variant, lookup.produce):
            for key in keys:
                if key in table:
                    if len({_name_key(row.metadata["name"]) for row in table[key]}) == 1:
                        return self._one_recipe(table[key], unit)  # 유자스무디 is 스무디 유자스무디, refused or not
                    return _consensus_row(_rows_for_unit(table[key], unit))
        for food, state, qualifiers in stated:
            rows = lookup.rows_in_state(food, state, qualifiers)
            if rows is not None:
                return _consensus_row(_rows_for_unit(rows, unit)) if rows else None
        reworded = lookup.reworded_rows(queries)
        if reworded is not None:
            return self._one_recipe(reworded, unit)
        if analysis.protected:
            return None
        for query, key in zip(queries, keys):
            rows = [r for r in index.lookup_lexical(query, limit=None) if _usable_nutrition(r.metadata)]
            if not rows:
                continue
            foods = {"".join(_name_words(r.metadata["name"])) for r in rows}
            if len(foods) > 1 or key in lookup.reps or not _names_the_same_food(rows[0].metadata, key):
                return None
            return _consensus_row(_rows_for_unit(rows, unit))
        if respelled:
            return None  # one respelling only: the others would lead back to the names already tried
        listed = set().union(*(lookup.spellings.get(_spelling_key(key), ()) for key in keys)).difference(keys)
        return self._match_csv_row(analysis, list(listed), unit, respelled=True) if len(listed) == 1 else None

    def _stated_state(self, analysis, queries) -> Optional[str]:
        """The state the user's own words name, or the ones that contradict each other: not the same as naming
        none, which any row fits. Unless the rest is an ingredient of the table, one syllable written onto it
        is no state (생선구이 is not a raw 선구이), and the state before a dish is that of its ingredient
        (말린 새우볶음 is fried)."""
        lookup, said = self._csv_lookup(), analysis.cleaned_query
        stated = lookup.read_state(said) if lookup is not None else None
        if stated is None:
            return None
        foods = {pair[0] for pair in map(lookup.read_state, queries) if pair is not None}
        glued = said.startswith(_WEAK_PREFIXES) and said.split()[0] not in _WEAK_PREFIXES
        known = not (foods.isdisjoint(lookup.ingredients) and foods.isdisjoint(lookup.unparsed_foods))
        if not known and (glued or stated[0].endswith(_COOKING_SUFFIXES)):
            return None
        return stated[1]

    def _in_another_state(self, meta: dict, state: str, food_name: str) -> bool:
        """Whether an ingredient row was measured in another state, and so was the cooked row that would
        replace it (삶은 병아리콩 may use the dried row: its sibling is boiled)."""
        if _fits_state(meta, state, food_name):
            return False
        sibling = self._cooked_sibling(meta, food_name)
        return sibling is None or not _fits_state(sibling, state, food_name)

    def _moist_cooked_keys(self, queries, state: str) -> set[tuple]:
        """The dedupe keys of the rows that may stand for the food in a state the table did not measure."""
        lookup = self._csv_lookup()
        if lookup is None or any(_spelling_key(_name_key(query)) in lookup.spellings for query in queries):
            return set()  # the table has a row of this very name and refused it: weaker evidence must not decide
        stated = [(pair[0], _qualifiers(query)) for query in queries
                  if (pair := lookup.split_state(query)) is not None]
        return {build_food_candidate_dedupe_key(row) for food, qualifiers in stated
                for row in lookup.moist_cooked_rows(food, state, qualifiers)}

    def _same_product_candidates(self, queries, pool) -> list[FoodSearchCandidate]:
        """What may answer for a labelled product when a sibling of it ranked first: the rows that name its label
        too (두유 검은콩 for 두유(검은콩)), else those of the bare name. Other members of the family are no closer
        than the sibling was."""
        lookup = self._csv_lookup()
        if lookup is not None and any(_spelling_key(_name_key(query)) in lookup.spellings for query in queries):
            return []  # the table has a row of this very name and refused it: weaker evidence must not decide
        bare, full = set(), set()
        for query in queries:
            food, label = _unlabelled_key(query), "".join(word for words in _labels(query) for word in words)
            bare.add(food)
            full.update((food + label, label + food))
        named, plain = [], []
        for candidate in pool:
            meta = candidate.document.metadata or {}
            if all(_is_sibling_product(meta, query) for query in queries):
                continue
            key = _unlabelled_key(meta.get("name"))
            keys = {key, key.removeprefix(_unlabelled_key(meta.get("rep_name")))}  # 떡볶이 치즈떡볶이
            if keys & full or (keys & bare and _labels(meta.get("name"))):
                named.append(candidate)
            elif keys & bare:
                plain.append(candidate)
        return named or plain

    def _in_logged_basis(self, meta: dict, unit) -> dict:
        """The row of the same name on the basis the unit asks for, when the one found is on the other: the
        ranking keeps a few hits only and need not have seen both. The row itself when there is no such row,
        it is incomplete, or the two bases describe different recipes."""
        want = preferred_basis_unit(unit)
        lookup = self._csv_lookup()
        if lookup is None or (meta.get("basis_unit") or "g") == want:
            return meta
        rows = lookup.exact.get(_name_key(meta.get("name")), [])
        logged = [r for r in rows if (r.metadata.get("basis_unit") or "g") == want]
        if not logged or _bases_conflict(rows) or _conflicting_recipes(rows):
            return meta
        record = _consensus_row(logged)
        return dict(record.metadata) if record is not None else meta

    def _settle_duplicates(self, meta: dict) -> Optional[dict]:
        """The row itself, unless other CSV rows of its name and basis contradict it: then the row most of
        them share, or None. The order they were found in does not say which was eaten."""
        lookup = self._csv_lookup()
        rows = lookup.exact.get(_name_key(meta.get("name")), []) if lookup is not None else []
        rows = [r for r in rows if r.metadata.get("basis_unit") == (meta.get("basis_unit") or "g")]
        if len(rows) < 2 or any(r.metadata.get("food_id") == meta.get("food_id") for _, r in _agreeing_rows(rows)):
            return meta
        record = _consensus_row(rows)
        return dict(record.metadata) if record is not None else None

    def search(self, food_name: str, amount=None, unit=None, small_portion: bool = False) -> Optional[dict]:
        if not self.available:
            return None
        food_name = _METHOD_PREFIX.sub("", (food_name or "").strip())
        back = _TAKEN_BACK_RE.match(food_name)
        if back and "(" not in back[1] and _read_state(back[1]) and not _read_state(food_name):
            food_name = back[2]  # 구운 감자 말고 감자: the ranking would still prefer the grilled row
        analysis = analyze_food_query_for_search(food_name)
        search_queries = build_food_search_queries(food_name)
        if not search_queries:
            return None

        # An explicitly named fresh variety is stronger evidence than a related drink or prepared dish.
        lookup = self._csv_lookup() if self._vector_store is not None else None
        acceptable_varieties = set()
        if lookup and (_read_state(food_name) or _name_key(food_name) in lookup.produce):
            # Keep a confirmed cooking state even when vectors yield no admissible row.
            # If several cultivars fit, the vector ranking may still choose among them.
            stated = lookup.split_state(food_name)
            qualifiers = _qualifiers(food_name)
            matching = lookup.rows_in_state(*stated, qualifiers) if stated else []
            record = self._match_csv_row(analysis, search_queries, unit)
            complex_rows = lookup.complex_states.get(stated, ()) if stated else ()
            alternatives = [row for row in complex_rows if _is_named_with(row, qualifiers)]
            if not record and qualifiers and len(alternatives) == 1 and not matching:
                # The user named the preceding step or part, e.g. 삶아서 말린 갯나물.
                record = self._one_recipe(alternatives, unit)
            if record and (_name_key(food_name) == _name_key(record.metadata["name"])
                           or (not alternatives and len(matching or ()) <= 1) or record in alternatives):
                return self._nutrition_result(
                    dict(record.metadata), 1.0, analysis.normalized_query, food_name, amount, unit, small_portion,
                    whole_name=True)

            if record:
                acceptable_varieties = {build_food_candidate_dedupe_key(row)
                                        for row in (matching or []) + alternatives}
                fallback = record

        result_groups = None
        if self._vector_store is not None:
            try:
                with self._lock:
                    result_groups = [
                        self._vector_store.similarity_search_with_score(query, k=FOOD_SEARCH_FETCH_K)
                        for query in search_queries
                    ]
            except Exception as exc:
                logger.warning("[food_engine] 벡터 검색 실패 → CSV 이름 매칭: %s", sanitize_exception_for_log(exc))
        if result_groups is None:
            record = self._match_csv_row(analysis, search_queries, unit)
            if record is None:
                return None
            return self._nutrition_result(
                dict(record.metadata), 1.0, analysis.normalized_query, food_name, amount, unit, small_portion,
                whole_name=True)

        reworded = self._reworded_rows(search_queries)
        if reworded is not None:
            # The ranking counts shared words only: a sibling (하늘솔 콩바 가당) ties with the product itself.
            record = self._one_recipe(reworded, unit)
            return record and self._nutrition_result(
                dict(record.metadata), 1.0, analysis.normalized_query, food_name, amount, unit, small_portion,
                whole_name=True)

        canonical_candidates = self._lookup_canonical_candidates(analysis)
        vector_candidates = self._collect_candidates(result_groups, search_queries)
        pool = self._dedupe_candidates(
            canonical_candidates + vector_candidates + self._lookup_lexical_candidates(analysis))
        candidates = rerank_food_candidates(analysis, pool, final_k=FOOD_SEARCH_FINAL_K)
        reordered = [c for c in canonical_candidates if c.source_query_index == _REORDERED_SOURCE_INDEX]
        if reordered and not any(_compact_name(c) == "".join(analysis.normalized_query.split()) for c in candidates):
            # the exact dish in MFDS word order beats the generic head row (돈가스 for 고구마돈가스)
            candidates = reordered + [c for c in candidates if c.dedupe_key != reordered[0].dedupe_key]
        if acceptable_varieties:
            if (not candidates or candidates[0].dedupe_key not in acceptable_varieties
                    or 1.0 - candidates[0].vector_score < SIMILARITY_THRESHOLD):
                return self._nutrition_result(
                    dict(fallback.metadata), 1.0, analysis.normalized_query, food_name, amount, unit, small_portion,
                    whole_name=True)
            # Unit preference below must not promote a different ingredient or preparation.
            candidates = [c for c in candidates if c.dedupe_key in acceptable_varieties]
        state = self._stated_state(analysis, search_queries)
        if state and candidates and self._in_another_state(candidates[0].document.metadata or {}, state, food_name):
            # Embeddings put every state of a food side by side, but 건표고버섯 has 8 times the energy of the
            # raw row: use the row the CSV names in that state, else the best hit that is not in another one
            # (a boiled row may stand for a steamed food when the table has nothing closer).
            record = self._match_csv_row(analysis, search_queries, unit)
            if record is not None:
                return self._nutrition_result(
                    dict(record.metadata), 1.0, analysis.normalized_query, food_name, amount, unit, small_portion,
                    whole_name=True)
            moist = self._moist_cooked_keys(search_queries, state)
            candidates = rerank_food_candidates(
                analysis, [c for c in pool if c.dedupe_key in moist
                           or not self._in_another_state(c.document.metadata or {}, state, food_name)],
                final_k=FOOD_SEARCH_FINAL_K)
        if candidates and all(_is_sibling_product(candidates[0].document.metadata or {}, query)
                              for query in search_queries):
            # A shared family name passes the similarity and lexical guards below, whichever product it is.
            record = self._match_csv_row(analysis, search_queries, unit)
            if record is not None:
                return self._nutrition_result(
                    dict(record.metadata), 1.0, analysis.normalized_query, food_name, amount, unit, small_portion,
                    whole_name=True)
            candidates = rerank_food_candidates(
                analysis, self._same_product_candidates(search_queries, pool), final_k=FOOD_SEARCH_FINAL_K)
        if candidates and all(_is_sibling_by_words(candidates[0].document.metadata or {}, query)
                              for query in search_queries):
            candidates = rerank_food_candidates(
                analysis, self._rows_without_a_descriptor(search_queries, pool), final_k=FOOD_SEARCH_FINAL_K)
        if not candidates:
            return None
        candidates = self._prefer_basis_unit(candidates, unit)

        # cosine space: score=거리(작을수록 유사), 코사인 유사도 = 1 - 거리
        doc = candidates[0].document
        distance = candidates[0].vector_score
        similarity = 1.0 - float(distance)
        meta_first = doc.metadata or {}
        query_compact = "".join((analysis.normalized_query or "").split())
        raw_name = meta_first.get("name") or ""
        paren_words = [w for part in re.findall(r"\(([^()]*)\)", raw_name) for w in re.split(r"[\s/,·]+", part)]
        head_words = [w for w in re.sub(r"\([^()]*\)", " ", raw_name).split()
                      if w not in {"생것", "구운것", "삶은것", "찐것", "볶은것", "튀긴것", "말린것", "데친것"}]
        # the queried name IS the row's food ("항정살" = "돼지고기 앞다리(항정살) 생것", "x" as the
        # head word): a weak embedding score must not hide it. A modifier word ("프로틴" in
        # "프로틴 돌체 라떼") is not that food.
        literal_hit = len(query_compact) >= 2 and (
            query_compact in paren_words or (head_words and head_words[-1] == query_compact))
        if similarity < SIMILARITY_THRESHOLD and not (literal_hit and similarity >= LITERAL_HIT_SIMILARITY):
            logger.debug("[food_engine] 임계값 미달: sim=%.3f", similarity)
            return None
        meta_top = doc.metadata or {}
        if similarity < LEXICAL_GUARD_SIMILARITY and not has_lexical_relation(
            analysis.normalized_query, meta_top.get("name") or "", meta_top.get("rep_name") or ""
        ):
            # Embedding neighbour only (맥주 -> 맥치킨 버거, 소주 -> 소금): not this food. Let the
            # LLM estimate stand instead of logging another food's macros.
            logger.debug("[food_engine] 어휘 불일치: sim=%.3f", similarity)
            return None
        meta_top = self._settle_duplicates(self._in_logged_basis(meta_top, unit))
        if meta_top is None:
            return None
        return self._nutrition_result(
            meta_top, similarity, analysis.normalized_query, food_name, amount, unit, small_portion)

    def has_conflicting_bases(self, food_name: str | None) -> bool:
        """Whether the rows of this name per 100 g and per 100 ml are different recipes. A row of that name found by
        its basis is then a guess: a stew is weighed or poured whatever is in it."""
        lookup = self._csv_lookup()
        if lookup is None or not food_name:
            return False
        keys = map(_name_key, build_food_search_queries(food_name))
        rows = next((lookup.exact[key] for key in keys if key in lookup.exact), [])
        return _bases_conflict(rows) or _conflicting_recipes(rows)

    def listed_name(self, food_name: str | None) -> Optional[str]:
        """The name under which the table writes this very dish in its category ("조림 돌배조림" for 돌배조림), if that is
        its only name there: not 무침 고춧가루 for 고춧가루, nor one of two categories that have such a dish, nor beside a row
        of the name itself, with a note or without.

        Read from the names alone, so that it is the same with and without a vector index: `search` finds one of the
        rows with it, and refuses a name whose rows are different recipes without it."""
        lookup, key = self._csv_lookup(), _name_key(food_name)
        if lookup is None or not key or any(key in table for table in (lookup.named, lookup.plain, lookup.produce)):
            return None
        names = [record.metadata["name"] for record in lookup.variant.get(key, ())]
        if len({_name_key(name) for name in names}) != 1:
            return None
        category, _, dish = names[0].partition(" ")
        if _name_key(dish) != key or not key.endswith(_name_key(category)):
            return None
        asked = _name_key(build_food_search_queries(food_name)[0])
        return names[0] if asked in (key, _name_key(names[0])) else None  # an alias rule may make it another food

    def measured_nutrition(self, food_name: str, amount, unit, estimate: dict) -> Optional[dict]:
        """The nutrition of a portion the user weighed or poured, when the rows of that very name per 100 g and per
        100 ml are different recipes, and `estimate` bears out the one of the logged basis (see `_bears_out`). None
        for everything else: the unit alone does not tell the recipe. Only the weight of a fried dish needs no
        estimate when its two rows are one recipe (see `_is_one_fried_dish`): just one of them was measured by weight.

        `estimate` has the macros and kcal of the whole portion (the keys of the result) from a source other than
        this table. The caller must know that the measure is the user's own."""
        lookup, want, grams = self._csv_lookup(), preferred_basis_unit(unit), resolve_portion_grams(None, amount, unit)
        if (lookup is None or not grams or portion_confidence(None, amount, unit) != "explicit"
                or not self.has_conflicting_bases(food_name)):
            return None
        key, query = _name_key(food_name), build_food_search_queries(food_name)[0]
        if _name_key(query) != key:
            return None  # an alias rule makes it another food
        rows = sorted((record.metadata for record in lookup.named.get(key, ())), key=lambda meta: meta["basis_unit"] != want)
        said = "".join(food_name.split()).casefold()
        if (sorted(meta["basis_unit"] for meta in rows) != ["g", "ml"]
                or len({(meta.get("rep_name"), meta.get("data_type")) for meta in rows}) > 1
                or any("".join(meta["name"].split()).casefold() != said for meta in rows)
                or not all(map(_is_complete_and_possible, rows))):
            return None  # not one food in two recipes, or a row that can be neither confirmed nor ruled out
        measured, other = rows
        eaten = {"basis_value": grams, "protein_g": estimate.get("protein_g"), "carb_g": estimate.get("carbs_g"),
                 "fat_g": estimate.get("fat_g"), "kcal": estimate.get("kcal")}
        weighed = want == "g" and is_measure_unit(unit)  # not a 근, whose weight depends on the food
        if not (weighed and _is_one_fried_dish(measured, other)) and not _bears_out(eaten, measured, other):
            return None
        return self._nutrition_result(dict(measured), 1.0, query, food_name, amount, unit, False,
                                      whole_name=True, as_it_is=True)

    def _nutrition_result(self, meta_top: dict, similarity: float, normalized_query: str, food_name: str,
                          amount, unit, small_portion: bool, whole_name: bool = False,
                          as_it_is: bool = False) -> Optional[dict]:
        """The matched row scaled to the eaten portion (shared by the vector and the CSV-only path). `as_it_is`: the
        row is the measured food, never replaced by a typical variant or a cooked sibling."""
        key = _name_key(normalized_query)
        meta = meta_top
        # A row named by the whole query is that recipe and keeps its own macros: rows that only contain
        # the name (떡볶이 매운치즈떡볶이 for 치즈떡볶이) are other dishes. The bare rep_name says no
        # recipe, so its row may still be an outlier among the variants.
        if not as_it_is and (
                key == _name_key(meta.get("rep_name")) or not (whole_name or key == _name_key(meta.get("name")))):
            meta = _median_density_row(meta_top, normalized_query) or meta_top
        if not as_it_is:
            meta = self._cooked_sibling(meta, food_name) or meta
        if meta is not meta_top:
            # the replacement may be on the other basis, or have conflicting duplicates, too
            meta = self._settle_duplicates(self._in_logged_basis(meta, unit))
            if meta is None:
                return None
        protein = meta.get("protein_g")
        carbs = meta.get("carb_g")   # CSV 컬럼명은 carb_g (출력은 carbs_g)
        fat = meta.get("fat_g")
        # 핵심 매크로가 전부 비어있으면 무의미한 매칭 → 폴백 (CSV 이름 매칭은 하나라도 비면 호출자의 추정치 유지)
        blanks = (protein, carbs, fat).count(None)
        if blanks == 3 or (whole_name and blanks):
            return None

        basis_value = meta.get("basis_value") or 100.0
        if not basis_value:
            basis_value = 100.0
        basis_unit = meta.get("basis_unit") or "g"

        grams = self._resolve_grams(food_name, amount, unit)
        if (grams is not None and (unit or "").strip() == "인분" and (meta.get("data_type") or "") == "음식"
                and portion_confidence(food_name, amount, unit) == "default" and not _protein_dense(meta)):
            # one serving of a prepared dish with no known serving (분짜, 쫄볶이 1인분): a meal portion,
            # not the 200 g raw-meat 1인분
            grams = float(amount) * _DISH_SERVING_G
        serving = serving_grams(food_name) if amount is None else None
        # the matched row's dish category refines blind table portions (공기 of any 밥류 row,
        # 접시 of a side dish, 전 pieces, 찜 home servings, banchan with no amount)
        category_grams = category_portion_grams(
            meta, food_name, amount, unit, grams if amount is not None else serving,
            basis_fallback=(grams is None and serving is None), small_portion=small_portion)
        if category_grams is not None:
            if amount is None:
                serving = category_grams
            else:
                grams = category_grams
        if grams is None and serving is not None:
            # 수량 미기재 → 1인분 기준 ("된장찌개 먹었어" 는 100g 이 아니라 한 그릇)
            factor = serving / float(basis_value)
            resolved_amount = 1.0
            resolved_unit = "인분"
            resolved_grams = serving
        elif grams is None:
            # 수량 없음 → basis(예:100g) 기준값 그대로, 수량은 basis 로 명시
            factor = 1.0
            resolved_amount = float(basis_value)
            resolved_unit = basis_unit
            resolved_grams = float(basis_value)
        else:
            factor = grams / float(basis_value)
            resolved_amount = float(amount)
            resolved_unit = unit
            resolved_grams = float(grams)

        def _scale(v):
            return round(v * factor, 1) if v is not None else None

        return {
            "protein_g": _scale(protein),
            "carbs_g": _scale(carbs),
            "fat_g": _scale(fat),
            "kcal": _scale(meta.get("kcal")),
            # 다영양소 (모델/프론트 확장 시 그대로 사용)
            "sugar_g": _scale(meta.get("sugar_g")),
            "fiber_g": _scale(meta.get("fiber_g")),
            "sodium_mg": _scale(meta.get("sodium_mg")),
            "source": "db",
            "matched_name": meta.get("name") or meta.get("rep_name"),
            "similarity": round(similarity, 3),
            "basis_value": float(basis_value),
            "basis_unit": basis_unit,
            "resolved_amount": resolved_amount,
            "resolved_unit": resolved_unit,
            "resolved_grams": round(resolved_grams, 1),
        }


# ── 프로세스 전역 싱글톤 ─────────────────────────────────────────
_engine_instance: Optional[FoodSearchEngine] = None
_engine_lock = threading.Lock()


def get_food_engine() -> FoodSearchEngine:
    """항상 인스턴스를 반환. 사용 불가 시 .available == False (search 는 None 반환)."""
    global _engine_instance
    if _engine_instance is None:
        with _engine_lock:
            if _engine_instance is None:
                _engine_instance = FoodSearchEngine()
    return _engine_instance
