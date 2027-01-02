"""Portion unit -> gram/ml conversion (single source for food_engine + diet_parser).

All values are estimated defaults. 1 ml is treated as 1 g (DB rows with
basis_unit=ml are scaled the same way).

Lookup order for (food, unit):
  1. per-food override by exact / compact / alias name ("계란" == "달걀")
  2. per-food override by head-noun suffix ("양념치킨" -> "치킨")
  3. generic per-unit default (never silently 100 g regardless of count)

An empty unit with a bare count ("계란 2") is treated as pieces for countable
foods, and as grams otherwise when the number is large (> _BARE_COUNT_MAX).
A large number whose pieces would weigh more than _BARE_COUNT_MAX_TOTAL_G
("우유 200") is grams for countable foods too.

A weight / volume spelling missing from the sets below is read as a count of
100 g pieces ("200미리" = 20 kg). diet_parser reads the same sets in the text
through logged_unit_words, so a spelling added here is known there as well. The
same goes for a spoon spelled in another language (_UNIT_SPELLINGS).
"""
from __future__ import annotations

import math
import re
import unicodedata

# curated_products compares units with these sets itself, so fullwidth letters are listed, not folded.
_ML_UNITS = {"ml", "밀리리터", "cc", "mL", "밀리", "미리", "미리리터", "씨씨", "㎖", "mℓ", "㏄",
             "milliliter", "milliliters", "millilitre", "millilitres", "mls", "ｍｌ", "ｃｃ"}
GRAM_UNITS = {"g", "gram", "grams", "그램", "그람", "gm", "gms", "ｇ"} | _ML_UNITS
_MG_UNITS = {"mg", "밀리그램", "밀리그람", "미리그램", "미리그람", "㎎", "milligram", "milligrams", "ｍｇ"}
_KG_UNITS = {"kg", "킬로", "킬로그램", "킬로그람", "키로", "키로그램", "키로그람", "㎏", "kilogram", "kilograms",
             "kilo", "kilos", "kgs", "ｋｇ"}
# 고기 "한 근" = 600 g (돼지·소 공통 관례)
_GEUN_UNITS = {"근"}
_LITER_UNITS = {"l", "리터", "ℓ", "liter", "liters", "litre", "litres", "ｌ"}
# Length sizes ("샌드위치 15cm", "30센치"): 15 cm is one standard piece, 30 cm two.
_LENGTH_UNITS = {"cm", "센치", "센티", "센티미터", "센치미터", "㎝", "centimeter", "centimeters", "centimetre",
                 "centimetres", "ｃｍ"}
_STANDARD_PIECE_CM = 15.0
# A pot ("꽃게탕 1냄비", "나는 1/4"): a 탕/전골/찌개 pot is cooked for the table (about four
# servings); any other dish in a pot (라면 한 냄비, 떡볶이 한 냄비) is one serving cooked in it.
_VESSEL_UNITS = {"냄비", "전골냄비"}
_SHARED_POT_SERVINGS = 4.0
_SHARED_POT_DISH_RE = re.compile(r"(?:탕|전골|찌개|샤브샤브|국)$")
_VESSEL_DEFAULT_SERVING_G = 400.0

# Generic per-unit defaults (used when no per-food override exists).
UNIT_DEFAULT_GRAMS: dict[str, float] = {
    "개": 100.0,
    "조각": 100.0,
    "캔": 355.0,
    "병": 500.0,
    "그릇": 400.0,
    "인분": 200.0,
    "봉지": 100.0,
    "팩": 200.0,
    "컵": 200.0,
    "잔": 250.0,
    "장": 20.0,
    "모": 300.0,
    "공기": 210.0,
    "스쿱": 30.0,
    "쪽": 10.0,
    "줄": 230.0,
    "알": 10.0,
    "접시": 300.0,
    "숟가락": 10.0, "숟갈": 10.0, "스푼": 10.0, "큰술": 12.0, "작은술": 4.0, "티스푼": 4.0,
    "큰 술": 12.0, "작은 술": 4.0,
    "술": 10.0,  # 밥 한 술. 큰술과 작은술은 별도의 단위로 보존한다.
}

# Another spelling of a unit above -> that unit, whose weight stays the only one (a "tbsp" is the 12 g 큰술, not
# 15 ml). Left out because they are no single unit: "T" / "t" (told apart by case, which is not kept), "oz"
# (weight or volume), "汤匙" (also any soup spoon).
_UNIT_SPELLINGS: dict[str, str] = {spelling: unit for unit, spellings in {
    "작은술": ("tsp", "tsps", "teaspoon", "teaspoons", "tea spoon", "tea spoons", "티 스푼", "小さじ"),
    "큰술": ("tbsp", "tbsps", "tbs", "tablespoon", "tablespoons", "table spoon", "table spoons",
             "테이블스푼", "테이블 스푼", "大さじ"),
    "스푼": ("spoon", "spoons"),
    "스쿱": ("scoop", "scoops"),
}.items() for spelling in spellings}

# Per-food overrides. Keys are compact (no whitespace) names.
# 라면: DB "라면" rows are the cooked dish (noodles + broth, ~82 kcal/100g),
# so one pack (120 g dry + water) is expressed as ~600 g cooked -> ~500 kcal.
FOOD_UNIT_GRAMS: dict[str, dict[str, float]] = {
    "계란": {"개": 50.0, "알": 50.0},
    "달걀": {"개": 50.0, "알": 50.0},
    "메추리알": {"개": 10.0, "알": 10.0},
    "사과": {"개": 200.0},
    "배": {"개": 400.0, "쪽": 400.0},  # "배 반쪽" = 0.5 쪽 = half a pear
    "귤": {"개": 80.0},
    "오렌지": {"개": 180.0},
    "키위": {"개": 90.0},
    "복숭아": {"개": 200.0},
    "토마토": {"개": 150.0},
    "방울토마토": {"개": 15.0, "알": 15.0},
    "고구마": {"개": 150.0},
    "라면": {"개": 600.0, "봉지": 600.0, "그릇": 600.0, "인분": 600.0},
    "컵라면": {"개": 300.0},
    "치킨": {"조각": 100.0, "개": 100.0, "마리": 800.0},  # cooked delivery chicken, edible ~800 g
    "피자": {"조각": 120.0},
    "케이크": {"조각": 100.0},
    "닭가슴살": {"개": 100.0, "팩": 100.0, "덩이": 100.0},
    "콜라": {"캔": 355.0, "병": 500.0, "잔": 250.0, "컵": 200.0},
    "사이다": {"캔": 355.0, "병": 500.0, "잔": 250.0, "컵": 200.0},
    "맥주": {"캔": 355.0, "병": 500.0, "잔": 500.0},
    "소주": {"병": 360.0, "잔": 50.0},
    "막걸리": {"병": 750.0, "잔": 200.0, "사발": 300.0},
    "와인": {"잔": 150.0, "병": 750.0},
    "파워에이드": {"병": 600.0, "캔": 355.0, "개": 600.0},
    "게토레이": {"병": 600.0, "캔": 355.0, "개": 600.0},
    "몬스터": {"캔": 355.0, "개": 355.0},
    "몬스터에너지": {"캔": 355.0, "개": 355.0},
    "몬스터울트라": {"캔": 355.0, "개": 355.0},
    "레드불": {"캔": 250.0, "개": 250.0},
    "한라봉": {"개": 250.0},
    "천혜향": {"개": 220.0},
    # whole produce eaten as "N개" (edible part, common market size)
    "용과": {"개": 350.0}, "자몽": {"개": 300.0}, "석류": {"개": 250.0}, "당근": {"개": 150.0},
    "양파": {"개": 200.0}, "파프리카": {"개": 150.0}, "피망": {"개": 100.0}, "레몬": {"개": 100.0},
    "라임": {"개": 70.0}, "자두": {"개": 70.0}, "천도복숭아": {"개": 150.0}, "살구": {"개": 40.0},
    "무화과": {"개": 50.0}, "홍시": {"개": 180.0}, "연시": {"개": 180.0}, "곶감": {"개": 40.0},
    "대추": {"개": 5.0, "알": 5.0}, "체리": {"개": 8.0, "알": 8.0}, "방울토마토": {"개": 15.0, "알": 15.0},
    "블루베리": {"알": 1.5}, "밤": {"개": 15.0, "알": 15.0}, "애호박": {"개": 300.0},
    "가지": {"개": 150.0}, "브로콜리": {"개": 300.0, "송이": 300.0}, "옥수수": {"개": 150.0},
    "찰옥수수": {"개": 150.0}, "고추": {"개": 15.0}, "풋고추": {"개": 15.0}, "마늘": {"쪽": 5.0, "알": 5.0},
    "금귤": {"개": 15.0}, "멜론": {"개": 1500.0, "조각": 150.0},
    "청하": {"병": 300.0, "잔": 50.0}, "청주": {"병": 300.0, "잔": 50.0}, "사케": {"병": 300.0, "잔": 50.0},
    "정종": {"병": 300.0, "잔": 50.0}, "고량주": {"잔": 30.0, "병": 500.0}, "백주": {"잔": 30.0, "병": 500.0},
    "보드카": {"잔": 40.0, "샷": 30.0}, "데킬라": {"잔": 40.0, "샷": 30.0}, "럼": {"잔": 40.0, "샷": 30.0},
    "복분자주": {"잔": 50.0, "병": 375.0}, "매실주": {"잔": 50.0, "병": 375.0}, "과실주": {"잔": 50.0, "병": 375.0},
    "과일소주": {"병": 360.0, "잔": 50.0, "캔": 355.0},
    **{brand: {"병": 360.0, "잔": 50.0} for brand in (
        "참이슬", "처음처럼", "진로", "진로이즈백", "대선", "새로", "좋은데이", "한라산", "잎새주", "c1", "시원",
        "맛있는참", "이제우린")},
    **{brand: {"병": 360.0, "잔": 50.0, "캔": 355.0} for brand in (
        "자몽에이슬", "청포도에이슬", "자두에이슬", "새로다래", "새로오미자")},
    **{brand: {"캔": 355.0, "개": 355.0, "병": 355.0} for brand in ("순하리", "순하리레몬진", "레몬진", "자몽진", "순하리자몽진")},
    "크로플": {"개": 70.0},
    "오메가3": {"알": 1.0, "캡슐": 1.0, "개": 1.0},
    "오메가": {"알": 1.0, "캡슐": 1.0, "개": 1.0},
    "멀티비타민": {"알": 1.2, "정": 1.2, "개": 1.2},
    "종합비타민": {"알": 1.2, "정": 1.2, "개": 1.2},
    "위스키": {"잔": 40.0, "샷": 30.0, "병": 700.0},
    "양주": {"잔": 40.0, "샷": 30.0, "병": 700.0},
    "하이볼": {"잔": 350.0, "캔": 355.0},
    "소맥": {"잔": 200.0},
    "생맥": {"잔": 500.0},
    "생맥주": {"잔": 500.0},
    "우유": {"팩": 200.0, "개": 200.0, "컵": 200.0, "잔": 200.0},
    "아메리카노": {"잔": 355.0, "컵": 355.0, "개": 355.0},
    "두부": {"모": 300.0},
    "김밥": {"줄": 230.0},
    "만두": {"개": 30.0},
    "햄버거": {"개": 220.0},
    "샌드위치": {"개": 200.0},
    "식빵": {"장": 35.0, "쪽": 35.0},
    "치즈": {"장": 20.0},
    "김": {"장": 2.0},
    "요거트": {"개": 85.0},
    # A plain-rice "그릇" is one 공기 (210g), not the 400g soup-bowl default.
    "쌀밥": {"공기": 210.0, "그릇": 210.0, "개": 210.0},
    # Piece weights of small items (one piece, not one generic 100 g serving).
    "초밥": {"개": 30.0, "피스": 30.0},
    "유부초밥": {"개": 30.0},
    "교자": {"개": 35.0},
    "왕교자": {"개": 35.0},
    "마카롱": {"개": 25.0},
    "인절미": {"개": 20.0, "조각": 20.0},
    "떡": {"개": 25.0, "조각": 25.0, "줄": 100.0},
    # 전·부침개 "한 장" is a pan-sized pancake, not a sheet of seaweed (장 = 20 g default)
    "전": {"장": 200.0, "개": 40.0, "조각": 50.0}, "부침개": {"장": 250.0}, "빈대떡": {"장": 250.0},
    "지짐이": {"장": 200.0}, "팬케이크": {"장": 80.0, "개": 80.0}, "핫케이크": {"장": 80.0, "개": 80.0},
    "빵": {"조각": 35.0}, "찹쌀떡": {"개": 60.0}, "꿀떡": {"개": 15.0}, "호떡": {"개": 80.0}, "모찌": {"개": 50.0}, "소박이": {"개": 60.0},
    "월남쌈": {"개": 40.0}, "꼬치": {"개": 80.0},
    # piece weights of common bakery / traditional snacks (one item as sold)
    "붕어빵": {"개": 60.0, "마리": 60.0}, "약과": {"개": 40.0}, "송편": {"개": 30.0}, "경단": {"개": 15.0},
    "다쿠아즈": {"개": 40.0}, "마카롱": {"개": 20.0}, "마들렌": {"개": 30.0}, "휘낭시에": {"개": 40.0},
    "쿠키": {"개": 20.0}, "머핀": {"개": 100.0}, "스콘": {"개": 100.0}, "크루아상": {"개": 60.0},
    "크로와상": {"개": 60.0}, "베이글": {"개": 110.0}, "에그타르트": {"개": 60.0}, "꽈배기": {"개": 70.0},
    "찐빵": {"개": 90.0}, "호빵": {"개": 90.0}, "만쥬": {"개": 30.0}, "소시지": {"개": 50.0},
    "닭가슴살소시지": {"개": 100.0}, "닭가슴살 소시지": {"개": 100.0},
    # whole-chicken dishes ordered by the bird
    "닭": {"마리": 1000.0}, "백숙": {"마리": 1000.0}, "찜닭": {"마리": 1200.0},
    "아몬드": {"알": 1.2, "개": 1.2, "줌": 25.0},
    "땅콩": {"알": 1.0, "개": 1.0, "줌": 25.0},
    "호두": {"알": 4.0, "개": 4.0, "줌": 25.0},
    # the same handful whichever nut it is (also the 25 g nut serving below), not a generic 100 g
    **{nuts: {"줌": 25.0} for nuts in ("견과", "견과류", "믹스넛", "캐슈넛")},
    "베이컨": {"장": 20.0, "줄": 20.0},  # a strip is the slice (장 default), not a 230 g roll of 김밥
    "달걀흰자": {"개": 33.0},
    "계란흰자": {"개": 33.0},
    "망고": {"개": 250.0},
    "오이": {"개": 200.0},
    "아보카도": {"개": 150.0},
    "크로와상": {"개": 60.0},
    "딸기": {"개": 15.0, "팩": 400.0},
    "블루베리": {"줌": 40.0, "컵": 150.0},
    "피자": {"조각": 120.0, "판": 950.0},
    "삼계탕": {"마리": 900.0, "그릇": 900.0},
    # Common piece / pack weights (식약처 1회 섭취참고량 · 일반 포장 기준).
    "새우": {"마리": 15.0, "개": 15.0},
    "너겟": {"조각": 17.0, "개": 17.0},
    "도넛": {"개": 60.0},
    "포도": {"송이": 400.0},
    "샤인머스캣": {"송이": 500.0, "알": 10.0},
    "수박": {"조각": 300.0},
    "멜론": {"조각": 150.0},
    "참외": {"개": 300.0},
    "두유": {"팩": 190.0, "개": 190.0},
    "오트밀": {"컵": 80.0},
    "버거": {"개": 190.0},
    "싸이버거": {"개": 230.0},
    "와퍼주니어": {"개": 180.0}, "와퍼쥬니어": {"개": 180.0},
    "와퍼": {"개": 280.0},
    "토스트": {"개": 40.0, "장": 40.0, "조각": 40.0},
    "라떼": {"잔": 355.0, "컵": 355.0},
    "버블티": {"잔": 500.0, "컵": 500.0},
    "김말이": {"개": 25.0},
    "새우튀김": {"마리": 25.0, "개": 25.0},
    "오징어튀김": {"개": 30.0},
    "파인애플": {"조각": 40.0},
    "복숭아": {"개": 200.0, "쪽": 200.0},
    "단감": {"개": 180.0},
    "감": {"개": 180.0},
    "감자": {"개": 130.0, "알": 130.0},
    "멜론": {"조각": 150.0, "통": 1500.0},
    "수박": {"조각": 300.0, "통": 5000.0},
    "단호박": {"통": 700.0, "개": 700.0},
    "바나나": {"개": 120.0, "송이": 720.0},
    "갈비": {"대": 100.0},
    "치즈스틱": {"개": 35.0},
    "삼각김밥": {"개": 110.0},
    "밥": {"공기": 210.0, "그릇": 210.0},
}

# One usual serving (g, ml treated as g) by dish-type head noun — restaurant / 1인분
# standard portions. The longest matching suffix wins ("떡국" beats "국").
SERVING_GRAMS_BY_SUFFIX: dict[str, float] = {
    # 국 · 찌개 · 탕
    "국": 350.0, "찌개": 400.0, "전골": 500.0, "탕": 700.0, "국밥": 700.0,
    "떡국": 600.0, "만두국": 600.0, "만둣국": 600.0, "육개장": 600.0, "해장국": 700.0,
    "순대국": 700.0, "순댓국": 700.0, "삼계탕": 900.0, "마라탕": 600.0,
    # 면
    "면": 600.0, "국수": 600.0, "우동": 600.0, "라면": 550.0, "라멘": 600.0, "소바": 400.0,
    "짬뽕": 800.0, "짜장면": 650.0, "자장면": 650.0, "냉면": 700.0, "칼국수": 750.0,
    "쌀국수": 700.0, "쫄면": 400.0, "파스타": 350.0, "스파게티": 350.0,
    # 밥 요리
    "비빔밥": 450.0, "덮밥": 450.0, "볶음밥": 350.0, "카레라이스": 450.0, "카레": 450.0,
    "오므라이스": 400.0, "김밥": 230.0, "쌀밥": 210.0, "밥": 210.0,
    "짬뽕밥": 750.0, "짜장밥": 500.0, "주먹밥": 120.0, "초밥": 250.0, "컵밥": 300.0, "솥밥": 450.0,
    # 일품 · 분식 · 고기
    "떡볶이": 300.0, "순대": 200.0, "정식": 500.0, "청국장": 300.0, "계란찜": 200.0, "수제비": 600.0,
    "찜": 400.0, "볶음탕": 500.0, "잡채": 200.0, "물회": 600.0, "프라푸치노": 473.0, "모카": 355.0,
    "마끼아또": 355.0, "녹차라떼": 355.0, "초코라떼": 355.0, "콜드브루": 473.0, "회": 250.0, "토스트": 40.0, "버블티": 600.0,
    "아몬드": 25.0, "견과": 25.0, "견과류": 25.0, "땅콩": 25.0, "호두": 25.0, "족발": 250.0, "보쌈": 250.0, "삼겹살": 200.0,
    "불고기": 200.0, "제육볶음": 250.0, "돈까스": 200.0, "돈가스": 200.0, "탕수육": 300.0,
    "꿔바로우": 300.0, "샐러드": 250.0, "치킨": 300.0, "감자튀김": 120.0,
    # 음료 (한 잔): 카페 에이드·스무디·차는 톨 사이즈보다 큰 컵이 기본
    "빙수": 500.0, "카푸치노": 355.0, "에이드": 450.0, "스무디": 400.0, "쉐이크": 400.0, "밀크티": 400.0, "차": 300.0, "식혜": 240.0,
    "아메리카노": 355.0, "커피": 355.0, "라떼": 355.0, "우유": 200.0, "콜라": 355.0,
}
# 컵 of a solid food with a cup-sized serving (감자튀김 120 g) is one serving; drinks keep 컵 =
# 200 ml, and handful-sized servings (견과 25 g) or table dishes (> 250 g) keep the default.
_CUP_SERVING_MIN_G = 100.0
_CUP_SERVING_MAX_G = 250.0
_LIQUID_NAME_RE = re.compile(
    r"커피|라떼|아메리카노|티$|차$|에이드|주스|스무디|쉐이크|음료|우유|식혜|콜라|사이다|맥주|국$|탕$|수프|스프")
_RICE_DISH_RE = re.compile(r"(?<!국)밥$")
# Units that mean "one serving of this dish" rather than a fixed weight.
_SERVING_UNITS = {"인분", "그릇", "접시", "개", "마리", "판", "공기", "대접", "뚝배기", "잔", "serving", "bowl", "plate"}


def serving_grams(food_name: str | None) -> float | None:
    """Grams in one usual serving of `food_name` (longest dish-type suffix), or None."""
    key = _food_key(food_name)
    if not key:
        return None
    try:  # search aliases name the same dish: "pho" -> 쌀국수, "카레" -> 카레라이스
        from engines.food.food_query_normalization import FOOD_SEARCH_ALIAS_RULES
        alias = FOOD_SEARCH_ALIAS_RULES.get((food_name or "").strip().lower()) or FOOD_SEARCH_ALIAS_RULES.get(key)
        if alias:
            key = _food_key(alias)
    except Exception:  # pragma: no cover - normalisation module always present in the app
        pass
    best = ""
    for suffix in SERVING_GRAMS_BY_SUFFIX:
        if key.endswith(suffix) and len(suffix) > len(best):
            best = suffix
    if best == "밥" and key != "밥" and not any(key[:-1].endswith(g) for g in _PLAIN_RICE_PREFIXES):
        # "잡채밥", "제육밥", "카레밥": a dish served over rice (덮밥 plate), not one bowl of rice
        return 400.0
    return SERVING_GRAMS_BY_SUFFIX.get(best)


# "보리밥", "현미밥", "햇반 같은 즉석밥", "찬밥": plain rice, one 공기
_PLAIN_RICE_PREFIXES = (
    "쌀", "흰", "백미", "보리", "현미", "잡곡", "흑미", "콩", "찹쌀", "오곡", "귀리", "기장", "수수", "율무",
    "공기", "공깃", "즉석", "햇", "찬", "식은", "곤약", "렌틸", "병아리콩", "오분도", "칠분도", "발아현미", "흑",
    "맨", "흰쌀", "누룽지", "곤드레", "영양", "약",
)


# Aliases resolved before the override lookup.
_FOOD_UNIT_ALIASES: dict[str, str] = {
    "삶은계란": "계란",
    "삶은달걀": "달걀",
    "구운계란": "계란",
    "계란후라이": "계란",
    "달걀후라이": "달걀",
    "흰쌀밥": "쌀밥",
    "공깃밥": "쌀밥",
    "공기밥": "쌀밥",
}

_BARE_COUNT_MAX = 20.0
# "아몬드 30" is 30 pieces, but 200 pieces of 우유 / 닭가슴살 (20-40 kg) is no portion: that number was
# a weight. Same cap as diet_parser._MAX_PLAUSIBLE_PORTION_G.
_BARE_COUNT_MAX_TOTAL_G = 3000.0
_QUANTITY_SUFFIX_RE = re.compile(r"\s*\d+(?:\.\d+)?\s*[가-힣A-Za-z]{0,3}\s*$")


def _compact(value: str | None) -> str:
    return "".join((value or "").split())


def _food_key(food_name: str | None) -> str:
    key = _compact(food_name)
    stripped = _QUANTITY_SUFFIX_RE.sub("", key)
    if stripped:
        key = stripped
    return _FOOD_UNIT_ALIASES.get(key, key)


_ONE_SYLLABLE_HEADS = frozenset({"떡", "전", "빵", "닭"})


def food_unit_override_key(food_name: str | None) -> str:
    """The FOOD_UNIT_GRAMS key that supplies `food_name`'s overrides ("" when none)."""
    key = _food_key(food_name)
    if not key:
        return ""
    if key in FOOD_UNIT_GRAMS:
        return key
    # Korean head noun is the last element: "양념치킨" -> "치킨", "삶은계란" -> "계란".
    best = ""
    for candidate in FOOD_UNIT_GRAMS:
        # one-syllable heads only for dish families whose head noun is one syllable (감자전, 찹쌀떡, 마늘빵)
        ok_len = len(candidate) >= 2 or candidate in _ONE_SYLLABLE_HEADS
        if ok_len and key.endswith(candidate) and len(candidate) > len(best):
            best = candidate
    return best


def food_unit_overrides(food_name: str | None) -> dict[str, float]:
    """Return per-food unit overrides (exact name first, then head-noun suffix)."""
    return FOOD_UNIT_GRAMS.get(food_unit_override_key(food_name), {})


def is_countable_food(food_name: str | None) -> bool:
    overrides = food_unit_overrides(food_name)
    return "개" in overrides or "알" in overrides


def _unit_key(unit: str | None) -> str:
    """`unit` as the tables spell it: "Tbsp." -> "큰술". Any unit without another spelling is only lower-cased."""
    u = (unit or "").strip().lower()
    spelled = " ".join(unicodedata.normalize("NFKC", u).rstrip(".").split())  # fullwidth letters, final dot, spaces
    return _UNIT_SPELLINGS.get(spelled, u)


# The same vessel or pack by another name, unless the food has its own weight for it (막걸리 한 사발).
_UNIT_SYNONYMS = {"봉": "봉지", "사발": "그릇"}


def _weighed_unit(food_name: str | None, unit: str | None) -> str:
    """The unit whose weight counts for `unit` of `food_name`."""
    u = _unit_key(unit)
    return u if u not in _UNIT_SYNONYMS or u in food_unit_overrides(food_name) else _UNIT_SYNONYMS[u]


def unit_to_grams(food_name: str | None, unit: str | None) -> float | None:
    """Grams per one `unit` of `food_name`. None for gram-like or unknown units."""
    u = _weighed_unit(food_name, unit)
    if not u or u in GRAM_UNITS:
        return None
    overrides = food_unit_overrides(food_name)
    if u in overrides:
        return overrides[u]
    return UNIT_DEFAULT_GRAMS.get(u)


def _portion_amount(amount) -> float | None:
    """`amount` as a number that can be eaten, or None (missing, not a number, NaN, infinite, negative)."""
    try:
        value = float(amount)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def resolve_portion_grams(food_name: str | None, amount, unit: str | None) -> float | None:
    """Total grams (ml treated as g) for an amount+unit. None when amount is missing or impossible."""
    amount = _portion_amount(amount)
    if amount is None:
        return None
    u = _weighed_unit(food_name, unit)
    if u in GRAM_UNITS:
        return amount
    if u in _MG_UNITS:
        return amount / 1000.0
    if u in _KG_UNITS:
        return amount * 1000.0
    if u in _GEUN_UNITS:
        return amount * 600.0
    if u in _LITER_UNITS:
        return amount * 1000.0
    if u in _LENGTH_UNITS:
        piece = unit_to_grams(food_name, "개") or 200.0
        return max(1.0, amount / _STANDARD_PIECE_CM) * piece if amount else 0.0
    if u in _VESSEL_UNITS:
        servings = _SHARED_POT_SERVINGS if _SHARED_POT_DISH_RE.search(_food_key(food_name)) else 1.0
        return amount * servings * (serving_grams(food_name) or _VESSEL_DEFAULT_SERVING_G)
    if not u:
        # Bare count: "계란 2" -> 2 pieces, not 2 g.
        if is_countable_food(food_name):
            pieces = food_unit_overrides(food_name)
            total = amount * pieces.get("개", pieces.get("알"))  # 마늘 only has a weight for 알
            return amount if amount > _BARE_COUNT_MAX and total > _BARE_COUNT_MAX_TOTAL_G else total
        serving = serving_grams(food_name)
        if serving is not None and amount <= _BARE_COUNT_MAX:
            return amount * serving  # "된장찌개 1" = one bowl
        if amount <= _BARE_COUNT_MAX:
            return amount * UNIT_DEFAULT_GRAMS["개"]
        return amount
    overrides = food_unit_overrides(food_name)
    if u == "컵" and u not in overrides and not _LIQUID_NAME_RE.search(_food_key(food_name)):
        # "감자튀김 한 컵": a snack served in a cup is one serving of it, not 200 ml of liquid
        serving = serving_grams(food_name)
        if serving is not None and _CUP_SERVING_MIN_G <= serving <= _CUP_SERVING_MAX_G:
            return amount * serving
    if u == "공기" and u not in overrides and _RICE_DISH_RE.search(_food_key(food_name)):
        return amount * UNIT_DEFAULT_GRAMS["공기"]  # one rice bowl of it, as `category_portion_grams` has it for 밥류 rows
    if u not in overrides and u in _SERVING_UNITS:
        serving = serving_grams(food_name)
        if serving is not None:
            return amount * serving  # "짬뽕 한 그릇", "칼국수 1인분", "돈까스 하나"
    per_unit = unit_to_grams(food_name, u)
    if per_unit is None:
        # Unknown count-like unit: one generic serving per count.
        per_unit = UNIT_DEFAULT_GRAMS["개"]
    return amount * per_unit


def portion_confidence(food_name: str | None, amount, unit: str | None) -> str:
    """How the grams of `resolve_portion_grams` were obtained.

    "explicit": the user gave a weight/volume (g, ml, mg, kg, 근, L).
    "exact":    a per-food table entry for this exact food (FOOD_UNIT_GRAMS or a serving entry
                whose key is the whole name), e.g. 계란 1개, 짜장면 1그릇.
    "suffix":   a head-noun guess (양념치킨 -> 치킨 조각, 잡채밥 -> 밥 = one rice bowl).
    "default":  a generic unit default with nothing known about the food (개 = 100 g).
    """
    u = _weighed_unit(food_name, unit)
    if any(u in units for units in (GRAM_UNITS, _MG_UNITS, _KG_UNITS, _GEUN_UNITS, _LITER_UNITS)):
        return "explicit"
    key = _food_key(food_name)
    if not key:
        return "inferred"
    try:
        from engines.food.food_query_normalization import FOOD_SEARCH_ALIAS_RULES
        alias = FOOD_SEARCH_ALIAS_RULES.get((food_name or "").strip().lower()) or FOOD_SEARCH_ALIAS_RULES.get(key)
    except Exception:  # pragma: no cover
        alias = None
    keys = {key} | ({_food_key(alias)} if alias else set())
    for k in keys:
        overrides = FOOD_UNIT_GRAMS.get(k, {})
        if u and u in overrides:
            return "exact"
        if (not u or u in _SERVING_UNITS) and k in SERVING_GRAMS_BY_SUFFIX:
            return "exact"
        if not u and ("개" in overrides or "알" in overrides):
            return "exact"
    # head-noun guesses: "양념치킨" -> 치킨 조각, "잡채밥" -> 밥 = one bowl
    suffix_overrides = food_unit_overrides(food_name)
    if (u and u in suffix_overrides) or (not u and is_countable_food(food_name)):
        return "suffix"
    if (not u or u in _SERVING_UNITS) and serving_grams(food_name) is not None:
        return "suffix"
    return "default"


def preferred_basis_unit(unit: str | None) -> str:
    """'ml' for liquid units, 'g' otherwise (used to pick among g/ml duplicate rows)."""
    u = (unit or "").strip().lower()
    if u in _ML_UNITS or u in _LITER_UNITS or u in {"캔", "병", "잔"}:
        return "ml"
    return "g"


# ---------- Category-level portion weights (the matched DB row's dish category) ----------
# Side-dish values: MFDS 식품영양성분 DB 음식 rows, 식품중량 column, school/home-meal rows per
# category (franchise rows and exact-100 g placeholders dropped), median rounded: 나물 50, 김치 51,
# 생채·무침 70, 조림 80. 장아찌/젓갈/볶음 and the plate weights are estimated house values.
# Per-dish MFDS weights are NOT used: they mix package sizes, school portions and servings.
# A side dish logged with no amount (and no dish-suffix serving): one banchan portion.
SIDE_DISH_SERVING_GRAMS: dict[str, float] = {
    "나물·숙채류": 50.0, "김치류": 50.0, "생채·무침류": 70.0, "장아찌·절임류": 40.0,
    "젓갈류": 20.0, "조림류": 80.0, "볶음류": 80.0,
}
_SIDE_DISH_MAX_PROTEIN = 8.0  # g/100 g: 멸치볶음/장조림-style protein dishes keep their basis
# "한 접시" of a side dish / pan dish is a shared plate of that dish type, not the 300 g default.
PLATE_GRAMS_BY_CATEGORY: dict[str, float] = {
    "나물·숙채류": 100.0, "김치류": 100.0, "생채·무침류": 150.0, "조림류": 120.0, "볶음류": 120.0,
    "전·적 및 부침류": 200.0, "찜류": 250.0, "구이류": 200.0,
}
_RICE_BOWL_G = 210.0
_JJIM_SUFFIX_SERVING_G = SERVING_GRAMS_BY_SUFFIX["찜"]
_JJIM_HOME_SERVING_G = 250.0
_JEON_PIECE_G = 25.0
_CUTLET_PIECE_G = 130.0  # "돈가스 한 장": one fried cutlet, not a 20 g sheet
# only cutlets: 깻잎튀김 / 김부각 / 고추튀김 "장" are 10-20 g sheets
_CUTLET_NAME_RE = re.compile(r"[가까]스|커틀릿|커틀렛|카츠|슈니첼")
# 전 sold as a pan-sized pancake: 개 of these is one pancake (the 장 weight), not a 25 g bite
_PANCAKE_JEON_RE = re.compile(r"파전|김치전|부추전|감자전|빈대떡|부침개|녹두전|장떡|배추전|메밀전|지짐|해물전")
# "조기찜 한 마리", "임연수 구이 한 마리": one fish (edible part), not one 400 g dish serving.
_FISH_PIECE_G = 120.0
_FISH_DISH_CATEGORIES = frozenset({"구이류", "찜류", "조림류", "튀김류"})
_NOT_FISH_RE = re.compile(r"닭|치킨|오리|칠면조|메추리|게|랍스터|가재|낙지|오징어|문어|주꾸미|쭈꾸미|새우|전복")
_EGG_WORDS_RE = re.compile(r"달걀|계란|오믈렛")


def _row_num(meta: dict, key: str) -> float:
    try:
        return float(meta.get(key) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def category_portion_grams(meta: dict | None, food_name: str | None, amount, unit: str | None,
                           grams: float | None, *, basis_fallback: bool = False,
                           small_portion: bool = False) -> float | None:
    """Portion grams from the matched dish row's MFDS category, or None to keep `grams`.

    `grams` is what the name/unit tables resolved (the suffix serving when no amount was given);
    `basis_fallback` says nothing resolved and the 100 g basis is in use. Rules (dish rows only):
      - 공기 of a 밥류 row is one rice bowl (210 g), whatever the X밥 prefix.
      - 접시 of a side/pan dish: category plate weight (vegetable 볶음 only; 잡채/마파두부 keep theirs).
      - 찜 that fell to the generic 400 g 찜 serving (접시 or no unit): a 250 g home serving.
      - 개 of a 전·적 row (호박전 2개): one small 25 g piece; egg rolls/omelettes excluded, and a
        pancake-type 전 (김치전 / 파전 1개) is one pan-sized pancake (the 장 weight).
      - 장 of a cutlet row (돈가스 / 생선가스 1장): one 130 g cutlet (other 튀김 sheets keep 장).
      - a low-protein side dish with no amount and no serving hit: one banchan portion.
    """
    if not meta or (meta.get("data_type") or "") != "음식":
        return None
    category = meta.get("major_category") or ""
    u = (unit or "").strip().lower()
    n = _portion_amount(amount) if amount is not None else 1.0
    if n is None:
        return None
    protein = _row_num(meta, "protein_g")
    kcal = _row_num(meta, "kcal")
    if amount is None:
        if basis_fallback and category in SIDE_DISH_SERVING_GRAMS and protein < _SIDE_DISH_MAX_PROTEIN:
            return SIDE_DISH_SERVING_GRAMS[category]
        if (category == "찜류" and not small_portion and grams is not None
                and grams >= _JJIM_SUFFIX_SERVING_G - 1):
            return _JJIM_HOME_SERVING_G
        return None
    if u == "공기" and category == "밥류":
        return _RICE_BOWL_G * n
    if u == "접시" and category in PLATE_GRAMS_BY_CATEGORY:
        if category == "볶음류" and not (protein < 5.0 and kcal < 120.0):
            return None
        return PLATE_GRAMS_BY_CATEGORY[category] * n
    if (category == "찜류" and u == "" and not small_portion and grams is not None
            and grams >= _JJIM_SUFFIX_SERVING_G * n - 1):
        return _JJIM_HOME_SERVING_G * n
    row_and_query = (meta.get("name") or "") + " " + (food_name or "")
    if (u == "개" and category == "전·적 및 부침류" and not _EGG_WORDS_RE.search(meta.get("name") or "")
            and "개" not in FOOD_UNIT_GRAMS.get(_food_key(food_name), {})):
        if _PANCAKE_JEON_RE.search(row_and_query):
            return (unit_to_grams(food_name, "장") or PLATE_GRAMS_BY_CATEGORY[category]) * n
        return _JEON_PIECE_G * n
    if u == "장" and category == "튀김류" and _CUTLET_NAME_RE.search(row_and_query):
        return _CUTLET_PIECE_G * n
    if (u == "마리" and category in _FISH_DISH_CATEGORIES and "마리" not in food_unit_overrides(food_name)
            and not _NOT_FISH_RE.search((meta.get("name") or "") + (food_name or ""))):
        return _FISH_PIECE_G * n
    return None


# ---------- Piece weights derived from MFDS multi-count dish rows ----------
# MFDS 통합식품영양성분정보(음식) 20260429 rows named "(N개입)" / "N개" with a real 식품중량:
# median 식품중량 / N per 대표식품명 (scripts/build_piece_weights.py; n = supporting rows).
# Fried / snack reps only: bakery multi-packs are mini breads and are skipped by the script, as
# are rows naming another cut (닭다리튀김_봉 = drumettes; 닭튀김 rows are all wings / tenders).
# Hand-set "개" weights above win; a new key keeps its head-noun entry's other units.
MFDS_PIECE_GRAMS: dict[str, float] = {
    "닭다리튀김": 82.0,  # n=1 (the "(1조각)" drumstick row)
    "도넛": 35.0,  # n=16
    "새우튀김": 25.0,  # n=2
    "츄러스": 62.1,  # n=2
    "치즈볼": 28.3,  # n=1
    "치즈스틱": 22.0,  # n=4
    "호떡": 49.0,  # n=1
}


def _merge_mfds_piece_grams() -> None:
    for key, grams in MFDS_PIECE_GRAMS.items():
        inherited = dict(food_unit_overrides(key))  # e.g. a suffix entry's 조각 keeps applying
        if "개" in inherited:
            continue
        inherited["개"] = grams
        FOOD_UNIT_GRAMS[key] = inherited


_merge_mfds_piece_grams()


# ---------- Unit words shared with diet_parser ----------
_MEASURE_UNITS = frozenset(
    unit.lower() for unit in GRAM_UNITS | _MG_UNITS | _KG_UNITS | _LITER_UNITS | _LENGTH_UNITS)


def is_measure_unit(word: str | None) -> bool:
    """`word` is a weight, volume or length: before a count it is the size of one piece, and never a food."""
    return (word or "").strip().lower() in _MEASURE_UNITS


# 술 is left out ("김밥 2 술 1병" is alcohol), and so is 근 ("피자 1/2 근데 ..." would become 0.5근).
_SPOON_UNITS = {"큰술", "큰 술", "작은술", "작은 술", "티스푼", "스푼", "숟가락", "숟갈",
                *_UNIT_SPELLINGS, "ｔｓｐ", "ｔｂｓｐ"}
# Words after a unit that are still about the same amount ("1키로 둘이서 나눠", "1큰술 반"). Any other word may
# be the food the amount belongs to ("치킨에 500cc 맥주") or say it was no food ("5키로 뛰고 닭가슴살").
_SAME_AMOUNT_WORDS = (
    "정도", "쯤", "먹", "마[시셨신심]", "아니", "말고", "넣", "구워", "사서", "시켜", "곁들[여였인임]", "반(?![가-힣])",
    "[아앗엇어](?![가-힣])", "정정",  # "1큰술 아 아니다 2큰술"
    "중(?:에서?)?(?![가-힣])",  # "1kg 중에 300g 남겼어"
    # at most one more word, unless it says they ate it: "5키로 혼자 뛰고 닭가슴살", but "1kg 둘이서 먹었는데 …"
    *(rf"{word}(?![가-힣])(?!\s+(?!먹|마[시셨신심]|나[눠누])[가-힣]+\s)" for word in ("[둘셋넷]이서?", "혼자", "같이", "다")))
_NO_OTHER_WORD = r"(?!\s+" + "".join(f"(?!{word})" for word in _SAME_AMOUNT_WORDS) + "[가-힣A-Za-z])"
_NOT_A_PIECE_SIZE = r"(?!\s*(?:[xX×*]\s*)?\d)"  # "1000mg 2알", "1.25L x 2병"
# the whole word, and not what was left: "밥 한 숟가락 남겼어", "한 숟가락 덜 먹었어"
_UNIT_WORD_END = "(?![A-Za-z])" + "".join(rf"(?!\s*(?:정도)?[은는만을를쯤]?\s*{word})" for word in (
    "남(?!김없이)[기김겼긴]", "덜(?![가-힣])", "버[리림렸]"))


def _any_unit_of(words: set[str]) -> str:
    """Regex for one of `words` in either case, longest first. Every letter is a [class]: the parser splits its
    list at "|" and takes a plain word as "a unit without a number is one of it", which is wrong for a weight."""
    return "(?:" + "|".join("".join(f"[{c}{c.upper()}]" for c in word)
                            for word in sorted(words, key=lambda word: (-len(word), word))) + ")"


MEASURE_UNIT_PATTERN = _any_unit_of(_MEASURE_UNITS)
MEASURE_OR_SPOON_PATTERN = _any_unit_of(_MEASURE_UNITS | _SPOON_UNITS)


def logged_unit_words(existing: str) -> str:
    """`existing` ("g|ml|개|...", the parser's regex alternatives) after the units this module converts.

    A unit the parser cannot read is dropped after a space ("1 큰술" -> 1 piece) and the LLM's macros are
    rescaled by the two weights. Without a space it is ignored and the LLM's item stays as it is, so there a
    unit is read only when it is clearly the amount.
    """
    every = (_MEASURE_UNITS | _SPOON_UNITS) - set(existing.split("|"))
    in_advance = every & {"미리"}  # "피자 반 미리 먹음", "만두 2 미리 먹음": after a space only for 10 and more
    kilograms = every & _KG_UNITS  # 키로 is also a distance: "5 키로 뛰고 닭가슴살"
    readings = (
        (r"(?<=\d)", every, _NOT_A_PIECE_SIZE + _NO_OTHER_WORD),
        (r"(?<!\d)", every - in_advance - kilograms, ""),
        (r"(?<!\d)", kilograms, _NO_OTHER_WORD),
        (r"(?<=\d\d\s)", in_advance, _NO_OTHER_WORD),
    )
    return "|".join([*(before + _any_unit_of(words) + _UNIT_WORD_END + after
                       for before, words, after in readings if words), existing])
