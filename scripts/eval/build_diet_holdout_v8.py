"""Build tests/evaluation/datasets/diet_eval_holdout_v8.jsonl (eighth blind held-out Korean diet-log set).

Purpose: a HELD-OUT set written blind to the pipeline's outputs, to measure generalisation of a parser that was tuned on
diet_eval_v1 / diet_eval_products_v1 / diet_eval_holdout_v1..v7. Every case is split "test", tagged set:holdout_v8
plus persona:<x>, style:<y> and domain:<z> (domain of the main = first required item).

v8 rotates the GENERATOR again. Personas and style framings differ from v4 (beginner/lifter/office/elderly/teen x
telegraphic/diary/typo/mixed/voice), v5 (pregnant/diabetic/nightshift/vegan/student/parent x kakao/list/oddnum/
honorific/english/emoji), v6 (soldier/rider/runner/couple/freelancer/shopowner x dictation/ask/afterthought/review/
banmal/memo) and v7 (hiker/gamer/roadtrip/bodyprofile/teacher/fieldworker x receipt/reply/dialect/timeline/regret/
slang); v1-v3 carry no persona/style tags:
  personas (>= 3 cases per persona x style cell; ~24 per persona):
                          sportsfan  (야구장·축구 직관/집관: 구장 매점, 치맥, 치킨 배달 - 장소·메뉴가 PC방 gamer와 다름)
                          camper     (캠핑·차박: 버너 조리, 고기 굽기, 라면·즉석밥 - 산행 간식 hiker와 다른 '조리' 맥락)
                          holiday    (명절·차례·가족 행사: 전, 송편, 갈비찜, 과일 - 계절 행사 음식, 기존 persona 없음)
                          caregiver  (병원 보호자·간병: 매점, 보호자식, 환자가 남긴 죽 - 기존 persona 없음)
                          salesrep   (외근 영업: 기사식당, 거래처 미팅 카페, 차 안 편의점, 접대 - 사무실 점심 office와 다름)
                          instructor (필라테스·요가 강사: 수업 사이 간단식, 그릭요거트·베리·브런치 - 체중 계량 중심의
                                      bodyprofile/lifter와 달리 가벼운 '카페형' 식사)
  styles (>= 3 per cell; tally is the smallest at 3 per persona). Each was checked against the texts (not only the
  tags) of the closest earlier style:
                          hashtag    (SNS 해시태그 나열 "#직관 #후라이드치킨 반마리") - vs v5 emoji: 음식이 이모지가 아니라
                                      '#붙은 단어'로 나옴, 기존 세트에 해시태그 표기 없음
                          caption    (사진 캡션 "📸 오늘의 한상: ~", "사진 속 ~") - vs v5 emoji: 이모지는 장식 1개 이하,
                                      '사진/사진 속/인증샷' 프레이밍이 핵심
                          planactual (계획 vs 실제 "~하려 했는데 결국 ~": 계획만 하고 안 먹은 음식은 정답에서 제외) -
                                      vs v7 regret(자책)·v6 afterthought(덧붙임): 계획 대비 결과 구조, 자책 어휘 없음
                          formal     (기록·보고체 "섭취 기록 — 중식: ~ 1인분 / 간식: ~", 조식·중식·석식·섭취 내역 등
                                      한자어 끼니명) - vs v5 list("점심: ~")·v6 memo("점심) ~1"): 보고 헤더 + 공식 어휘
                          ssul       (커뮤니티 썰체 "~썰) ... 먹음": 에피소드 제목 + 음슴체 + 결말) - vs v4 diary(~다체
                                      일기 서술): 제목형 '썰' 프레이밍과 음슴체 종결
                          tally      (회차·누적 표현 "오늘 커피 세 잔째", "3일째", "두 번째 끼니": 회차 숫자는 양이 아님) -
                                      vs v7 timeline(시각 표기): 시각이 아니라 서수·누적 회차
  natural mix (not adversarial): most cases are plain logs; sharing / ordered-vs-eaten / leftovers / partial eating /
                          planned-but-not-eaten appear where the persona would naturally say them. Numbers that are NOT
                          amounts (시각, 날짜, 회차 "3잔째", "7회") are traps (flag:non_amount_number, medium).
  domains (main item):    v7 domains + delivery (배달 치킨·피자·족발·짬뽕)

Labels describe what is CORRECT for a real person's meal, never what the code returns. Label sources (only these):
  - data/food_db/food_db_clean.csv          (generic foods: gold_food_ids + kcal/100 of those rows; rows trace to the
                                             MFDS/RDA/NIFS public composition tables in data/food_db/raw)
  - data/food_db/raw/식품의약품안전처_통합식품영양성분정보(가공식품)_20261111.csv
                                             (branded / packaged products: label values, asserted at build)
  - public common-knowledge Korean portion sizes (stated in each registry note / basis = the gram assumption)
engines/*, data/curated/*, processed_product_index.csv, LLM caches, eval harness internals, baselines and eval
reports/results were NOT consulted; the estimator was NOT run on this set. Registry entries marked "(v7)" are copied
from build_diet_holdout_v7.py (same DB/MFDS rows and portions).

Gold method = build_diet_holdout_v7.py, unchanged (schema of diet_eval_holdout_v7.jsonl):
  - names / gold_food_ids / amount / units / grams / kcal as in v7: generic kcal = min/max DB kcal/100 x grams, widened
    10% and +-5 kcal (solid foods use only their per-100g gold rows when any exist); product kcal = min/max MFDS label
    kcal/100 x single-unit size x quantity, widened 10%.
  - Sharing / partial eating: amount = [eaten share, literal total], grams = what the person actually ate.
  - Planned-but-not-eaten foods ("샐러드 먹으려 했는데", "햇반 대신") are not expected items (flag:planned_not_eaten).
  - Raw vs cooked: stated weighing state -> rows of that state only; unstated -> union (flag:raw_cooked).
  - Completeness (asserted): same-name food_db rows / same FOOD_NM MFDS rows are in gold or excluded with a reason.
  - Independence (asserted): near-duplicate texts (bigram Jaccard >= 0.4 vs the ten existing sets, the scratch inputs or
    an earlier v8 case) and repeated food combinations (item-for-item match vs any existing case or earlier v8 case)
    are DROPPED before ids are assigned.

Run:  PYTHONUTF8=1 python scripts/eval/build_diet_holdout_v8.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "data" / "food_db" / "food_db_clean.csv"
MFDS_PATH = ROOT / "data" / "food_db" / "raw" / "식품의약품안전처_통합식품영양성분정보(가공식품)_20261111.csv"
DATASETS = ROOT / "tests" / "evaluation" / "datasets"
OUT_PATH = DATASETS / "diet_eval_holdout_v8.jsonl"
EXISTING = [DATASETS / "diet_eval_v1.jsonl", DATASETS / "diet_eval_products_v1.jsonl",
            DATASETS / "diet_eval_holdout_v1.jsonl", DATASETS / "diet_eval_holdout_v2.jsonl",
            DATASETS / "diet_eval_holdout_v3.jsonl", DATASETS / "diet_eval_holdout_v4.jsonl",
            DATASETS / "diet_eval_holdout_v5.jsonl", DATASETS / "diet_eval_holdout_v6.jsonl",
            DATASETS / "diet_eval_holdout_v7.jsonl"]
TEMPLATE = DATASETS / "diet_eval_holdout_v7.jsonl"

KCAL_TOL = 0.10
NEAR_JACCARD = 0.4  # cases at or above this vs existing / earlier v8 texts are dropped
KCAL_ABS = 5.0
LLM = "llm_estimate_ok"
CUR = "curated"
G_ML = {"g": (1, 1), "ml": (1, 1)}
SET_TAG = "set:holdout_v8"
ID_PREFIX = "dh8_"
N_RANGE = (130, 150)   # asserted size of the written set
MIN_CELL = 3           # asserted minimum cases per persona x style cell

PERSONAS = ("sportsfan", "camper", "holiday", "caregiver", "salesrep", "instructor")
STYLES = ("hashtag", "caption", "planactual", "formal", "ssul", "tally")
DOMAINS = ("staple", "home", "restaurant", "street", "cafe", "cvs", "snack", "fruit", "school", "highway", "diet",
           "dessert", "delivery")
STYLE_NOISE = {"hashtag": ["해시태그"], "caption": ["사진캡션"], "planactual": ["계획대비실제"], "formal": ["기록체"],
               "ssul": ["썰체"], "tally": ["회차표현"]}
_EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
_LATIN_RE = re.compile(r"[A-Za-z]{2,}")


# ---------------------------------------------------------------------------
# Registry.  units: grams per ONE unit (lo, hi); serving: portion when no number is given.
#   F(...)  generic food: gold = DB ids (+ optional tokens); excl = {id: reason} for same-name rows left out
#   P(...)  branded product: mfds = [(FOOD_CD, kcal_per_100, "exact FOOD_NM")], units = single-unit size
# ---------------------------------------------------------------------------
def F(group, domain, names, gold, units=None, serving=None, note=None, excl=None):
    assert domain in DOMAINS, domain
    return dict(kind="generic", group=group, domain=domain, names=names, gold=gold, units=units or {}, serving=serving,
                est=None, est_basis=None, note=note, excl=excl or {})


def P(group, domain, names, mfds, units, serving, note, gold=(LLM, CUR), excl=None):
    assert domain in DOMAINS, domain
    return dict(kind="product", group=group, domain=domain, names=names, gold=list(gold), units=units, serving=serving,
                mfds=mfds, note=note, excl=excl or {})


GUK = {"그릇": (250, 350), "뚝배기": (250, 350), "bowl": (250, 350), **G_ML}
GUK_NOTE = "국·찌개 1그릇 250-350g"
NAMUL = {"접시": (60, 100), **G_ML}
NAMUL_NOTE = "나물·볶음·무침 반찬 1회 40-70g, 1접시 60-100g"
KIMCHI_NOTE = "김치 반찬 1회 30-60g"
NOODLE = {"그릇": (600, 800), "인분": (600, 800), "bowl": (600, 800), **G_ML}
NOODLE_NOTE = "국물 면 1그릇(국물 포함) 600-800g"
DRINK = {"잔": (350, 500), "cup": (350, 500), **G_ML}
DRINK_NOTE = "카페 음료 1잔(톨~그란데) 350-500ml"
TEA = {"잔": (250, 350), "cup": (250, 350), **G_ML}
TEA_NOTE = "전통차 1잔 250-350ml"


def BAG(g):
    return {"봉": (g, g), "봉지": (g, g), "개": (g, g)}


R = {
    # ---------------- staples (v7) ----------------
    "rice": F("밥", "staple", ["쌀밥", "밥", "공기밥", "공깃밥", "공밥", "흰쌀밥", "흰밥", "백미밥", "rice"], ["음식_011600", "음식_011599", CUR],
              units={"공기": (190, 230), "그릇": (190, 230), "개": (190, 230), "bowl": (190, 230), **G_ML}, serving=(190, 230),
              note="밥 1공기 210g(식약처 1회 제공량)"),
    "egg": F("계란유제품", "staple", ["계란", "달걀", "삶은계란", "삶은 계란", "삶은 달걀", "egg", "eggs", "boiled eggs"],
             [CUR, "원재_001702", "음식_017044", "원재_001700"], units={"개": (50, 60), "알": (50, 60)}, serving=(50, 60)),
    "americano": F("음료", "staple", ["아메리카노", "아아", "아이스 아메리카노", "아이스아메리카노", "커피", "americano", "iced americano"],
                   ["음식_009004", "음식_008945", "음식_008940", "음식_009005", "음식_008946"], units={"잔": (300, 500)}, serving=(300, 500)),
    "cola": P("음료", "staple", ["콜라", "코카콜라", "coke"],
              [("P109-401040100-0479", 43, "코카콜라"), ("P109-401040100-2381", 44, "코카콜라"), ("P109-401040100-2382", 44, "코카콜라")],
              {"캔": (250, 355), "잔": (200, 300), "개": (250, 355)}, (250, 355),
              "콜라 1캔 250-355ml; P109-401040100-1982(코카-콜라 158/100ml)는 1캔값 오기로 보고 제외"),
    "milk": F("음료", "staple", ["우유", "흰우유", "milk"], ["원재_001728", "음식_010323"],
              units={"잔": (200, 250), "컵": (200, 250), "팩": (200, 200), **G_ML}, serving=(200, 250),
              note="우유 1잔/1컵 200-250ml, 1팩 200ml"),
    "banana": F("과일", "staple", ["바나나", "banana"], ["원재_001183"], units={"개": (100, 130)}, serving=(100, 130),
                note="바나나 1개(가식부) 100-130g; 말린 바나나(원재_001184)는 다른 이름"),

    # ---------------- 구장·분식·길거리 (street) ----------------
    "gimbap": F("밥", "street", ["김밥", "야채김밥", "gimbap"], ["음식_017295", "음식_017294"],
                units={"줄": (200, 250), "알": (15, 25)}, serving=(200, 250), note="김밥 1줄 200-250g, 1알 15-25g (v7)"),
    "fries": F("빵과자", "street", ["감자튀김", "french fries", "프렌치프라이"], ["음식_017952", "음식_017935", "음식_017951"],
               units={"컵": (100, 150), "접시": (100, 150), "개": (100, 150)}, serving=(100, 150),
               note="감자튀김 1컵·1접시 100-150g; '감자튀김 프렌치 프라이' 행 포함 (v7)"),
    "dakgangjeong": F("고기", "street", ["닭강정", "sweet crispy chicken"], ["음식_017011"],
                      units={"컵": (150, 250), "인분": (150, 250), **G_ML}, serving=(150, 250),
                      note="닭강정 1컵·1인분 150-250g; DB의 유일한 닭강정 행은 100ml 기준(182)이라 매칭만 허용하고, kcal은 MFDS 가공식품 '닭강정' 품목(소스·전용유 제외, n=401) 사분위 209-300kcal/100g 사용 (v7)"),
    "hotdog": F("빵과자", "street", ["핫도그", "hot dog", "corn dog"], ["음식_002362", "음식_002307"], units={"개": (90, 130)},
                serving=(90, 130), note="핫도그 1개 90-130g; '핫도그 핫도그' 행 포함, 맛 변형 행은 다른 이름 (v7)"),
    "popcorn": F("빵과자", "street", ["팝콘", "popcorn"], ["음식_007019"],
                 units={"봉지": (60, 90), "봉": (60, 90), "컵": (60, 90)}, serving=(60, 90),
                 note="극장·구장 팝콘 1봉지(레귤러) 60-90g; '팝콘' 행, 카라멜(음식_007018)은 다른 이름"),
    "churros": F("빵과자", "street", ["츄러스", "churros"], ["음식_009918", "음식_009892", "음식_009919"], units={"개": (50, 80)},
                 serving=(50, 80), note="츄러스 1개(롱) 50-80g; '츄러스'·'츄러스 츄러스' 행, 필링·맛 변형 행은 다른 이름"),
    "grill_sausage": F("고기", "street", ["그릴소시지", "소시지 구이", "소시지구이", "구운 소시지", "소시지", "grilled sausage"],
                       ["음식_012957"], units={"개": (60, 90), "꼬치": (60, 90)}, serving=(60, 90),
                       note="그릴 소시지 1개(큰 것·꼬치) 60-90g; '소시지 그릴소시지' 행"),
    "tteokbokki": F("빵과자", "street", ["떡볶이", "tteokbokki"], ["음식_016227", "음식_016226"],
                    units={"인분": (250, 350), "접시": (250, 350), "컵": (150, 200)}, serving=(250, 350),
                    note="떡볶이 1인분 250-350g, 컵떡볶이 1컵 150-200g"),
    "hamburger": F("빵과자", "street", ["햄버거", "버거", "hamburger"], ["음식_002278", "음식_002277"], units={"개": (200, 250)},
                   serving=(200, 250), note="햄버거 1개 200-250g; 브랜드·메뉴명 행은 다른 이름"),

    # ---------------- 배달 (delivery) ----------------
    "fried_chicken": F("고기", "delivery", ["후라이드치킨", "후라이드 치킨", "후라이드", "프라이드치킨", "fried chicken"],
                       ["음식_016759"], units={"마리": (700, 1000), "조각": (50, 80), "개": (50, 80)}, serving=(150, 250),
                       note="후라이드 치킨 1마리(가식부·튀김옷 포함) 700-1000g, 1조각 50-80g; '닭튀김 후라이드 치킨' 행, 크리스피·핫·살살 등 수식어 행은 다른 이름"),
    "yangnyeom": F("고기", "delivery", ["양념치킨", "양념 치킨", "양념", "yangnyeom chicken"], ["음식_016839", "음식_016834"],
                   units={"마리": (700, 1000), "조각": (50, 80), "개": (50, 80)}, serving=(150, 250),
                   note="양념치킨 1마리(가식부·양념 포함) 700-1000g, 1조각 50-80g; '닭튀김 양념 치킨'·'닭튀김 오리지날 양념 치킨' 행, 매운양념·너겟 행은 다른 이름"),
    "pepperoni": F("빵과자", "delivery", ["페퍼로니 피자", "페퍼로니피자", "pepperoni pizza"], ["음식_003114", "음식_003181"],
                   units={"조각": (100, 150), "판": (800, 1200)}, serving=(200, 300),
                   note="페퍼로니 피자 L 1조각(1/8판) 100-150g; '피자 페퍼로니피자'·'피자 페퍼로니 피자' 행, 사이즈·크러스트 표기 행은 다른 이름"),
    # audit: "jjamppong" removed with its only case (dh8_097)
    "jokbal": F("고기", "delivery", ["족발", "jokbal"], ["음식_010061"], units={"인분": (200, 300), **G_ML}, serving=(200, 300),
                note="족발 1인분 200-300g, 중자(3-4인) 800-1000g"),

    # ---------------- 식당 (restaurant) ----------------
    "samgyeop_grilled": F("고기", "restaurant", ["삼겹살", "삼겹살구이", "구운 삼겹살", "grilled pork belly"], ["음식_013453", "원재_001355"],
                          units={"인분": (130, 170), **G_ML}, serving=(130, 170),
                          note="삼겹살구이 1인분(생 200g을 구운 뒤) 130-170g; '삼겹살구이' + '돼지고기 삼겹살(삼겹살) 구운것(팬)' 행; 고추장 행은 다른 이름"),
    "samgyeop_raw": F("고기", "restaurant", ["삼겹살", "생삼겹살", "raw pork belly"], ["원재_001353", "원재_001372"], units=G_ML,
                      serving=(180, 220), note="생것 무게 기준 -> '돼지고기 삼겹살(삼겹살) 생것'·'돼지고기 삼겹살 생것' 행"),
    "moksal_cooked": F("고기", "restaurant", ["목살", "목살구이", "목살 구이", "구운 목살", "grilled pork neck"], ["원재_001381"],
                       units={"인분": (130, 170), **G_ML}, serving=(130, 170),
                       note="조리 후 무게 기준 -> '돼지고기 목심(목심살) 구운것(팬)' 행; 1인분 130-170g"),
    "jeyuk": F("고기", "restaurant", ["제육볶음", "제육", "돼지고기볶음", "spicy stir-fried pork"], ["음식_016370", "음식_010082"],
               units={"인분": (150, 250), "접시": (150, 250), **G_ML}, serving=(150, 250),
               note="제육볶음 1인분 150-250g; '돼지고기볶음(제육볶음)' 100g 행 + 100ml 행 (v7)"),
    "doenjang": F("국찌개", "restaurant", ["된장찌개", "된찌", "doenjang jjigae"], ["음식_016312", "음식_016311"], units=GUK,
                  serving=(250, 350), note=GUK_NOTE + "; 부재료 표기 행은 다른 이름 (v7)"),
    "kimchi_jjigae": F("국찌개", "restaurant", ["김치찌개", "kimchi jjigae"], ["음식_017233", "음식_017234"],
                       units={**GUK, "인분": (250, 350)}, serving=(250, 350),
                       note=GUK_NOTE + "; 돼지고기·두부 등 부재료 표기 행은 다른 이름"),
    "sundae_gukbap": F("국찌개", "restaurant", ["순대국밥", "sundae gukbap"], ["음식_017618"],
                       units={"그릇": (600, 800), "뚝배기": (600, 800), "bowl": (600, 800), **G_ML}, serving=(600, 800),
                       note="순대국밥 1그릇(밥·국물 포함) 600-800g; '국밥 순대국밥' 행 (v7)"),
    "kongnamul_gukbap": F("국찌개", "restaurant", ["콩나물국밥", "bean sprout gukbap"], ["음식_007610"],
                          units={"그릇": (600, 800), "뚝배기": (600, 800), **G_ML}, serving=(600, 800),
                          note="콩나물국밥 1그릇(밥 포함) 600-800g; '콩나물국밥'(100ml) 행"),
    "yukgaejang": F("국찌개", "restaurant", ["육개장", "yukgaejang"], ["음식_010251", "음식_010250"],
                    units={"그릇": (400, 550), "뚝배기": (400, 550), **G_ML}, serving=(400, 550),
                    note="식당 육개장 1그릇 400-550g; 소고기·닭고기 표기 행은 다른 이름"),
    "samgyetang": F("국찌개", "restaurant", ["삼계탕", "samgyetang"], ["음식_013448", "음식_013447"],
                    units={"그릇": (800, 1000), "뚝배기": (800, 1000), "마리": (800, 1000), **G_ML}, serving=(800, 1000),
                    note="삼계탕 1그릇(영계 1마리·찹쌀·국물 포함) 800-1000g"),
    "kalguksu": F("면", "restaurant", ["칼국수", "kalguksu"], ["음식_009724", "음식_009723"], units=NOODLE, serving=(600, 800),
                  note=NOODLE_NOTE + "; 간편조리세트·해물 행은 다른 이름"),
    "mul_naengmyeon": F("면", "restaurant", ["물냉면", "냉면", "naengmyeon"], ["음식_017115", "음식_017116", "음식_014826"],
                        units=NOODLE, serving=(600, 800),
                        note=NOODLE_NOTE + "; '냉면 물냉면'(100g·100ml) + '물냉면'(100ml) 행"),
    "udon": F("면", "highway", ["우동", "udon"], ["음식_010357"], units=NOODLE, serving=(600, 800),
              note=NOODLE_NOTE + "; '우동'(100ml) 행 (v7)"),
    "donkatsu": F("고기", "restaurant", ["돈가스", "돈까스", "경양식 돈가스", "pork cutlet"], ["음식_016425", "음식_016424"],
                  units={"인분": (180, 260), "장": (180, 260), "접시": (180, 260), "개": (180, 260)}, serving=(180, 260),
                  note="돈가스 1인분·1장(소스 포함) 180-260g; 등심돈가스·김밥 돈가스 행은 다른 이름"),
    "gopchang": F("고기", "restaurant", ["곱창볶음", "야채곱창", "돼지곱창볶음"], ["음식_017827", "음식_017828"],
                  units={"인분": (250, 350), "접시": (250, 350), **G_ML}, serving=(250, 350),
                  note="곱창볶음 1인분(채소 포함) 250-350g; '곱창볶음 돼지고기' 행; 돼지껍데기 행은 다른 이름"),
    "omurice": F("밥", "restaurant", ["오므라이스", "omurice"], ["음식_010660", "음식_010659"],
                 units={"접시": (350, 450), "그릇": (350, 450), "인분": (350, 450)}, serving=(350, 450),
                 note="오므라이스 1접시 350-450g"),
    "bibimbap": F("밥", "restaurant", ["비빔밥", "bibimbap"], ["음식_013743", "음식_013742"],
                  units={"그릇": (400, 500), "bowl": (400, 500), **G_ML}, serving=(400, 500), note="비빔밥 1그릇 400-500g (v7)"),

    # ---------------- 집밥·명절·캠핑 (home) ----------------
    "budae": F("국찌개", "home", ["부대찌개", "budae jjigae"], ["음식_013807", "음식_013808"],
               units={"인분": (400, 500), "그릇": (400, 500), "냄비": (1600, 2000), **G_ML}, serving=(400, 500),
               note="부대찌개 1인분 400-500g, 4인 냄비 1600-2000g; 간편조리세트 행은 다른 이름"),
    "eomuktang": F("국찌개", "home", ["어묵탕", "오뎅탕", "어묵국", "fish cake soup"], ["음식_010920", "음식_010903"],
                   units={"그릇": (300, 400), **G_ML}, serving=(300, 400),
                   note="어묵탕 1그릇(어묵 포함) 300-400g; '어묵국(어묵탕)'(100g) + '어묵탕'(100ml) 행; 고춧가루·츠쿠네 행은 다른 이름"),
    "miyeokguk": F("국찌개", "home", ["미역국", "seaweed soup"], ["음식_014788", "음식_014787"], units=GUK, serving=(250, 350),
                   note=GUK_NOTE + "; 굴·홍합·참치 등 부재료 행은 다른 이름 (v7)"),
    "tteokguk": F("국찌개", "home", ["떡국", "rice cake soup"], ["음식_016237"], units={"그릇": (500, 700), "bowl": (500, 700), **G_ML},
                  serving=(500, 700), note="떡국 1그릇(국물 포함) 500-700g; 굴·소고기 등 부재료(100ml) 행은 다른 이름 (v7)"),
    "torangukk": F("국찌개", "home", ["토란국", "taro soup"], ["음식_007137", "음식_007136"], units=GUK, serving=(250, 350),
                   note=GUK_NOTE),
    "japchae": F("반찬", "home", ["잡채", "japchae"], ["음식_010136"], units={"접시": (100, 150), **G_ML}, serving=(60, 100),
                 note="잡채 반찬 1회 60-100g, 1접시 100-150g; 잡채밥·고추잡채 등은 다른 이름 (v7)"),
    "galbijjim": F("고기", "home", ["갈비찜", "소갈비찜", "galbi jjim"], ["음식_018016", "음식_018017"],
                   units={"인분": (250, 350), "그릇": (250, 350), "접시": (250, 350), "대": (70, 110), "개": (70, 110)},
                   serving=(250, 350),
                   note="갈비찜 1인분(뼈·무·당근 포함) 250-350g, 갈비 1대 70-110g; '갈비찜 소고기'·'갈비찜 고춧가루' 행"),
    "donggeurang": F("반찬", "home", ["동그랑땡", "완자전", "육원전"], ["음식_010389"], units={"개": (20, 30), "접시": (150, 250)},
                     serving=(60, 100), note="동그랑땡 1개 20-30g; '완자전 소고기(동그랑땡/육원전)' 행"),
    "dongtaejeon": F("반찬", "home", ["동태전", "pollack jeon"], ["음식_016406", "음식_016405"],
                     units={"장": (20, 30), "개": (20, 30), "접시": (150, 250)}, serving=(60, 100), note="동태전 1장 20-30g"),
    "sanjeok": F("고기", "home", ["산적", "꼬치산적", "sanjeok"], ["음식_013459", "음식_013068"],
                 units={"개": (40, 60), "꼬치": (40, 60)}, serving=(40, 60), note="산적 1꼬치 40-60g; '산적 돼지고기'·'소고기산적' 행"),
    "songpyeon": F("떡", "home", ["송편", "깨송편", "콩송편", "팥송편", "songpyeon"],
                   ["음식_012944", "음식_012945", "음식_012946", "음식_012947"], units={"개": (15, 25), "접시": (150, 250)},
                   serving=(75, 125), note="송편 1개 15-25g; 소(팥·콩·깨·검정콩) 4행 범위"),
    "sigeumchi": F("반찬", "home", ["시금치나물", "시금치무침", "seasoned spinach"], ["음식_011731", "음식_011730"], units=NAMUL,
                   serving=(40, 70), note=NAMUL_NOTE + "; 양념 표기 행은 다른 이름"),
    "baechu_kimchi": F("반찬", "home", ["배추김치", "김치", "kimchi"], ["음식_014367", "음식_014364", "음식_014365", "음식_014366"],
                       units=G_ML, serving=(30, 60), note=KIMCHI_NOTE + "; 재배시기 표기 3행 포함"),
    "kkakdugi": F("반찬", "home", ["깍두기", "cubed radish kimchi"], ["음식_017213", "음식_017214"], units=G_ML,
                  serving=(30, 60), note=KIMCHI_NOTE + " (v7)"),
    "dalgyalmari": F("반찬", "home", ["달걀말이", "계란말이", "rolled omelette"], ["음식_017039", "음식_017038"],
                     units={"조각": (25, 35), "개": (25, 35), "접시": (100, 150), **G_ML}, serving=(50, 70),
                     note="달걀말이 1조각 25-35g; 햄·채소·부추 등 부재료 표기 행은 다른 이름"),
    "gim": F("반찬", "home", ["조미김", "김", "도시락김", "seasoned laver"], ["음식_017300"],
             units={"봉": (4, 5), "봉지": (4, 5), "개": (4, 5)}, serving=(4, 5), note="도시락김 1봉 4-5g; '김구이 조미김' 행"),
    "beef_juk": F("밥", "home", ["소고기버섯죽", "소고기죽", "beef mushroom porridge"], ["음식_013078", "음식_013077"],
                  units={"그릇": (350, 500), **G_ML}, serving=(350, 500), note="죽 1그릇(포장 1인분) 350-500g"),
    "chaesojuk": F("밥", "home", ["야채죽", "채소죽", "vegetable porridge"], ["음식_009971", "음식_009970"],
                   units={"그릇": (350, 500), **G_ML}, serving=(350, 500), note="죽 1그릇(포장 1인분) 350-500g; '채소죽 달걀'은 다른 이름"),

    # ---------------- 과일·채소 (fruit) ----------------
    "apple": F("과일", "fruit", ["사과", "부사", "apple"], ["원재_001202", "원재_001203"],
               units={"개": (200, 280), "쪽": (25, 45), "조각": (25, 45)}, serving=(200, 280),
               note="사과 1개(가식부) 200-280g, 1쪽 25-45g (v7)"),
    "cucumber": F("채소", "fruit", ["오이", "생오이", "cucumber"], ["원재_000836", "원재_000839"], units={"개": (150, 250)},
                  serving=(150, 250), note="오이 1개 150-250g(생것) (v7)"),
    "watermelon": F("과일", "fruit", ["수박", "watermelon"], ["원재_001214"], units={"조각": (200, 350), "쪽": (200, 350)},
                    serving=(200, 350), note="수박 1조각·1쪽(가식부) 200-350g (v7)"),
    "pear": F("과일", "fruit", ["배", "신고배", "pear"], ["원재_001185", "원재_001187"],
              units={"개": (400, 600), "쪽": (50, 80), "조각": (50, 80)}, serving=(100, 160),
              note="배 1개(가식부) 400-600g, 1쪽 50-80g; '배 생것'·'배 신고 생것' 행"),
    "dangam": F("과일", "fruit", ["단감", "감", "sweet persimmon"],
                ["원재_001125", "원재_000036", "원재_000037", "원재_000038", "원재_000039"], units={"개": (150, 200), "쪽": (25, 40)},
                serving=(150, 200), note="단감 1개(가식부) 150-200g; '감 단감 생것' + 품종(부유·서촌조생·차랑·태추) 생것 행"),
    "gyul": F("과일", "fruit", ["귤", "감귤", "mandarin"], ["원재_001133"], units={"개": (70, 100)}, serving=(70, 100),
              note="귤 1개(가식부) 70-100g; '귤 온주밀감 생것' 행"),
    "blueberry": F("과일", "fruit", ["블루베리", "blueberry"], ["원재_001198", "원재_001200"],
                   units={"줌": (40, 60), "컵": (100, 150), **G_ML}, serving=(50, 100),
                   note="블루베리 한 줌 40-60g, 1컵 100-150g; 생것·얼린것 행"),
    "avocado": F("과일", "fruit", ["아보카도", "avocado"], ["원재_001218"], units={"개": (130, 170)}, serving=(65, 85),
                 note="아보카도 1개(가식부) 130-170g"),
    "cherry_tomato": F("채소", "fruit", ["방울토마토", "cherry tomato"], ["원재_000915"], units={"개": (12, 18), "알": (12, 18)},
                       serving=(100, 150), note="방울토마토 1개 12-18g"),
    "roasted_goguma": F("곡류", "fruit", ["군고구마", "구운 고구마", "roasted sweet potato"], ["원재_000337", "원재_000345", "원재_000348"],
                        units={"개": (150, 250), **G_ML}, serving=(150, 250),
                        note="군고구마 중 1개 150-250g; 고구마·밤고구마·호박고구마 구운것 행"),

    # ---------------- 식단 재료 (diet) ----------------
    "chicken_cooked": F("고기", "diet", ["닭가슴살", "구운 닭가슴살", "삶은 닭가슴살", "cooked chicken breast"],
                        ["원재_001315", "원재_001314"], units=G_ML, serving=(100, 150),
                        note="조리 후 무게 기준 -> 가슴(껍질 제거) 구운것(팬)·삶은것 행 (v7)"),
    "chicken_any": F("고기", "diet", ["닭가슴살", "chicken breast"], ["원재_001313", "원재_001314", "원재_001315"], units=G_ML,
                     serving=(100, 150), note="계량 상태 미기재 -> 가슴(껍질 제거) 생것·삶은것·구운것 행 모두 (v7)"),
    "goguma_steamed": F("곡류", "diet", ["고구마", "찐고구마", "찐 고구마", "steamed sweet potato"],
                        ["원재_000336", "원재_000344", "원재_000347"], units={"개": (150, 250), **G_ML}, serving=(150, 250),
                        note="찐고구마 중 1개 150-250g (v7)"),
    "hyunmi_bap": F("밥", "diet", ["현미밥", "brown rice"], ["음식_001990", "음식_001989", "원재_000152"],
                    units={"공기": (190, 230), "그릇": (190, 230), **G_ML}, serving=(190, 230),
                    note="밥 1공기 190-230g; '멥쌀밥 현미'(RDA 현미밥) 행 포함 (v7)"),
    "danhobak": F("채소", "diet", ["단호박", "찐 단호박", "kabocha"], ["원재_000955"],
                  units={"개": (600, 900), "조각": (80, 150), **G_ML}, serving=(100, 150),
                  note="찐 단호박 1회(1/4통) 100-150g, 1조각 80-150g; '호박 단호박 찐것' 행 (v7 + 조각)"),
    "greek_yogurt": F("계란유제품", "diet", ["그릭요거트", "그릭 요거트", "플레인 그릭요거트", "greek yogurt"], ["음식_010360"],
                      units={"컵": (100, 150), "개": (100, 150), **G_ML}, serving=(100, 150),
                      note="그릭요거트 1컵 100-150g; '요구르트(호상) 플레인그릭요거트' 행"),
    "oatmeal": F("곡류", "diet", ["오트밀", "oatmeal"], ["원재_019893"], units=G_ML, serving=(40, 50),
                 note="건조 오트밀 무게 기준 -> '오트밀' 행"),
    "almond": F("견과", "snack", ["아몬드", "almond"], ["원재_000490", "원재_000491"],
                units={"줌": (20, 30), "알": (1.1, 1.4), "개": (1.1, 1.4), **G_ML}, serving=(20, 30),
                note="아몬드 1알 1.1-1.4g, 한 줌 20-30g; 말린것·볶은것 행"),

    # ---------------- 디저트·베이커리 (dessert) ----------------
    "salt_bread": F("빵과자", "dessert", ["소금빵", "salt bread"], ["음식_013043", "음식_013039", "음식_014003"],
                    units={"개": (60, 80)}, serving=(60, 80), note="소금빵 1개 60-80g (v7)"),
    "bagel": F("빵과자", "dessert", ["베이글", "플레인 베이글", "bagel"], ["음식_013870", "음식_013880", "음식_013929"],
               units={"개": (100, 130)}, serving=(100, 130),
               note="플레인 베이글 1개 100-130g; '베이글 플레인베이글'·'베이글 플레인 베이글'·'베이글 베이글 플레인' 행"),
    "acai": F("빵과자", "dessert", ["아사이볼", "아사이 볼", "acai bowl"],
              ["음식_011155", "음식_011196", "음식_011256", "음식_011285", "음식_011287", "음식_011456", "음식_011526", "음식_011543"],
              units={"그릇": (250, 350), "bowl": (250, 350), **G_ML}, serving=(250, 350),
              note="아사이볼 1그릇(토핑 포함) 250-350g; DB 아사이볼 메뉴 8행(129-182kcal) 범위"),
    "castella": F("빵과자", "dessert", ["카스테라", "카스텔라", "castella"], ["음식_009733", "음식_009737"],
                  units={"개": (60, 100), "조각": (40, 60)}, serving=(60, 100),
                  note="개별포장 카스테라 1개 60-100g, 1조각 40-60g; '카스텔라 플레인 카스테라'·'클래식 카스테라' 행"),
    "egg_mayo": F("빵과자", "cvs", ["에그마요 샌드위치", "에그 마요 샌드위치", "에그샌드위치", "계란 샌드위치", "egg mayo sandwich"],
                  ["음식_013314", "음식_013322"], units={"개": (150, 200), "팩": (150, 200)}, serving=(150, 200),
                  note="편의점 샌드위치 1개(2-3쪽) 150-200g; '샌드위치 에그마요 샌드위치'·'샌드위치 에그 마요 샌드위치' 행"),
    "yakgwa": F("빵과자", "dessert", ["약과", "yakgwa"], ["음식_010959"], units={"개": (25, 45)}, serving=(25, 45),
                note="약과 1개(중) 25-45g; '약과' 행, 아카시아 허니 글레이즈드·쿠키 등은 다른 이름"),
    "yugwa": F("빵과자", "dessert", ["유과", "한과", "yugwa"], ["음식_010314"], units={"개": (10, 20)}, serving=(10, 20),
               note="유과 1개 10-20g"),
    "hodu": F("빵과자", "highway", ["호두과자", "walnut cake"], ["음식_006975", "음식_006977", "음식_006978"],
              units={"개": (13, 18), "알": (13, 18)}, serving=(40, 90), note="호두과자 1개 13-18g (v7)"),

    # ---------------- 음료 (cafe) ----------------
    "cafe_latte": F("음료", "cafe", ["카페라떼", "라떼", "cafe latte"], ["음식_009731"], units=DRINK, serving=(350, 500),
                    note=DRINK_NOTE + "; '카페라떼'(100ml) 행; 카라멜·시럽 행은 다른 이름"),
    "vanilla_latte": F("음료", "cafe", ["바닐라라떼", "바닐라 라떼", "vanilla latte"], ["음식_015799", "음식_015800", "음식_015803"],
                       units=DRINK, serving=(350, 500), note=DRINK_NOTE + "; '라떼 바닐라라떼 핫/아이스' + '라떼 바닐라' 행"),
    "ginger_tea": F("음료", "cafe", ["생강차", "ginger tea"], ["음식_013136", "음식_013134", "음식_013135"], units=TEA, serving=(250, 350),
                    note=TEA_NOTE + "; 핫·아이스 행(온도 미기재) (v7)"),
    "sikhye": F("음료", "home", ["식혜", "sikhye"], ["음식_011610", "음식_011605"],
                units={"잔": (200, 250), "컵": (200, 250), "그릇": (200, 250), **G_ML}, serving=(200, 250),
                note="식혜 1잔 200-250ml; '식혜'(100g) + '식혜 식혜 아이스(ICED)'(100ml) 행; 얼음동동·살얼음·단호박 등 수식어 행은 다른 이름"),
}

# ---------------- 브랜드 제품 (MFDS 가공식품 라벨; 각 행은 빌드 시 원본 CSV와 대조) ----------------
PR = {
    "makgeolli": P("음료", "restaurant", ["막걸리", "makgeolli"],
                   [("P115-101010100-0006", 63, "막걸리"), ("P115-101010100-0007", 56, "막걸리"), ("P115-101010100-0008", 63, "막걸리"),
                    ("P115-101010100-0001", 54, "막걸리(알코올 6)"), ("P115-101010100-0013", 43, "장수생막걸리"),
                    ("P115-101010100-0011", 41, "월매 막걸리"), ("P115-101010100-0012", 42, "월매 쌀막걸리")],
                   {"병": (750, 750), "잔": (150, 250), "사발": (200, 300)}, (200, 300),
                   "막걸리 1병 750ml, 1잔 150-250ml, 1사발 200-300ml (v7)"),
    "cass": P("음료", "cvs", ["카스", "카스 프레시", "카스맥주", "cass"], [("P115-104010400-0010", 49, "카스 프레시(CASS Fresh)")],
              {"캔": (355, 355), "개": (355, 355), "잔": (400, 500), "컵": (400, 500)}, (355, 355),
              "1캔 355ml(500ml 캔은 사례별 grams), 생맥주 1잔·1컵 400-500ml; 카스 0.0·올 제로는 다른 이름"),
    "sinramyeon": P("면", "cvs", ["신라면", "농심 신라면", "shin ramyun"],
                    [("P108-003000400-1040", 417, "신라면"), ("P108-003000400-1086", 417, "신라면"), ("P108-003000400-0925", 417, "신라면"),
                     ("P108-003000400-0970", 417, "신라면"), ("P108-003000400-0924", 417, "신라면"), ("P108-003000400-0138", 417, "신라면")],
                    BAG(120), (120, 120), "1봉 120g(조리 전 면+스프)"),
    "jinjjambbong": P("면", "cvs", ["진짬뽕", "오뚜기 진짬뽕"], [("P108-003000400-1075", 385, "진짬뽕"), ("P108-003000400-0247", 385, "진짬뽕")],
                      BAG(130), (130, 130), "1봉 130g; 진짬뽕Cup(75g)은 다른 이름"),
    "buldak": P("면", "cvs", ["불닭볶음면", "불닭"],
                [("P108-009000400-0125", 379, "불닭볶음면"), ("P108-009000400-0021", 379, "불닭볶음면"),
                 ("P108-009000400-0210", 379, "불닭볶음면"), ("P108-009000400-0194", 379, "불닭볶음면")],
                BAG(140), (140, 140), "1봉 140g(700g 행은 5개입 묶음)"),
    "yuk_sabal": P("면", "cvs", ["육개장사발면", "육개장 사발면"],
                   [("P108-003000400-0215", 436, "육개장사발면"), ("P108-003000400-0942", 436, "육개장사발면"),
                    ("P108-003000400-0870", 436, "육개장사발면"), ("P108-003000400-1087", 436, "육개장사발면"),
                    ("P108-003000400-0989", 436, "육개장사발면"), ("P108-003000400-0943", 436, "육개장사발면")],
                   {"개": (86, 86), "컵": (86, 86)}, (86, 86), "1개 86g"),
    "hetbahn": P("밥", "cvs", ["햇반", "즉석밥", "hetbahn"],
                 [("P123-201020300-6281", 150, "햇반"), ("P123-201020300-5470", 150, "햇반"), ("P123-201020300-2924", 150, "햇반")],
                 {"개": (210, 210), "공기": (210, 210)}, (210, 210), "1개 210g"),
    "wanggyoja": P("만두", "cvs", ["비비고 왕교자", "비비고왕교자", "왕교자"],
                   [("P123-302030100-0317", 190, "비비고 왕교자"), ("P123-302030100-0336", 205, "비비고왕교자")],
                   {"개": (33, 38)}, (165, 190), "1개 33-38g(1050g 봉 약 30개입의 낱개); 490g 봉 '비비고왕교자' 행 포함; Light는 다른 이름"),
    "merona": P("빵과자", "snack", ["메로나", "빙그레 메로나"],
                [("P102-101010100-2097", 160, "메로나"), ("P102-103010300-0733", 160, "메로나"), ("P102-103010300-0951", 160, "메로나"),
                 ("P102-103010300-0952", 160, "메로나"), ("P102-103010300-0950", 160, "메로나"), ("P102-103010300-0149", 160, "메로나")],
                {"개": (75, 75)}, (75, 75), "바 1개 75ml; 600ml 행은 홈타입(같은 kcal/100)"),
    "letsbe": P("음료", "cvs", ["레쓰비 마일드", "레쓰비마일드", "레쓰비"],
                [("P109-201020000-2603", 40, "레쓰비마일드"), ("P109-201020000-2438", 31, "레쓰비마일드"), ("P109-201020000-0098", 40, "레쓰비마일드")],
                {"캔": (175, 200), "개": (175, 200)}, (175, 200), "1캔 175ml(200ml 캔 행 31kcal 포함)"),
    "monchel": P("빵과자", "snack", ["몽쉘 오리지널", "몽쉘"],
                 [("P103-102020500-0404", 507, "몽쉘 오리지널"), ("P103-103020500-0078", 518, "몽쉘 오리지널"),
                  ("P103-102020500-4124", 507, "몽쉘 오리지널"), ("P103-102020500-4794", 507, "몽쉘 오리지널")],
                 {"개": (34, 34)}, (34, 34), "1개 34g(12개입 408g / 6개입 204g의 낱개)"),
    "oyes": P("빵과자", "snack", ["오예스", "oh yes"], [("P103-103020500-0122", 500, "오예스"), ("P103-103020500-0034", 500, "오예스")],
              {"개": (30, 30)}, (30, 30), "1개 30g(12개입 360g / 24개입 720g의 낱개)"),
    "kkul": P("빵과자", "snack", ["꿀꽈배기", "농심 꿀꽈배기"],
              [("P101-106000100-0302", 500, "꿀꽈배기"), ("P101-106000100-6281", 500, "꿀꽈배기"), ("P101-104000100-1900", 500, "꿀꽈배기"),
               ("P101-106000100-7143", 500, "꿀꽈배기"), ("P101-104000100-2343", 500, "꿀꽈배기")],
              BAG(90), (90, 90), "1봉 90g(300g 행은 대용량, kcal/100만 반영)",
              excl={"P101-106000100-6426": "SHANDONG DINGXIAN 수입 동명 제품(595kcal, 500g) - 농심 꿀꽈배기와 다른 제품"}),
    "squid_peanut": P("빵과자", "snack", ["오징어땅콩", "오리온 오징어땅콩"],
                      [("P101-106000100-7179", 496, "오징어땅콩"), ("P101-104000100-2377", 496, "오징어땅콩"),
                       ("P101-104000100-2378", 496, "오징어땅콩"), ("P101-106000100-1319", 490, "오징어땅콩")],
                      {"봉": (202, 202), "봉지": (202, 202), "줌": (20, 35)}, (202, 202), "1봉 202g, 한 줌 20-35g"),
    "kkokalcorn": P("빵과자", "snack", ["꼬깔콘 고소한맛", "꼬깔콘고소한맛", "꼬깔콘"],
                    [("P101-106000100-7140", 583, "꼬깔콘고소한맛"), ("P101-104000100-0885", 550, "꼬깔콘고소한맛")],
                    BAG(67), (67, 67), "1봉 67g(134g 행은 대용량, kcal/100만 반영)"),
    "maxbong": P("고기", "cvs", ["맥스봉 오리지널", "맥스봉", "maxbong"], [("P120-100010500-0033", 186, "맥스봉오리지널"), ("P120-100010500-0031", 171, "맥스봉"),
                  ("P120-100010500-0032", 148, "맥스봉 오리지널(어린이기호식품)"), ("P120-100010500-0096", 143, "맥스봉 더오리지널")],
                 {"개": (35, 35)}, (35, 35), "1개 35g(묶음의 낱개); 오리지널 계열 4행 143-186kcal/100g (v7)"),
    "pocari": P("음료", "cvs", ["포카리스웨트", "포카리", "pocari sweat"],
                [("P109-801080100-1518", 25, "포카리스웨트"), ("P109-801080100-5500", 25, "포카리스웨트")],
                {"캔": (245, 245), "병": (500, 620), "개": (245, 245)}, (245, 245), "1캔 245ml, 1병 500-620ml"),
    "hotsix": P("음료", "cvs", ["핫식스", "hot6"],
                [("P109-401040100-0991", 53, "핫식스"), ("P109-401040100-0604", 48, "핫식스"), ("P109-401040100-2189", 46, "핫식스"),
                 ("P109-401040100-2424", 46, "핫식스")], {"캔": (250, 250), "개": (250, 250)}, (250, 250),
                "1캔 250ml(355ml 캔 행은 kcal/100만 반영)"),
    "vita500": P("음료", "cvs", ["비타500", "비타 500", "vita500"],
                 [("P109-801080100-0632", 34, "비타500"), ("P109-801080100-0631", 50, "비타500")],
                 {"병": (100, 100), "개": (100, 100)}, (100, 100), "1병 100ml(1000·2500ml 행은 박스 표기, kcal/100만 반영)"),
    "banana_milk": P("음료", "cvs", ["바나나맛우유", "빙그레 바나나맛우유", "바나나우유"],
                     [("P119-204020400-0807", 80, "바나나맛우유"), ("P119-204020400-0200", 90, "바나나맛우유")],
                     {"개": (200, 240), "병": (200, 240)}, (200, 240), "단지 1개 200-240ml(MFDS 200ml 표기, 시판 240ml)"),
    "yakult": P("음료", "cvs", ["야쿠르트", "야쿠르트 오리지널"],
                [("P119-401040100-0311", 77, "야쿠르트 오리지널"), ("P119-401040100-0175", 69, "야쿠르트")],
                {"개": (65, 65), "병": (65, 65)}, (65, 65), "1개 65ml"),
    "maeil_dooyu": P("음료", "cvs", ["매일두유 99.9", "매일두유", "두유"],
                     [("P109-500050200-0515", 50, "매일두유 99.9"), ("P109-500050200-0516", 50, "매일두유 99.9")],
                     {"팩": (190, 190), "개": (190, 190)}, (190, 190), "1팩 190ml"),
    "birak": P("음료", "cvs", ["비락식혜", "비락 식혜"], [("P109-600080100-0039", 34, "비락식혜")],
               {"캔": (238, 238), "개": (238, 238)}, (238, 238), "1캔 238ml; 비락식혜 제로는 다른 이름"),
    "condition": P("음료", "cvs", ["컨디션 헛개", "컨디션", "헛개 컨디션"],
                   [("P109-801080100-1378", 30, "컨디션 헛개"), ("P109-801080100-2725", 60, "컨디션 헛개")],
                   {"병": (100, 100), "개": (100, 100)}, (100, 100), "1병 100ml; 동명 2행 30-60kcal/100ml"),
    "whitegold": P("음료", "cvs", ["맥심 화이트골드", "화이트골드 커피믹스", "화이트골드", "커피믹스"],
                   [("P109-202020000-0636", 417, "Maxim 화이트골드 커피믹스"), ("P109-202020000-0025", 427, "Maxim 화이트골드 커피믹스")],
                   {"봉": (11.7, 11.7), "개": (11.7, 11.7), "잔": (11.7, 11.7)}, (11.7, 11.7),
                   "스틱 1봉 11.7g(1잔 = 1봉 타서) (v7)"),
}
assert not set(R) & set(PR)
R.update(PR)
EXTRA_DENS: dict = {}  # no density outside DB/MFDS rows
# Solid foods whose only food_db rows are per-100ml take kcal/100g from MFDS processed-food labels (v7 rule).
EXTRA_DENS_G = {"dakgangjeong": (209.0, 300.0, "MFDS 가공식품 FOOD_NM에 '닭강정' 포함 행(소스·전용유 제외, n=401) 사분위 209-300kcal/100g")}

MULTIPACK = {"monchel", "oyes", "maxbong", "whitegold", "vita500", "wanggyoja", "buldak"}
COMPOUND = {"egg_mayo", "acai", "vanilla_latte"}
RAW_COOKED_KEYS = {"samgyeop_raw", "chicken_any", "chicken_cooked", "moksal_cooked"}


# ---------------------------------------------------------------------------
# Case DSL
# ---------------------------------------------------------------------------
def I(key, amt=None, unit=None, grams=None, optional=False, units_ok=None, note=None, low=False, gunit=None):
    """gunit = implied unit for a bare number without a unit word ("공기밥 1"): used for grams only, units -> []."""
    assert unit is None or gunit is None
    return dict(key=key, amt=amt, unit=unit, grams=grams, optional=optional, units_ok=units_ok, note=note, low=low,
                gunit=gunit)


CASES: list[dict] = []

# Product keys -> tokens that identify the transcribed SKU in the text (None = exempt: label spans same-name SKUs).
BRAND_TOKENS = {
    "cola": None, "makgeolli": None, "cass": ["카스"], "sinramyeon": ["신라면"], "jinjjambbong": ["진짬뽕"],
    "buldak": ["불닭"], "yuk_sabal": ["육개장사발면", "육개장 사발면"], "hetbahn": ["햇반"], "wanggyoja": ["왕교자"],
    "merona": ["메로나"], "letsbe": ["레쓰비"], "monchel": ["몽쉘"], "oyes": ["오예스"], "kkul": ["꿀꽈배기"],
    "squid_peanut": ["오징어땅콩"], "kkokalcorn": ["꼬깔콘"], "maxbong": ["맥스봉"], "pocari": ["포카리"],
    "hotsix": ["핫식스"], "vita500": ["비타500"], "banana_milk": ["바나나맛우유"],
    "yakult": ["야쿠르트"], "maeil_dooyu": ["매일두유"], "birak": ["비락"], "condition": ["컨디션"],
    "whitegold": ["화이트골드"],
}
UNBRANDED = "flag:unbranded"

SHARE = "flag:share"
SIZE = "flag:size"
PROD = "flag:product"
RANGE = "flag:range"
PART = "flag:partial"
NEG = "flag:negation"
CORR = "flag:correction"
TRAP = "flag:non_amount_number"
LEFT = "flag:leftover"
RAWC = "flag:raw_cooked"
MULTI = "flag:multipack_unit"
CMPD = "flag:compound_name"
PLAN = "flag:planned_not_eaten"
ORDER = "flag:ordered_vs_eaten"
VAGUE = "모호량"


def C(text, items, persona, style, noise=(), tags=(), conf="high", note=None, max_items=None, min_items=None):
    assert persona in PERSONAS, persona
    assert style in STYLES, style
    low_text = text.lower()
    tags = list(tags)
    keys = {it["key"] for it in items}
    if any(R[k]["kind"] == "product" for k in keys) and PROD not in tags:
        tags.append(PROD)
    if keys & MULTIPACK:
        tags.append(MULTI)
    if keys & COMPOUND:
        tags.append(CMPD)
    if keys & RAW_COOKED_KEYS and RAWC not in tags:
        tags.append(RAWC)
    unbranded = []
    for it in items:
        if R[it["key"]]["kind"] != "product":
            continue
        toks = BRAND_TOKENS[it["key"]]
        if toks is not None and not any(t.lower() in low_text for t in toks):
            unbranded.append(R[it["key"]]["names"][0])
    if unbranded:
        tags.append(UNBRANDED)
        if conf == "high":
            conf = "medium"
        extra = "브랜드 미기재 -> 대표 SKU 라벨: " + ", ".join(unbranded)
        note = f"{note}; {extra}" if note else extra
    if TRAP in tags and conf == "high":
        conf = "medium"
    nz = list(STYLE_NOISE[style]) + [n for n in noise if n not in STYLE_NOISE[style]]
    if _EMOJI_RE.search(text) and "이모지" not in nz:
        nz.append("이모지")
    if _LATIN_RE.search(text) and "영어혼용" not in nz:
        nz.append("영어혼용")
    if NEG in tags and "부정" not in nz:
        nz.append("부정")
    if CORR in tags and "정정" not in nz:
        nz.append("정정")
    CASES.append(dict(text=text, items=items, persona=persona, style=style, noise=nz, extra_tags=tags,
                      conf=conf, note=note, max_items=max_items, min_items=min_items))


SF, CP, HD, CG, SR, IN = PERSONAS
HT, CA, PA, FO, SU, TA = STYLES

# ============================== sportsfan (야구장·축구 직관/집관) ==============================
C("직관 승리 기념 #후라이드치킨 반마리 #카스 한캔 #야구장",
  [I("fried_chicken", 0.5, "마리"), I("cass", 1, "캔")], SF, HT)
C("#집관 #양념치킨 3조각 #포카리스웨트 한캔 오늘 연장까지 감", [I("yangnyeom", 3, "조각"), I("pocari", 1, "캔")], SF, HT)
C("#야구장먹방 #츄러스 1개 #그릴소시지 1개 #비타500",
  [I("churros", 1, "개"), I("grill_sausage", 1, "개"), I("vita500")], SF, HT)
C("#축구직관 #핫도그 하나 #포카리스웨트 한캔", [I("hotdog", 1, gunit="개"), I("pocari", 1, "캔")], SF, HT)
C("📸 3루 응원석 오늘의 한상: 컵떡볶이 한 컵이랑 그릴소시지 1개", [I("tteokbokki", 1, "컵"), I("grill_sausage", 1, "개")], SF, CA)
C("사진 속 저 팝콘 한 봉지 친구랑 반띵함 ㅎ 콜라 1캔은 내 거",
  [I("popcorn", (0.5, 1), "봉지", grams=(30, 45)), I("cola", 1, "캔")], SF, CA, tags=[SHARE],
  note="팝콘 1봉지 60-90g을 둘이 나눔 -> 30-45g")
C("경기 전 구장 앞에서 산 김밥 한 줄 + 바나나맛우유 하나, 직관 루틴 완성 📷",
  [I("gimbap", 1, "줄"), I("banana_milk", 1, gunit="개")], SF, CA)
C("치맥 인증샷 🍗🍺 후라이드 두 조각에 카스 생맥주 한 잔, 감자튀김은 조금",
  [I("fried_chicken", 2, "조각"), I("cass", 1, "잔"), I("fries", grams=(40, 80), note="'조금' -> 1컵 100-150g보다 적은 40-80g")],
  SF, CA, noise=[VAGUE], conf="medium", note="감자튀김 '조금'은 소량(40-80g)")  # audit: was full-cup default
C("야구장 가면 가볍게 먹으려 했는데 결국 후라이드 한 마리 시켜서 셋이 나눠 먹음. 콜라는 각자 한 캔",
  [I("fried_chicken", (1 / 3, 1), "마리", grams=(233, 333)), I("cola", 1, "캔")], SF, PA, tags=[SHARE, ORDER],
  note="후라이드 1마리 700-1000g을 셋이 나눔 -> 233-333g")
C("맥주는 참으려 했는데 카스 한 캔 마셔버렸고 감자튀김도 한 컵 먹음", [I("cass", 1, "캔"), I("fries", 1, "컵")], SF, PA)
C("샐러드 싸가려다 귀찮아서 구장 매점에서 핫도그 2개랑 바나나맛우유 하나 사 먹음", [I("hotdog", 2, "개"), I("banana_milk", 1, gunit="개")], SF, PA, tags=[PLAN],
  note="샐러드는 계획만")
C("직관 끝나고 국밥 먹기로 했다가 다들 피곤해서 편의점에서 신라면 하나 끓여 먹고 맥스봉 하나로 끝",
  [I("sinramyeon", 1, gunit="봉"), I("maxbong", 1, gunit="개")], SF, PA, tags=[PLAN], note="국밥은 계획만")
C("섭취 기록 / 경기장: 양념치킨 4조각, 감자튀김 1컵, 포카리스웨트 1캔",
  [I("yangnyeom", 4, "조각"), I("fries", 1, "컵"), I("pocari", 1, "캔")], SF, FO)
C("[직관 식단] 중식 – 김밥 1줄 / 간식 – 츄러스 1개, 포카리스웨트 1캔",
  [I("gimbap", 1, "줄"), I("churros", 1, "개"), I("pocari", 1, "캔")], SF, FO)
C("기록: 18시 입장 전 햄버거 1개, 7회 말에 팝콘 1봉지(혼자)", [I("hamburger", 1, "개"), I("popcorn", 1, "봉지")], SF, FO,
  tags=[TRAP], note="18시·7회는 양이 아님")
C("섭취 내역 - 카스 프레시 2캔, 그릴소시지 1개, 오징어땅콩 1/4봉지",
  [I("cass", 2, "캔"), I("grill_sausage", 1, "개"), I("squid_peanut", 0.25, "봉지")], SF, FO)
C("첫 직관 썰) 회사 동기들이랑 갔는데 줄이 미쳐서 닭강정 한 컵 겨우 사서 둘이 나눠 먹음. 포카리는 각자 한 캔씩 ㅋㅋ",
  [I("dakgangjeong", (0.5, 1), "컵", grams=(75, 125)), I("pocari", 1, "캔")], SF, SU, tags=[SHARE], note="닭강정 1컵 150-250g을 둘이 나눔")
C("우천취소 썰 푼다: 비 와서 조마조마하면서 매점 우동 한 그릇이랑 핫도그 하나 먹었는데 결국 취소됨 ㅋㅋㅋ",
  [I("udon", 1, "그릇"), I("hotdog", 1, gunit="개")], SF, SU)
C("목 쉰 썰) 응원가 부르다 목 나가서 포카리 한 캔 사 마시고 9회에 배고파서 츄러스 하나 더 먹음",
  [I("pocari", 1, "캔"), I("churros", 1, gunit="개")], SF, SU, tags=[TRAP], note="9회는 양이 아님")
C("한일전 썰: 혼자 보면서 페퍼로니 피자 L 한 판 시켰는데 두 조각 먹고 나머진 냉장고행, 꼬깔콘 고소한맛도 반 봉지 털었음",
  [I("pepperoni", 2, "조각"), I("kkokalcorn", 0.5, "봉지")], SF, SU, tags=[ORDER], note="1판 주문, 먹은 건 2조각")
C("오늘 치킨 두 번째... 아까 후라이드 2조각 먹었고 지금 양념 3조각에 카스 한 잔",
  [I("fried_chicken", 2, "조각"), I("yangnyeom", 3, "조각"), I("cass", 1, "잔")], SF, TA, tags=[TRAP], note="'두 번째'는 회차")
C("직관 3연전 마지막 날, 오늘은 소시지 구이 하나랑 카스 한 캔만", [I("grill_sausage", 1, gunit="개"), I("cass", 1, "캔")], SF, TA,
  tags=[TRAP], note="3연전은 양이 아님")
C("맥주 몇 캔째인지 모르겠다… 마지막으로 카스 한 캔 더 땄고 안주로 꿀꽈배기 반 봉지",
  [I("cass", 1, "캔"), I("kkul", 0.5, "봉지")], SF, TA, conf="medium", note="앞선 캔 수는 미기재 -> 이번 기록만")

# ============================== camper (캠핑·차박) ==============================
C("#캠핑 #삼겹살 2인분 #햇반 하나 #쌈채소는 패스", [I("samgyeop_grilled", 2, "인분"), I("hetbahn", 1, gunit="개")], CP, HT,
  tags=[NEG])
C("#차박 #신라면 1봉 #왕교자 4개 넣어서", [I("sinramyeon", 1, "봉"), I("wanggyoja", 4, "개")], CP, HT)
C("#불멍 #군고구마 2개 #메로나 1개", [I("roasted_goguma", 2, "개"), I("merona", 1, "개")], CP, HT)
C("#캠핑요리 #부대찌개 한냄비 넷이서 #공기밥 1",
  [I("budae", (0.25, 1), "냄비", grams=(400, 500)), I("rice", 1, gunit="공기")], CP, HT, tags=[SHARE],
  note="부대찌개 4인 냄비 1600-2000g을 넷이 나눔 -> 400-500g")
C("🏕️ 캠핑 아침, 버너에 끓인 어묵탕 한 그릇이랑 햇반 반 개", [I("eomuktang", 1, "그릇"), I("hetbahn", 0.5, "개")], CP, CA)
C("사진은 목살 한 판인데 나는 구운 거 기준 200g 정도 먹은 듯, 쌈 대신 배추김치 조금",
  [I("moksal_cooked", 200, "g"), I("baechu_kimchi")], CP, CA, conf="medium", noise=[VAGUE], note="판 전체가 아니라 먹은 200g(조리 후)")
C("바다 앞 차박 저녁 📷 비비고 왕교자 6개 구워서 + 카스 한 캔", [I("wanggyoja", 6, "개"), I("cass", 1, "캔")], CP, CA)
C("새벽 캠핑장 매점에서 산 레쓰비 마일드 하나랑 몽쉘 오리지널 2개, 그거 먹으면서 일출 구경함",
  [I("letsbe", 1, gunit="캔"), I("monchel", 2, "개")], CP, CA)
C("캠핑 가서 고기 적게 먹으려 했는데 생삼겹살 300g 산 거 혼자 다 구워 먹고 카스도 한 캔",
  [I("samgyeop_raw", 300, "g"), I("cass", 1, "캔")], CP, PA,
  note="생것 300g 계량")
C("라면은 하나만 끓이려다 너무 맛있어서 진짬뽕 두 봉 끓여서 둘이 나눠 먹고, 나는 계란 하나 더 넣어 먹음",
  [I("jinjjambbong", (1, 2), "봉", grams=(130, 130)), I("egg", 1, gunit="개")], CP, PA, tags=[SHARE], note="2봉을 둘이 -> 1인 1봉 130g")
C("아침은 시리얼로 대충 하려 했는데 캠핑장 옆 식당에서 김치찌개 1인분이랑 계란말이 두 조각",
  [I("kimchi_jjigae", 1, "인분"), I("dalgyalmari", 2, "조각")], CP, PA, tags=[PLAN], note="시리얼은 계획만")
C("다이어트 중이라 고구마만 먹을 계획이었는데 군고구마 1개에 꿀꽈배기 한 봉지 다 먹음",
  [I("roasted_goguma", 1, "개"), I("kkul", 1, "봉지")], CP, PA)
C("캠핑 1일차 식사 기록: 석식 – 목살구이 1인분, 배추김치 약간, 햇반 1개",
  [I("moksal_cooked", 1, "인분"), I("baechu_kimchi"), I("hetbahn", 1, "개")], CP, FO, tags=[TRAP], noise=[VAGUE])
C("조식 기록) 육개장사발면 1개, 삶은 달걀 2개", [I("yuk_sabal", 1, "개"), I("egg", 2, "개")], CP, FO)
C("섭취: 어묵탕 한 그릇 / 소시지 구이 2개", [I("eomuktang", 1, "그릇"), I("grill_sausage", 2, "개")], CP, FO)
C("기록 – 밤 간식: 오징어땅콩 한 줌, 카스 1캔", [I("squid_peanut", 1, "줌"), I("cass", 1, "캔")], CP, FO, conf="medium",
  noise=[VAGUE])
C("텐트 감금 썰) 비 와서 할 게 없어서 불닭볶음면 하나 끓였는데 너무 매워서 반만 먹고 바나나맛우유 하나로 진화함",
  [I("buldak", (0.5, 1), "봉", grams=(70, 70)), I("banana_milk", 1, gunit="개")], CP, SU, tags=[PART], note="1봉 140g 중 절반")
C("애들이랑 첫 캠핑 썰: 정신없어서 목살구이 1인분 겨우 먹고 애들이 남긴 햇반 반 공기 정도 해치움",
  [I("moksal_cooked", 1, "인분"), I("hetbahn", 0.5, "공기")], CP, SU, tags=[LEFT])
C("산속 캠핑장 얼어 죽을 뻔한 썰) 너무 추워서 화이트골드 두 봉 연달아 타 마시고 군고구마도 하나 까먹음",
  [I("whitegold", 2, "봉"), I("roasted_goguma", 1, gunit="개")], CP, SU)
C("수박 통째 썰: 친구가 아이스박스에 수박을 통으로 들고 옴. 나는 큰 조각 두 개 먹고 맥주는 사양, 메로나 하나로 마무리",
  [I("watermelon", 2, "조각", grams=(500, 700), note="'큰 조각' 250-350g"), I("merona", 1, gunit="개")], CP, SU, tags=[NEG, SIZE], conf="medium")
C("캠핑 둘째 날 아침: 남은 부대찌개 1인분 데워서 햇반 하나랑", [I("budae", 1, "인분"), I("hetbahn", 1, gunit="개")], CP, TA,
  tags=[TRAP, LEFT])
C("오늘 세 끼째 고기… 저녁엔 소시지 구이 3개랑 오이 하나로 끝", [I("grill_sausage", 3, "개"), I("cucumber", 1, gunit="개")], CP, TA,
  tags=[TRAP])
C("캠핑 3박 중 마지막 밤, 남은 고기 털이로 목살 구운 거 150g이랑 신라면 반 봉",
  [I("moksal_cooked", 150, "g"), I("sinramyeon", 0.5, "봉")], CP, TA, tags=[TRAP, LEFT])

# ============================== holiday (명절·가족 행사) ==============================
C("#추석 #송편 5개 #식혜 한잔 #배부름", [I("songpyeon", 5, "개"), I("sikhye", 1, "잔")], HD, HT)
C("#설날 #떡국 한그릇 #동그랑땡 4개 #세배", [I("tteokguk", 1, "그릇"), I("donggeurang", 4, "개")], HD, HT)
C("#명절 #갈비찜 1인분 #잡채 한접시 #흰밥 한공기",
  [I("galbijjim", 1, "인분"), I("japchae", 1, "접시"), I("rice", 1, "공기")], HD, HT)
C("#제사음식 #동태전 3장 #산적 2개 #배 한쪽", [I("dongtaejeon", 3, "장"), I("sanjeok", 2, "개"), I("pear", 1, "쪽")], HD, HT)
C("할머니 댁 상차림 사진 📷 나는 토란국 한 그릇이랑 밥 반 공기만", [I("torangukk", 1, "그릇"), I("rice", 0.5, "공기")], HD, CA)
C("엄마표 약과 2개랑 생강차 한 잔, 명절 끝 디저트 타임 📸", [I("yakgwa", 2, "개"), I("ginger_tea", 1, "잔")], HD, CA)
C("사진은 큰 상인데 내 접시엔 시금치나물 조금, 동그랑땡 3개, 쌀밥 한 공기",
  [I("sigeumchi"), I("donggeurang", 3, "개"), I("rice", 1, "공기")], HD, CA, noise=[VAGUE])
C("조카들이랑 빚은 송편 사진! 근데 나는 3개만 먹고 단감 1개", [I("songpyeon", 3, "개"), I("dangam", 1, "개")], HD, CA)
C("명절엔 적게 먹자 다짐했는데 갈비찜 두 그릇에 식혜까지 마심", [I("galbijjim", 2, "그릇"), I("sikhye")], HD, PA)
C("전은 안 먹으려 했는데 동태전 다섯 장 집어먹고 유과도 2개", [I("dongtaejeon", 5, "장"), I("yugwa", 2, "개")], HD, PA)
C("다이어트 식단 지키려다 큰집 가서 떡국 반 그릇에 동태전 두 장만 먹음, 선방",
  [I("tteokguk", 0.5, "그릇"), I("dongtaejeon", 2, "장")], HD, PA)
C("과일은 한 조각만 먹으려 했는데 결국 단감 2개랑 배 3쪽", [I("dangam", 2, "개"), I("pear", 3, "쪽")], HD, PA)
C("섭취 기록(설 당일) — 조식: 떡국 1그릇 / 중식: 갈비찜 1인분, 백미밥 2/3공기",
  [I("tteokguk", 1, "그릇"), I("galbijjim", 1, "인분"), I("rice", 2 / 3, "공기")], HD, FO)
C("[명절 기록] 간식: 약과 1개, 비락식혜 1캔", [I("yakgwa", 1, "개"), I("birak", 1, "캔")], HD, FO)
C("기록: 성묘 후 산적 3꼬치, 동그랑땡 5개, 막걸리 1잔",
  [I("sanjeok", 3, "꼬치"), I("donggeurang", 5, "개"), I("makgeolli", 1, "잔")], HD, FO)
C("식사 내역: 차례 후 아침 – 토란국 1그릇, 시금치나물 1접시, 쌀밥 1공기",
  [I("torangukk", 1, "그릇"), I("sigeumchi", 1, "접시"), I("rice", 1, "공기")], HD, FO)
C("시댁 송편 썰) 어머님이 계속 권하셔서 송편 열 개 가까이 먹고 비락식혜도 한 캔 마신 듯.. 거절 불가",
  [I("songpyeon", (8, 10), "개"), I("birak", 1, "캔")], HD, SU, tags=[RANGE], conf="medium", noise=[VAGUE], note="'열 개 가까이' -> 8-10개")
C("전 부치기 노동 썰: 새벽부터 부치느라 밥은 못 먹고 동태전 두 장이랑 산적 하나 집어먹은 게 전부임",
  [I("dongtaejeon", 2, "장"), I("sanjeok", 1, gunit="꼬치")], HD, SU)
C("치킨 쟁탈전 썰) 가족 다섯이 양념 한 마리 나눠 먹는 바람에 나는 두 조각에 식혜 한 잔이 끝",
  [I("yangnyeom", 2, "조각"), I("sikhye", 1, "잔")], HD, SU, tags=[SHARE, ORDER], note="1마리를 다섯이 나눔, 본인 2조각")
C("단감 썰: 큰아버지가 직접 따 오신 단감이 너무 달아서 앉은 자리에서 3개 먹고 약과도 하나 먹음",
  [I("dangam", 3, "개"), I("yakgwa", 1, gunit="개")], HD, SU)
C("연휴 3일째 기름진 음식에 질려서 오늘 첫 끼는 토란국 남은 거 한 그릇이랑 배추김치",
  [I("torangukk", 1, "그릇"), I("baechu_kimchi")], HD, TA, tags=[TRAP, LEFT])
C("오늘 송편 두 번째 접시: 이번엔 깨송편 4개 + 생강차 한 잔", [I("songpyeon", 4, "개"), I("ginger_tea", 1, "잔")], HD, TA,
  tags=[TRAP])
C("설 연휴 마지막 날, 남은 전 정리 담당: 동그랑땡 6개에 막걸리 반 잔",
  [I("donggeurang", 6, "개"), I("makgeolli", 0.5, "잔")], HD, TA, tags=[LEFT])

# ============================== caregiver (병원 보호자·간병) ==============================
C("#보호자밥 #병원매점 #에그마요샌드위치 하나 #바나나맛우유 하나",
  [I("egg_mayo", 1, gunit="개"), I("banana_milk", 1, gunit="개")], CG, HT)
C("#간병일기 #소고기버섯죽 한그릇 #야쿠르트", [I("beef_juk", 1, "그릇"), I("yakult")], CG, HT)
C("#병원밥 #보호자식 #미역국 #흰밥 #달걀말이 두조각",
  [I("miyeokguk"), I("rice"), I("dalgyalmari", 2, "조각")], CG, HT)
C("#밤샘간병 #비타500 한병 #카스테라 한조각", [I("vita500", 1, "병"), I("castella", 1, "조각")], CG, HT)
C("엄마 수술 끝나고 겨우 한숨 돌리며 먹은 육개장사발면 1개 + 매일두유 99.9 한 팩 사진",
  [I("yuk_sabal", 1, "개"), I("maeil_dooyu", 1, "팩")], CG, CA)
C("병실 창가에서 찍은 오늘 아침: 아빠가 남기신 야채죽 반 그릇 + 귤 2개", [I("chaesojuk", 0.5, "그릇"), I("gyul", 2, "개")], CG, CA,
  tags=[LEFT])
C("📷 병원 지하 식당 김치찌개 정식, 밥은 반만 먹고 조미김 한 봉 추가",
  [I("kimchi_jjigae"), I("rice", (0.5, 1), "공기", grams=(95, 115)), I("gim", 1, "봉")], CG, CA, tags=[PART], note="정식 밥 1공기 중 절반")
C("보호자 대기실에서 먹은 오예스 2개, 그리고 야쿠르트 하나 📸", [I("oyes", 2, "개"), I("yakult", 1, gunit="개")], CG, CA)
C("밥 제대로 먹으려 했는데 시간이 없어서 에그마요 샌드위치 반 개랑 레쓰비마일드 한 캔으로 때움",
  [I("egg_mayo", 0.5, "개"), I("letsbe", 1, "캔")], CG, PA)
C("병원 식당 가려다 줄이 너무 길어서 매점 햇반 하나랑 조미김 한 봉만 먹음",
  [I("hetbahn", 1, gunit="개"), I("gim", 1, "봉")], CG, PA, tags=[PLAN])
C("오늘은 꼭 따뜻한 밥 먹자 했는데 결국 육개장사발면이랑 바나나 1개", [I("yuk_sabal"), I("banana", 1, "개")], CG, PA,
  note="사발면 수량 미기재 -> 1개")
C("단 거 안 먹으려 했는데 간호사 선생님들이 주신 몽쉘 오리지널 하나 먹고 아메리카노 한 잔",
  [I("monchel", 1, gunit="개"), I("americano", 1, "잔")], CG, PA)
C("보호자 식사 기록 — 조식: 소고기버섯죽 1/2그릇(환자분 남긴 것) / 중식: 김밥 1줄",
  [I("beef_juk", 0.5, "그릇"), I("gimbap", 1, "줄")], CG, FO, tags=[LEFT])
C("기록) 병원 매점: 바나나맛우유 1개, 호두과자 5알", [I("banana_milk", 1, "개"), I("hodu", 5, "알")], CG, FO)
C("섭취 내역 3/12: 비빔밥 1그릇(병원 식당), 비타500 1병", [I("bibimbap", 1, "그릇"), I("vita500", 1, "병")], CG, FO,
  tags=[TRAP], note="3/12는 날짜")
C("보호자 배고픔 썰) 아버지 항암 주사 기다리다 배고파서 매점 카스테라 하나를 통째로 다 먹어버림",
  [I("castella", 1, gunit="개")], CG, SU)
C("새벽 병실 썰: 엄마랑 같이 깨서 야쿠르트 하나씩 나눠 마시고 나는 귤 하나 더 까먹음",
  [I("yakult", 1, gunit="개"), I("gyul", 1, gunit="개")], CG, SU, note="야쿠르트는 1인 1개")
C("교대 국밥 썰) 동생이랑 교대하면서 순대국밥 한 그릇을 반씩 나눠 먹고 비타500도 하나씩 마심",
  [I("sundae_gukbap", (0.5, 1), "그릇", grams=(300, 400)), I("vita500", 1, gunit="병")], CG, SU, tags=[SHARE], note="1그릇 600-800g을 둘이 나눔")
C("퇴원 기념 삼계탕 썰: 다 같이 갔는데 입맛 없어서 나는 반 마리 정도랑 배추김치만 조금 먹음",
  [I("samgyetang", 0.5, "마리", grams=(400, 500)), I("baechu_kimchi")], CG, SU, tags=[PART], conf="medium", noise=[VAGUE],
  note="1마리 뚝배기 800-1000g 중 절반 정도(국물·찹쌀 포함 전체 요리 밀도 기준)")
C("커피 오늘 세 캔째... 레쓰비마일드 1캔 더 + 오예스 1개", [I("letsbe", 1, "캔"), I("oyes", 1, "개")], CG, TA, tags=[TRAP],
  note="'세 캔째'는 누적 회차 -> 이번 1캔만")
C("보호자식 두 번째 신청한 날: 미역국 1그릇, 쌀밥 1공기, 동그랑땡 3개",
  [I("miyeokguk", 1, "그릇"), I("rice", 1, "공기"), I("donggeurang", 3, "개")], CG, TA, tags=[TRAP])
C("병원 생활 2주차, 소고기죽은 질려서 오늘은 야채죽 1그릇이랑 매일두유 99.9 1팩",
  [I("chaesojuk", 1, "그릇"), I("maeil_dooyu", 1, "팩")], CG, TA, tags=[TRAP])

# ============================== salesrep (외근 영업) ==============================
C("#외근러 #기사식당 #돈가스 1인분 #우동 반그릇", [I("donkatsu", 1, "인분"), I("udon", 0.5, "그릇")], SR, HT)
C("#거래처미팅 #카페라떼 한잔 #소금빵 1개", [I("cafe_latte", 1, "잔"), I("salt_bread", 1, "개")], SR, HT)
C("#운전중간식 #핫식스 1캔 #맥스봉 1개", [I("hotsix", 1, "캔"), I("maxbong", 1, "개")], SR, HT)
C("#접대 #삼겹살 2인분 #소주는안마심 #된장찌개", [I("samgyeop_grilled", 2, "인분"), I("doenjang")], SR, HT, tags=[NEG])
C("국도변 식당 사진 📷 칼국수 한 그릇에 김치 조금", [I("kalguksu", 1, "그릇"), I("baechu_kimchi")], SR, CA, noise=[VAGUE])
# audit: dropped "짬뽕 한 그릇, 면이랑 건더기만 먹고 국물은 거의 남김" - eaten solids priced at whole-bowl (broth-diluted) density -> gold biased low
C("차 안에서 찍은 점심: 편의점 김밥 한 줄 + 컨디션 헛개 한 병 (어제 회식 여파)",
  [I("gimbap", 1, "줄"), I("condition", 1, "병")], SR, CA)
C("영업 마감 기념 📸 콩나물국밥 한 그릇 + 깍두기", [I("kongnamul_gukbap", 1, "그릇"), I("kkakdugi")], SR, CA)
C("점심 샐러드로 하려 했는데 거래처 부장님이 사주셔서 삼계탕 한 그릇 다 먹고 깍두기도 조금",
  [I("samgyetang", 1, "그릇"), I("kkakdugi")], SR, PA, tags=[PLAN])
C("오늘은 굶으려다 오후 미팅 전 너무 배고파서 햇반 대신 김밥 한 줄 + 핫식스",
  [I("gimbap", 1, "줄"), I("hotsix")], SR, PA, tags=[PLAN], note="햇반은 먹지 않음")
C("커피 줄이기로 했는데 미팅 두 탕 뛰면서 아메리카노 2잔에 바닐라라떼 1잔",
  [I("americano", 2, "잔"), I("vanilla_latte", 1, "잔")], SR, PA, tags=[TRAP], note="'두 탕'은 미팅 횟수")
C("저녁은 집에서 먹으려 했는데 회식이 잡혀서 곱창볶음 1인분이랑 공깃밥 반",
  [I("gopchang", 1, "인분"), I("rice", 0.5, gunit="공기")], SR, PA)
C("업무일지식 식사 기록: 11:40 중식 – 김치찌개 1인분, 공기밥 1 / 15:00 – 아메리카노 1잔",
  [I("kimchi_jjigae", 1, "인분"), I("rice", 1, gunit="공기"), I("americano", 1, "잔")], SR, FO, tags=[TRAP])
C("기록) 외근 중 – 돈가스 1장, 콜라 1캔", [I("donkatsu", 1, "장"), I("cola", 1, "캔")], SR, FO)
C("식사 보고: 거래처 접대 – 삼겹살 1.5인분, 물냉면 1그릇", [I("samgyeop_grilled", 1.5, "인분"), I("mul_naengmyeon", 1, "그릇")],
  SR, FO)
C("[식사] 육개장 1그릇, 쌀밥 2/3공기, 깍두기 약간",
  [I("yukgaejang", 1, "그릇"), I("rice", 2 / 3, "공기"), I("kkakdugi")], SR, FO, noise=[VAGUE])
C("운전 지옥 썰) 하루 종일 운전하다 4시쯤에야 기사식당 들어가서 제육볶음 1인분이랑 콜라 한 캔 흡입",
  [I("jeyuk", 1, "인분"), I("cola", 1, "캔")], SR, SU, tags=[TRAP])
C("계약 축하 족발 썰: 팀장님이 족발 중자 쏘셨는데 넷이서 똑같이 나눠 먹었고 막걸리는 한 잔만",
  [I("jokbal", grams=(200, 250), note="중자 800-1000g을 넷이 똑같이 나눔 -> 1/4 = 200-250g"),
   I("makgeolli", 1, "잔")], SR, SU,
  tags=[SHARE, ORDER], conf="medium", note="중자 1개를 넷이 균등 분배")  # audit: removed unquantifiable '조금 덜'
C("비 오는 날 외근 썰) 따뜻한 게 당겨서 칼국수 한 그릇 먹었는데 김치는 너무 시어서 안 먹고 식후에 아메리카노 한 잔",
  [I("kalguksu", 1, "그릇"), I("americano", 1, "잔")], SR, SU, tags=[NEG])
C("행사장 득템 썰: 고객사가 나눠준 꼬깔콘 고소한맛 한 봉지랑 포카리스웨트 한 캔 차에서 다 먹음",
  [I("kkokalcorn", 1, "봉지"), I("pocari", 1, "캔")], SR, SU)
C("오늘 세 번째 미팅 끝, 이번엔 카페라떼 1잔이랑 호두과자 3알", [I("cafe_latte", 1, "잔"), I("hodu", 3, "알")], SR, TA,
  tags=[TRAP])
C("국밥만 두 끼 연속이라 오늘은 육개장 1그릇 + 깍두기 조금", [I("yukgaejang", 1, "그릇"), I("kkakdugi")], SR, TA,
  tags=[TRAP])
C("하루 커피 다섯 잔째지만 마지막 아메리카노 한 잔에 오예스 하나", [I("americano", 1, "잔"), I("oyes", 1, gunit="개")], SR, TA,
  tags=[TRAP], note="'다섯 잔째'는 누적 -> 이번 1잔만")

# ============================== instructor (필라테스·요가 강사) ==============================
C("#필라테스강사 #수업사이 #그릭요거트 한컵 #방울토마토 6개", [I("greek_yogurt", 1, "컵"), I("cherry_tomato", 6, "개")], IN, HT)
C("#브런치 #아보카도 반개 #베이글 1개 #아메리카노", [I("avocado", 0.5, "개"), I("bagel", 1, "개"), I("americano")], IN, HT)
C("#클린식단 #닭가슴살 100g #방울토마토 10개", [I("chicken_any", 100, "g"), I("cherry_tomato", 10, "개")], IN, HT,
  conf="medium", note="닭가슴살 계량 상태 미기재")
C("#요가끝 #아사이볼 한그릇 #아몬드 한줌", [I("acai", 1, "그릇"), I("almond", 1, "줌")], IN, HT)
C("수업 전 🥣 건조 오트밀 40g을 우유 한 컵에 불려서 바나나 반 개 썰어 올림",
  [I("oatmeal", 40, "g"), I("milk", 1, "컵"), I("banana", 0.5, "개")], IN, CA)
C("회원님이 주신 단호박 한 조각이랑 매일두유 99.9 한 팩 📸", [I("danhobak", 1, "조각"), I("maeil_dooyu", 1, "팩")], IN, CA)
C("점심 사진.. 구운 닭가슴살 120g + 현미밥 반 공기", [I("chicken_cooked", 120, "g"), I("hyunmi_bap", 0.5, "공기")], IN, CA)
C("📷 오늘의 간식: 삶은 계란 2개, 아몬드 10알, 블루베리 한 줌",
  [I("egg", 2, "개"), I("almond", 10, "알"), I("blueberry", 1, "줌")], IN, CA)
C("수업 끝나고 샐러드 먹으려 했는데 회원님들이랑 떡볶이 1인분이랑 어묵탕 한 그릇 시켜서 셋이 나눠 먹음",
  [I("tteokbokki", (1 / 3, 1), "인분", grams=(83, 117)), I("eomuktang", (1 / 3, 1), "그릇", grams=(100, 133))], IN, PA,
  tags=[SHARE, PLAN, ORDER], note="각 1인분을 셋이 나눔")
C("단백질 챙기려다 깜빡해서 편의점 에그마요 샌드위치 1개랑 매일두유 하나로 대체",
  [I("egg_mayo", 1, "개"), I("maeil_dooyu", 1, gunit="팩")], IN, PA)
C("오늘 치팅 안 하려 했는데 친구랑 페퍼로니 피자 L 한 판 시켜서 나는 세 조각 먹고 포카리스웨트 한 캔",
  [I("pepperoni", 3, "조각"), I("pocari", 1, "캔")], IN, PA, tags=[ORDER], note="1판 주문, 본인 3조각")
C("저녁은 그릭요거트로 때우려다 배고파서 오므라이스 한 접시 다 먹고 바닐라라떼까지 마셨다", [I("omurice", 1, "접시"), I("vanilla_latte")], IN, PA, tags=[PLAN],
  note="그릭요거트는 계획만")
C("식단 기록 — 아침: 오트밀 50g(건조 중량), 블루베리 50g", [I("oatmeal", 50, "g"), I("blueberry", 50, "g")], IN, FO)
C("섭취 기록: 그릭요거트 150g, 아몬드 20g, 사과 1/2개",
  [I("greek_yogurt", 150, "g"), I("almond", 20, "g"), I("apple", 0.5, "개")], IN, FO)
C("기록) 수업 4타임 후 – 찐고구마 1개, 매일두유 99.9 1팩", [I("goguma_steamed", 1, "개"), I("maeil_dooyu", 1, "팩")], IN, FO,
  tags=[TRAP])
C("식사 내역: 플레인 베이글 1개(크림치즈 없이), 아메리카노 1잔", [I("bagel", 1, "개"), I("americano", 1, "잔")], IN, FO,
  tags=[NEG])
C("새벽 수업 썰) 6시 수업이라 눈 뜨자마자 바나나 하나 먹고 출근, 수업 끝나고 아사이볼 한 그릇으로 보상",
  [I("banana", 1, gunit="개"), I("acai", 1, "그릇")], IN, SU, tags=[TRAP])
C("쉬는 날 브런치 썰: 계란 2개로 스크램블 하고 베이글 반 개 구워 먹음, 이게 행복이지",
  [I("egg", 2, "개"), I("bagel", 0.5, "개")], IN, SU)
C("요가 후 탈수 썰) 목이 너무 말라서 포카리스웨트 한 캔 원샷하고 남은 방울토마토 대여섯 개 집어먹음",
  [I("pocari", 1, "캔"), I("cherry_tomato", (5, 6), "개")], IN, SU, tags=[RANGE])
C("요거트 맛집 썰: 회원님이 추천한 가게 가서 그릭요거트 한 컵에 아몬드 몇 알 토핑해서 먹음",
  [I("greek_yogurt", 1, "컵"), I("almond", grams=(5, 12), note="'몇 알' 4-10알 추정")], IN, SU, conf="medium", noise=[VAGUE])
C("오늘 수업 5타임 중 3타임 끝, 쉬는 시간에 단호박 1조각 + 아메리카노 1잔",
  [I("danhobak", 1, "조각"), I("americano", 1, "잔")], IN, TA, tags=[TRAP])
C("물 2L 목표 중 1L 달성, 간식은 블루베리 한 컵이랑 매일두유 99.9 한 팩",
  [I("blueberry", 1, "컵"), I("maeil_dooyu", 1, "팩")], IN, TA, tags=[TRAP], note="물 목표량은 섭취 기록 아님")
C("점심을 두 번에 나눠 먹는 중 2/2: 남은 구운 닭가슴살 80g + 현미밥 1/3공기 + 방울토마토 5개",
  [I("chicken_cooked", 80, "g"), I("hyunmi_bap", 1 / 3, "공기"), I("cherry_tomato", 5, "개")], IN, TA, tags=[TRAP, LEFT])

# ---------------- extra cases (natural mix) ----------------
C("📸 외야석 직관 간식: 오징어땅콩 한 줌이랑 콜라 한 캔", [I("squid_peanut", 1, "줌"), I("cola", 1, "캔")], SF, CA,
  conf="medium", noise=[VAGUE])
C("#집관 #족발 1인분 #카스 두캔", [I("jokbal", 1, "인분"), I("cass", 2, "캔")], SF, HT)
C("#캠핑아침 #오뎅탕 한그릇 #왕교자 네개 구움", [I("eomuktang", 1, "그릇"), I("wanggyoja", 4, "개")], CP, HT)
C("📷 차례상 물리고 나서 내 몫: 산적 1꼬치, 시금치나물 조금, 배 2쪽",
  [I("sanjeok", 1, "꼬치"), I("sigeumchi"), I("pear", 2, "쪽")], HD, CA, noise=[VAGUE])
C("#보호자 #편의점저녁 #햇반 #조미김 2봉 #매일두유",
  [I("hetbahn"), I("gim", 2, "봉"), I("maeil_dooyu")], CG, HT)
C("식사 기록: 야채죽 1/2그릇, 카스테라 1개, 야쿠르트 1개",
  [I("chaesojuk", 0.5, "그릇"), I("castella", 1, "개"), I("yakult", 1, "개")], CG, FO)
C("#외근 #편의점점심 #육개장사발면 1개 #햇반 반개 #핫식스",
  [I("yuk_sabal", 1, "개"), I("hetbahn", 0.5, "개"), I("hotsix")], SR, HT)
C("기록: 아사이볼 1그릇(토핑 포함), 아메리카노 1잔", [I("acai", 1, "그릇"), I("americano", 1, "잔")], IN, FO)
C("📸 브런치 플레이트: 베이글 반 개, 아보카도 반 개, 삶은 계란 1개",
  [I("bagel", 0.5, "개"), I("avocado", 0.5, "개"), I("egg", 1, "개")], IN, CA)


# ---------------------------------------------------------------------------
# Build (helpers copied unchanged from build_diet_holdout_v7.py)
# ---------------------------------------------------------------------------
_SYN_GROUPS = [
    {"개", "알", "ea", "pc", "피스"}, {"공기", "그릇"}, {"그릇", "인분", "접시", "대접"}, {"잔", "컵"},
    {"봉", "봉지", "개"}, {"조각", "쪽", "피스", "개"}, {"장", "쪽", "개", "slice"}, {"캔", "개"}, {"병", "개"},
    {"팩", "개"}, {"줄", "개"}, {"토막", "조각", "개"}, {"스쿱", "scoop", "숟가락"}, {"L", "l", "리터"},
    {"g", "그램", "gram", "grams"}, {"ml", "mL", "cc", "밀리리터"}, {"통", "개"}, {"갑", "곽", "개"},
    {"뚝배기", "그릇"}, {"대", "개"}, {"꼬치", "개"},
]
_HANGUL_NUM_RE = re.compile(r"(?:(?:한|두|세|네|다섯|여섯|일곱|여덟|아홉|열|서너|두세|대여섯|한두|이백)\s*(?:개|공기|그릇|잔|캔|병|조각|줄|장|마리|인분|봉지|팩|컵|스쿱|토막|송이|모|알|줌|갑|통|판|덩이|접시|쪽|봉|대|대접|뚝배기|미리|시|스쿱)(?![가-힣])|(?:한|두|세|네|다섯)\s*(?:개|공기|그릇|잔|캔|병|조각|줄|장|마리|인분|봉지|팩|컵|토막|송이|모|알|줌|갑|통|판|접시|쪽|봉|대|대접|뚝배기)|하나|둘이|셋이|넷이)")
UNIT_TAGS = {"g": "g", "ml": "ml", "cc": "ml", "L": "ml", "개": "개", "알": "개", "조각": "조각", "토막": "조각",
             "그릇": "그릇", "접시": "그릇", "대접": "그릇", "뚝배기": "그릇", "공기": "공기", "인분": "인분", "캔": "캔",
             "병": "병", "잔": "잔", "컵": "컵", "스쿱": "스쿱", "줄": "줄", "봉": "봉지", "봉지": "봉지", "팩": "팩",
             "마리": "마리", "모": "모", "송이": "송이", "줌": "줌", "갑": "갑", "통": "통", "판": "판", "대": "개", "세트": "세트",
             "덩이": "개", "사발": "그릇", "근": "근", "꼬치": "개", "냄비": "냄비"}


def _units_ok(unit, explicit):
    if explicit is not None:
        return list(explicit) if explicit else ([unit] if unit else [])
    if unit is None:
        return []
    out = {unit}
    for grp in _SYN_GROUPS:
        if unit in grp:
            out |= grp
    return sorted(out)


def _compact(s: str) -> str:
    s = unicodedata.normalize("NFC", s).lower()
    return re.sub(r"[\s\W_]+", "", s)


def _bigrams(s: str) -> set:
    c = _compact(s)
    return {c[i:i + 2] for i in range(len(c) - 1)} or {c}


def _jac(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def _check_mfds():
    """Stream the raw MFDS CSV once; assert every transcribed (FOOD_CD, kcal, name) row and that every MFDS row whose
    FOOD_NM is identical to a transcribed name is either transcribed or excluded (with a reason) for that key."""
    want, names = {}, {}
    for key, f in R.items():
        if f["kind"] == "product":
            for code, k, nm in f["mfds"]:
                want[code] = (key, float(k), nm)
                names.setdefault(nm, set()).add(key)
    seen, same_name = {}, {}
    with MFDS_PATH.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["FOOD_CD"] in want:
                seen[row["FOOD_CD"]] = row
            nm = row["FOOD_NM"].strip()
            if nm in names:
                same_name.setdefault(nm, []).append((row["FOOD_CD"], row["ENERC"], row["FOOD_SIZE"]))
    for code, (key, k, nm) in want.items():
        assert code in seen, f"{key}: MFDS code {code} not found"
        row = seen[code]
        assert float(row["ENERC"]) == k, f"{key}: {code} ENERC {row['ENERC']} != {k}"
        assert row["FOOD_NM"].strip() == nm, f"{key}: {code} name {row['FOOD_NM']!r} != {nm!r}"
        assert row["NUT_CON_SRTR_QUA"] in ("100g", "100ml"), f"{key}: {code} basis {row['NUT_CON_SRTR_QUA']}"
    missing = []
    for nm, rows_ in same_name.items():
        for key in names[nm]:
            f = R[key]
            listed = {c for c, _, _ in f["mfds"]} | set(f["excl"])
            missing += [(key, nm, c, e, s) for c, e, s in rows_ if c not in listed]
    assert not missing, f"same-name MFDS rows neither transcribed nor excluded: {missing}"
    return len(want)


def _check_db_complete(rows):
    """Every food_db row whose name is identical to a gold row's name must be in gold or in excl (with a reason)."""
    by_name = {}
    for fid, r in rows.items():
        by_name.setdefault(r["name"], []).append(fid)
    missing = []
    for key, f in R.items():
        if f["kind"] != "generic":
            continue
        gold = {g for g in f["gold"] if g not in (CUR, LLM)}
        for g in gold:
            assert g in rows, f"{key}: unknown food_id {g}"
            for fid in by_name[rows[g]["name"]]:
                if fid not in gold and fid not in f["excl"]:
                    missing.append((key, fid, rows[fid]["name"], rows[fid]["kcal"]))
    assert not missing, f"same-name food_db rows neither in gold nor excluded: {missing}"


def _review_token_twins(rows) -> list:
    """PRINT-only review: food_db rows whose name token set equals a gold row's token set (reordered wording such as
    '근대 된장국' / '된장국 근대') but that are neither in gold nor excluded."""
    by_tok = {}
    for fid, r in rows.items():
        by_tok.setdefault(frozenset(r["name"].split()), []).append(fid)
    out = []
    for key, f in R.items():
        if f["kind"] != "generic":
            continue
        gold = {g for g in f["gold"] if g not in (CUR, LLM)}
        for g in gold:
            for fid in by_tok.get(frozenset(rows[g]["name"].split()), []):
                if fid not in gold and fid not in f["excl"]:
                    out.append((key, fid, rows[fid]["name"]))
    return sorted(set(out))


def _densities(f, rows, cid):
    dens, parts = [], []
    if f["kind"] == "product":
        for code, k, nm in f["mfds"]:
            dens.append(float(k))
            parts.append(f"MFDS {code}[{nm}] {k}kcal/100")
        return dens, parts
    ids = [g for g in f["gold"] if g not in (CUR, LLM)]
    for gid in ids:
        assert gid in rows, f"{cid}: unknown food_id {gid}"
    # Label-audit rule (from v6): grams are grams, so a SOLID food with any per-100g gold row takes its kcal from the
    # per-100g rows only (labels follow public per-100g data).  Unioning per-100ml twins with a different value
    # (김치볶음 44/ml vs 106/g, 쌀밥 120/ml vs 166/g, 들깨칼국수 113/ml vs 76/g) made ranges 3-8x wide.  The ml rows
    # stay in gold_food_ids (matching still accepts them).  Drinks (group 음료) keep every row: ml ~ g for liquids.
    ml_skip = []
    if f["group"] != "음료" and any(rows[g]["basis_unit"] == "g" for g in ids):
        ml_skip = [g for g in ids if rows[g]["basis_unit"] != "g"]
    for gid in ids:
        if gid in ml_skip:
            continue
        k = float(rows[gid]["kcal"])
        dens.append(k)
        parts.append(f"{gid}[{rows[gid]['name']}] {k:g}kcal/100{rows[gid]['basis_unit']}")
    if ml_skip:
        parts[-1] += " (kcal은 100g 기준 행만; 100ml 행 " + ",".join(ml_skip) + "은 매칭만 허용)"
    return dens, parts


def _scratch_inputs() -> list[str]:
    src = (ROOT / "scripts" / "eval" / "build_diet_eval_v1.py").read_text(encoding="utf-8")
    block = src[src.index("SCRATCH_INPUTS = {"):]
    block = block[:block.index("}") + 1]
    return re.findall(r'"([^"]+)"', block)


def _category(tags: set) -> str:
    if tags & {SHARE, RANGE, PART, NEG, CORR}:
        return "tricky"
    if PROD in tags:
        return "product"
    return "generic"


def main():
    rows = {r["food_id"]: r for r in csv.DictReader(CSV_PATH.open(encoding="utf-8-sig"))}
    _check_db_complete(rows)
    n_mfds = _check_mfds()
    existing, ex_rows = [], []
    for p in EXISTING:
        for line in p.open(encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                existing.append(d["text"])
                ex_rows.append(d)
    scratch = _scratch_inputs()
    assert len(scratch) == 12, scratch
    existing += scratch
    ex_compact = {_compact(t): t for t in existing}
    ex_bigrams = [(t, _bigrams(t)) for t in existing]
    template = json.loads(TEMPLATE.open(encoding="utf-8").readline())
    case_keys, item_keys = set(template), set(template["expected_items"][0])

    # existing item vocabulary (for the new-key measurement)
    ex_keys, ex_gold, ex_names = set(), {}, set()
    for d in ex_rows:
        for it in d.get("expected_items", []):
            ex_keys.add(it["key"])
            for g in it.get("gold_food_ids") or []:
                if g not in (CUR, LLM):
                    ex_gold.setdefault(g, set()).add(it["key"])
            ex_names |= {_compact(n) for n in it.get("names") or []}

    # ---- food-combination signatures (existing sets) ----
    # Label audit: items match on ANY shared compacted name (names[0]-only matching let product items and renamed
    # generics such as 초코파이 / 순대국밥 single-item cases slip past v1-v6).
    def _ex_item_sig(it):
        gold = frozenset(g for g in (it.get("gold_food_ids") or []) if g not in (CUR, LLM))
        names = it.get("names") or [it["key"]]
        return gold, frozenset(_compact(n) for n in names)

    def _spec_item_sig(key):
        f = R[key]
        gold = frozenset(g for g in f["gold"] if g not in (CUR, LLM)) if f["kind"] == "generic" else frozenset()
        return gold, frozenset(_compact(n) for n in f["names"])

    def _item_match(a, b):
        return bool(a[0] & b[0]) or bool(a[1] & b[1])

    def _combo_match(sa, sb):
        if len(sa) != len(sb):
            return False
        return all(any(_item_match(x, y) for y in sb) for x in sa) and all(any(_item_match(y, x) for x in sa) for y in sb)

    ex_combos = [(d["text"], [_ex_item_sig(it) for it in d.get("expected_items", [])]) for d in ex_rows
                 if d.get("expected_items")]

    # ---- drop near duplicates (text) and repeated food combinations BEFORE assigning ids ----
    kept, dropped, kept_bg, kept_combo = [], [], [], []
    for spec in CASES:
        text = spec["text"]
        c = _compact(text)
        bg = _bigrams(text)
        combo = [_spec_item_sig(it["key"]) for it in spec["items"]]
        why = None
        for t, sb in ex_combos:
            if _combo_match(combo, sb):
                why = f"food combination repeats existing {t!r}"
                break
        if why is None:
            for t, sb in kept_combo:
                if _combo_match(combo, sb):
                    why = f"food combination repeats earlier v8 {t!r}"
                    break
        if why is not None:
            dropped.append((text, why))
            continue
        if c in ex_compact:
            why = f"exact dup of existing {ex_compact[c]!r}"
        else:
            for t, b in ex_bigrams:
                j = _jac(bg, b)
                if j >= NEAR_JACCARD:
                    why = f"jaccard {j:.2f} vs existing {t!r}"
                    break
        if why is None:
            for t, b in kept_bg:
                j = _jac(bg, b)
                if j >= NEAR_JACCARD:
                    why = f"jaccard {j:.2f} vs earlier v8 {t!r}"
                    break
        if why:
            dropped.append((text, why))
            continue
        kept.append(spec)
        kept_bg.append((text, bg))
        kept_combo.append((text, combo))

    out, meta = [], []
    for n, spec in enumerate(kept, 1):
        cid = f"{ID_PREFIX}{n:03d}"
        text = spec["text"]
        items_out, tags = [], set()
        for it in spec["items"]:
            f = R[it["key"]]
            tags.add(f"group:{f['group']}")
            amt, unit, gunit = it["amt"], it["unit"], it["gunit"]
            if amt is None:
                amount = None
                tags.add("unit:숫자없음")
            elif isinstance(amt, tuple):
                amount = [round(float(amt[0]), 4), round(float(amt[1]), 4)]
                tags.add("unit:범위")
            else:
                amount = [round(float(amt), 4), round(float(amt), 4)]
                if float(amt) < 1:
                    tags.add("unit:반" if abs(float(amt) - 0.5) < 1e-9 else "unit:분수")
                elif float(amt) != int(float(amt)):
                    tags.add("unit:분수")
            if unit:
                tags.add(f"unit:{UNIT_TAGS.get(unit, unit)}")
            elif gunit is not None:
                tags.add("unit:단위생략")
            # grams
            gu = unit or gunit
            if it["grams"] is not None:
                g_lo, g_hi = it["grams"]
                g_basis = f"{g_lo}-{g_hi}g (case-specific)"
            elif amt is None:
                g_lo, g_hi = f["serving"]
                g_basis = f"1회 제공량/1개 {g_lo}-{g_hi}g"
            elif isinstance(amt, tuple):
                # explicit range ("서너 개"); sharing/partial tuples always pass grams
                assert RANGE in spec["extra_tags"], f"{cid}: tuple amount without grams must be a range case"
                a_lo, a_hi = float(amt[0]), float(amt[1])
                per = f["units"][gu]
                g_lo, g_hi = a_lo * per[0], a_hi * per[1]
                g_basis = f"{a_lo:g}-{a_hi:g}{gu} x {per[0]}-{per[1]}g"
            else:
                a = float(amt)
                assert gu is not None, f"{cid}: numeric amount for {it['key']} needs unit or gunit"
                if gu in ("g", "ml", "cc"):
                    g_lo, g_hi = a * 0.98, a * 1.02
                    g_basis = f"{a:g}{gu}"
                else:
                    assert gu in f["units"], f"{cid}: unit {gu!r} not in registry units of {it['key']}"
                    per = f["units"][gu]
                    g_lo, g_hi = a * per[0], a * per[1]
                    g_basis = f"{a:g}{gu} x {per[0]}-{per[1]}g" + (" (단위 생략, 암묵 단위)" if unit is None else "")
            g_lo, g_hi = round(g_lo, 1), round(g_hi, 1)
            dens, parts = _densities(f, rows, cid)
            if it["key"] in EXTRA_DENS_G:
                lo_, hi_, why_ = EXTRA_DENS_G[it["key"]]
                dens = [lo_, hi_]
                parts = [why_ + " (DB 100ml 행 " + ",".join(g for g in f["gold"] if g not in (CUR, LLM)) + "은 매칭만 허용)"]
            if it["key"] in EXTRA_DENS:
                dens += list(EXTRA_DENS[it["key"]])
            assert dens, f"{cid}: no kcal basis for {it['key']}"
            if f["kind"] == "product":
                k_lo = min(dens) * g_lo / 100 * (1 - KCAL_TOL)
                k_hi = max(dens) * g_hi / 100 * (1 + KCAL_TOL)
                basis = f"{' | '.join(parts)} x {g_basis} (label +-10%)"
            else:
                k_lo = max(0.0, min(dens) * g_lo / 100 * (1 - KCAL_TOL) - KCAL_ABS)
                k_hi = max(dens) * g_hi / 100 * (1 + KCAL_TOL) + KCAL_ABS
                basis = f"{' | '.join(parts)} x {g_basis} (+-10%, +-5kcal)"
            if f.get("note"):
                basis += f"; {f['note']}"
            for xid, why in f.get("excl", {}).items():
                basis += f"; {xid} 제외: {why}"
            if it.get("note"):
                basis += f"; {it['note']}"
            item = {
                "key": it["key"],
                "names": f["names"],
                "gold_food_ids": f["gold"],
                "amount": amount,
                "units": _units_ok(unit, it["units_ok"]),
                "grams": [g_lo, g_hi],
                "kcal": [round(k_lo, 1), round(k_hi, 1)],
                "basis": basis,
                "optional": bool(it["optional"]),
                "low_discrimination": bool(it["low"] or it["key"] in EXTRA_DENS_G or (k_lo > 0 and k_hi / k_lo > 3.0)),
            }
            assert set(item) == item_keys, f"{cid}: item keys {set(item) ^ item_keys}"
            items_out.append(item)
        req = [i for i in items_out if not i["optional"]]
        n_req = len(req)
        tags.add("items:" + ("0" if n_req == 0 else "1" if n_req == 1 else "2" if n_req == 2 else "3+"))
        for nz in spec["noise"]:
            tags.add(f"noise:{nz}")
        if not spec["noise"]:
            tags.add("noise:없음")
        if _HANGUL_NUM_RE.search(text):
            tags.add("unit:한글숫자")
        for t in spec["extra_tags"]:
            tags.add(t if ":" in t else f"flag:{t}")
        main_key = next((i["key"] for i in req), None)
        domain = R[main_key]["domain"] if main_key else "none"
        tags |= {f"persona:{spec['persona']}", f"style:{spec['style']}", f"domain:{domain}", SET_TAG}
        assert "set:holdout" not in tags
        total_lo = round(sum(i["kcal"][0] for i in req), 1)
        total_hi = round(sum(i["kcal"][1] for i in items_out), 1)
        row = {
            "id": cid,
            "text": text,
            "split": "test",
            "tags": sorted(tags),
            "expected_items": items_out,
            "expected_item_count": {
                "min": spec["min_items"] if spec["min_items"] is not None else n_req,
                "max": spec["max_items"] if spec["max_items"] is not None else len(items_out),
            },
            "total_kcal": [total_lo, total_hi],
            "label_confidence": spec["conf"],
            "note": spec["note"],
        }
        if row["label_confidence"] == "high" and any(i["low_discrimination"] and i["kcal"][1] >= 100 for i in req):
            row["label_confidence"] = "medium"
        assert set(row) == case_keys, f"{cid}: case keys {set(row) ^ case_keys}"
        out.append(row)
        meta.append((spec["persona"], spec["style"], domain))

    # ---- balance checks (asserted) ----
    for t, why in dropped:
        print(f"    DROP {t!r}: {why}")
    assert N_RANGE[0] <= len(out) <= N_RANGE[1], f"case count {len(out)} outside {N_RANGE}"
    cells = Counter((m[0], m[1]) for m in meta)
    thin = [(p, s, cells[(p, s)]) for p in PERSONAS for s in STYLES if cells[(p, s)] < MIN_CELL]
    assert not thin, f"persona x style cells below {MIN_CELL}: {thin}"
    assert all(r["split"] == "test" and SET_TAG in r["tags"] for r in out)
    unused = sorted(set(R) - {it["key"] for c in kept for it in c["items"]})
    assert not unused, f"registry keys never used by a kept case: {unused}"

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        for row in out:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ---- summary ----
    def is_new(key):
        if key in ex_keys:
            return False
        f = R[key]
        if f["kind"] == "generic":
            return not any(g in ex_gold for g in f["gold"] if g not in (CUR, LLM))
        return _compact(f["names"][0]) not in ex_names

    tg = Counter(t for r in out for t in r["tags"])
    cf = Counter(r["label_confidence"] for r in out)
    cat = Counter(_category(set(r["tags"])) for r in out)
    ld = sum(1 for r in out for i in r["expected_items"] if i["low_discrimination"])
    mains = [next(i["key"] for i in r["expected_items"] if not i["optional"]) for r in out if r["expected_items"]]
    items_all = [i["key"] for r in out for i in r["expected_items"]]
    new_main = sum(is_new(k) for k in mains)
    new_items = sum(is_new(k) for k in items_all)
    uniq = sorted(set(items_all))
    renamed = [(k, sorted({ek for g in R[k]["gold"] for ek in ex_gold.get(g, ())})) for k in uniq
               if k not in ex_keys and R[k]["kind"] == "generic" and not is_new(k)]
    renamed += [(k, "names[0] in existing names") for k in uniq
                if k not in ex_keys and R[k]["kind"] == "product" and not is_new(k)]
    name_overlap = sorted(k for k in set(mains) if is_new(k) and _compact(R[k]["names"][0]) in ex_names)
    print(f"MFDS rows asserted against raw CSV: {n_mfds}")
    print(f"written {len(CASES)} specs, dropped {len(dropped)} near-duplicates (listed above)")
    twins = _review_token_twins(rows)
    print(f"REVIEW same-token-set food_db rows not in gold/excl (print only): {twins}")
    print(f"wrote {len(out)} cases -> {OUT_PATH.relative_to(ROOT)}")
    print(f"persona: {dict(Counter(m[0] for m in meta))}")
    print(f"style:   {dict(Counter(m[1] for m in meta))}")
    print(f"domain (main item): {dict(Counter(m[2] for m in meta))}")
    grid = Counter((m[0], m[1]) for m in meta)
    print("grid persona x style: " + "  ".join(f"{p}:" + ",".join(str(grid[(p, s)]) for s in STYLES) for p in PERSONAS))
    print(f"category: {dict(cat)}  ({', '.join(f'{k} {v / len(out):.0%}' for k, v in cat.items())})")
    print(f"label_confidence: {dict(cf)}  low_discrimination items: {ld}")
    print(f"low-confidence ids: {[r['id'] for r in out if r['label_confidence'] == 'low']}")
    print(f"main-item keys new vs existing sets: {new_main}/{len(mains)} = {new_main / max(1, len(mains)):.0%}")
    print(f"all items new: {new_items}/{len(items_all)} = {new_items / max(1, len(items_all)):.0%}; unique keys {len(uniq)}")
    print(f"new-named keys that overlap existing gold/names (not counted new): {renamed}")
    print(f"main keys counted new but whose names[0] appears in existing names: {name_overlap}")
    for t, c in sorted(tg.items()):
        if not t.startswith(("group:", "noise:")):
            print(f"  {t}: {c}")
    print("sha256:", hashlib.sha256(OUT_PATH.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
