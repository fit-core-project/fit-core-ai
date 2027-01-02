"""The kcal a user reads off a package is the energy of what they logged (synthetic logs only).

`_stated_energies` decides which number belongs to which logged amount, `_with_stated_energy` writes it into the
public JSON. The LLM is a stub and every food search is off; no test touches data files or a service.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")


def _items(*logged):
    return [{"food_name": name, "amount": amount, "unit": unit} for name, amount, unit in logged]


def _logged(*items) -> str:
    return json.dumps({"items": list(items)}, ensure_ascii=False, separators=(",", ":"))


def _macro_kcal(item) -> float:
    return 4 * item["protein_g"] + 4 * item["carbs_g"] + 9 * item["fat_g"]


# ---------- which amount the number is for ----------

@pytest.mark.parametrize("text, logged, expected", [
    ("프로틴바 1개 210kcal 먹었어", [("프로틴바", 1, "개")], {0: 210}),
    ("프로틴바 1개(210kcal) 먹었어", [("프로틴바", 1, "개")], {0: 210}),
    ("프로틴바 210칼로리 먹었어", [("프로틴바", None, None)], {0: 210}),
    ("쿠키 3개 먹었는데 개당 150kcal였어", [("쿠키", 3, "개")], {0: 450}),
    ("쿠키는 개당 150kcal인데 3개 먹었어", [("쿠키", 3, "개")], {0: 450}),
    ("시리얼 100g당 380kcal인데 40g 먹었어", [("시리얼", 40, "g")], {0: 152}),
    ("500kcal짜리 과자 0.5봉지 먹었어", [("과자", 0.5, "봉지")], {0: 250}),
    ("과자 2봉지 총 600kcal 먹었어", [("과자", 2, "봉지")], {0: 600}),
    ("김밥 1줄 320kcal, 콜라 1캔 140kcal 먹었어", [("김밥", 1, "줄"), ("콜라", 1, "캔")], {0: 320, 1: 140}),
], ids=["one piece", "in brackets", "no amount", "each, said after", "each, said before", "per weight",
        "label of the whole, part eaten", "total", "one number per food"])
def test_a_stated_energy_follows_the_logged_amount(text, logged, expected):
    found = diet_parser._stated_energies(_items(*logged), text)
    assert set(found) == set(expected)
    for n, kcal in expected.items():
        assert found[n] == pytest.approx(kcal)


@pytest.mark.parametrize("text, logged", [
    ("과자 2봉지 600kcal 먹었어", [("과자", 2, "봉지")]),                       # each bag or both?
    ("과자 0.5봉지 250kcal 먹었어", [("과자", 0.5, "봉지")]),                   # the half or the bag?
    ("김밥 1줄이랑 라면 1개 800kcal 먹었어", [("김밥", 1, "줄"), ("라면", 1, "개")]),  # the noodles or the meal?
    ("800kcal짜리 피자 2조각 먹었어", [("피자", 2, "조각")]),                    # a label is not per slice
    ("닭가슴살 150g 165kcal 먹었어", [("닭가슴살", 150, "g")]),                 # a weight: left to `_mark_measured`
    ("100g당 165kcal인 닭가슴살 200g 먹었어", [("닭가슴살", 200, "g")]),
    ("과자 1봉지 420kcal 먹었어", [("과자", 2, "봉지")]),                       # the log holds another amount
    ("시리얼 1봉지에 380kcal인데 40g 먹었어", [("시리얼", 40, "g")]),            # no weight of a bag is guessed
    ("시리얼 100g당 3800kcal인데 40g 먹었어", [("시리얼", 40, "g")]),            # above 9 kcal/g: a typo
    ("개당 150kcal 쿠키 먹었어", [("쿠키", None, None)]),                       # no count, none assumed
    ("과자 1봉지 400~500kcal 먹었어", [("과자", 1, "봉지")]),                   # a range
    ("과자 1봉지 500kcal 넘는 거 먹었어", [("과자", 1, "봉지")]),               # a bound
    ("라면 1개 먹고 운동으로 500kcal 태웠어", [("라면", 1, "개")]),             # burnt
    ("500kcal짜리 과자 1봉지 둘이서 나눠 먹었어", [("과자", 1, "봉지")]),       # shared: the portion rules own it
    ("500kcal짜리 과자 1봉지 반만 먹었어", [("과자", 1, "봉지")]),              # a part eaten
    ("컵라면 1개 300kcal 먹었어", [("라면", 1, "개"), ("컵라면", 1, "개")]),    # the mention fits two items
    ("오늘 총 1800kcal 먹었어", [("과자", 1, "봉지")]),                         # no food named
    ("과자 1봉지 먹었어", [("과자", 1, "봉지")]),
])
def test_a_doubtful_energy_changes_nothing(text, logged):
    assert diet_parser._stated_energies(_items(*logged), text) == {}


# ---------- what is written into the log ----------

def test_stated_energy_does_not_rescale_estimated_nutrients():
    bar = {"food_name": "프로틴바", "amount": 1, "unit": "개", "protein_g": 10.0, "carbs_g": 30.0, "fat_g": 8.0,
           "kcal": None, "nutrition_basis": "per_serving"}
    out = json.loads(diet_parser._with_stated_energy(_logged(bar), "프로틴바 1개 210kcal 먹었어"))["items"][0]
    assert out["kcal"] == pytest.approx(210.0)
    assert _macro_kcal(out) == _macro_kcal(bar)
    assert out["protein_g"] / out["carbs_g"] == pytest.approx(10.0 / 30.0, rel=0.02)
    assert (out["food_name"], out["amount"], out["unit"], out["source"]) == ("프로틴바", 1, "개", "manual")
    assert "nutrition_basis" not in out


def test_energy_outside_the_macros_keeps_the_reported_values():
    beer = {"food_name": "맥주", "amount": 1, "unit": "캔", "protein_g": 1.4, "carbs_g": 12.4, "fat_g": 0.0, "kcal": 152.7}
    out = json.loads(diet_parser._with_stated_energy(_logged(beer), "맥주 1캔 140kcal 마셨어"))["items"][0]
    assert out["kcal"] == pytest.approx(140.0)
    assert out["carbs_g"] == pytest.approx(12.4)
    assert out["fat_g"] == 0.0


def test_an_item_without_nutrition_gets_the_energy_only():
    bar = {"food_name": "프로틴바", "amount": 1, "unit": "개", "protein_g": None, "carbs_g": None, "fat_g": None, "kcal": None}
    out = json.loads(diet_parser._with_stated_energy(_logged(bar), "프로틴바 1개 210kcal 먹었어"))["items"][0]
    assert out["kcal"] == pytest.approx(210.0)
    assert [out[key] for key in MACRO_KEYS] == [None, None, None]


@pytest.mark.parametrize("text", ["과자 2봉지 먹었어", "과자 2봉지 600kcal 먹었어", "러닝으로 300kcal 태웠어"])
def test_the_log_is_returned_untouched_without_a_clear_label(text):
    logged = _logged({"food_name": "과자", "amount": 2, "unit": "봉지", "protein_g": 6.0, "carbs_g": 60.0,
                      "fat_g": 28.0, "kcal": None})
    assert diet_parser._with_stated_energy(logged, text) is logged


def test_broken_json_is_returned_as_it_came():
    assert diet_parser._with_stated_energy("not json", "프로틴바 1개 210kcal 먹었어") == "not json"


# ---------- through the public parser ----------

class _StubLLM:
    """No `__ror__`, so parse_diet_log calls `invoke` directly instead of building a chain."""

    def __init__(self, items):
        self._items = items

    def with_structured_output(self, *_args, **_kwargs):
        return self

    def invoke(self, *_args, **_kwargs):
        return LLMDietLog(items=[LLMDietItem(eaten=True, **item) for item in self._items])


@pytest.fixture
def parse(monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider",
                        lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))

    def run(text, *llm_items):
        monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: _StubLLM(llm_items))
        return diet_parser.parse_diet_log(text)

    return run


def _llm_item(name, amount, unit, macros):
    return {"food_name": name, "amount": amount, "unit": unit, **dict(zip(MACRO_KEYS, macros)),
            "consumed_amount": None, "consumed_unit": None, "consumed_fraction": None}


def test_the_label_of_one_piece_replaces_the_estimate(parse):
    item = json.loads(parse("프로틴바 1개 210kcal 먹었어", _llm_item("프로틴바", 1, "개", (10.0, 30.0, 8.0))))["items"][0]
    assert item["food_name"] == "프로틴바"
    assert item["kcal"] == pytest.approx(210.0)


def test_a_log_without_a_label_is_the_log_of_before(parse):
    text, bar = "프로틴바 2개 먹었어", _llm_item("프로틴바", 2, "개", (20.0, 60.0, 16.0))
    assert parse(text, bar) == diet_parser._parse_diet_log(text)


@pytest.mark.parametrize("text, logged", [
    ("과자 1개 120kcal 대신 150kcal 먹었어", [("과자",1,"개")]),
    ("우유 1팩 6500kcal", [("우유",1,"팩")]),
    ("바나나우유 1팩 180kcal", [("우유",1,"팩")]),
    ("시리얼 100g당 380kcal", [("시리얼",100,"g")]),
    ("빵 1개 200kcal에서 250kcal", [("빵",1,"개")]),
    ("빵 1개 200kcal~300kcal", [("빵",1,"개")]),
    ("우유 1팩 170kcal 아님", [("우유",1,"팩")]),
])
def test_competing_or_out_of_range_values_are_not_written(text, logged):
    assert diet_parser._stated_energies(_items(*logged), text) == {}


def test_stated_kcal_survives_storage_and_does_not_invent_macros():
    bar = {"food_name":"프로틴바","amount":1,"unit":"개","source":"ai","protein_g":12,"fat_g":7,"carbs_g":14}
    item = json.loads(diet_parser._with_stated_energy(_logged(bar),"프로틴바 1개 210kcal"))["items"][0]
    assert item["source"] == "manual"  # FE and BE discard explicit kcal on source=ai
    assert [item[k] for k in MACRO_KEYS] == [12,14,7]


@pytest.mark.parametrize("text, name, amount, unit, expected", [
    ("시리얼 100g당 380kcal인데 40g 먹었어","시리얼",40,"g",152),
    ("쿠키는 개당 150kcal인데 3개 먹었어","쿠키",3,"개",450),
    ("과자 2봉지 총 600kcal 먹었어","과자",2,"봉지",600),
    ("주스 100ml당 50kcal인데 0.2L 마셨어","주스",0.2,"l",100),
])
def test_explicit_label_through_full_parse(parse,text,name,amount,unit,expected):
    item = json.loads(parse(text,_llm_item(name,amount,unit,(2.0,10.0,4.0))))["items"][0]
    assert (item["food_name"], item["kcal"],item["source"]) == (name,expected,"manual"),item


@pytest.mark.parametrize("text, logged", [
    ("음료 100ml당 35kcal인데 케이크 2개 먹었어",[("음료",100,"ml"),("케이크",2,"개")]),
    ("초코바 1개 130kcal, 아니 155kcal 먹었어",[("초코바",1,"개")]),
    ("빵 100g당 300kcal인데 40ml만 섭취",[("빵",40,"g")]),
    ("빵 100g당 300kcal인데 40g만 섭취",[("빵",100,"g")]),
    ("빵 1개 130kcal 먹을 예정",[("빵",1,"개")]),
])
def test_unbound_energy_samples_are_not_claimed(text,logged):
    assert diet_parser._stated_energies(_items(*logged), text) == {}
