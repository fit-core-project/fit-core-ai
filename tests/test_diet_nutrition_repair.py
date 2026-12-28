"""An estimate keeps its source and nutrition when only the wording of its amount changes.

Public `parse_diet_log` only, synthetic logs only, no LLM and no food data: the LLM, the food engine and
the product line lookup are stubs. The LLM weighs a dish the user counted ("1그릇" -> 250 g). The weight
of a generic 그릇 / 잔 / 쪽 says nothing about that estimate, so it must neither replace it by an unrelated
product line nor shrink it, and it must not hide an estimate that is impossible by its own weight.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.food.food_units import resolve_portion_grams
from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")
BOTH_SCHEMAS = pytest.mark.parametrize("typed", [True, False], ids=["typed", "legacy"])

RICE_BALL = (5.0, 42.0, 3.0)      # one 주먹밥
COLD_SOUP = (2.0, 5.5, 1.2)       # 250 g, 16 kcal/100 g; a generic 국 bowl is 350 g (12 kcal/100 g)
SHAKE = (18.0, 110.0, 32.0)       # 700 ml, 114 kcal/100 ml; a generic 쉐이크 glass is 400 ml (200 kcal/100 ml)
NOODLES_100G = (5.0, 12.0, 2.5)   # per 100 g; a generic 면 bowl is 600 g


def _line(kcal, protein, carbs, fat, unit_g):
    return {"kcal_100": kcal, "protein_100": protein, "carbs_100": carbs, "fat_100": fat, "unit_g": unit_g}


DRIED_BLOCK = _line(330.0, 20.0, 45.0, 8.0, 60.0)  # a dry product line that merely shares the name


def _item(name, amount, unit, macros):
    return {"food_name": name, "amount": amount, "unit": unit, **dict(zip(MACRO_KEYS, macros))}


def _times(macros, factor):
    return tuple(round(value * factor, 1) for value in macros)


def _assert_item(item, name, amount, unit, macros, source):
    assert (item["food_name"], item["unit"], item["source"]) == (name, unit, source)
    assert item["amount"] == pytest.approx(amount, abs=0.001)
    for key, value in zip(MACRO_KEYS, macros):
        assert item[key] == pytest.approx(value, abs=0.15), (name, key)


class _StubLLM:
    """No `__ror__`, so parse_diet_log calls `invoke` directly instead of building a chain."""

    def __init__(self, items, typed):
        self._items, self._typed = items, typed

    def with_structured_output(self, *_args, **_kwargs):
        return self

    def invoke(self, *_args, **_kwargs):
        if self._typed:
            return LLMDietLog(items=[LLMDietItem(eaten=True, **item) for item in self._items])
        return {"items": [dict(item) for item in self._items]}


class _StubEngine:
    """Per-100 g rows (protein, carbs, fat, kcal) x the portion the parser asks for."""

    available = True

    def __init__(self, rows):
        self._rows, self.asked = rows, []

    def search(self, name, amount, unit):
        self.asked.append((name, amount, unit))
        if name not in self._rows:
            return None
        grams = resolve_portion_grams(name, amount, unit)
        return {key: round(value * grams / 100.0, 1) for key, value in zip((*MACRO_KEYS, "kcal"), self._rows[name])}


@pytest.fixture
def parse(monkeypatch):
    def reraise(exc):
        raise exc

    # surface errors instead of silently testing the regex fallback
    monkeypatch.setattr(diet_parser, "sanitize_exception_for_log", reraise)
    for name in ("product_nutrition", "find_processed_product", "category_nutrition"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider",
                        lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))

    def run(text, *llm_items, typed=True, lines=None, engine=None):
        monkeypatch.setattr(diet_parser, "product_family_density", lambda name: (lines or {}).get(name))
        monkeypatch.setattr(diet_parser, "get_food_engine", (lambda: engine) if engine else None)
        monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: _StubLLM(llm_items, typed))
        return json.loads(diet_parser.parse_diet_log(text))["items"]

    return run


# ---------- a plausible estimate is not overwritten ----------

@BOTH_SCHEMAS
@pytest.mark.parametrize("lines", [{}, {"콩나물냉국": DRIED_BLOCK, "딸기쉐이크": DRIED_BLOCK}], ids=["no-line", "dry-line"])
@pytest.mark.parametrize("text, name, unit, weighed, macros", [
    ("주먹밥 1개랑 콩나물냉국 1그릇 먹었어", "콩나물냉국", "그릇", (250, "g"), COLD_SOUP),
    ("주먹밥 1개랑 딸기쉐이크 1잔 마셨어", "딸기쉐이크", "잔", (700, "ml"), SHAKE),
], ids=["thin-soup", "large-shake"])
def test_a_generic_serving_weight_does_not_replace_the_estimate(parse, text, name, unit, weighed, macros, lines, typed):
    out = parse(text, _item("주먹밥", 1, "개", RICE_BALL), _item(name, *weighed, macros), typed=typed, lines=lines)
    assert len(out) == 2
    _assert_item(out[0], "주먹밥", 1, "개", RICE_BALL, None)
    _assert_item(out[1], name, 1, unit, macros, None)


@pytest.mark.parametrize("typed, weight, factor", [(True, 750, 3), (False, 250, 1)], ids=["typed-order", "legacy-part"])
def test_the_eaters_part_of_an_order_keeps_its_estimate(parse, typed, weight, factor):
    out = parse("콩나물냉국 3인분 시켜서 나는 1인분 먹고 주먹밥 1개 먹었어",
                _item("콩나물냉국", weight, "g", _times(COLD_SOUP, factor)), _item("주먹밥", 1, "개", RICE_BALL),
                typed=typed, lines={"콩나물냉국": DRIED_BLOCK})
    _assert_item(out[0], "콩나물냉국", 1, "인분", COLD_SOUP, None)
    _assert_item(out[1], "주먹밥", 1, "개", RICE_BALL, None)


@BOTH_SCHEMAS
def test_a_shared_order_keeps_its_estimate_and_is_divided_once(parse, typed):
    out = parse("셋이서 콩나물냉국 3그릇이랑 주먹밥 3개 나눠 먹었어",
                _item("콩나물냉국", 750, "g", _times(COLD_SOUP, 3)), _item("주먹밥", 3, "개", _times(RICE_BALL, 3)),
                typed=typed, lines={"콩나물냉국": DRIED_BLOCK})
    _assert_item(out[0], "콩나물냉국", 1, "그릇", COLD_SOUP, None)
    _assert_item(out[1], "주먹밥", 1, "개", RICE_BALL, None)


def test_a_generic_piece_weight_does_not_shrink_the_estimate(parse):
    chicken = (38.0, 30.0, 30.0)  # 240 g; three generic 쪽 are 30 g
    out = parse("쌀밥 1공기랑 돼지강정 3쪽 먹었어",
                _item("쌀밥", 1, "공기", (5.0, 60.0, 0.6)), _item("돼지강정", 240, "g", chicken))
    _assert_item(out[0], "쌀밥", 1, "공기", (5.0, 60.1, 0.6), "db")
    _assert_item(out[1], "돼지강정", 3, "쪽", chicken, None)


# ---------- an implausible estimate is still corrected ----------

def test_an_estimate_too_dense_by_its_own_weight_still_gets_the_label_density(parse):
    # 560 kcal in 300 ml; the generic 400 ml glass would make it look possible
    out = parse("주먹밥 1개랑 딸기쉐이크 1잔 마셨어",
                _item("주먹밥", 1, "개", RICE_BALL), _item("딸기쉐이크", 300, "ml", (10.0, 40.0, 40.0)),
                lines={"딸기쉐이크": _line(110.0, 3.0, 16.0, 4.0, 250.0)})
    _assert_item(out[1], "딸기쉐이크", 1, "잔", (12.0, 64.0, 16.0), "db")
    assert out[1]["kcal"] == pytest.approx(440.0)


def test_per_100g_macros_of_a_small_item_are_converted_by_its_own_weight(parse):
    # 90 g of macros in a 40 g bar are per 100 g; a generic 개 (100 g) would let them pass
    out = parse("우유 1잔이랑 견과바 1개 먹었어",
                _item("우유", 1, "잔", (6.6, 9.6, 7.0)), _item("견과바", 40, "g", (12.0, 50.0, 28.0)))
    _assert_item(out[1], "견과바", 1, "개", (4.8, 20.0, 11.2), None)


@pytest.mark.parametrize("weight", [100, 120], ids=["placeholder", "too-light"])
def test_a_wrong_weight_does_not_discard_a_possible_estimate(parse, weight):
    lunch_box = (35.0, 110.0, 30.0)  # 175 g of macros: the weight is wrong, not the lunch box
    out = parse("닭가슴살 100g이랑 도시락 1개 먹었어",
                _item("닭가슴살", 100, "g", (31.0, 0.0, 3.6)), _item("도시락", weight, "g", lunch_box))
    _assert_item(out[1], "도시락", 1, "개", lunch_box, None)


@pytest.mark.parametrize("unit", ["그릇", "사발"])
def test_a_label_density_is_applied_to_the_bowl_the_user_wrote(parse, unit):
    out = parse(f"주먹밥 1개랑 콩나물냉국 1{unit} 먹었어",
                _item("주먹밥", 1, "개", RICE_BALL), _item("콩나물냉국", 1, unit, (0.0, 0.0, 0.0)),
                lines={"콩나물냉국": _line(20.0, 1.2, 2.5, 0.5, 60.0)})
    _assert_item(out[1], "콩나물냉국", 1, unit, (4.2, 8.75, 1.75), "db")
    assert out[1]["kcal"] == pytest.approx(70.0)  # 350 g, not one 60 g package


# ---------- the LLM's placeholder 100 g ----------

@pytest.mark.parametrize("name, unit, basis, per_100, servings", [
    ("산들면", "그릇", "g", NOODLES_100G, 6.0),
    ("자몽에이드", "잔", "ml", (0.2, 11.0, 0.0), 4.5),
], ids=["bowl", "glass"])
def test_another_dish_in_grams_does_not_leave_a_counted_dish_per_100g(parse, name, unit, basis, per_100, servings):
    out = parse(f"닭가슴살 100g이랑 {name} 1{unit} 먹었어",
                _item("닭가슴살", 100, "g", (31.0, 0.0, 3.6)), _item(name, 100, basis, per_100))
    _assert_item(out[0], "닭가슴살", 100, "g", (31.0, 0.0, 3.6), "db")
    _assert_item(out[1], name, 1, unit, _times(per_100, servings), None)


def test_a_per_100g_order_is_converted_before_it_is_split(parse):
    out = parse("산들면 3인분 시켜서 나는 1인분 먹고 닭가슴살 100g 먹었어",
                _item("산들면", 100, "g", NOODLES_100G), _item("닭가슴살", 100, "g", (31.0, 0.0, 3.6)))
    _assert_item(out[0], "산들면", 1, "인분", _times(NOODLES_100G, 6), None)
    _assert_item(out[1], "닭가슴살", 100, "g", (31.0, 0.0, 3.6), "db")


def test_100g_written_by_the_user_is_a_real_weight(parse):
    out = parse("산들면 100g이랑 주먹밥 1개 먹었어",
                _item("산들면", 100, "g", NOODLES_100G), _item("주먹밥", 1, "개", RICE_BALL))
    _assert_item(out[0], "산들면", 100, "g", NOODLES_100G, None)


# ---------- trusted DB values ----------

@BOTH_SCHEMAS
def test_a_db_row_follows_the_users_quantity_and_is_shared_once(parse, typed):
    engine = _StubEngine({"제육볶음": (10.0, 8.0, 12.0, 180.0)})  # 1인분 = 250 g
    noodles = (22.0, 49.0, 11.0)
    out = parse("제육볶음 2인분이랑 산들면 1그릇 둘이서 먹었어",
                _item("제육볶음", 700, "g", (90.0, 60.0, 99.0)), _item("산들면", 410, "g", noodles),
                typed=typed, engine=engine)
    assert engine.asked == [("제육볶음", 2.0, "인분"), ("산들면", 1.0, "그릇")]
    _assert_item(out[0], "제육볶음", 1, "인분", (25.0, 20.0, 30.0), "db")
    assert out[0]["kcal"] == pytest.approx(450.0)
    _assert_item(out[1], "산들면", 1, "그릇", noodles, None)  # the eater's own bowl
