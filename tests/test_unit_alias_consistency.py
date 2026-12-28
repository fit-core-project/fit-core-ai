"""The same unit in another spelling is the same amount, whoever spells it: the user, the LLM or both.

A spelling food_units does not know is one generic 100 g piece, so "1큰술" answered as "tbsp" lost 88 % of its
macros, and "1 tbsp" answered as "큰술" got eight times as many. Most tests are pairs: only the spelling differs
between the two sides, so the result may not.
"""
from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from engines.food import food_units
from engines.food.food_units import (
    is_measure_unit,
    logged_unit_words,
    portion_confidence,
    preferred_basis_unit,
    resolve_portion_grams,
    unit_to_grams,
)
from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

FOODS = ["고추장", "프로틴", "계란", "우유", "이름없는음식", None]

SPOONS = [  # spelling, the unit it spells, grams of one (the existing Korean defaults)
    *((unit, "작은술", 4.0) for unit in ("tsp", "tsps", "teaspoon", "teaspoons", "tea spoon", "tea spoons", "티 스푼", "小さじ")),
    *((unit, "큰술", 12.0) for unit in ("tbsp", "tbsps", "tbs", "tablespoon", "tablespoons", "table spoon", "table spoons",
                                       "테이블스푼", "테이블 스푼", "大さじ")),
    *((unit, "스푼", 10.0) for unit in ("spoon", "spoons")),
    *((unit, "스쿱", 30.0) for unit in ("scoop", "scoops")),
]
MEASURES = [  # spelling, the unit it spells
    ("ｇ", "g"), ("gm", "g"), ("gms", "g"), ("ｍｌ", "ml"), ("ｃｃ", "ml"), ("mls", "ml"),
    ("ｍｇ", "mg"), ("milligram", "mg"), ("milligrams", "mg"),
    ("ｋｇ", "kg"), ("kgs", "kg"), ("kilo", "kg"), ("kilos", "kg"), ("ｌ", "l"),
    ("ｃｍ", "cm"), ("centimeter", "cm"), ("centimeters", "cm"), ("centimetre", "cm"), ("centimetres", "cm"),
]
EVERY_SPOON = pytest.mark.parametrize("spelling, unit, grams", SPOONS, ids=[spelling for spelling, *_ in SPOONS])
EVERY_MEASURE = pytest.mark.parametrize("spelling, unit", MEASURES, ids=[spelling for spelling, _ in MEASURES])


def _fullwidth(text):
    return "".join(chr(ord(char) + 0xFEE0) if "!" <= char <= "~" else char for char in text)


# ---------- one amount, two spellings ----------

def _facts(food, amount, unit):
    return (resolve_portion_grams(food, amount, unit), unit_to_grams(food, unit), portion_confidence(food, amount, unit),
            preferred_basis_unit(unit))


@EVERY_SPOON
def test_a_respelled_spoon_is_the_same_spoon(spelling, unit, grams):
    assert resolve_portion_grams("고추장", 1, spelling) == grams
    for food in FOODS:
        for amount in (0, 0.5, 1, 3, 25):
            assert _facts(food, amount, spelling) == _facts(food, amount, unit)
    assert not is_measure_unit(spelling)


@pytest.mark.parametrize("written", [
    str.upper, str.title, _fullwidth, lambda text: _fullwidth(text.upper()), lambda text: f"  {text}\t",
    lambda text: f"{text}.", lambda text: text.replace(" ", "  "), lambda text: text.replace(" ", "\u3000"),
], ids=["upper", "title", "fullwidth", "fullwidth-upper", "padded", "final-dot", "two-spaces", "wide-space"])
@EVERY_SPOON
def test_case_width_spacing_and_a_final_dot_do_not_change_a_spoon(spelling, unit, grams, written):
    assert resolve_portion_grams("고추장", 2, written(spelling)) == 2 * grams


@EVERY_MEASURE
def test_a_respelled_measure_is_the_same_measure(spelling, unit):
    for written in (spelling, spelling.upper(), spelling.title(), f" {spelling} "):
        for food in FOODS:
            assert _facts(food, 1.5, written) == _facts(food, 1.5, unit)
        assert is_measure_unit(written)


@EVERY_MEASURE
def test_a_respelled_measure_stays_a_weight_a_volume_or_a_length(spelling, unit):
    # curated_products compares the unit with these sets itself: water for noodles is no weight, mg is no portion
    kinds = (food_units._ML_UNITS, food_units.GRAM_UNITS, food_units._MG_UNITS, food_units._KG_UNITS,
             food_units._LITER_UNITS, food_units._LENGTH_UNITS)
    assert [spelling.lower() in kind for kind in kinds] == [unit in kind for kind in kinds]


@pytest.mark.parametrize("food", FOODS)
@pytest.mark.parametrize("one, other", [
    ((3, "tsp"), (1, "tbsp")), ((3, "teaspoons"), (1, "큰술")), ((3, "작은술"), (1, "Tablespoon")),
    ((5000, "milligrams"), (5, "gm")), ((1.5, "kilos"), (1500, "ｇ")), ((0.2, "ｌ"), (200, "mls")),
])
def test_an_exchange_between_units_holds_in_every_spelling(food, one, other):
    assert resolve_portion_grams(food, *one) == pytest.approx(resolve_portion_grams(food, *other))


def test_a_spoon_is_still_no_exact_volume():
    # Korean defaults (12 g / 4 g) and written volumes (15 ml / 5 ml) disagree on purpose; no spelling settles that
    for spoon, volume, grams in (("tbsp", 15, 12.0), ("tsp", 5, 4.0)):
        assert resolve_portion_grams("고추장", 1, spoon) == grams
        assert resolve_portion_grams("고추장", volume, "ml") == resolve_portion_grams("고추장", volume, "ｍｌ") == volume
        assert portion_confidence("고추장", 1, spoon) == "default"


# ---------- no guess ----------

@pytest.mark.parametrize("unit", [
    "t", "T",                    # teaspoon, tablespoon or tonne: told apart by case only, and case is not kept
    "tb", "ts", "gr", "oz",      # tub / tablespoon, grain / gram, weight / volume
    "汤匙", "dash", "pinch", "spoonful", "tspx", "kilometers", ".",
])
def test_an_ambiguous_or_unknown_unit_gets_no_new_meaning(unit):
    for food in FOODS:
        assert _facts(food, 2, unit) == _facts(food, 2, "뭉치")
    assert not is_measure_unit(unit)


@pytest.mark.parametrize("food, amount, grams", [("고추장", 1, 100.0), ("계란", 2, 100.0), ("이름없는음식", 150, 150.0)])
@pytest.mark.parametrize("unit", [None, "", " "])
def test_a_number_without_a_unit_is_read_as_before(food, amount, grams, unit):
    assert resolve_portion_grams(food, amount, unit) == grams


# ---------- in the text ----------

@pytest.mark.parametrize("spelling", [spelling for spelling, *_ in (*SPOONS, *MEASURES)] + ["ｔｓｐ", "ｔｂｓｐ"])
def test_the_parser_reads_every_spelling(spelling):
    words = logged_unit_words("g|그램|ml|개|스쿱|리터")
    for text in (f"15{spelling}", f"15 {spelling}", f"15 {spelling.upper()}"):
        assert re.fullmatch(rf"\d+\s*(?:{words})", text), text


@pytest.mark.parametrize("text", ["5 kilometers", "5 kilocalories", "2 scooped", "2 spoonfuls", "2 tbspx", "2 gmo", "2 tea", "2 table"])
def test_a_longer_word_is_not_a_unit(text):
    assert not re.search(rf"\d\s*(?:{logged_unit_words('g|ml|개')})(?![A-Za-z])", text, re.IGNORECASE)


# ---------- through the parser: the user's spelling and the LLM's ----------

PER_GRAM = (0.05, 0.45, 0.02)


def _macros(grams):
    return tuple(round(value * grams, 1) for value in PER_GRAM)


@pytest.fixture
def no_food_search(monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider",
                        lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))


@pytest.fixture
def logged(monkeypatch, no_food_search):
    def reraise(exc):
        raise exc

    # surface errors instead of silently testing the regex fallback
    monkeypatch.setattr(diet_parser, "sanitize_exception_for_log", reraise)

    def run(text, amount, unit, macros, name="고추장"):
        """(amount, unit), macros of the one item logged when the LLM answers with this one."""
        answer = LLMDietLog(items=[LLMDietItem.model_validate({
            "food_name": name, "eaten": True, "amount": amount, "unit": unit,
            **dict(zip(("protein_g", "carbs_g", "fat_g"), macros))})])
        llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: answer)
        llm.with_structured_output = lambda *_args, **_kwargs: llm
        monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: llm)
        item, = json.loads(diet_parser.parse_diet_log(text))["items"]
        return (item["amount"], item["unit"]), (item["protein_g"], item["carbs_g"], item["fat_g"])

    return run


@pytest.fixture
def logged_without_llm(monkeypatch, no_food_search):
    def unavailable(*_args, **_kwargs):
        raise RuntimeError("stub: LLM unavailable")

    monkeypatch.setattr(diet_parser, "get_llm", unavailable)
    return lambda text: json.loads(diet_parser.parse_diet_log(text))["items"]


@pytest.mark.parametrize("space", ["", " "], ids=["attached", "spaced"])
@EVERY_SPOON
def test_the_macros_survive_when_only_one_side_spells_it_differently(logged, spelling, unit, grams, space):
    macros = _macros(2 * grams)
    for text_unit, llm_unit in ((unit, spelling), (spelling, unit), (spelling, spelling), (spelling.upper(), spelling)):
        assert logged(f"고추장 2{space}{text_unit} 먹었어", 2, llm_unit, macros) == ((2, text_unit), macros)


@EVERY_SPOON
def test_a_wrong_count_of_the_llm_is_scaled_by_the_count_only(logged, spelling, unit, grams):
    for text_unit, llm_unit in ((unit, spelling), (spelling, unit)):
        portion, macros = logged(f"고추장 4 {text_unit} 먹었어", 2, llm_unit, _macros(2 * grams))
        assert portion == (4, text_unit)
        assert macros == pytest.approx(_macros(4 * grams), abs=0.11)


@EVERY_MEASURE
def test_a_measure_keeps_its_macros_in_either_spelling(logged, spelling, unit):
    # a volume is one of milk: the parser takes any food in ml for a drink and corrects a density no drink has
    name, macros = ("우유", (6.4, 9.4, 6.8)) if unit in ("ml", "l") else ("고추장", (10.0, 90.0, 4.0))
    amount = {"mg": 200000, "kg": 0.2, "l": 0.2, "cm": 30}.get(unit, 200)
    for text_unit, llm_unit in ((unit, spelling), (spelling, unit), (unit, unit)):
        assert logged(f"{name} {amount} {text_unit} 먹었어", amount, llm_unit, macros, name) == ((amount, text_unit), macros)


@pytest.mark.parametrize("spelling", ["mls", "ｍｌ", "ｃｃ"])
def test_a_thick_food_in_ml_is_judged_alike_in_every_spelling_of_the_llm(logged, spelling):
    # what the drink check makes of 15 ml of 고추장 is the parser's business; the LLM's spelling has no part in it
    answers = [logged("고추장 15 ml 먹었어", 15, llm_unit, _macros(15)) for llm_unit in (spelling, "ml")]
    assert answers[0] == answers[1]


@pytest.mark.parametrize("text", [
    "닭가슴살 먹고 5 kilo 뛰었어", "닭가슴살 먹고 5 kilos 뛰었어", "5 kilo 뛰고 닭가슴살 먹었어", "닭가슴살 먹고 60 kgs 벤치 했어",
])
def test_a_distance_or_a_lifted_weight_is_no_amount_in_the_new_spellings_either(logged, text):
    macros = (31.0, 0.0, 3.6)
    assert logged(text, None, None, macros, "닭가슴살") == ((None, None), macros)


@pytest.mark.parametrize("text, amount, unit, portion, grams", [
    ("고추장 2 tbsp. 먹었어", 2, "큰술", (2, "tbsp"), 24),
    ("고추장 한 tablespoon 먹었어", 1, "큰술", (1, "tablespoon"), 12),
    ("고추장 1/2 tsp 먹었어", 0.5, "작은술", (0.5, "tsp"), 2),
    ("고추장 ２ ｔｂｓｐ 먹었어", 2, "큰술", (2, "ｔｂｓｐ"), 24),
    ("고추장 2큰술 먹었어", None, "2 Tbsp.", (2, "큰술"), 24),        # the number inside the LLM's unit
    ("고추장 1큰술 먹었어", 3, "tsp", (1, "큰술"), 12),               # the LLM changed the unit and the number
    ("고추장 1 tbsp 먹었어", 15, "ml", (1, "tbsp"), 12),              # a recipe volume: the LLM's macros stay
])
def test_other_ways_to_write_a_spoon(logged, text, amount, unit, portion, grams):
    assert logged(text, amount, unit, _macros(grams)) == (portion, _macros(grams))


@pytest.mark.parametrize("small, big", [("tsp", "tbsp"), ("작은술", "tablespoon"), ("teaspoon", "큰술")])
def test_a_corrected_spoon_changes_the_macros_by_three(logged, small, big):
    for said, eaten, grams in ((small, big, 12), (big, small, 4)):
        portion, macros = logged(f"고추장 2 {said} 아니 2 {eaten} 먹었어", 2, said, _macros(2 * (16 - grams)))
        assert portion == (2, eaten)
        assert macros == pytest.approx(_macros(2 * grams), abs=0.16)


@EVERY_SPOON
def test_without_an_llm_both_spellings_log_the_same_food(logged_without_llm, spelling, unit, grams):
    (other,), (item,) = (logged_without_llm(f"오트밀 2 {written} 먹었어") for written in (unit, spelling))
    assert (item["food_name"], item["amount"], item["unit"]) == ("오트밀", 2, spelling)
    assert {**item, "unit": None} == {**other, "unit": None}
    assert item["carbs_g"] == pytest.approx(66.3 * 2 * grams / 100, abs=0.051)  # table: 66.3 g / 100 g
