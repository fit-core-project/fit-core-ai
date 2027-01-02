"""Food weights and nutrition sources in the review payload, without a provider call."""
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser as dp


def enrich(monkeypatch, name, amount, unit, text, **macros):
    monkeypatch.setattr(dp, "get_food_engine", lambda: SimpleNamespace(available=False))
    monkeypatch.setattr(dp, "product_nutrition", lambda *args: None)
    row = dp.DietParseItem(food_name=name, amount=amount, unit=unit, **macros)
    marked = dp._mark_measured(dp.ParsedDietLog(items=[row]), text)
    return dp._enrich_macros(marked).model_dump()["items"][0]


def test_same_named_weighed_ingredient_prefers_verified_complete_catalog_row(monkeypatch):
    row = enrich(monkeypatch, "두부", 150, "g", "점심 두부 150g 먹음")
    assert (row["kcal"], row["protein_g"], row["carbs_g"], row["fat_g"]) == (145.5, 14.4, 5.6, 6.9)
    assert row["nutrition_basis"] == "catalog"
    assert not row.get("assumed_portion")


@pytest.mark.parametrize("text", ["두부 한 모", "두부 150g 구운 것", "두부 150g 단백질 20g", "조리 전 두부 150g"])
def test_only_plain_measured_ingredients_can_displace_the_serving_table(monkeypatch, text):
    row = enrich(monkeypatch, "두부", 150, "g", text)
    assert row.get("nutrition_basis") != "catalog"


def test_kg_in_a_side_dish_is_a_measure_but_not_a_distance_or_package_size():
    assert dp._QTY_RE.search("채소볶음 0.24kg 곁들여서 먹음")
    assert not dp._QTY_RE.search("5키로 뛰고 채소볶음")
    assert not dp._QTY_RE.search("0.24kg x 상자 2개").group().startswith("0.24")


def test_state_conflict_is_rejected_even_without_a_model_estimate(monkeypatch):
    def search(*args):
        return dict(matched_name="표고버섯 말린것", basis_unit="g", kcal=300,
                    protein_g=18, carbs_g=52, fat_g=2)

    monkeypatch.setattr(dp, "get_food_engine", lambda: SimpleNamespace(available=True, search=search))
    monkeypatch.setattr(dp, "product_nutrition", lambda *args: None)
    row = dp.DietParseItem(food_name="삶은 표고버섯", amount=100, unit="g")
    result = dp._enrich_macros(dp.ParsedDietLog(items=[row])).items[0]
    assert result.source is None
    assert result.kcal is None


@pytest.mark.parametrize("first", ["망고 320g 담았다가 50g은 남겼어요", "또 50g은 남겼어요"])
def test_leftover_measure_cannot_introduce_a_food_in_the_next_sentence(first):
    parsed = dp._deterministic_diet_parse(first + ". 볶음밥 190g은 싹 비웠고요")
    assert [row.amount for row in parsed.items if row.food_name == "볶음밥"] == [190]


def test_category_and_implicit_serving_are_disclosed(monkeypatch):
    monkeypatch.setattr(dp, "category_nutrition", lambda *args: dict(
        protein_g=5, carbs_g=11, fat_g=2, kcal=82, amount=1, unit="인분", basis="g"))
    row = enrich(monkeypatch, "봄꽃볶음", None, None, "봄꽃볶음")
    assert row["nutrition_basis"] == "category"
    assert row["assumed_portion"] is True


def test_missing_meal_on_the_last_drink_of_one_explicit_list():
    rows = dp.ParsedDietLog(items=[dp.DietParseItem(food_name="쌀밥", meal_type="lunch"),
                                   dp.DietParseItem(food_name="우유")])
    got = dp._label_meals(rows, "점심 먹은 양만요\n- 쌀밥 150g\n음료 우유 200ml", from_llm=True)
    assert got.items[-1].meal_type == "lunch"


@pytest.mark.parametrize("suffix", ["으로 먹었어", " 곁들여 먹었어"])
def test_measure_before_particle_or_side_dish_verb(monkeypatch, suffix):
    row = enrich(monkeypatch, "쌀국수", 270, "g", "쌀국수 270g" + suffix,
                 protein_g=17, carbs_g=63, fat_g=9)
    assert row["source"] == "db_estimate"
    assert row["reference"]["basis_unit"] == "g"
    assert row["kcal"] == 143.1


def test_many_portions_read_the_same_fraction_text_once(monkeypatch):
    foods = [dp.DietParseItem(food_name=name, amount=100, unit="g") for name in ("딸기", "수박", "키위")]
    read = dp._text_fractions
    calls = []

    def track(view):
        calls.append(view.text)
        return read(view)

    monkeypatch.setattr(dp, "_text_fractions", track)
    parsed = dp._apply_portion_context(dp.ParsedDietLog(items=foods), "딸기 100g 반 남김, 수박 100g, 키위 100g 반 남김")
    assert [row.amount for row in parsed.items] == [50, 100, 50]
    assert len(calls) == 1
