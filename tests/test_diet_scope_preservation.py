"""A weight the user wrote and the model logged for that very food is kept, whatever stands between the two or behind the number.

The parser drops a weight that the model took from another food. Words such as "무게는", "집에서" or "구운 거" are no other food. What still
has to be dropped is here too: another food's, another diner's or a nutrient's amount, and one the text leaves open.

Public `parse_diet_log` on synthetic logs, with the model and every nutrition source stubbed.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

G, ML = "g", "ml"


@pytest.fixture
def parse(monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider", lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
    monkeypatch.setattr(diet_parser.logger, "disabled", True)

    def run(text, logged):
        """`logged`: what the model answers, as (name, amount, unit[, other fields])."""
        items = []
        for name, amount, unit, *more in logged:
            grams = amount or 100.0
            items.append(LLMDietItem.model_validate({
                "food_name": name, "eaten": True, "amount": amount, "unit": unit, "protein_g": grams * 0.1, "carbs_g": grams * 0.2,
                "fat_g": grams * 0.05, **(more[0] if more else {})}))
        llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: LLMDietLog(items=items))
        llm.with_structured_output = lambda *_args, **_kwargs: llm
        monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: llm)
        return json.loads(diet_parser.parse_diet_log(text))["items"]

    return run


def _check(items, wanted):
    assert [(item["food_name"], item["amount"], item["unit"]) for item in items] == [
        (name, amount if amount is None else pytest.approx(amount, abs=0.001), unit) for name, amount, unit in wanted]


# ---------- one food ----------

@pytest.mark.parametrize("text", [
    "고등어 140g이었고 짰어", "고등어 140그램이었고 든든했어", "고등어 140g이었는데 비렸어", "고등어 140g였고 괜찮았어", "고등어 140그램이었지만 다 먹었어",
    "고등어는 140g이고 밥은 안 먹었어", "고등어, 140g이었고 짰어", "고등어, 140g이었는데, 비렸어", "고등어 먹었고 140g이었어",
])
def test_what_follows_the_weight(parse, text):
    _check(parse(text, [("고등어", 140, G)]), [("고등어", 140, G)])


@pytest.mark.parametrize("between", [
    " 무게는", " 양이", " 중량", ", 총", " 총량은", " 익힌 무게로", ", 구운 거", ", 얼린 거", ", 훈제", " 구이로", " 맛있게", " 두껍게", " 저울에 달아서", " 저울로 재니까",
    " 집에서", " 회식에서", " 남편이랑", " 혼자서", " 배고파서", " 한우로", " 살코기만", " 스테이크용", " 필레", " 스테이크", " 실제로는", " 점심 메뉴로", " 엄마가 해줘서",
    " 엄마네 집에서", " 먹은 양이", " 먹었어. 무게는", ", 순살로",
])
@pytest.mark.parametrize("behind", ["g이었고 다 먹었어", "그램이었는데 만족해", "g 먹었어"])
def test_words_between_a_food_and_its_weight(parse, between, behind):
    """The same item, nutrition included, as without those words."""
    logged = [("소고기", 230, G)]
    out = parse(f"소고기{between} 230{behind}", logged)
    _check(out, logged)
    assert out == parse("소고기 230g 먹었어", logged)


@pytest.mark.parametrize("text, name, amount", [
    ("두유 용량은 240ml였고 달았어", "두유", 240), ("두유 컵에 따라서 240ml였고 달았어", "두유", 240), ("두유, 따뜻하게 240밀리리터였는데 좋았어", "두유", 240),
])
def test_volume(parse, text, name, amount):
    _check(parse(text, [(name, amount, ML)]), [(name, amount, ML)])


# ---------- several foods ----------

@pytest.mark.parametrize("text, foods", [
    ("가지 110g이었고 갈비 320g이었어", [("가지", 110, G), ("갈비", 320, G)]),
    ("가지는 110그램이었는데 갈비는 320그램이었고 두유는 190ml였어", [("가지", 110, G), ("갈비", 320, G), ("두유", 190, ML)]),
    ("가지 무게가 110그램이었는데 갈비 무게는 320그램이었어", [("가지", 110, G), ("갈비", 320, G)]),
    ("가지 110g,갈비 320g,두유 190ml", [("가지", 110, G), ("갈비", 320, G), ("두유", 190, ML)]),
    ("가지, 110g, 갈비, 320g", [("가지", 110, G), ("갈비", 320, G)]),
    ("가지, 구운 거 110g, 갈비 320g", [("가지", 110, G), ("갈비", 320, G)]),
    ("가지, 찐 걸로 110g이었고 갈비, 양념으로 320g이었어", [("가지", 110, G), ("갈비", 320, G)]),
    ("가지, 갈비, 110g, 320g", [("가지", 110, G), ("갈비", 320, G)]),
    ("가지, 갈비 먹었고 순서대로 110g, 320g이었어", [("가지", 110, G), ("갈비", 320, G)]),
    ("가지와 갈비를 각각 110g과 320g 먹었어", [("가지", 110, G), ("갈비", 320, G)]),
    ("가지/갈비 110g/320g", [("가지", 110, G), ("갈비", 320, G)]),
    ("가지, 갈비 각 150g", [("가지", 150, G), ("갈비", 150, G)]),
    ("가지랑 갈비 둘 다 150g이었고 맛있었어", [("가지", 150, G), ("갈비", 150, G)]),
    ("가지, 갈비 각각 150g, 190ml 두유", [("가지", 150, G), ("갈비", 150, G), ("두유", 190, ML)]),
    ("가지, 갈비, 고등어 150g씩이었고 배불러", [("가지", 150, G), ("갈비", 150, G), ("고등어", 150, G)]),
])
def test_lists(parse, text, foods):
    _check(parse(text, foods), foods)


# ---------- corrections, leftovers and shares behind such words ----------

@pytest.mark.parametrize("model", ["first", "final"])
@pytest.mark.parametrize("text, first, final", [
    ("갈비 무게는 320g이 아니라 280g이었어", 320, 280),
    ("갈비, 구운 거 320g 아니 280g 먹었어", 320, 280),
    ("갈비 집에서 320g 먹었어 아니 280g", 320, 280),
    ("갈비 맛있게 320g 먹었어. 다시 보니 280g이었어", 320, 280),
    ("갈비 무게는 320g이었고 70g 남겼어", 320, 250),
    ("갈비 집에서 320g 구워서 70g 남겼어", 320, 250),
    ("갈비 320그램이었고 반은 남겼어", 320, 160),
    ("갈비 총 450g이었고 셋이서 나눠 먹었어", 450, 150),
    ("갈비 무게는 450g이었는데 셋이서 나눠 먹었어", 450, 150),
    ("갈비 집에서 450g 구워서 셋이 나눠 먹었어", 450, 150),
    ("갈비 총 450g이었는데 나는 200g 먹었어", 450, 200),
    ("갈비 넷이서 먹었는데 내가 먹은 양은 120g이었어", 120, 120),
])
def test_corrected_left_or_shared(parse, model, text, first, final):
    amount = first if model == "first" else final
    _check(parse(text, [("갈비", amount, G)]), [("갈비", final, G)])


@pytest.mark.parametrize("text, more, final", [
    ("갈비 총 450g이었는데 내가 1/3만 먹었어", {"consumed_fraction": 1 / 3}, 150),
    ("갈비 무게는 450g이었는데 내가 2/3 먹었어", {"consumed_fraction": 2 / 3}, 300),
    ("갈비 식당에서 400g 시켰고 내가 3/4 먹었어", {}, 300),
    ("갈비, 구운 거 450g이었는데 절반만 먹었어", {}, 225),
    ("갈비 총 450g이었는데 그중 200g 먹었어", {"consumed_amount": 200.0, "consumed_unit": G}, 200),
])
def test_own_part_is_of_the_weight_not_of_a_serving(parse, text, more, final):
    ordered = 400 if "400g" in text else 450
    _check(parse(text, [("갈비", ordered, G, more)]), [("갈비", final, G)])


def test_correction_in_a_list(parse):
    logged = [("가지", 110, G), ("갈비", 320, G)]
    _check(parse("가지 집에서 110g, 갈비 320g 먹었어 아니 가지 130g", logged), [("가지", 130, G), ("갈비", 320, G)])
    _check(parse("가지, 갈비 무게는 각각 110g, 320g이었어 아니 갈비는 280g", logged), [("가지", 110, G), ("갈비", 280, G)])
    _check(parse("가지랑 갈비 둘 다 90g이었고 셋이서 나눠 먹었어", [("가지", 90, G), ("갈비", 90, G)]), [("가지", 30, G), ("갈비", 30, G)])


@pytest.mark.parametrize("text, logged, final", [
    ("닭다리 냉장고에 200g 넣고 80g 먹었어", 80, 80),
    ("닭다리 지호에게 200g 주고 나는 80g 먹었어", 80, 80),
    ("닭다리 집에서 셋이서 600g 나눠 먹었어", 600, 200),
])
def test_storage_gift_and_company_are_still_read(parse, text, logged, final):
    _check(parse(text, [("닭다리", logged, G)]), [("닭다리", final, G)])


# ---------- what is still not this food's amount ----------

@pytest.mark.parametrize("text, foods", [
    ("부추랑 고등어 140g이었고 짰어", [("부추", None, None), ("고등어", 140, G)]),
    ("부추, 고등어 140g 먹었어", [("부추", None, None), ("고등어", 140, G)]),
    ("부추 먹고 고등어 무게는 140g이었어", [("부추", None, None), ("고등어", 140, G)]),
    ("고등어 140그램이었고 부추도 먹었어", [("고등어", 140, G), ("부추", None, None)]),
    ("고등어 집에서 140g이었는데 부추랑 먹었어", [("고등어", 140, G), ("부추", None, None)]),
    ("부추 먹고 부추전 140g 먹었어", [("부추", None, None), ("부추전", 140, G)]),
    ("부추, 고등어, 140g이었고 짰어", [("부추", None, None), ("고등어", 140, G)]),
])
def test_weight_of_another_food(parse, text, foods):
    _check(parse(text, [(name, 140, G) for name, *_rest in foods]), foods)


@pytest.mark.parametrize("text, logged", [
    ("부추랑 우엉채 60g 먹었어", ("부추", 60, G)),
    ("부추, 우엉채 집에서 60g 먹었어", ("부추", 60, G)),
    ("부추, 꽃게 120g 먹었어", ("부추", 120, G)),
    ("부추, 망고 130g 먹었어", ("부추", 130, G)),
    ("우유식빵 80g이랑 우유 마셨어", ("우유", 80, G)),
    ("부추 커피 300ml 마셨어", ("부추", 300, ML)),
    ("고등어 남편이 140g 먹었고 나는 조금 먹었어", ("고등어", 140, G)),
    ("고등어 남편이 집에서 140g 먹었고 나는 조금 먹었어", ("고등어", 140, G)),
    ("고등어 단백질 28g", ("고등어", 28, G)),
    ("고등어 먹었고 단백질 양은 28g이었어", ("고등어", 28, G)),
])
def test_amount_of_something_the_model_left_out(parse, text, logged):
    _check(parse(text, [logged]), [(logged[0], None, None)])


@pytest.mark.parametrize("text", [
    "고등어 80~120g이었고 짰어", "고등어 무게는 80g이나 120g이었어", "고등어 양은 80g인지 120g인지 모르겠어", "고등어 집에서 80~120g 먹었어",
])
def test_open_amount(parse, text):
    _check(parse(text, [("고등어", 100, G)]), [("고등어", None, None)])


def test_nutrient_that_is_the_food(parse):
    _check(parse("단백질 30g 먹었어", [("단백질", 30, G)]), [("단백질", 30, G)])


@pytest.mark.parametrize("text", ["고등어 먹고 스쿼트 무게는 80kg이었어", "고등어 먹었는데 내 몸무게는 60kg이야"])
def test_other_weights_do_not_touch_the_estimate(parse, text):
    _check(parse(text, [("고등어", 140, G)]), [("고등어", 140, G)])
