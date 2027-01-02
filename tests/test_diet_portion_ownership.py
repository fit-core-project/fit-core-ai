"""Whose portion an amount is: a shared dish is divided, the eater's own food beside it is not (public `parse_diet_log`).

The LLM is a stub and every food search is off, so each amount comes from the portion rules alone. Nutrition is
compared with that of the same food logged alone: it always changes by the same part as the amount.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import DietParseItem, ParsedDietLog

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")


@pytest.fixture
def parse(monkeypatch):
    def reraise(exc):
        raise exc  # an error must not look like the fallback's answer

    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider",
                        lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
    monkeypatch.setattr(diet_parser, "sanitize_exception_for_log", reraise)

    def run(text, *foods):
        items = [{"food_name": name, "amount": amount, "unit": unit, "meal_type": None, "time_of_day": None,
                  "consumed_fraction": rest[0] if rest else None,
                  "protein_g": 20.0, "carbs_g": 40.0, "fat_g": 10.0} for name, amount, unit, *rest in foods]

        class Stub:
            def with_structured_output(self, *_args, **_kwargs):
                return self

            def invoke(self, *_args, **_kwargs):
                return {"items": items}

        monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: Stub())
        return json.loads(diet_parser.parse_diet_log(text))["items"]

    return run


def _check(parse, text, foods, eaten):
    """`foods` as the LLM logs them, `eaten` the amounts that belong in the log."""
    items = parse(text, *foods)
    assert [(item["food_name"], item["unit"]) for item in items] == [(food[0], food[2]) for food in foods]
    assert [item["amount"] for item in items] == pytest.approx(eaten, abs=0.01)
    for item, (name, logged, unit, *_rest), amount in zip(items, foods, eaten):
        alone, = parse(f"{name} {logged}{unit} 먹었어", (name, logged, unit))
        key = max(MACRO_KEYS, key=lambda macro: alone[macro] or 0.0)
        if alone[key]:
            assert item[key] / alone[key] == pytest.approx(amount / logged, abs=0.01)


# ---------- a shared dish beside the eater's own food ----------

OWN_BESIDE_SHARED = [
    # the eater's own plate / place, after the shared dish
    ("총 만두 480g을 3명이서 나눠 먹었고 내 접시에는 오이 90g도 따로 있었음",
     [("만두", 480, "g"), ("오이", 90, "g")], [160, 90]),
    ("탕수육 600g을 넷이서 나눠 먹었고 제 앞에는 단무지 40g이 따로 있었어요",
     [("탕수육", 600, "g"), ("단무지", 40, "g")], [150, 40]),
    ("찜닭 900g 셋이서 나눠 먹음. 내 그릇에는 고구마 120g도 있었음",
     [("찜닭", 900, "g"), ("고구마", 120, "g")], [300, 120]),
    ("보쌈 800g을 4명이서 나눠 먹었고 나는 막국수 250g도 따로 먹었어",
     [("보쌈", 800, "g"), ("막국수", 250, "g")], [200, 250]),
    # said to be the eater's own, before or after the shared dish
    ("쌀밥 130g은 내 밥이고 불고기 450g만 셋이 똑같이 나눔",
     [("쌀밥", 130, "g"), ("불고기", 450, "g")], [130, 150]),
    ("두부 120g은 제 반찬이고 제육볶음 600g을 넷이 똑같이 나눴어요",
     [("두부", 120, "g"), ("제육볶음", 600, "g")], [120, 150]),
    ("닭갈비 900g을 셋이 나눠 먹었고 볶음밥 200g은 내 거였어",
     [("닭갈비", 900, "g"), ("볶음밥", 200, "g")], [300, 200]),
    ("샐러드 150g은 나 혼자 먹었고 치킨 900g을 셋이서 나눠 먹었어",
     [("샐러드", 150, "g"), ("치킨", 900, "g")], [150, 300]),
    ("피자 800g 둘이서 나눠 먹고 감자튀김 130g은 저 혼자 먹었어요",
     [("피자", 800, "g"), ("감자튀김", 130, "g")], [400, 130]),
    # only the marked dish was shared
    ("고구마 200g, 족발 900g만 셋이서 나눠 먹음",
     [("고구마", 200, "g"), ("족발", 900, "g")], [200, 300]),
    # the eater finished their part and had something else
    ("친구 2명이랑 저까지 해서 피자 900g을 똑같이 나눴어요. 제 몫은 다 먹었고 물 250ml도 마셨어요",
     [("피자", 900, "g"), ("물", 250, "ml")], [300, 250]),
    ("동생 1명이랑 저까지 해서 족발 700g을 똑같이 나눴어요. 제 몫은 다 먹었고 콜라 355ml도 마셨어요",
     [("족발", 700, "g"), ("콜라", 355, "ml")], [350, 355]),
    ("떡볶이 600g 셋이서 나눠 먹었어. 내 몫은 다 먹고 우유 200ml도 마셨어",
     [("떡볶이", 600, "g"), ("우유", 200, "ml")], [200, 200]),
    # several shared dishes and one of the eater's own
    ("불고기 450g이랑 잡채 300g을 셋이 나눠 먹었고 내 접시에는 김치 50g도 따로 있었음",
     [("불고기", 450, "g"), ("잡채", 300, "g"), ("김치", 50, "g")], [150, 100, 50]),
    # several foods of the eater's own
    ("쌀밥 320g이랑 김치 50g은 내 거고 불고기 450g을 셋이 나눠 먹음",
     [("쌀밥", 320, "g"), ("김치", 50, "g"), ("불고기", 450, "g")], [320, 50, 150]),
    # the eater's own plate comes first
    ("내 접시에는 오이 90g, 만두 480g을 셋이서 나눠 먹음",
     [("오이", 90, "g"), ("만두", 480, "g")], [90, 160]),
    ("제 앞에는 단무지 40g이 있었고 넷이서 탕수육 600g 나눠 먹음",
     [("단무지", 40, "g"), ("탕수육", 600, "g")], [40, 150]),
    # the shared dish is the topic, with the company named before the number of people
    ("쌀밥 200g, 불고기 450g은 친구 둘이랑 나눠 먹음",
     [("쌀밥", 200, "g"), ("불고기", 450, "g")], [200, 150]),
    # "my" right before the food, and the plate named behind it
    ("저까지 4명이서 보쌈 800g 나눠 먹었고 제 쌀밥 320g도 다 먹었어요",
     [("보쌈", 800, "g"), ("쌀밥", 320, "g")], [200, 320]),
    ("만두 480g 3명이서 나눠 먹었는데 오이 90g은 내 접시에만 있었음",
     [("만두", 480, "g"), ("오이", 90, "g")], [160, 90]),
    ("넷이 나눠 먹은 피자 800g이랑 나만 먹은 샐러드 100g",
     [("피자", 800, "g"), ("샐러드", 100, "g")], [200, 100]),
    ("셋이 똑같이 나눈 건 불고기 450g이고 쌀밥 130g은 내 밥이었어",
     [("불고기", 450, "g"), ("쌀밥", 130, "g")], [150, 130]),
    # eaten apart, though more than one person's usual portion
    ("만두 480g을 3명이서 나눠 먹었고 김밥 350g도 따로 먹었음",
     [("만두", 480, "g"), ("김밥", 350, "g")], [160, 350]),
    # a glass or a small bottle in a clause of its own
    ("치킨 900g 셋이서 나눠 먹고 콜라 355ml도 마셨어",
     [("치킨", 900, "g"), ("콜라", 355, "ml")], [300, 355]),
    ("치킨 900g 셋이서 나눠 먹고 콜라 500ml 마셨어",
     [("치킨", 900, "g"), ("콜라", 500, "ml")], [300, 500]),
]


@pytest.mark.parametrize("text, foods, eaten", OWN_BESIDE_SHARED)
def test_only_the_shared_dish_is_divided(parse, text, foods, eaten):
    _check(parse, text, foods, eaten)


@pytest.mark.parametrize("text, foods, eaten", OWN_BESIDE_SHARED[:5])
def test_the_part_the_llm_already_took_is_not_divided_again(parse, text, foods, eaten):
    parts = [(name, amount, unit, round(part / amount, 4) if part < amount else None)
             for (name, amount, unit), part in zip(foods, eaten)]
    _check(parse, text, parts, eaten)


@pytest.mark.parametrize("text, foods, eaten", [
    ("만두 480g이랑 김밥 300g을 3명이서 나눠 먹었음", [("만두", 480, "g"), ("김밥", 300, "g")], [160, 100]),
    ("피자 900g, 파스타 600g 셋이 똑같이 나눔", [("피자", 900, "g"), ("파스타", 600, "g")], [300, 200]),
    ("셋이서 불고기 450g이랑 잡채 300g 나눠 먹었어", [("불고기", 450, "g"), ("잡채", 300, "g")], [150, 100]),
    ("떡볶이 600g이랑 순대 300g만 셋이서 나눠 먹음", [("떡볶이", 600, "g"), ("순대", 300, "g")], [200, 100]),
    ("둘이서 피자 600g 먹고 파스타 400g도 먹었어", [("피자", 600, "g"), ("파스타", 400, "g")], [300, 200]),
    ("피자 900g 먹고 콜라 1500ml 마셨어. 셋이서 나눠 먹음", [("피자", 900, "g"), ("콜라", 1500, "ml")], [300, 500]),
    ("친구 2명이랑 저까지 해서 피자 900g이랑 콜라 1500ml를 똑같이 나눴어요",
     [("피자", 900, "g"), ("콜라", 1500, "ml")], [300, 500]),
    # "내" that says nothing about whose portion it is
    ("내가 산 만두 480g이랑 김밥 300g을 셋이서 나눠 먹었어", [("만두", 480, "g"), ("김밥", 300, "g")], [160, 100]),
    ("내 생일이라 케이크 600g이랑 피자 900g을 셋이 나눠 먹었어", [("케이크", 600, "g"), ("피자", 900, "g")], [200, 300]),
    ("내 친구들이랑 셋이서 치킨 900g이랑 피자 600g 나눠 먹음", [("치킨", 900, "g"), ("피자", 600, "g")], [300, 200]),
    ("케이크 600g은 제 케이크였고 셋이 나눠 먹었어요", [("케이크", 600, "g")], [200]),
    ("저는 피자 900g, 콜라 1500ml를 친구 둘이랑 나눠 먹었어요", [("피자", 900, "g"), ("콜라", 1500, "ml")], [300, 500]),
    # the eater finished their part of both, or the next dish was divided as well
    ("피자 900g이랑 콜라 1500ml를 셋이 나눴어요. 제 몫은 다 먹었고 콜라도 다 마셨어요",
     [("피자", 900, "g"), ("콜라", 1500, "ml")], [300, 500]),
    ("피자 900g을 셋이 나눴어요. 제 몫은 다 먹었고 콜라 1500ml도 나눠 마셨어요",
     [("피자", 900, "g"), ("콜라", 1500, "ml")], [300, 500]),
    ("피자 900g은 셋이서 나눠 먹고 콜라 1500ml도 나눠 마셨어", [("피자", 900, "g"), ("콜라", 1500, "ml")], [300, 500]),
    # a table's bottle, and a small one that is listed with the shared dish
    ("치킨 900g 셋이서 나눠 먹고 콜라 1500ml도 마셨어", [("치킨", 900, "g"), ("콜라", 1500, "ml")], [300, 500]),
    ("치킨 900g이랑 콜라 450ml를 셋이서 나눠 먹었어", [("치킨", 900, "g"), ("콜라", 450, "ml")], [300, 150]),
])
def test_a_list_shared_together_is_divided_together(parse, text, foods, eaten):
    _check(parse, text, foods, eaten)


# ---------- the amount the LLM read right ----------

@pytest.mark.parametrize("text, foods, eaten", [
    ("사과 70g이랑 우유 500ml 마셨다고 쓴 거 음료는 250ml로 수정해 줘",
     [("사과", 70, "g"), ("우유", 250, "ml")], [70, 250]),
    ("김밥 200g이랑 콜라 500ml 먹었다고 적은 거 음료는 355ml로 바꿔 줘",
     [("김밥", 200, "g"), ("콜라", 355, "ml")], [200, 355]),
    ("식빵 80g하고 두유 400ml 마셨다고 했는데 음료만 190ml로 고쳐 줘",
     [("식빵", 80, "g"), ("두유", 190, "ml")], [80, 190]),
])
def test_a_correction_of_the_only_drink_keeps_the_new_amount(parse, text, foods, eaten):
    _check(parse, text, foods, eaten)


@pytest.mark.parametrize("text, foods, eaten", [
    ("키위 200g 담았다가 30g은 남겼어요. 잡채 200g은 싹 비웠고요",
     [("키위", 200, "g", 0.85), ("잡채", 200, "g")], [170, 200]),
    ("수박 400g 덜었다가 100g은 남겼어요. 카레 350g은 싹 비웠고요",
     [("수박", 400, "g", 0.75), ("카레", 350, "g")], [300, 350]),
])
def test_what_was_left_is_no_amount_of_the_next_food(parse, text, foods, eaten):
    _check(parse, text, foods, eaten)
    # the same log when the LLM gives no fraction, or has taken the rest off already
    for logged in (foods[0][1], eaten[0]):
        items = parse(text, (foods[0][0], logged, "g"), foods[1])
        assert [item["amount"] for item in items] == pytest.approx(eaten, abs=0.01)


@pytest.mark.parametrize("text, logged, written", [
    ("사과 70g이랑 우유 500ml 마셨어", [("사과", 70, "g"), ("우유", 250, "ml")], [70, 500]),
    # two drinks: the text does not say which one is meant
    ("사과 70g이랑 우유 500ml랑 주스 300ml 마셨다고 쓴 거 음료는 250ml로 수정해 줘",
     [("사과", 250, "g"), ("우유", 500, "ml"), ("주스", 300, "ml")], [70, 500, 300]),
    # the correction is about the drink, not the food
    ("사과 70g이랑 우유 500ml 마셨다고 쓴 거 음료는 250ml로 수정해 줘",
     [("사과", 250, "g"), ("우유", 250, "ml")], [70, 250]),
])
def test_an_invented_amount_is_still_replaced_by_the_written_one(parse, text, logged, written):
    assert [item["amount"] for item in parse(text, *logged)] == pytest.approx(written)


# ---------- an explicit piece count in an order ----------

@pytest.mark.parametrize("text, foods", [
    ("주문 내역 감자 90g 빅맥 1개", [("감자", 90, "g"), ("빅맥", 1, "개")]),
    ("배달 주문 콜라 355ml 치즈버거 1개", [("콜라", 355, "ml"), ("치즈버거", 1, "개")]),
])
def test_a_written_piece_count_survives_an_order(parse, text, foods):
    assert [(item["food_name"], item["amount"], item["unit"]) for item in parse(text, *foods)] == foods


@pytest.mark.parametrize("text, amount, unit, expected", [
    ("미지의요리 1개 주문", 1.0, "개", (1.0, "개")),
    ("미지의요리 한 개 시켰어", 1.0, "개", (1.0, "개")),
    ("미지의요리 시켜먹음", 1.0, "개", (1.0, "인분")),
    ("미지의요리 시켜먹음", None, None, (1.0, "인분")),
    ("미지의요리 하나 시킴", 1.0, "개", (1.0, "인분")),
    ("미지의요리 시켰고 만두 1개 먹음", 1.0, "개", (1.0, "인분")),  # the count of another food
])
def test_only_an_unwritten_count_becomes_a_serving(text, amount, unit, expected):
    logged = ParsedDietLog(items=[DietParseItem(food_name="미지의요리", amount=amount, unit=unit)])
    item, = diet_parser._apply_ordered_dish_serving(logged, text).items
    assert (item.amount, item.unit) == expected
