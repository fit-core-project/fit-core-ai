"""A dish that only a friend or the family ate is not logged, whatever the model lists; any doubt keeps it.

The LLM is a stub that lists every food of the log, as the real one sometimes does, and every food search is off.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_subject import drop_others_items


def _item(name, amount=None, unit=None, meal_type=None):
    return {"food_name": name, "amount": amount, "unit": unit, "meal_type": meal_type, "time_of_day": None,
            "protein_g": 10.0, "carbs_g": 30.0, "fat_g": 8.0}


class _StubLLM:
    def __init__(self, items):
        self._items = items

    def with_structured_output(self, *_args, **_kwargs):
        return self

    def invoke(self, *_args, **_kwargs):
        return {"items": [dict(item) for item in self._items]}


@pytest.fixture
def parse(monkeypatch):
    def reraise(exc):
        raise exc

    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider", lambda *_a, **_k: SimpleNamespace(effective_provider="stub"))
    monkeypatch.setattr(diet_parser, "sanitize_exception_for_log", reraise)  # no silent regex fallback

    def run(text, *foods):
        items = [food if isinstance(food, dict) else _item(food) for food in foods]
        monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: _StubLLM(items))
        return json.loads(diet_parser.parse_diet_log(text))["items"]

    return run


def _names(items):
    return [item["food_name"] for item in items]


@pytest.mark.parametrize("text, foods, mine", [
    ("친구는 쫄면 먹고 나는 우동 먹었어", ["쫄면", "우동"], ["우동"]),
    ("나는 우동 먹었고 친구는 쫄면 먹었어", ["우동", "쫄면"], ["우동"]),
    ("점심에 언니가 카레 먹었고 나는 메밀국수 한 그릇 먹었어", ["카레", "메밀국수"], ["메밀국수"]),
    ("친구랑 분식집 가서 친구는 라볶이 먹고 난 참치김밥 먹었어", ["라볶이", "참치김밥"], ["참치김밥"]),
    ("아빠는 막걸리 드셨고 저는 식혜 마셨어요", ["막걸리", "식혜"], ["식혜"]),
    ("남편은 물냉면, 나는 비빔국수 먹었어", ["물냉면", "비빔국수"], ["비빔국수"]),
    ("나는 샌드위치 먹고 동생은 와플", ["샌드위치", "와플"], ["샌드위치"]),
    ("엄마는 잡채 아빠는 갈비탕 나는 수제비 먹었어", ["잡채", "갈비탕", "수제비"], ["수제비"]),
    ("와이프는 리조또 시키고 나는 파스타 시켰어", ["리조또", "파스타"], ["파스타"]),
    ("후배는 돈까스랑 콜라 먹었고 나는 냉모밀 먹었어", ["돈까스", "콜라", "냉모밀"], ["냉모밀"]),
    ("친구는 족발 먹고 맥주 마셨고 나는 두부만 먹었어", ["족발", "맥주", "두부"], ["두부"]),
    ("쫄면은 친구가 먹었고 나는 우동 먹었어", ["쫄면", "우동"], ["우동"]),
    ("우리 아들은 짜장라면 끓여 먹고 나는 시리얼 먹었어", ["짜장라면", "시리얼"], ["시리얼"]),
    ("친구 두 명은 순대국 먹고 나는 콩나물국밥 먹었어", ["순대국", "콩나물국밥"], ["콩나물국밥"]),
    ("친구는 쫄면 먹었고 나는 쫄면 안 먹었어. 나는 우동 먹었어", ["쫄면", "우동"], ["우동"]),
], ids=["before-mine", "after-mine", "subject-particle", "went-together", "honorific", "no-verb-before", "no-verb-after",
        "three-people", "ordered-each", "two-foods", "verb-chain", "food-first", "cooked-and-ate", "counted-friends", "refused-by-me"])
def test_dish_of_somebody_else_is_dropped(parse, text, foods, mine):
    assert _names(parse(text, *foods)) == mine


@pytest.mark.parametrize("text, foods, mine", [
    ("애 미역국 먹이고 나는 토스트 먹었어", ["미역국", "토스트"], ["토스트"]),
    ("아기한테 고구마 먹였고 나는 바나나 먹었어", ["고구마", "바나나"], ["바나나"]),
    ("볶음밥 만들어서 애들 먹이고 나는 샐러드 먹었어", ["볶음밥", "샐러드"], ["샐러드"]),
    ("애들한테 떡국 끓여주고 나는 요거트 먹었어", ["떡국", "요거트"], ["요거트"]),
], ids=["fed", "fed-to", "cooked-and-fed", "served-to"])
def test_food_fed_to_a_child_is_dropped(parse, text, foods, mine):
    assert _names(parse(text, *foods)) == mine


def test_log_of_only_somebody_elses_meal_is_empty(parse):
    assert parse("동생이 쫄면 먹었어", "쫄면") == []


@pytest.mark.parametrize("text, foods", [
    # made, bought or handed over for the eater
    ("엄마가 해준 김치찌개 먹었어", ["김치찌개"]),
    ("엄마가 잡채 해줘서 맛있게 먹었어", ["잡채"]),
    ("친구가 준 쿠키 먹었어", ["쿠키"]),
    ("친구가 와플 사줘서 먹었어", ["와플"]),
    ("남편이 끓인 떡국 먹고 출근했어", ["떡국"]),
    ("엄마 김치찌개 먹었어", ["김치찌개"]),
    ("엄마가 죽 먹여줬어", ["죽"]),
    ("아들이 남긴 볶음밥 먹었어", ["볶음밥"]),
    ("친구가 추천한 마라탕 먹었어", ["마라탕"]),
    ("언니가 생일이라 케이크 먹었어", ["케이크"]),
    ("동생이 시험 끝나 피자 먹었어", ["피자"]),
    ("친구가 카페 데려가 라떼 마셨어", ["라떼"]),
    # shared
    ("친구랑 족발 먹었어", ["족발"]),
    ("친구는 나랑 족발 먹었어", ["족발"]),
    ("나랑 친구는 쫄면 먹었어", ["쫄면"]),
    ("남편이랑 나는 갈비탕 먹었어", ["갈비탕"]),
    ("친구는 파스타 시키고 나는 리조또 시켜서 나눠 먹었어", ["파스타", "리조또"]),
    ("친구가 족발 시켰고 같이 먹었어", ["족발"]),
    # the eater had some of it as well
    ("친구가 쫄면 먹어서 나도 먹었어", ["쫄면"]),
    ("친구는 쫄면 먹었고 나도 먹었어", ["쫄면"]),
    ("동생이 와플 먹는데 한입 뺏어 먹었어", ["와플"]),
    ("친구는 쫄면 먹고 나는 우동 먹다가 친구 거 한 입 먹었어", ["쫄면", "우동"]),
    ("아들이 돈까스 먹고 남긴 거 내가 먹었어", ["돈까스"]),
    ("고등어 남편이 먹었고 나는 조금 먹었어", ["고등어"]),
    ("피자 친구가 3조각 먹었어", ["피자"]),
    # not a statement about who ate it
    ("친구도 쫄면 먹었어", ["쫄면"]),
    ("친구가 쫄면 먹고 싶다고 해서 쫄면 먹었어", ["쫄면"]),
    ("친구는 쫄면 안 먹었고 우동 먹었어", ["우동"]),
    ("엄마는 외계인 먹었어", ["엄마는 외계인"]),
    ("친구네 집에서 카레 먹었어", ["카레"]),
    ("친구는 쫄면 먹고 커피 마셨어", ["커피"]),
    ("점심에 우동 먹고 저녁에 카레 먹었어", ["우동", "카레"]),
])
def test_own_shared_or_unclear_food_is_kept(parse, text, foods):
    assert _names(parse(text, *foods)) == foods


@pytest.mark.parametrize("text", [
    "친구는 쫄면 먹었고 나도 쫄면 먹었어",
    "나는 쫄면 먹었고 친구도 쫄면 먹었어",
    "점심에 친구는 쫄면 먹고 나는 우동 먹었는데 저녁엔 내가 쫄면 먹었어",
])
def test_food_the_eater_had_too_is_logged_once(parse, text):
    assert _names(parse(text, "쫄면")) == ["쫄면"]


def test_own_dish_the_model_kept_alone_is_not_taken_for_the_friends(parse):
    # the model already left the friend's dish out
    for text in ("점심 우동, 친구는 쫄면 먹었어", "나는 우동 친구는 쫄면 먹었어", "친구는 쫄면 먹고 나는 우동 먹었어"):
        assert _names(parse(text, "우동")) == ["우동"]


def test_the_friends_count_goes_with_their_dish(parse):
    out = parse("친구는 만두 6개 먹었고 나는 김밥 2줄 먹었어", _item("만두", 6, "개"), _item("김밥", 2, "줄"))
    assert [(item["food_name"], item["amount"], item["unit"]) for item in out] == [("김밥", 2, "줄")]


def test_same_dish_listed_for_both_leaves_the_eaters(parse):
    out = parse("친구는 만두 6개 먹었고 나는 만두 4개 먹었어", _item("만두", 6, "개"), _item("만두", 4, "개"))
    assert [(item["food_name"], item["amount"]) for item in out] == [("만두", 4)]


def test_log_without_anybody_else_is_returned_as_it_is():
    parsed = diet_parser.ParsedDietLog(items=[diet_parser.DietParseItem(food_name="우동")])
    assert drop_others_items(parsed, "나는 우동 먹었어") is parsed
