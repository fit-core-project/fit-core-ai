"""Food that was only put away is no intake (public `parse_diet_log`, model unavailable, synthetic logs only).

"콜라 1캔은 냉장고에 넣었어" tells where the can is, not that it was drunk. It is logged when the text says that it was eaten: before it
was put away, after it was taken out again, or at another meal. Every food search is off. Most cases compare a log with the same log
without the storing, so that nothing here depends on one food or one spelling.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider", lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
    monkeypatch.setattr(diet_parser.logger, "disabled", True)


@pytest.fixture
def parse(monkeypatch, offline):
    def unavailable(*_args, **_kwargs):
        raise RuntimeError("stub: LLM unavailable")

    monkeypatch.setattr(diet_parser, "get_llm", unavailable)
    return lambda text: json.loads(diet_parser.parse_diet_log(text))["items"]


def _logged(items):
    return sorted(((i["food_name"], i["amount"], i["unit"], i["meal_type"]) for i in items), key=str)


def _same(parse, text, plain):
    """`text` logs what `plain` does, the log without the storing."""
    assert _logged(parse(text)) == _logged(parse(plain)), text


# ---------- only put away ----------

@pytest.mark.parametrize("text", [
    "콜라 1캔은 냉장고에 넣었어", "콜라 1캔 냉장고에 넣었어", "콜라 한 캔을 냉장고에 넣어뒀어요", "콜라 냉장고에 넣었어", "콜라는 냉장고에 넣어 두었어",
    "냉장고에 콜라 1캔 넣었어", "냉장고에 콜라 넣었어", "냉장고에 콜라 1캔이랑 두부 1모 넣었어", "냉장고 안에 콜라 1캔 넣어놨어", "콜라 1캔 냉장고 안에 넣었음",
    "콜라 1캔 회사 냉장고에 넣었어", "콜라 1캔은 김치 냉장고에 넣었어", "김치찌개 1통 냉장고에 넣었어", "흑당퐁당 2개는 냉동실에 넣었어", "냉동실에 흑당퐁당 2개 넣었어",
    "약과 5개랑 콜라 1캔은 냉장고에 넣었어", "약과 5개, 콜라 1캔 냉장고에 넣었어", "약과 7개는 얼렸어", "약과 7개 냉동 보관했어", "약과 7개는 냉동실로 옮겼어",
    "김치찌개는 반찬통에 담아 냉장고에 넣었어", "어제 콜라 1캔 냉장고에 넣었어", "나는 콜라 1캔 냉장고에 넣었어", "콜라 1.5L 1병 냉장고에 넣었어",
])
def test_food_that_was_only_put_away_is_not_logged(parse, text):
    assert _logged(parse(text)) == [], text


@pytest.mark.parametrize("text", [
    "교자 12개 사서 얼렸어", "교자 12개 사서 다 얼렸어", "교자 12개 사서 전부 냉동실에 넣었어", "교자 12개 사서 냉동실에 다 넣었어", "교자 12개 사와서 냉동실에 넣었어",
    "교자 12개 샀는데 전부 냉동실에 넣었어", "교자 12개 샀어. 다 냉동실에 넣었어", "교자 12개 시켜서 냉장고에 넣었어", "흑당퐁당 3개 사서 모두 냉동실에 넣어뒀어",
    "계란 10개 삶아서 냉장고에 넣었어", "김치찌개 끓여서 냉장고에 넣었어", "편의점에서 콜라 1캔 사서 냉장고에 넣었어", "교자 12개랑 콜라 1캔 사서 냉장고에 넣었어",
])
def test_food_bought_or_cooked_and_all_put_away_is_not_logged(parse, text):
    assert _logged(parse(text)) == [], text


@pytest.mark.parametrize("text", [
    "내일 먹을 김밥 1줄 냉장고에 넣었어", "내일 아침에 먹을 김밥 1줄 냉장고에 넣었어", "김밥 1줄 내일 먹으려고 냉장고에 넣었어", "냉장고에 내일 먹을 김밥 1줄 넣었어",
    "내일 먹으려고 냉장고에 김밥 1줄 넣었어", "김밥 1줄 내일 아침용으로 냉장고에 넣어뒀어", "김밥 1줄 냉장고에 넣었어 내일 먹을 거야", "김밥 1줄 냉장고에 넣어두고 아직 안 먹었어",
    "내일 점심으로 김밥 1줄 냉장고에 넣었어",
])
def test_food_stored_for_later_is_not_logged(parse, text):
    assert _logged(parse(text)) == [], text


# ---------- another dish was eaten ----------

@pytest.mark.parametrize("stored", [
    "콜라 1캔은 냉장고에 넣{}", "콜라는 냉장고에 넣{}", "콜라 1캔 냉장고에 넣{}", "냉장고에 콜라 1캔 넣{}", "냉장고에 콜라 1캔이랑 두부 1모 넣{}", "흑당퐁당은 냉장고에 넣{}",
    "냉동실에 흑당퐁당 2개 넣{}", "콜라 1캔이랑 두부 1모는 냉장고에 넣{}", "교자 12개 사서 냉동실에 넣{}", "콜라 1캔은 회사 냉장고에 넣{}", "내일 아침에 먹을 두부 1모 냉장고에 넣{}",
])
@pytest.mark.parametrize("eaten", ["약과 5개 먹", "점심에 약과 5개 먹", "두바이찹쌀쿠키 2개 먹", "두바이찹쌀쿠키 먹", "약과 5개랑 김밥 1줄 먹"])
def test_the_dish_next_to_the_stored_one_is_all_that_is_logged(parse, stored, eaten):
    _same(parse, f"{eaten}고 {stored.format('었어')}", f"{eaten}었어")
    _same(parse, f"{eaten}었어. {stored.format('었어')}", f"{eaten}었어")
    _same(parse, f"{stored.format('고')} {eaten}었어", f"{eaten}었어")
    _same(parse, f"{stored.format('었어')}. {eaten}었어", f"{eaten}었어")


@pytest.mark.parametrize("text, plain", [
    # what the order and its second mention log is not tested here, only that the stored dish is gone
    ("김밥 1줄이랑 콜라 1캔 사서 김밥은 먹고 콜라는 냉장고에 넣었어", "김밥 1줄 사서 김밥은 먹었어"),
    ("김밥 1줄이랑 콜라 1캔 시켜서 김밥 먹고 콜라는 냉장고에 넣었어", "김밥 1줄 시켜서 김밥 먹었어"),
    ("아침에 김밥 1줄 먹고 콜라는 냉장고에 넣고 저녁에 두부 1모 먹었어", "아침에 김밥 1줄 먹고 저녁에 두부 1모 먹었어"),
    ("콜라 1캔은 냉장고에 넣고 교자 7개는 얼리고 약과 5개 먹었어", "약과 5개 먹었어"),
    ("저녁에 콜라 1캔은 냉장고에 넣고 약과 5개 먹었어", "저녁에 약과 5개 먹었어"),
    ("콜라는 냉장고에 넣었어. 약과 5개 먹었어. 잘 먹었다", "약과 5개 먹었어"),
    ("콜라 1캔은 냉장고에 넣었는데 동생이 마셨어. 나는 약과 5개 먹었어", "약과 5개 먹었어"),
    ("피자 2조각 먹고 남은 치킨 3조각은 냉장고에 넣었어", "피자 2조각 먹었어"),
    ("약과 5개 먹고 콜라 1캔은 냉장고에 넣었다가 동생이 마셨어", "약과 5개 먹었어"),
    ("교자 12개 시켜서 콜라 1캔은 냉장고에 넣고 나는 5개 먹었어", "교자 12개 시켜서 나는 5개 먹었어"),
    ("약과 5개 먹고 콜라 2캔 냉장고에 넣고 1캔 마셨어", "약과 5개 먹고 콜라 1캔 마셨어"),
    ("김밥 1줄, 콜라는 냉장고에 넣었어", "김밥 1줄"),
    ("마트 가서 교자 12개 사서 냉동실에 넣고 약과 5개 먹었어", "약과 5개 먹었어"),
    ("냉장고에 있던 콜라는 냉동실로 옮기고 약과 5개 먹었어", "약과 5개 먹었어"),
    ("냉장고에 넣어둔 콜라 1캔 마시고 두부 1모는 냉동실에 넣었어", "냉장고에 넣어둔 콜라 1캔 마셨어"),
    ("둘이서 피자 1판 시켜서 나는 2조각 먹고 콜라 1캔은 냉장고에 넣었어", "둘이서 피자 1판 시켜서 나는 2조각 먹었어"),
])
def test_mixed_logs(parse, text, plain):
    _same(parse, text, plain)


# ---------- it was eaten ----------

@pytest.mark.parametrize("text, plain", [
    ("콜라 1캔은 냉장고에 넣었다가 마셨어", "콜라 1캔 마셨어"),
    ("콜라 1캔 냉장고에 넣었다가 저녁에 마셨어", "저녁에 콜라 1캔 마셨어"),
    ("콜라 1캔 냉장고에 넣었는데 결국 마셨어", "콜라 1캔 마셨어"),
    ("콜라 1캔 냉장고에 넣었어. 저녁에 마셨어", "저녁에 콜라 1캔 마셨어"),
    ("콜라 1캔 냉장고에 넣었다가 꺼내 마셨어", "콜라 1캔 마셨어"),
    ("콜라 1캔 냉장고에 넣었다가 꺼내서 마셨어", "콜라 1캔 마셨어"),
    ("콜라 1캔은 냉장고에 넣고 이따가 꺼내 마셨어", "콜라 1캔 마셨어"),
    ("콜라 1캔 냉장고에 넣고 시원하게 마셨어", "콜라 1캔 마셨어"),
    ("냉장고에 콜라 1캔 넣었다가 마셨어", "콜라 1캔 마셨어"),
    ("교자 12개 사서 냉동실에 넣었다가 저녁에 먹었어", "저녁에 교자 12개 먹었어"),
    ("흑당퐁당 2개 냉동실에 넣었다가 먹었어", "흑당퐁당 2개 먹었어"),
    ("흑당퐁당 2개 얼려서 먹었어", "흑당퐁당 2개 먹었어"),
    ("콜라 2캔 냉장고에 넣고 1캔 마셨어", "콜라 1캔 마셨어"),
    ("교자 12개 사서 냉동실에 넣고 5개 먹었어", "교자 5개 먹었어"),
    ("콜라 냉장고에 넣고 약과 5개 먹고 저녁에 마셨어", "약과 5개 먹고 저녁에 콜라 마셨어"),
])
def test_food_taken_out_again_and_eaten_is_logged(parse, text, plain):
    def foods(items):
        return [entry[:3] for entry in _logged(items)]

    assert foods(parse(text)) == foods(parse(plain)), text


@pytest.mark.parametrize("text, plain", [
    ("점심에 교자 5개 먹고 교자 7개는 냉장고에 넣고 저녁에 교자 3개 먹었어", "점심에 교자 5개 먹고 저녁에 교자 3개 먹었어"),
    ("교자 7개는 냉장고에 넣고 교자 5개 먹었어", "교자 5개 먹었어"),
    ("콜라 1캔 마시고 콜라 1캔은 냉장고에 넣었어", "콜라 1캔 마셨어"),
    ("콜라 1캔은 냉장고에 넣고 저녁에 콜라 2캔 마셨어", "저녁에 콜라 2캔 마셨어"),
    ("아침에 흑당퐁당 1개 먹고 흑당퐁당 2개는 얼리고 저녁에 흑당퐁당 1개 먹었어", "아침에 흑당퐁당 1개 먹고 저녁에 흑당퐁당 1개 먹었어"),
])
def test_the_same_food_at_another_meal_stays(parse, text, plain):
    _same(parse, text, plain)


@pytest.mark.parametrize("text", [
    # some of it was eaten, or may have been: the log is read as before
    "콜라 1캔 마시고 냉장고에 넣었어", "피자 3조각 먹고 냉장고에 넣었어", "피자 먹다가 냉장고에 넣었어", "먹다 남은 피자 냉장고에 넣었어", "마시던 콜라 냉장고에 넣었어",
    "콜라 1캔 다 못 마시고 냉장고에 넣었어", "콜라 1캔 따서 냉장고에 넣었어", "피자 1판 절반은 냉장고에 넣었어", "콜라 2캔 중 1캔은 냉장고에 넣었어", "콜라 2캔 사서 1캔은 냉장고에 넣었어",
    "콜라 1캔 냉장고에 안 넣었어", "콜라 1캔 냉장고에 넣었어 아니 마셨어", "콜라 1캔 얼려서 레몬이랑 섞어 마셨어", "콜라 1캔 냉장고에 넣고 티비 보면서 마셨어",
    "콜라 2캔 시켜서 1캔 마시고 콜라는 냉장고에 넣었어", "콜라 1캔 입만 대고 냉장고에 넣었어",
])
def test_a_dish_that_may_have_been_eaten_stays(parse, text):
    assert any(food in i["food_name"] for i in parse(text) for food in ("콜라", "피자")), text


# ---------- lookalikes ----------

@pytest.mark.parametrize("name", [
    # names that end or begin like a particle, a joining word or a verb
    "사과", "망고", "연어", "포도", "사이다", "두유", "삶은 계란", "제육볶음", "표고", "가지볶음", "담양떡갈비", "남은 치킨", "배추김치", "게",
])
def test_any_name_can_be_put_away(parse, name):
    for stored in (f"{name} 2개 냉장고에 넣", f"냉장고에 {name} 2개 넣", f"{name} 냉장고에 넣"):
        assert parse(f"{stored}었어") == [], stored
        _same(parse, f"{stored}고 약과 5개 먹었어", "약과 5개 먹었어")


def test_food_from_the_fridge_that_went_into_a_dish_stays(parse):
    assert any("두부" in i["food_name"] for i in parse("냉장고에 있던 두부 1모 넣고 라면 1봉지 끓여 먹었어"))


@pytest.mark.parametrize("name", [
    "냉장고 모양 쿠키", "김치 냉장고 모양 쿠키", "냉동 만두", "냉장 우동", "얼려먹는요구르트", "나눠먹는치즈", "얼린 바나나", "마시멜로",
])
def test_a_name_that_looks_like_storage(parse, name):
    item, = parse(f"{name} 2개 먹었어")
    assert (item["food_name"], item["amount"]) == (name, 2)
    _same(parse, f"{name} 2개 먹고 콜라 1캔은 냉장고에 넣었어", f"{name} 2개 먹었어")
    _same(parse, f"콜라 1캔은 냉장고에 넣고 {name} 2개 먹었어", f"{name} 2개 먹었어")
    assert parse(f"{name} 2개 냉동실에 넣었어") == []


@pytest.mark.parametrize("text", [
    "만두 3개 라면에 넣어 먹었어", "냉장고에 넣어둔 콜라 1캔 마셨어", "냉장고에 있던 콜라 1캔 마셨어", "냉장고에서 콜라 1캔 꺼내 마셨어", "라면에 계란 1개 넣었어", "김치 냉장고에 넣었어",
    "교자 5개 먹고 7개는 냉장고에 넣었어", "교자 12개 시켜서 나는 5개 먹고 나머지는 냉장고에 넣었어", "김밥 1줄 먹고 콜라 1캔 마셨어", "콜라 1캔은 식탁에 놔뒀어",
])
def test_what_is_no_plain_storing_is_not_rewritten(text):
    assert diet_parser._restate_roles(text) == text


# ---------- the rest of the pipeline ----------

def test_the_name_extraction_itself_still_reads_the_stored_dish():
    """Whether it was eaten is decided for the public parse only."""
    item, = diet_parser._deterministic_diet_parse("콜라 1캔은 냉장고에 넣었어").items
    assert (item.food_name, item.amount, item.unit) == ("콜라", 1, "캔")


def test_nutrition_is_of_the_eaten_dish(parse):
    plain, = parse("계란 2개 먹었어")
    part, = parse("계란 2개 먹고 콜라 1캔은 냉장고에 넣었어")
    assert plain["protein_g"] and part == plain


def test_a_model_that_answers_is_not_affected(monkeypatch, offline):
    answer = LLMDietLog(items=[LLMDietItem.model_validate(
        {"eaten": True, "food_name": "약과", "amount": 5, "unit": "개", "protein_g": 5, "carbs_g": 35, "fat_g": 5})])
    llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: answer)
    llm.with_structured_output = lambda *_args, **_kwargs: llm
    monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: llm)
    monkeypatch.setattr(diet_parser, "_restate_roles", lambda _text: pytest.fail("the model path must not restate the log"))
    out = json.loads(diet_parser.parse_diet_log("약과 5개 먹고 콜라 1캔은 냉장고에 넣었어"))["items"]
    assert [(i["food_name"], i["amount"], i["protein_g"]) for i in out] == [("약과", 5, 5)]


@pytest.mark.parametrize("text", [
    "콜라 1캔은 냉장고에 넣고 약과 5개 먹었어. " * 40, "콜라 " * 1500 + "냉장고에 넣었어", "냉장고에 " * 1500, "냉장고에 콜라 " * 700, "가" * 4000 + " 냉장고에 넣었어",
], ids=["logs", "names", "places", "frames", "long-word"])
def test_reading_the_storing_is_quick(text):
    diet_parser._restate_roles("약과 1개")
    began = time.perf_counter()
    diet_parser._restate_roles(text)
    assert time.perf_counter() - began < 3.0
