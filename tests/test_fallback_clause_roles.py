"""What a clause does with the food is no further food (public `parse_diet_log`, model unavailable, synthetic logs only).

"셋이서 교자 12개 나눴고 나는 5개 먹고 나머지는 냉장고에 넣었어" names one dish. The verb of the sharing, the place the rest was put and
the word for the rest are parts of the sentence; read as foods they also take the eater's count away from the dish.
Every food search is off. Names that may be food stay, known or not.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

THIRD = 1 / 3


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


def _check(parse, text, *eaten):
    assert [(i["food_name"], i["amount"], i["unit"]) for i in parse(text)] == [
        (name, amount if amount is None else pytest.approx(amount, abs=0.001), unit) for name, amount, unit in eaten], text


def _cases(cases):
    return pytest.mark.parametrize("text, eaten", [(text, eaten) for text, *eaten in cases.values()], ids=list(cases))


# ---------- the verb of the sharing ----------

@pytest.mark.parametrize("shared", [
    "나눴고", "나누고", "나누어서", "나눠서", "나눴는데", "나눈 뒤", "나눈 다음에", "나눠 담고", "나눠 가졌고", "나눠가졌는데", "반으로 나눠서",
    "똑같이 나눴고", "공평하게 나누고", "쪼개서", "덜어서", "공유하고", "나눴어.", "나눴다.",
])
def test_the_eaters_count_behind_a_sharing_verb_is_of_the_dish(parse, shared):
    _check(parse, f"셋이서 교자 12개 {shared} 나는 5개 먹었어", ("교자", 5, "개"))


@_cases({
    "long-form": ("둘이서 피자 1판 나누어 먹었어", ("피자", 0.5, "판")),
    "long-form-in-one-word": ("둘이서 피자 1판 나누어먹었어", ("피자", 0.5, "판")),
    "only-shared": ("셋이서 약과 12개 나눴어", ("약과", 4, "개")),
    "pieces-of-a-pan": ("둘이서 피자 1판 나눴고 나는 3조각 먹었어", ("피자", 3, "조각")),
    "unknown-dish": ("셋이서 두바이찹쌀쿠키 9개 나눴고 나는 4개 먹었어", ("두바이찹쌀쿠키", 4, "개")),
})
def test_a_sharing_verb_is_no_second_food(parse, text, eaten):
    _check(parse, text, *eaten)


# ---------- where the rest went ----------

@pytest.mark.parametrize("tail", [
    "나머지는 냉장고에 넣었어", "나머지는 냉장고에 넣어뒀어", "나머지는 냉장고에 넣어 두었어요", "나머지 냉장고에 넣었어", "나머지를 냉동실에 넣어놨어",
    "나머지는 회사 냉장고에 넣었어", "나머지는 김치 냉장고에 넣었어", "나머지는 냉장고 안에 넣었어", "나머지는 바로 냉장고에 넣었어",
    "나머지는 반찬통에 담았어", "나머지는 반찬통에 담아 냉장고에 넣었어", "나머지는 냉동실로 옮겼어", "나머지는 식탁에 놔뒀어",
    "나머지는 냉장 보관했어", "나머지는 냉동 보관함", "나머지는 보관했어", "나머지는 얼렸어", "나머지는 버렸어", "나머지는 쓰레기통에 버렸어",
    "나머지는 남겼어", "나머지는 동생 줬어", "남은 건 냉장고에 넣었어", "남은 거 냉장고에 넣었어", "남은 교자는 냉장고에 넣었어",
    "남은 교자 냉장고에 넣었어", "7개는 냉장고에 넣었어", "7개는 회사 냉장고에 넣었어", "7개는 얼렸어", "교자 7개는 냉장고에 넣었어",
    "냉장고에 넣었어", "냉장고에 7개 넣었어", "냉장고에 교자 7개 넣었어", "일곱 개는 냉동실에 넣었어요",
])
def test_the_tail_behind_the_eaters_count_adds_no_food(parse, tail):
    _check(parse, f"교자 12개 시켜서 나는 5개 먹고 {tail}", ("교자", 5, "개"))
    _check(parse, f"셋이서 교자 12개 나눴고 나는 5개 먹었어. {tail}", ("교자", 5, "개"))


@pytest.mark.parametrize("before", [
    "나머지는 냉장고에 넣고", "7개는 냉동실에 넣고", "7개는 냉동실에 넣어두고", "냉동실에 7개 넣고", "냉동실에 7개 넣어 놓고", "교자 7개는 냉동실에 넣고",
    "7개는 냉동 보관하고", "7개는 얼리고", "7개는 반찬통에 담고", "7개는 냉동실에 넣었고", "7개는 냉동실에 넣었는데",
])
def test_the_eaters_count_behind_the_put_away_part_is_of_the_dish(parse, before):
    _check(parse, f"교자 12개 사서 {before} 나는 5개 먹었어", ("교자", 5, "개"))


@_cases({
    "count-first": ("둘이서 피자 2판 시켜서 나는 3조각 먹고 나머지는 냉장고에 넣었어", ("피자", 3, "조각")),
    "both-shared-and-put-away": ("둘이서 약과 10개 나눠 먹고 나머지는 냉동실에 넣었어", ("약과", 5, "개")),
    "one-dish-uncounted": ("피자 먹고 나머지는 냉장고에 넣었어", ("피자", None, None)),
    "unknown-dish": ("두바이찹쌀쿠키 6개 사서 나는 2개 먹고 나머지는 냉장고에 넣었어", ("두바이찹쌀쿠키", 2, "개")),
    "name-of-two-words": ("김치 만두 9개 사서 나는 4개 먹고 김치 만두 5개는 냉장고에 넣었어", ("김치 만두", 4, "개")),
})
def test_the_put_away_part_of_other_logs(parse, text, eaten):
    _check(parse, text, *eaten)


# ---------- a second dish stays a second dish ----------

@_cases({
    # 계란 has nutrition offline: next to such a dish the sharing rules leave a can to one person
    "behind-the-sharing": ("셋이서 계란 12개 나눴고 나는 5개 먹고 콜라 1캔 마셨어", ("계란", 5, "개"), ("콜라", 1, "캔")),
    "behind-the-rest": ("교자 12개 시켜서 나는 5개 먹고 나머지는 냉장고에 넣고 콜라 1캔 마셨어", ("교자", 5, "개"), ("콜라", 1, "캔")),
    "behind-a-counted-rest": ("교자 12개 시켜서 나는 5개 먹고 7개는 냉장고에 넣고 콜라 1캔 마셨어", ("교자", 5, "개"), ("콜라", 1, "캔")),
    "uncounted-behind-a-counted-rest": ("교자 12개 시켜서 나는 5개 먹고 7개는 냉장고에 넣고 콜라 마셨어", ("교자", 5, "개"),
                                         ("콜라", 1, "인분")),  # as "콜라 마셨어" alone, not the 7
    "unknown-behind-the-rest": ("교자 12개 시켜서 나는 5개 먹고 나머지는 냉장고에 넣고 흑당퐁당 1잔 마셨어", ("교자", 5, "개"), ("흑당퐁당", 1, "잔")),
    "unknown-uncounted": ("교자 12개 시켜서 나는 5개 먹었어. 나머지는 냉장고에 넣었어. 흑당퐁당 마셨어", ("교자", 5, "개"), ("흑당퐁당", None, None)),
    "joined": ("셋이서 교자 12개랑 떡볶이 3인분 나눴고 나는 교자 5개 먹었어", ("떡볶이", 1, "인분"), ("교자", 5, "개")),
    "another-shared-dish": ("둘이서 피자 1판 나누어 먹고 약과 4개 나눴어", ("피자", 0.5, "판"), ("약과", 2, "개")),
    "two-behind-the-sharing": ("셋이서 계란 12개 나눴고 나는 5개 먹고 콜라 1캔이랑 약과 2개 먹었어",
                               ("계란", 5, "개"), ("콜라", 1, "캔"), ("약과", 2 / 3, "개")),
    "tofu-behind-the-verb": ("교자 12개 시켜서 나는 5개 먹고 나머지는 냉장고에 넣고 두부 1모 먹었어", ("교자", 5, "개"), ("두부", 1, "모")),
    "count-before-the-second-dish": ("교자 12개 시켜서 나는 5개 먹고 나머지는 냉장고에 넣고 2줄 김밥 먹었어", ("교자", 5, "개"), ("김밥", 2, "줄")),
    "same-dish-at-dinner": ("점심에 교자 5개 먹고 나머지는 냉장고에 넣었어 저녁에 교자 3개 먹었어", ("교자", 5, "개"), ("교자", 3, "개")),
})
def test_a_real_second_dish_is_kept(parse, text, eaten):
    _check(parse, text, *eaten)


@_cases({
    # another dish that was put away: the extraction only takes the place out; that it was not eaten is decided by the public parse
    "another-dish-put-away": ("교자 5개 먹고 콜라 1캔은 냉장고에 넣었어", ("교자", 5, "개"), ("콜라", 1, "캔")),
    "unknown-dish-put-away": ("교자 5개 먹고 흑당퐁당은 냉장고에 넣었어", ("교자", 5, "개"), ("흑당퐁당", None, None)),
    "unknown-dish-in-the-frame": ("교자 5개 먹고 냉장고에 흑당퐁당 2개 넣었어", ("교자", 5, "개"), ("흑당퐁당", 2, "개")),
})
def test_a_dish_that_was_put_away_keeps_its_own_name(parse, text, eaten):
    named = diet_parser._deterministic_diet_parse(text).items
    assert [(item.food_name, item.amount, item.unit) for item in named] == eaten, text
    _check(parse, text, ("교자", 5, "개"))  # only the dish that was eaten


def test_a_count_without_an_eater_leaves_the_next_name_whole(parse):
    """Only the names: that these 5 are the eater's is decided by `_personal_target`, which reads "나머지는 …" as a possible food."""
    out = parse("교자 12개 사서 나머지는 냉장고에 넣고 5개 먹고 콜라 1캔 마셨어")
    assert [i["food_name"] for i in out] == ["교자", "콜라"] and (out[1]["amount"], out[1]["unit"]) == (1, "캔")


@pytest.mark.parametrize("shared", ["나눴고", "나누고", "나눠 담고", "공유하고", "쪼개서"])
@pytest.mark.parametrize("log", [
    "셋이서 교자 12개랑 떡볶이 3인분 {} 나는 교자 5개 먹었어", "셋이서 교자 12개 {} 나는 5개 먹고 콜라 1캔 마셨어", "둘이서 피자 1판 {} 흑당퐁당 2잔 마셨어",
])
def test_every_sharing_verb_reads_like_the_one_that_was_known(parse, log, shared):
    assert parse(log.format(shared)) == parse(log.format("나눠서"))


# ---------- lookalikes ----------

def test_a_food_right_before_the_place_is_kept_when_nothing_tells_it_from_the_place(parse):
    """김치 may have been put into the fridge, or it was a kimchi fridge."""
    assert [i["food_name"] for i in parse("교자 12개 시켜서 나는 5개 먹고 김치 냉장고에 넣었어")] == ["교자", "김치"]


@pytest.mark.parametrize("name", [
    "나눠먹는치즈", "냉동 만두", "냉동해물", "냉동함박", "냉장 우동", "얼려먹는요구르트", "얼린 바나나", "남은 치킨", "가지볶음", "담양떡갈비", "두유", "버섯전",
    "나누리떡", "왔다 껌", "김치 냉장고 모양 쿠키", "갈라디너",
])
def test_a_product_that_looks_like_a_verb_or_a_place_keeps_its_name(parse, name):
    _check(parse, f"{name} 2개 먹었어", (name, 2, "개"))


@_cases({
    # the place is a dish, and it was eaten
    "into-the-noodles": ("만두 3개 라면에 넣어 먹었어", ("만두", 3, "개"), ("라면 넣어", None, None)),
    "eaten-in-an-unknown-dish": ("만두 3개 마라샹궈에 넣어 먹었어", ("만두", 3, "개"), ("마라샹궈 넣어", None, None)),
    "sharing-verb-before-eggplant": ("둘이서 나눠 가지볶음 2접시 먹었어", ("가지볶음", 1, "접시")),
})
def test_a_place_that_may_be_a_dish_is_not_taken_out(parse, text, eaten):
    _check(parse, text, *eaten)


def test_food_that_was_only_bought_next_to_a_workout_is_still_not_eaten(parse):
    """The workout rules read the verb of the food ("넣었어"), so it may not be taken out before them."""
    _check(parse, "닭가슴살 200g 냉장고에 넣었어 5km 뛰었어")


# ---------- the rest of the pipeline ----------

def test_nutrition_is_of_the_eaten_count(parse):
    whole, = parse("계란 6개 먹었어")
    part, = parse("셋이서 계란 9개 나눴고 나는 6개 먹고 나머지는 냉장고에 넣었어")
    assert whole["protein_g"] and [part[key] for key in ("protein_g", "carbs_g", "fat_g")] == [
        pytest.approx(whole[key], abs=0.2) for key in ("protein_g", "carbs_g", "fat_g")]


def test_a_model_that_answers_is_not_affected(monkeypatch, offline):
    answer = LLMDietLog(items=[LLMDietItem.model_validate(
        {"eaten": True, "food_name": name, "amount": amount, "unit": "개", "protein_g": 2 * amount, "carbs_g": 7 * amount, "fat_g": amount})
        for name, amount in (("교자", 12), ("초밥", 3))])
    llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: answer)
    llm.with_structured_output = lambda *_args, **_kwargs: llm
    monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: llm)
    out = json.loads(diet_parser.parse_diet_log("교자 12개 시켜서 나는 5개 먹고 나머지는 냉장고에 넣고 초밥 3개 먹었어"))["items"]
    assert [(i["food_name"], i["amount"], i["protein_g"]) for i in out] == [("교자", 5, 10), ("초밥", 3, 6)]


@pytest.mark.parametrize("text", [
    "교자 12개 사서 나는 5개 먹고 나머지는 회사 냉장고에 넣었어. " * 60, "교자 12개 " + "나머지는 " * 1500, "교자 12개 " + "냉장고에 " * 1500,
    "가" * 4000 + "에 넣었어", "나눠" * 2000 + " 5개",
], ids=["logs", "rests", "places", "long-word", "long-verb"])
def test_reading_the_roles_is_quick(text):
    diet_parser._deterministic_diet_parse("교자 1개")
    began = time.perf_counter()
    diet_parser._mark_role_words(text)
    assert time.perf_counter() - began < 1.0
