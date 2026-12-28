"""A dish that was put away and eaten after all is intake (public `parse_diet_log`, model unavailable, synthetic logs only).

"콜라 1캔 냉장고에 넣고 친구랑 마셨어" and "… 산책 후에 마셨어" name no other dish: 친구 is who was there and 산책 is when. The log has to say
what the same log without the storing says. A dish that really stands in between ("친구랑 약과 5개 먹었어") leaves the stored one stored.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser


@pytest.fixture
def parse(monkeypatch):
    def unavailable(*_args, **_kwargs):
        raise RuntimeError("stub: LLM unavailable")

    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider", lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
    monkeypatch.setattr(diet_parser, "get_llm", unavailable)
    monkeypatch.setattr(diet_parser.logger, "disabled", True)
    return lambda text: json.loads(diet_parser.parse_diet_log(text))["items"]


def _logged(items):
    return sorted(((i["food_name"], i["amount"], i["unit"]) for i in items), key=str)


STORED = [("식혜 1캔은 냉장고에 넣", "식혜 1캔"), ("냉장고에 식혜 1캔 넣", "식혜 1캔"), ("흑당퐁당 2개 냉동실에 넣", "흑당퐁당 2개")]
LINKS = ["고", "었는데", "었다가", "었어.", "어뒀다가"]

# who was there
COMPANY = ["친구랑", "친구와 함께", "동료하고 같이", "회사 동료랑", "엄마랑 동생이랑"]
# a name that no list knows, a side dish, a group: the parser reads these words in any log, so the log without the storing is the measure
READ_BY_THE_PARSER = ["지호랑", "서연이랑 같이", "저녁에 지호랑", "김밥이랑", "둘이서", "친구랑 나눠", "친구 둘이랑 나눠"]
# what was done before
ACTIVITY = ["산책 후에", "산책하고", "산책 다녀와서", "퇴근 후", "퇴근 직후", "운동후에", "등산 뒤에", "공부 하고", "회의 전에", "친구랑 산책 후에", "점심때"]


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("stored, dish", STORED)
@pytest.mark.parametrize("beside", COMPANY + ACTIVITY)
def test_the_stored_dish_was_eaten_with_somebody_or_after_something(parse, stored, dish, beside, link):
    assert _logged(parse(f"{stored}{link} {beside} 먹었어")) == _logged(parse(f"{dish} 먹었어"))


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("stored, dish", STORED)
@pytest.mark.parametrize("beside", READ_BY_THE_PARSER)
def test_the_stored_dish_is_read_like_one_that_was_not_stored(parse, stored, dish, beside, link):
    logged = _logged(parse(f"{stored}{link} {beside} 먹었어"))
    assert logged == _logged(parse(f"{dish} {beside} 먹었어"))
    assert dish.split()[0] in [name for name, _amount, _unit in logged]


@pytest.mark.parametrize("beside", COMPANY + ACTIVITY)
def test_a_stored_dish_without_a_count(parse, beside):
    logged = parse(f"식혜는 냉장고에 넣고 {beside} 마셨어")
    assert [i["food_name"] for i in logged] == ["식혜"]


@pytest.mark.parametrize("beside", ["지호랑", "서연이랑 같이", "저녁에 지호랑", "김밥이랑"])
def test_a_name_beside_a_stored_dish_without_a_count_is_not_glued_to_it(parse, beside):
    assert "식혜" in [i["food_name"] for i in parse(f"식혜는 냉장고에 넣고 {beside} 마셨어")]


@pytest.mark.parametrize("beside", ["친구랑", "지호랑", "산책 후에", "산책하고"])
def test_a_part_of_the_stored_dish(parse, beside):
    assert ("식혜", 1, "캔") in _logged(parse(f"식혜 3캔 냉장고에 넣고 {beside} 1캔 마셨어"))


@pytest.mark.parametrize("text", [
    "식혜 1캔 냉장고에 넣고 약과 5개랑 마셨어", "식혜 1캔 냉장고에 넣고 약과 5개 먹은 뒤에 마셨어", "식혜 1캔 냉장고에 넣고 친구랑 약과 5개 먹으면서 마셨어",
])
def test_the_stored_drink_went_with_another_dish(parse, text):
    logged = _logged(parse(text))
    assert ("식혜", 1, "캔") in logged and any("약과" in name and amount == 5 for name, amount, _unit in logged)


# ---------- only put away ----------

@pytest.mark.parametrize("link", ["고", "었는데", "었어."])
@pytest.mark.parametrize("stored, _dish", STORED)
@pytest.mark.parametrize("eaten", [
    "친구랑 약과 5개 먹었어", "지호랑 약과 먹었어", "약과 친구랑 먹었어", "약과를 지호랑 먹었어", "산책 후에 약과 5개 먹었어", "약과 산책 후에 먹었어",
    "약과 5개 산책하고 먹었어", "친구와 함께 두바이찹쌀쿠키 2개 먹었어", "산책 다녀와서 두바이찹쌀쿠키 2개 먹었어", "약과랑 김밥이랑 먹었어",
    "약과 5개 먹었어. 친구랑 잘 먹었다", "김치 전 먹었어",
])
def test_another_dish_leaves_the_stored_one_out(parse, stored, _dish, link, eaten):
    """The log is the one without the storing."""
    logged = _logged(parse(f"{stored}{link} {eaten}"))
    assert logged and logged == _logged(parse(eaten))


@pytest.mark.parametrize("text", [
    "식혜 1캔 냉장고에 넣었는데 동생이 친구랑 마셨어", "식혜 1캔 냉장고에 넣었는데 친구랑 동생이 마셨어", "식혜 1캔 냉장고에 넣고 친구랑 산책했어",
    "식혜 1캔은 냉장고에 넣었어. 친구들이랑 잘 먹었다", "식혜 1캔은 냉장고에 넣고 친구랑 안 마셨어", "식혜 1캔 냉장고에 넣었어 산책 후에 마실 거야",
])
def test_nobody_says_that_the_eater_had_it(parse, text):
    assert parse(text) == []


@pytest.mark.parametrize("text", [
    "식혜 1캔은 냉장고에 넣고 약과 5개 아니 3개 먹었어", "식혜 1캔은 냉장고에 넣었어. 약과 5개 아니 3개 먹었어", "약과 5개 아니 3개 먹고 식혜 1캔은 냉장고에 넣었어",
])
def test_a_correction_of_another_dish_does_not_log_the_stored_one(parse, text):
    assert _logged(parse(text)) == [("약과", 3, "개")]


@pytest.mark.parametrize("text", ["식혜 1캔 냉장고에 넣었어 아니 마셨어", "식혜 1캔 냉장고에 넣었어. 아니다 친구랑 마셨어"])
def test_a_correction_of_the_storing_itself_keeps_the_dish(parse, text):
    assert any("식혜" in i["food_name"] for i in parse(text))
