"""A food the text names but says was cancelled, left untouched, turned down or taken back is not logged,
and neither is water or a non-food the text never says was had (public `parse_diet_log` only).

The LLM is a stub that returns every food in `extra` next to the ones eaten, so each result comes from the
rules behind it. The sentences are made up; `kept` holds what must survive the same words used otherwise.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser


class _StubLLM:
    def __init__(self, names):
        self._names = names

    def with_structured_output(self, *_args, **_kwargs):
        return self

    def invoke(self, *_args, **_kwargs):
        return {"items": [{"food_name": name, "amount": 1, "unit": None, "meal_type": None, "time_of_day": None,
                           "protein_g": 5.0, "carbs_g": 30.0, "fat_g": 3.0} for name in self._names]}


@pytest.fixture
def no_food_search(monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider",
                        lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))


@pytest.fixture
def logged(monkeypatch, no_food_search):
    """Names logged when the LLM returns `names`."""
    def reraise(exc):
        raise exc  # an error must not look like the fallback's answer

    monkeypatch.setattr(diet_parser, "sanitize_exception_for_log", reraise)

    def run(text, *names):
        monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: _StubLLM(names))
        return [item["food_name"] for item in json.loads(diet_parser.parse_diet_log(text))["items"]]

    return run


CANCELLED = [
    ("피자 주문했다가 취소하고 김밥 1줄 먹었어", "피자", "김밥"),
    ("피자는 주문 취소했고 김밥 1줄 먹었어", "피자", "김밥"),
    ("떡볶이 시켰는데 취소됐어. 라면 1개 먹었어", "떡볶이", "라면"),
    ("짬뽕 취소하고 짜장면 1그릇 먹었어", "짬뽕", "짜장면"),
    ("김밥 1줄 먹었어. 치킨은 취소했어", "치킨", "김밥"),
    ("치킨 주문은 취소하고 샐러드 1접시 먹었어", "치킨", "샐러드"),
    ("피자 1판 시켰다가 취소하고 치킨 1마리 먹었어", "피자", "치킨"),
    ("케이크 1조각 환불하고 김밥 1줄 먹었어", "케이크", "김밥"),
]
UNTOUCHED = [
    ("김밥 1줄 먹고 샌드위치는 손도 안 댔어", "샌드위치", "김밥"),
    ("샐러드는 손도 안 대고 스테이크 1접시 먹었어", "샐러드", "스테이크"),
    ("케이크는 입에도 안 댔고 커피 1잔 마셨어", "케이크", "커피"),
    ("김치는 건드리지도 않고 밥 1공기 먹었어", "김치", "밥"),
    ("단무지는 손 안 댔고 짜장면 1그릇 먹었어", "단무지", "짜장면"),
    ("빵은 뜯지도 않았고 우유 1잔 마셨어", "빵", "우유"),
    ("과자는 그대로 남겼고 사과 1개 먹었어", "과자", "사과"),
    ("샌드위치는 그대로 두고 사과 1개 먹었어", "샌드위치", "사과"),
    ("밥 1공기 먹었고 국은 다 남겼어", "국", "밥"),
    ("밥 1공기 먹었고 국은 전부 버렸어", "국", "밥"),
    ("라면은 냄새만 맡고 김밥 1줄 먹었어", "라면", "김밥"),
    ("치킨은 구경만 하고 샐러드 1접시 먹었어", "치킨", "샐러드"),
]
TURNED_DOWN = [
    ("맥주는 거절했고 콜라 1캔 마셨어", "맥주", "콜라"),
    ("맥주 권했는데 거절하고 콜라 1캔 마셨어", "맥주", "콜라"),
    ("케이크는 사양하고 커피 1잔 마셨어", "케이크", "커피"),
    ("콜라는 패스하고 김밥 1줄 먹었어", "콜라", "김밥"),
    ("콜라는 생략하고 김밥 1줄 먹었어", "콜라", "김밥"),
    ("콜라는 건너뛰고 김밥 1줄 먹었어", "콜라", "김밥"),
    ("콜라는 뺐고 김밥 1줄 먹었어", "콜라", "김밥"),
    ("케이크는 포기하고 김밥 1줄 먹었어", "케이크", "김밥"),
]
TAKEN_BACK = [
    ("라면이 아니고 우동 1그릇 먹었어", "라면", "우동"),
    ("피자 2조각이랑 콜라 1캔 시켰는데 콜라는 안 마셨어", "콜라", "피자"),
    ("김밥 1줄이랑 샐러드 1개 주문했는데 샐러드는 손도 안 댔어", "샐러드", "김밥"),
    ("김밥 1줄이랑 라면 1개 먹었어. 아 라면은 빼줘", "라면", "김밥"),
    ("김밥 1줄이랑 라면 1개 먹었어. 라면은 삭제해줘", "라면", "김밥"),
    ("김밥 1줄이랑 라면 1개 먹었어. 라면은 기록하지 마", "라면", "김밥"),
]
NOT_HAD = [
    ("김밥 1줄 먹었어", "물", "김밥"),
    ("밥 1공기를 물에 말아 먹었어", "물", "밥"),
    ("물놀이 하고 김밥 1줄 먹었어", "물", "김밥"),
    ("물냉면 1그릇 먹었어", "물", "물냉면"),
    ("선물로 받은 초콜릿 1개 먹었어", "물", "초콜릿"),
    ("운동 끝나고 닭가슴살 1개 먹었어", "운동", "닭가슴살"),
    ("체중 70kg이고 김밥 1줄 먹었어", "체중", "김밥"),
]


@pytest.mark.parametrize("text, extra, eaten", CANCELLED + UNTOUCHED + TURNED_DOWN + TAKEN_BACK + NOT_HAD)
def test_a_food_that_was_not_had_is_dropped(logged, text, extra, eaten):
    assert logged(text, extra, eaten) == [eaten]


@pytest.mark.parametrize("text, kept", [
    ("콜라 2캔 시켰는데 동생은 콜라 안 마셨어", ["콜라"]),
    ("콜라 2캔 시켰는데 콜라 1캔은 취소했어", ["콜라"]),
    ("점심에 콜라 1캔 마시고 저녁엔 콜라 취소했어", ["콜라"]),
    ("피자 1판 시켰는데 반은 다 남겼어", ["피자"]),
    ("피자 취소했다가 다시 시켜서 2조각 먹었어", ["피자"]),
    ("빵 뜯지도 않고 먹었어", ["빵"]),
    ("주문 취소하려다 그냥 피자 2조각 먹었어", ["피자"]),
    ("약속 취소되고 집에서 피자 2조각 먹었어", ["피자"]),
    ("피자 취소 안 하고 2조각 먹었어", ["피자"]),
    ("피자 취소하려다가 그냥 2조각 먹었어", ["피자"]),
    ("피자 취소하고 다시 피자 2조각 주문해서 먹었어", ["피자"]),
    ("김밥 1줄 먹고 저녁 약속은 취소했어", ["김밥"]),
    ("김밥 1줄 저녁 약속 취소하고 먹었어", ["김밥"]),
    ("초콜릿 거절 못 하고 1개 먹었어", ["초콜릿"]),
    ("맥주 거절하다가 결국 1잔 마셨어", ["맥주"]),
    ("맥주 권하는 거 거절 못 해서 1잔 마셨어", ["맥주"]),
    ("폰은 손도 안 대고 김밥 1줄 먹었어", ["김밥"]),
    ("김밥 1줄 손도 안 대고 먹었어", ["김밥"]),
    ("국은 조금 남겼고 밥 1공기 먹었어", ["국", "밥"]),
    ("케이크 포기 못 하고 1조각 먹었어", ["케이크"]),
    ("케이크 포기하지 않고 1조각 먹었어", ["케이크"]),
    ("김밥 1줄 먹었는데 라면도 추가해줘", ["김밥", "라면"]),
    ("김밥 1줄에서 단무지는 빼고 먹었어", ["김밥"]),
    ("생수 1병 마셨어", ["생수"]),
    ("물 2잔 마시고 사과 1개 먹었어", ["물", "사과"]),
    ("따뜻한 물이랑 사과 1개 먹었어", ["물", "사과"]),
    ("사과 1개 먹고 미지근한물 1잔 마셨어", ["사과", "물"]),
    ("아침에 물 한 컵", ["물"]),
])
def test_lookalikes_keep_the_food_that_was_had(logged, text, kept):
    assert logged(text, *kept) == kept
