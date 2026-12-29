"""A weight or volume the user wrote is what gets logged: after a correction, without the leftover, as the eater's own part.
Where the text gives no single amount, none is logged.

Public `parse_diet_log` on synthetic logs, with every nutrition source stubbed: with the LLM down, with one that logged
the first amount it read, and with one that already logged the final amount. All three must agree.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog


@pytest.fixture
def parse(monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider", lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
    monkeypatch.setattr(diet_parser.logger, "disabled", True)

    def run(text, logged=None):
        """`logged`: what the model answers, as (name, amount, unit); None when it is down."""
        def get_llm(*_args, **_kwargs):
            if logged is None:
                raise RuntimeError("stub: LLM unavailable")
            items = [LLMDietItem.model_validate({
                "food_name": name, "amount": amount, "unit": unit, "eaten": True, "protein_g": (amount or 100.0) * 0.1,
                "carbs_g": (amount or 100.0) * 0.2, "fat_g": (amount or 100.0) * 0.05}) for name, amount, unit in logged]
            llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: LLMDietLog(items=items))
            llm.with_structured_output = lambda *_args, **_kwargs: llm
            return llm

        monkeypatch.setattr(diet_parser, "get_llm", get_llm)
        return json.loads(diet_parser.parse_diet_log(text))["items"]

    return run


def _cases(cases):
    """id: (text, what a model logs that reads only the first amounts, what was eaten)"""
    return pytest.mark.parametrize("text, first, final", list(cases.values()), ids=list(cases))


MODEL = pytest.mark.parametrize("model", ["down", "first", "final"])


def _check(parse, model, text, first, final):
    out = parse(text, {"down": None, "first": first, "final": final}[model])
    assert [(item["food_name"], item["amount"], item["unit"]) for item in out] == [
        (name, amount if amount is None else pytest.approx(amount, abs=0.001), unit) for name, amount, unit in final]


G, ML = "g", "ml"


@MODEL
@_cases({
    "ani": ("닭가슴살 150g 아니 180g 먹었어", [("닭가슴살", 150, G)], [("닭가슴살", 180, G)]),
    "ani-next-sentence": ("닭가슴살 150g 먹었어. 아 아니다 180g이었어", [("닭가슴살", 150, G)], [("닭가슴살", 180, G)]),
    "names-the-food": ("우유 200ml 마시고 닭가슴살 150g 먹었어 아니 우유 250ml", [("우유", 200, ML), ("닭가슴살", 150, G)], [("우유", 250, ML), ("닭가슴살", 150, G)]),
    "unit-tells-the-food": ("우유 200ml 마시고 닭가슴살 150g 먹었어 아니 250ml", [("우유", 200, ML), ("닭가슴살", 150, G)], [("우유", 250, ML), ("닭가슴살", 150, G)]),
    "not-this-but-that": ("닭가슴살 150g이 아니라 120g 먹었어", [("닭가슴살", 150, G)], [("닭가슴살", 120, G)]),
    "malgo": ("현미밥 210g 말고 130g 먹었어", [("현미밥", 210, G)], [("현미밥", 130, G)]),
    "decimals": ("연어 150.5g 아니 132.5g 먹었어", [("연어", 150.5, G)], [("연어", 132.5, G)]),
    "second-food": ("두유 190ml랑 고구마 120g 먹었어 아니 고구마 140g", [("두유", 190, ML), ("고구마", 120, G)], [("두유", 190, ML), ("고구마", 140, G)]),
    "jeongjeong": ("고구마 120g 먹었어 정정 140g", [("고구마", 120, G)], [("고구마", 140, G)]),
    "fix-second": ("연어 200g이랑 두부 150g 먹었는데 두부는 130g으로 수정해줘", [("연어", 200, G), ("두부", 150, G)], [("연어", 200, G), ("두부", 130, G)]),
    "fix-first": ("연어 200g이랑 두부 150g 먹었는데 연어는 170g으로 정정", [("연어", 200, G), ("두부", 150, G)], [("연어", 170, G), ("두부", 150, G)]),
    "litres": ("우유 0.5L 아니 0.3L 마셨어", [("우유", 0.5, "L")], [("우유", 0.3, "L")]),
    "litres-hangul": ("우유 1.5리터 아니 1.2리터 마셨어", [("우유", 1.5, "리터")], [("우유", 1.2, "리터")]),
    "grams-hangul": ("닭가슴살 200그램 아니 150그램 먹었어", [("닭가슴살", 200, G)], [("닭가슴살", 150, G)]),
    "number-words": ("연어 백오십 그램 먹었어 아니 이백 그램", [("연어", 150, G)], [("연어", 200, G)]),
    "wrote-it-wrong": ("연어 200g 먹었어 아 잘못 썼다 170g", [("연어", 200, G)], [("연어", 170, G)]),
    "looked-again": ("연어 200g 먹었어. 다시 보니 170g이었어", [("연어", 200, G)], [("연어", 170, G)]),
    "looked-again-one-food": ("연어 200g이랑 두부 150g 먹었어. 다시 보니 두부는 120g이었어", [("연어", 200, G), ("두부", 150, G)], [("연어", 200, G), ("두부", 120, G)]),
    "had-written": ("연어 200g이라고 적었는데 사실 170g이야", [("연어", 200, G)], [("연어", 170, G)]),
    "had-thought": ("연어 200g인 줄 알았는데 재보니 170g이었어", [("연어", 200, G)], [("연어", 170, G)]),
    "arrow": ("연어 200g → 170g", [("연어", 200, G)], [("연어", 170, G)]),
    "from-to-fix": ("연어 200g에서 170g으로 수정", [("연어", 200, G)], [("연어", 170, G)]),
    "from-to-change": ("연어 200g에서 170g으로 바꿔줘", [("연어", 200, G)], [("연어", 170, G)]),
    "change-to": ("연어 200g 먹었는데 170g으로 바꿔줘", [("연어", 200, G)], [("연어", 170, G)]),
    "kg-to-g": ("삼겹살 1kg 아니 800g 먹었어", [("삼겹살", 1, "kg")], [("삼겹살", 800, G)]),
    "l-to-ml": ("우유 1L 아니 500ml 마셨어", [("우유", 1, "L")], [("우유", 500, ML)]),
    "bowl-to-g": ("쌀밥 1공기 아니 150g 먹었어", [("쌀밥", 1, "공기")], [("쌀밥", 150, G)]),
    "pieces-stay": ("계란 2개랑 쌀밥 200g 먹었어 아니 150g", [("계란", 2, "개"), ("쌀밥", 200, G)], [("계란", 2, "개"), ("쌀밥", 150, G)]),
    "said-twice": ("연어 200g 먹었어 아니 200g 아니고 180g", [("연어", 200, G)], [("연어", 180, G)]),
    "inside-the-list": ("연어 200g이랑 두부 150g 아니 두부 100g 먹었어", [("연어", 200, G), ("두부", 150, G)], [("연어", 200, G), ("두부", 100, G)]),
    "both": ("연어 200g이랑 두부 150g 먹었어 아니 둘 다 100g", [("연어", 200, G), ("두부", 150, G)], [("연어", 100, G), ("두부", 100, G)]),
    "other-food-instead": ("닭가슴살 150g 아니고 샐러드 150g 먹었어", [("닭가슴살", 150, G), ("샐러드", 150, G)], [("샐러드", 150, G)]),
    "actually-one-more-food": ("우유 200ml 마셨어. 사실 두부도 100g 먹었어", [("우유", 200, ML), ("두부", 100, G)], [("우유", 200, ML), ("두부", 100, G)]),
    "a-question-is-none": ("연어 200g 먹었어 170g 아니야?", [("연어", 200, G)], [("연어", 200, G)]),
    "body-weight-is-none": ("체중 72kg → 71kg, 닭가슴살 200g 먹었어", [("닭가슴살", 200, G)], [("닭가슴살", 200, G)]),
})
def test_corrected_measure(parse, model, text, first, final):
    _check(parse, model, text, first, final)


@MODEL
@_cases({
    "left-of": ("쌀밥 300g 중에 100g 남겼어", [("쌀밥", 300, G)], [("쌀밥", 200, G)]),
    "left-from": ("쌀밥 300g에서 80g 남겼어", [("쌀밥", 300, G)], [("쌀밥", 220, G)]),
    "ordered-left": ("파스타 400g 시켜서 150g 남겼어", [("파스타", 400, G)], [("파스타", 250, G)]),
    "half-left": ("파스타 400g 만들어서 반 남겼어", [("파스타", 400, G)], [("파스타", 200, G)]),
    "it-was-left": ("파스타 400g인데 120g은 남겼어", [("파스타", 400, G)], [("파스타", 280, G)]),
    "all-but": ("파스타 400g 중에서 120g 빼고 다 먹었어", [("파스타", 400, G)], [("파스타", 280, G)]),
    "ate-less": ("쌀밥 200g에서 50g 덜 먹었어", [("쌀밥", 200, G)], [("쌀밥", 150, G)]),
    "took-off": ("쌀밥 200g에서 50g 덜어내고 먹었어", [("쌀밥", 200, G)], [("쌀밥", 150, G)]),
    "took-off-short": ("쌀밥 200g 중 50g 덜고 먹었어", [("쌀밥", 200, G)], [("쌀밥", 150, G)]),
    "drank-of": ("우유 500ml 중 200ml 마셨어", [("우유", 500, ML)], [("우유", 200, ML)]),
    "drank-only-from": ("우유 500ml에서 200ml만 마셨어", [("우유", 500, ML)], [("우유", 200, ML)]),
    "bought-drank-only": ("우유 500ml 사서 200ml만 마셨어", [("우유", 500, ML)], [("우유", 200, ML)]),
    "litre-bought-ml-drunk": ("우유 1L 사서 300ml 마셨어", [("우유", 1, "L")], [("우유", 300, ML)]),
    "litre-ml-left": ("우유 1L 사서 300ml 남겼어", [("우유", 1, "L")], [("우유", 700, ML)]),
    "kg-g-left": ("삼겹살 1kg 구워서 400g 남겼어", [("삼겹살", 1, "kg")], [("삼겹살", 600, G)]),
    "litre-then-other-food": ("우유 1L 중에 300ml 마시고 시리얼 40g 먹었어", [("우유", 1, "L"), ("시리얼", 40, G)], [("우유", 300, ML), ("시리얼", 40, G)]),
    "cooked-ate": ("닭가슴살 300g 구워서 180g 먹었어", [("닭가슴살", 300, G)], [("닭가슴살", 180, G)]),
    "ordered-in-fact-ate": ("연어 200g 시켰는데 실제로는 150g 먹었어", [("연어", 200, G)], [("연어", 150, G)]),
    "meant-to-eat": ("연어 150g 먹으려다 100g만 먹었어", [("연어", 150, G)], [("연어", 100, G)]),
    "meant-another-food": ("연어 150g 먹으려다 두부 100g만 먹었어", [("연어", 150, G), ("두부", 100, G)], [("두부", 100, G)]),
    "topic-first-food": ("삼겹살 300g이랑 쌀밥 200g 시켜서 삼겹살은 100g 남겼어", [("삼겹살", 300, G), ("쌀밥", 200, G)], [("삼겹살", 200, G), ("쌀밥", 200, G)]),
    "topic-second-food": ("삼겹살 300g이랑 쌀밥 200g 시켰는데 쌀밥은 50g 남겼어", [("삼겹살", 300, G), ("쌀밥", 200, G)], [("삼겹살", 300, G), ("쌀밥", 150, G)]),
    "topic-half": ("샐러드 150g, 드레싱 20g 먹었는데 드레싱은 반만 먹었어", [("샐러드", 150, G), ("드레싱", 20, G)], [("샐러드", 150, G), ("드레싱", 10, G)]),
    "topic-half-pieces": ("만두 10개랑 김밥 2줄 먹었는데 김밥은 반만 먹었어", [("만두", 10, "개"), ("김밥", 2, "줄")], [("만두", 10, "개"), ("김밥", 1, "줄")]),
    "eaten-before-the-rest": ("고기 600g 먹고 200g 남겼어", [("고기", 600, G)], [("고기", 600, G)]),
    "given-after-eating": ("연어 200g 먹고 100g은 동생 줬어", [("연어", 200, G)], [("연어", 200, G)]),
    "given-of-the-order": ("연어 300g 사서 100g은 동생 줬어", [("연어", 300, G)], [("연어", 200, G)]),
    "bought-not-eaten": ("연어 200g 샀는데 안 먹었어", [("연어", 200, G)], []),
    "planned-for-tomorrow": ("내일 연어 200g 먹을 예정, 오늘은 두부 150g 먹었어", [("연어", 200, G), ("두부", 150, G)], [("두부", 150, G)]),
})
def test_leftover_measure(parse, model, text, first, final):
    _check(parse, model, text, first, final)


@MODEL
@_cases({
    "divided": ("삼겹살 600g 셋이서 나눠 먹었어", [("삼겹살", 600, G)], [("삼겹살", 200, G)]),
    "divided-thousands": ("삼겹살 1,200g 셋이서 나눠 먹었어", [("삼겹살", 1200, G)], [("삼겹살", 400, G)]),
    "divided-kg": ("삼겹살 1kg 넷이서 나눠 먹었어", [("삼겹살", 1, "kg")], [("삼겹살", 0.25, "kg")]),
    "divided-litre": ("주스 1L 둘이서 나눠 마셨어", [("주스", 1, "L")], [("주스", 0.5, "L")]),
    "divided-aside": ("연어 200g (둘이서)", [("연어", 200, G)], [("연어", 100, G)]),
    "both-divided": ("연어(200g)랑 두부(150g) 둘이서 나눠 먹었어", [("연어", 200, G), ("두부", 150, G)], [("연어", 100, G), ("두부", 75, G)]),
    "own-part": ("삼겹살 600g 셋이서 먹고 나는 150g 먹었어", [("삼겹살", 600, G)], [("삼겹살", 150, G)]),
    "own-part-of-kg": ("삼겹살 1kg 넷이서 먹었는데 나는 300g 먹었어", [("삼겹살", 1, "kg")], [("삼겹살", 300, G)]),
    "own-part-company-first": ("친구랑 둘이서 삼겹살 600g 먹었는데 나는 250g 먹었어", [("삼겹살", 600, G)], [("삼겹살", 250, G)]),
    "own-part-not-half": ("연어 200g 둘이 나눠서 나는 130g 먹었어", [("연어", 200, G)], [("연어", 130, G)]),
    "each": ("삼겹살 600g 셋이서 200g씩 먹었어", [("삼겹살", 600, G)], [("삼겹살", 200, G)]),
    "each-is-not-divided": ("셋이서 삼겹살 200g씩 먹었어", [("삼겹살", 200, G)], [("삼겹살", 200, G)]),
    "per-head": ("삼겹살 1인당 200g씩 먹었어", [("삼겹살", 200, G)], [("삼겹살", 200, G)]),
    "friends-uncounted": ("삼겹살 600g 친구들이랑 먹었어", [("삼겹살", 600, G)], [("삼겹살", 600, G)]),
    "leftover-then-divided": ("삼겹살 600g 구워서 둘이서 먹었는데 100g 남겼어", [("삼겹살", 600, G)], [("삼겹살", 250, G)]),
    "both-counts": ("삼겹살 600g 구웠는데 친구가 400g 먹고 나는 200g 먹었어", [("삼겹살", 600, G)], [("삼겹살", 200, G)]),
    "friends-count": ("삼겹살 600g 둘이서 먹었는데 친구가 400g 먹었어", [("삼겹살", 600, G)], [("삼겹살", 200, G)]),
    "friends-count-of-kg": ("삼겹살 1kg 둘이서 먹었는데 친구가 600g 먹었어", [("삼겹살", 1, "kg")], [("삼겹살", 400, G)]),
    "other-food-alone": ("삼겹살 600g 둘이서 나눠 먹고 쌀밥 200g은 혼자 먹었어", [("삼겹살", 600, G), ("쌀밥", 200, G)], [("삼겹살", 300, G), ("쌀밥", 200, G)]),
    "evenly-other-food-alone": ("삼겹살 600g 셋이서 똑같이 나눠 먹고 쌀밥 200g 혼자 먹었어", [("삼겹살", 600, G), ("쌀밥", 200, G)], [("삼겹살", 200, G), ("쌀밥", 200, G)]),
    "all-shared": ("삼겹살 600g이랑 쌀밥 200g 둘이서 나눠 먹었어", [("삼겹살", 600, G), ("쌀밥", 200, G)], [("삼겹살", 300, G), ("쌀밥", 100, G)]),
    "people-corrected": ("삼겹살 600g 둘이서 먹었어 아니 셋이서", [("삼겹살", 600, G)], [("삼겹살", 200, G)]),
    "amount-corrected": ("삼겹살 600g 아니 900g 셋이서 나눠 먹었어", [("삼겹살", 600, G)], [("삼겹살", 300, G)]),
    "amount-corrected-behind": ("콜라 500ml 셋이서 나눠 마셨어 아니 1.5L였어", [("콜라", 500, ML)], [("콜라", 0.5, "L")]),
})
def test_shared_measure(parse, model, text, first, final):
    _check(parse, model, text, first, final)


@MODEL
@_cases({
    "decimals": ("닭가슴살 100.5g, 우유 200.5ml, 계란 2개", [("닭가슴살", 100, G), ("우유", 200, ML), ("계란", 2, "개")], [("닭가슴살", 100.5, G), ("우유", 200.5, ML), ("계란", 2, "개")]),
    "no-commas": ("닭가슴살 100g 샐러드 80g 드레싱 15ml", [("닭가슴살", 100, G), ("샐러드", 80, G), ("드레싱", 15, ML)], [("닭가슴살", 100, G), ("샐러드", 80, G), ("드레싱", 15, ML)]),
    "about": ("연어 약 180g 정도 먹었어", [("연어", 170, G)], [("연어", 180, G)]),
    "about-first": ("약 200g 연어 먹었어", [("연어", 200, G)], [("연어", 200, G)]),
    "bracketed": ("연어(180g) 먹었어", [("연어", 170, G)], [("연어", 180, G)]),
    "bracketed-over-a-piece": ("한라봉(300g) 먹었어", [("한라봉", 1, "개")], [("한라봉", 300, G)]),
    "one-pack-weighed": ("닭가슴살 1팩(200g) 먹었어", [("닭가슴살", 200, G)], [("닭가슴살", 200, G)]),
    "one-bowl-weighed": ("쌀밥 한 공기(210g) 먹었어", [("쌀밥", 1, "공기")], [("쌀밥", 210, G)]),
    "two-packs-stay-packs": ("닭가슴살 2팩(200g) 먹었어", [("닭가슴살", 2, "팩")], [("닭가슴살", 2, "팩")]),
    "bracketed-remark": ("닭가슴살 200g(조리 후) 먹었어", [("닭가슴살", 200, G)], [("닭가슴살", 200, G)]),
    "colon": ("연어: 180g", [("연어", 170, G)], [("연어", 180, G)]),
    "colon-pieces": ("콜라: 1캔 마셨어", [("콜라", 1, "캔")], [("콜라", 1, "캔")]),
    "measure-first": ("180g 연어 먹었어", [("연어", 170, G)], [("연어", 180, G)]),
    "each-of-two": ("연어랑 두부 각각 150g 먹었어", [("연어", 150, G), ("두부", 150, G)], [("연어", 150, G), ("두부", 150, G)]),
    "size-of-a-piece": ("닭가슴살 100g짜리 2개 먹었어", [("닭가슴살", 2, "개")], [("닭가슴살", 2, "개")]),
    "more-of-it": ("닭가슴살 100g 먹고 50g 더 먹었어", [("닭가슴살", 150, G)], [("닭가슴살", 150, G)]),
    "more-of-the-meal": ("쌀밥 200g 먹고 연어 100g 더 먹었어", [("쌀밥", 200, G), ("연어", 100, G)], [("쌀밥", 200, G), ("연어", 100, G)]),
    "twice": ("닭가슴살 100g씩 두 번 먹었어", [("닭가슴살", 100, G)], [("닭가슴살", 200, G)]),
    "two-meals": ("아침에 우유 200ml, 점심에 우유 300ml 마셨어", [("우유", 200, ML), ("우유", 300, ML)], [("우유", 200, ML), ("우유", 300, ML)]),
    "two-meals-litre": ("우유 1L 마시고 저녁에 우유 200ml 마셨어", [("우유", 1, "L"), ("우유", 200, ML)], [("우유", 1, "L"), ("우유", 200, ML)]),
    "kg-then-other-food": ("삼겹살 1kg 먹고 저녁에 두부 200g 먹었어", [("삼겹살", 1, "kg"), ("두부", 200, G)], [("삼겹살", 1, "kg"), ("두부", 200, G)]),
    "total-of-one-food": ("연어 총 300g 먹었어", [("연어", 300, G)], [("연어", 300, G)]),
    "total-of-the-counts": ("연어 200g이랑 두부 100g 합쳐서 300g 먹었어", [("연어", 200, G), ("두부", 100, G)], [("연어", 200, G), ("두부", 100, G)]),
    "protein-in-it": ("단백질 30g 들어있는 쉐이크 300ml 마셨어", [("쉐이크", 300, ML)], [("쉐이크", 300, ML)]),
    "kcal-per-100g": ("100g당 165kcal인 닭가슴살 200g 먹었어", [("닭가슴살", 100, G)], [("닭가슴살", 200, G)]),
    "lifted-weight": ("벤치프레스 60kg씩 10회 하고 닭가슴살 200g 먹었어", [("닭가슴살", 200, G)], [("닭가슴살", 200, G)]),
    "distance": ("5키로 뛰고 닭가슴살 200g 먹었어", [("닭가슴살", 200, G)], [("닭가슴살", 200, G)]),
})
def test_written_measure(parse, model, text, first, final):
    _check(parse, model, text, first, final)


@MODEL
@_cases({
    "range": ("연어 100~150g 먹었어", [("연어", 125, G)], [("연어", None, None)]),
    "range-pieces": ("만두 2~3개 먹었어", [("만두", 3, "개")], [("만두", None, None)]),
    "range-shared": ("삼겹살 500~600g 셋이서 나눠 먹었어", [("삼겹살", 550, G)], [("삼겹살", None, None)]),
    "range-own-part-known": ("삼겹살 500~600g 시켜서 나는 200g 먹었어", [("삼겹살", 550, G)], [("삼겹살", 200, G)]),
    "range-corrected": ("연어 100~150g 먹었어 아니 130g", [("연어", 125, G)], [("연어", 130, G)]),
    "whether-or": ("연어 150g인지 200g인지 모르겠어", [("연어", 175, G)], [("연어", None, None)]),
    "or": ("연어 150g이나 200g 먹었어", [("연어", 175, G)], [("연어", None, None)]),
    "did-i": ("연어 200g 먹었나 150g 먹었나", [("연어", 175, G)], [("연어", None, None)]),
    "some-hundred": ("연어 몇백 그램 먹었어", [("연어", 300, G)], [("연어", None, None)]),
    "total-of-two-foods": ("연어랑 두부 합쳐서 300g 먹었어", [("연어", 150, G), ("두부", 150, G)], [("연어", None, None), ("두부", None, None)]),
    "total-corrected": ("연어랑 두부 합쳐서 300g 아니 400g 먹었어", [("연어", 150, G), ("두부", 150, G)], [("연어", None, None), ("두부", None, None)]),
    "total-next-to-a-count": ("우유 200ml 마시고 연어랑 두부 합쳐서 300g 먹었어", [("우유", 200, ML), ("연어", 150, G), ("두부", 150, G)], [("우유", 200, ML), ("연어", None, None), ("두부", None, None)]),
    "count-of-the-last-food": ("연어랑 두부 150g 먹었어", [("연어", 150, G), ("두부", 150, G)], [("연어", None, None), ("두부", 150, G)]),
    "borrowed": ("닭가슴살 150g이랑 샐러드 먹었어", [("닭가슴살", 150, G), ("샐러드", 150, G)], [("닭가슴살", 150, G), ("샐러드", None, None)]),
    "borrowed-100g": ("닭가슴살 100g이랑 된장찌개 먹었어", [("닭가슴살", 100, G), ("된장찌개", 100, G)], [("닭가슴살", 100, G), ("된장찌개", None, None)]),
    "borrowed-by-a-little": ("닭가슴살 200g 먹고 샐러드 조금 먹었어", [("닭가슴살", 200, G), ("샐러드", 200, G)], [("닭가슴살", 200, G), ("샐러드", None, None)]),
    "borrowed-from-the-protein": ("단백질 20g 들어있는 요거트 먹었어", [("요거트", 20, G)], [("요거트", None, None)]),
    "placeholder-next-to-100kg": ("스쿼트 100kg 하고 된장찌개 먹었어", [("된장찌개", 100, G)], [("된장찌개", None, None)]),
})
def test_unclear_measure_stays_open(parse, model, text, first, final):
    _check(parse, model, text, first, final)


@pytest.mark.parametrize("logged", [None, [("연어", 150, G), ("두부", 150, G)], [("연어", 200, G), ("두부", None, None)]], ids=["down", "first", "final"])
def test_a_total_leaves_the_food_with_its_own_count_alone(parse, logged):
    out = parse("연어랑 두부 합쳐서 300g 먹었는데 연어는 200g 먹었어", logged)
    assert len(out) == 2  # in either order: without a model the food counted last is listed last
    assert {item["food_name"]: (item["amount"], item["unit"]) for item in out} == {"연어": (200, G), "두부": (None, None)}


def test_an_estimate_the_text_does_not_contradict_stays(parse):
    item, = parse("연어 스테이크 먹었어", [("연어 스테이크", 180, G)])
    assert (item["amount"], item["unit"]) == (180, G)


@pytest.mark.parametrize("model", ["down", "first"])
@pytest.mark.parametrize("text, name, logged, eaten", [
    ("파스타 400g 시켜서 150g 남겼어", "파스타", 400, 250), ("연어 200g → 170g", "연어", 200, 170),
    ("삼겹살 600g 셋이서 나눠 먹었어", "삼겹살", 600, 200), ("연어(180g) 먹었어", "연어", 170, 180)],
    ids=["leftover", "corrected", "shared", "bracketed"])
def test_nutrition_follows_the_measure(parse, model, text, name, logged, eaten):
    out, = parse(text, None if model == "down" else [(name, logged, G)])
    alone, = parse(f"{name} {eaten}g 먹었어", None if model == "down" else [(name, eaten, G)])
    assert out["amount"] == alone["amount"]
    for key in ("protein_g", "carbs_g", "fat_g"):
        assert out[key] == (alone[key] if alone[key] is None else pytest.approx(alone[key], abs=0.2))
