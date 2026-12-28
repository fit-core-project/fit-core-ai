"""A drink, place or cold medicine is not a supplement because its name or the wording resembles one.

The curated engine, prompt and OpenAI adapter are real; only the budget ledger and the HTTP transport are
fake. Every question that would be paid for therefore shows up in `sent`.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import httpx
import pytest

from engines.supplement.query_understanding import EntityType, parse_supplement_query
from engines.supplement.supplement_engine import SupplementRAGEngine
from tests.test_supplement_topicality import ANSWER, _text


COFFEE_RULE = {"SAFE_CAFFEINE_HYPERTENSION"}
TYLENOL_RULE = {"SAFE_ACETAMINOPHEN_LIVER_ALCOHOL"}


@pytest.fixture
def ask(monkeypatch):
    sent = []

    def post(url, **kwargs):
        sent.append(kwargs["json"])
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"finish_reason": "stop", "message": {"content": ANSWER}}]})

    ledger = ModuleType("engines.ai_budget")
    ledger.begin_call = Mock()
    monkeypatch.setitem(sys.modules, "engines.ai_budget", ledger)
    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-token")
    monkeypatch.delenv("APP_ENV", raising=False)
    # no index at this path: the tracked JSON next to it is the whole KB
    engine = SupplementRAGEngine(str(Path(__file__).parents[1] / "data" / "absent_index"))
    assert engine.ready and engine.curated_only

    def _ask(question):
        result = engine.answer_question(question)
        assert ledger.begin_call.call_count == len(sent)
        return result, {source["id"] for source in result["sources"]}, sent

    return _ask


def _supplements(question: str) -> set[str]:
    return {e.canonical for e in parse_supplement_query(question).entities
            if e.type == EntityType.SUPPLEMENT_INGREDIENT}


@pytest.mark.parametrize("question", [
    # caffeine-free, or "카페" + 이다
    "디카페인 라떼 마셔도 되나요?", "무카페인 차 마셔도 되나요?", "카페인 없는 차 마셔도 되나요?",
    "지금 카페인데 뭐 마실까요?", "스터디카페인데 커피 마셔도 되나요?", "거기 카페인가요?",
    "여기가 카페인지 모르겠어요", "카페인 줄 알고 들어왔어요",
    # the alias is only part of another word
    "서브웨이 먹어도 되나요?", "노르웨이 연어 먹어도 되나요?", "식당 웨이팅 중이에요", "웨이퍼 과자 먹어도 되나요?",
    "지하철분실물센터 어디예요?", "지하철분식집 떡볶이 먹어도 되나요?", "낙엽산책 가도 되나요?", "유아연고 발라도 되나요?",
    # one jamo away from an ingredient, but a word of its own
    "아인슈페너 마셔도 되나요?", "아현역 카페 어디예요?", "여기 카페입니다", "회사 앞 카페이고 커피 마셔요",
    "콜라엔 뭐가 들었나요?", "카제인나트륨 든 커피믹스 마셔도 되나요?", "셀렉토커피 마셔도 되나요?",
    "칼만둣국 먹어도 되나요?", "오메기떡 먹어도 되나요?", "오레가노 뿌려 먹어도 되나요?", "웨지감자 먹어도 되나요?",
])
def test_another_word_is_not_an_ingredient(question):
    assert _supplements(question) == set()


@pytest.mark.parametrize("question, expected", [
    ("카페인 먹어도 되나요?", {"caffeine"}), ("이게 카페인인데 괜찮나요?", {"caffeine"}),
    ("무수카페인이랑 철분 같이 먹어도 되나요?", {"caffeine", "iron"}), ("카페인가루 먹어도 되나요?", {"caffeine"}),
    ("고카페인 음료랑 철분 같이 먹어도 되나요?", {"caffeine", "iron"}),
    ("디카페인 커피랑 카페인 알약 같이 먹어도 되나요?", {"caffeine"}),
    ("지금 카페인데 마그네슘 먹어도 되나요?", {"magnesium"}),
    # an ingredient attached to its form, its product word, another ingredient or the rest of the question
    ("해조칼슘은 언제 먹나요?", {"calcium"}), ("임산부철분제 언제 먹나요?", {"iron"}),
    ("활성엽산 언제 먹나요?", {"folate"}), ("마그네슘아연칼슘 같이 먹어도 되나요?", {"magnesium", "zinc", "calcium"}),
    ("아연언제먹나요?", {"zinc"}), ("고함량아연먹어도되나요?", {"zinc"}),
    ("웨이프로틴 언제 먹나요?", {"protein"}), ("웨이는 언제 먹나요?", {"protein"}), ("웨이 먹어도 되나요?", {"protein"}),
    # typos
    ("철뷴이랑 비타민C 같이 먹어도 되나요?", {"iron", "vitamin c"}), ("칼숨 언제 먹나요?", {"calcium"}),
    ("카패인 먹어도 되나요?", {"caffeine"}), ("프로딘 언제 먹나요?", {"protein"}),
    ("콜라젠 언제 먹나요?", {"collagen"}), ("마그네슙 언제 먹나요?", {"magnesium"}),
    # found in review: "안 들어가면" does not describe a caffeine-free drink; joined product names
    ("카페인이 안 들어가면 집중이 안 되는데 먹어도 되나요?", {"caffeine"}),
    ("웨이파우더 언제 먹나요?", {"protein"}), ("골드스탠다드웨이 먹어도 되나요?", {"protein"}),
])
def test_a_named_ingredient_is_still_recognised(question, expected):
    assert _supplements(question) == expected


@pytest.mark.parametrize("question, rule", [
    # drinks and foods
    ("혈압약 먹는데 디카페인 커피 마셔도 되나요?", COFFEE_RULE),
    ("혈압약 먹는데 카페인 없는 차 마셔도 되나요?", set()),
    ("혈압약 먹는데 아인슈페너 마셔도 되나요?", set()),
    ("혈압약 먹는데 콜라엔 문제 없나요?", set()),
    ("혈압약 먹는데 서브웨이 먹어도 되나요?", set()),
    ("감기약 먹는데 오메기떡 먹어도 되나요?", set()),
    ("혈압약 먹는데 미네랄워터 마셔도 되나요?", set()),
    ("혈압약 먹는데 미네랄 워터는 괜찮나요?", set()),
    ("임신 중인데 비타민 음료 마셔도 되나요?", set()),
    # places
    ("지금 카페인데 혈압약 먹고 커피 마셔도 되나요?", COFFEE_RULE),
    ("카페 웨이팅 중인데 혈압약 먹고 커피 마셔도 되나요?", COFFEE_RULE),
    ("여기 카페입니다. 감기약이랑 타이레놀 같이 먹어도 되나요?", TYLENOL_RULE),
    ("노르웨이 여행 중인데 감기약이랑 타이레놀 같이 먹어도 되나요?", TYLENOL_RULE),
    ("지하철분실물센터 가는데 감기약이랑 타이레놀 같이 먹어도 되나요?", TYLENOL_RULE),
    ("아현 근처인데 감기약이랑 타이레놀 같이 먹어도 되나요?", TYLENOL_RULE),
    # a goal word, but the choice is of a medicine, a drink or a place
    ("근육통 있는데 감기약이랑 타이레놀 중에 뭐 먹어야 하나요?", TYLENOL_RULE),
    ("근육통에 타이레놀 어떤 거 먹어야 도움 되나요?", set()),
    ("근육통이 있는데 감기약 뭐 먹을지 추천해 주세요", set()),
    ("커피랑 녹차 중에 뭐 마시면 집중에 도움 되나요?", set()),
    ("잠 잘 오게 마실 탄산수 추천해 주세요", set()),
    ("집중 잘 되는 카페 추천해 주세요. 커피 마시려고요", set()),
    ("지금 카페인데 집중하려면 뭐 먹는 게 좋아요?", set()),
    # 잠실 is a place, not sleep
    ("잠실에서 저녁에 뭐 먹을지 추천해 주세요", set()),
    # found in review: pain is not a muscle-gain goal, whatever the medicines are called; a meal is a meal
    ("몸살로 근육통 있는데 판콜이랑 판피린 중에 뭐 먹어야 하나요?", set()),
    ("오늘 너무 피곤한데 저녁 뭐 먹을까요?", set()),
    ("피곤해서 커피 뭐 마실지 모르겠는데 추천해 주세요", set()),
])
def test_drink_place_or_medicine_question_is_never_paid_for(question, rule, ask):
    result, sources, sent = ask(question)
    assert sent == []
    assert sources == rule and result["mode"] == ("full" if rule else "degraded")
    assert ANSWER not in _text(result) and "상담" in _text(result)


@pytest.mark.parametrize("question, expected", [
    ("고혈압인데 카페인 알약 먹어도 되나요?", COFFEE_RULE),
    ("철분제 먹는데 무수카페인 먹어도 되나요?", {"INT_IRON_CAFFEINE"}),
    ("디카페인 커피 마시는데 철분은 언제 먹나요?", {"ING_IRON"}),
    ("지금 카페인데 마그네슘은 언제 먹나요?", {"ING_MAGNESIUM"}),
    ("마그네슘언제먹나요?", {"ING_MAGNESIUM"}),
    ("해조칼슘이랑 철분 같이 먹어도 되나요?", {"INT_IRON_CALCIUM"}),
    ("항생제 먹는데 아연 먹어도 되나요?", {"INT_ZINC_ANTIBIOTICS"}),
    ("철뷴 언제 먹나요?", {"ING_IRON"}),
    # the general nouns, on their own or taken with a drink
    ("혈압약 먹는데 미네랄 먹어도 되나요?", {"INT_COENZYME_Q10_BLOOD_PRESSURE_MEDICATION"}),
    ("와파린 먹는데 비타민 주스랑 같이 먹어도 되나요?", {"INT_OMEGA3_ANTICOAGULANTS"}),
    # an open request for a goal, whatever else the user takes, drinks or does
    ("감기약이랑 타이레놀 먹는데 근육에 좋은 거 추천해 주세요", {"ING_PROTEIN", "ING_CREATINE"}),
    ("임신 준비 중에 잠 잘 오게 뭐 먹으면 좋아요?", {"ING_MAGNESIUM"}),
    ("커피 중독인데 잠 잘 오게 뭐 먹으면 좋아요?", {"ING_MAGNESIUM"}),
    ("잠이 안 오는데 먹을 만한 거 추천해 주세요", {"ING_MAGNESIUM"}),
    ("잠실 카페에서 일하는데 잠 잘 오는 영양제 추천해 주세요", {"ING_MAGNESIUM"}),
    # found in review: a place, medicine or drink in the background does not cancel the request after it
    ("회사 근처에서 운동하는데 운동 전에 뭐 먹으면 좋아요?", {"ING_CREATINE"}),
    ("카페에서 일하는데 피곤할 때 먹을 만한 거 추천해 주세요", {"ING_IRON"}),
    ("의사가 수면제 추천했는데 그거 말고 잠 잘 오게 뭐 먹으면 좋을까요?", {"ING_MAGNESIUM"}),
    ("먹는 약 중에 혈압약이 있는데 잠 잘 오게 뭐 먹으면 좋아요?", {"ING_MAGNESIUM"}),
    ("커피 마실 때만 안 피곤한데 뭐 먹으면 좋아요?", {"ING_IRON"}),
    ("헬스 3개월차 어떤 거 먹어야 근육에 도움 돼요?", {"ING_PROTEIN"}),
    ("요즘 잠좀 푹 자고 싶은데 뭐 먹으면 좋을까요?", {"ING_MAGNESIUM"}),
    ("철분제 먹는데 콜라 제로 카페인 괜찮나요?", {"INT_IRON_CAFFEINE"}),
    ("임팩트웨이 언제 먹는 게 좋아요?", {"ING_PROTEIN"}),
    ("유상균이랑 항생제 같이 먹어도 되나요?", {"INT_PROBIOTIC_ANTIBIOTICS"}),
    # soreness from training, or an explicit supplement, is still answered
    ("운동하고 근육통에 좋은 거 추천해 주세요", {"ING_PROTEIN"}),
    ("근육통에 좋은 영양제 추천해 주세요", {"ING_PROTEIN"}),
])
def test_supplement_question_is_still_sent_once(question, expected, ask):
    result, sources, sent = ask(question)
    assert len(sent) == 1 and result["mode"] == "full"
    assert expected <= sources
    # some rules say "의사 또는 약사에게 확인하세요" rather than 상담
    assert any(word in _text(result) for word in ("의사", "약사", "의료진"))
    assert question in sent[0]["messages"][-1]["content"]
    assert all(source in sent[0]["messages"][0]["content"] for source in sources)
