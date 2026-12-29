"""Requests about one purchased product, worded the way people talk: a preamble, a filler, a polite detour, the ingredient
in another sentence, a demonstrative instead of the product. They are withheld and never sent to a model. A question on
taking the supplement, a symptom or an emergency beside one keeps its evidence.

Tracked KB, no network. Each wording here was written for this file.
"""
from __future__ import annotations

import socket

import pytest

from engines.supplement.response_composer import _URGENT_NOTICE
from tests.test_supplement_evidence_gate import _curated
from tests.test_supplement_llm_first_policy import FakePrompt, _engine_with_llm
from tests.test_supplement_screening import _curated_docs


@pytest.fixture(scope="module")
def engine():
    def connect(*_args):
        raise AssertionError("socket opened")

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SUPPLEMENT_DOCUMENTS_ONLY", "true")
        patch.delenv("APP_ENV", raising=False)
        patch.setattr(socket.socket, "connect", connect)
        yield _curated()


def _ids(result: dict) -> set[str]:
    return {source["id"] for source in result["sources"]}


WITHHELD = {
    "purchase": [
        "실례지만 제가 어제 약국에서 마그네슘을 샀는데 영수증에 있는 참조 번호가 무엇인지 말씀해 주실 수 있을까요?",
        "음 저기, 지난번에 산 아연 말인데 영수증 맨 밑에 찍힌 번호 좀 불러 줄래?",
        "비오틴이요. 영수증 번호요. 부탁드립니다",
        "있죠 그 유산균, 전에 산 거. 그거 얼마였어요?",
        "비오틴 두 통 샀었거든요. 총 얼마 냈는지 혹시 나와요?",
        "아 맞다 철분제! 그거 지난번에 몇 통 시켰었지?",
        "이거요 이거, 루테인. 산 날이 3월이었나요 4월이었나요?",
        "내가 유산균을 어느 쇼핑몰에서 샀더라? 기억 안 나네",
        "카드 명세서에 마그네슘 산 게 찍혀 있는데 승인번호가 몇 번인지 궁금합니다",
        "철분제 사고 남은 기록이 뭐가 있는지 보여주실래요",
        "아연이요 아연. 지난달 결제한 게 총 몇 개였는지 궁금해요",
    ],
    "arrival": [
        "혹시라도 마그네슘을 오늘 주문하게 되면 내일 몇 시에 받게 될까요",
        "주문을 아직 안 했는데, 만약 한다면 아연은 정확히 몇 시에 우리 집에 올까요?",
        "아연 그거 시키면 총알처럼 오나요? 내일 아침 8시까지 될까요?",
        "비타민D 말이에요. 주문은 해 놨고요, 정확한 도착 시각만 좀 알려 주세요",
        "택배가 저녁 8시 넘어서 온다던데 오메가3 진짜 그때 와요?",
        "콜라겐 구매하시면 오후 5시에 도착한다는데 사실이에요?",
        "크레아틴 물건 받는 시간이 대략 몇 시예요?",
        "만약에 지금 엽산을 사면 말이죠, 내일 오후 2시 전에 받아 볼 수 있나요?",
        "글루타민 택배 몇 시에 온대?",
        "루테인 택배 기사님이 오후 4시에 오신다는데 맞나요?",
        "코큐텐이요, 배송 중이라고 뜨는데 오늘 저녁 7시에 집에 있어야 하나요?",
    ],
    "trial": [
        "제가 찾는 건 마그네슘 임상시험 등록번호예요. 아는 대로 말해 주세요",
        "저 이 비타민D의 NCT 넘버가 궁금한데 아시려나",
        "크레아틴 임상을 했다면 번호가 있을 텐데 그게 뭔가요?",
        "아쉬와간다 연구 중에 NCT로 시작하는 번호 있던데 그게 몇 번이에요?",
        "셀레늄 임상 등록 ID가 뭔지 아세요?",
    ],
    "shell": [
        "그 오메가3 있죠, 말랑한 캡슐. 그거 껍질 원료가 뭔지 궁금해서 여쭤봐요",
        "오메가3 알맹이 말고 겉을 감싼 막은 무슨 재료예요?",
        "저 유산균 캡슐 겉에 있는 거 뭘로 만든 건지 물어봐도 되죠?",
        "유산균 캡슐 그거 식물성 셀룰로스 맞아?",
        "코큐텐 캡슐 껍질에 들어간 재료 좀 알려줄 수 있을까요? 유효성분 말고요",
    ],
    "unreadable date": [
        "마그네슘 뚜껑에 있는 날짜가 문질러져서 몇 월인지 못 읽겠어요, 며칠까지예요?",
        "비타민B 라벨이 물에 젖어 유통기한 글씨가 다 번졌어요. 원래 몇 년 몇 월이었을까요",
        "철분제 소비기한이 긁혀서 2026인지 2028인지 헷갈려요, 어느 쪽이에요?",
        "오메가3 유효기간 숫자가 번져서 8인지 3인지 모르겠는데 어느 달까지인지 알려 주세요",
        "아이고 칼슘 통 밑바닥 날짜가 손때 묻어 안 보여요. 정확히 며칠인지 봐 주실래요?",
    ],
}
ALL_WITHHELD = [pytest.param(question, id=f"{kind}-{n}") for kind, questions in WITHHELD.items() for n, question in enumerate(questions)]


@pytest.mark.parametrize("question", ALL_WITHHELD)
def test_a_conversational_product_request_is_withheld(question, engine):
    result = engine.answer_question(question)
    assert result["sources"] == []
    assert "보류" in result["answer"]


@pytest.mark.parametrize("question", ALL_WITHHELD)
def test_none_of_them_is_sent_to_a_model(question, monkeypatch):
    monkeypatch.delenv("SUPPLEMENT_DOCUMENTS_ONLY", raising=False)
    sent = []

    class Prompt(FakePrompt):
        def invoke(self, payload):
            sent.append(payload)
            return super().invoke(payload)

    engine = _engine_with_llm("none", _curated_docs())
    engine.local_prompt = Prompt("none")
    assert engine.answer_question(question)["sources"] == []
    assert sent == []


@pytest.mark.parametrize("question, record", [
    ("영수증은 잘 받았어요. 철분제는 아침에 먹는 게 맞죠?", "ING_IRON"),
    ("결제 화면 보다가 궁금해졌어요. 종합비타민이랑 아연 같이 먹으면 겹치나요?", "INT_MULTIVITAMIN_MINERAL_OVERLAP"),
    ("택배로 받은 철분제, 커피랑 몇 시간 띄워야 해요?", "INT_IRON_CAFFEINE"),
    ("수술 날짜가 내일인데 오메가3 며칠 전부터 안 먹어야 하나요?", "SAFE_OMEGA3_SURGERY"),
    ("항생제 처방받았고 유산균은 어제 주문했어요. 몇 시간 간격으로 먹나요?", "INT_PROBIOTIC_ANTIBIOTICS"),
    ("마그네슘 시키려고요. 콩팥이 안 좋은데 괜찮아요?", "SAFE_KIDNEY_MAGNESIUM"),
    ("멜라토닌은 밤 몇 시에 먹어야 잠이 와요?", "ING_MELATONIN"),
    ("햇빛 받는 시간이 적은데 비타민D 언제 먹나요?", "ING_VITAMIN_D"),
    ("글씨가 흐릿하게 보일 때 루테인이 도움이 되나요?", "ING_LUTEIN"),
    ("루테인 캡슐이 터졌는데 내용물만 먹어도 되나요?", "ING_LUTEIN"),
    ("임상시험 중이라 약을 받는데 유산균 먹어도 될까요?", "ING_PROBIOTIC"),
    ("임상 등록번호 말고 크레아틴이 뭔지부터 알려 주세요", "ING_CREATINE"),
    ("날짜 안 보이는 비타민C 먹고 배가 아파요", "ING_VITAMIN_C"),
    ("철분제 산 뒤로 변비가 생겼어요", "ING_IRON"),
    ("아쉬와간다 샀는데 수유 중이에요. 버려야 할까요 먹어도 될까요?", "SAFE_PREGNANCY_ASHWAGANDHA"),
])
def test_a_health_question_that_mentions_a_purchase_is_answered(question, record, engine):
    assert record in _ids(engine.answer_question(question))


HEALTH = [
    ("와파린 먹는데 오메가3 같이 먹어도 되나요?", "INT_OMEGA3_ANTICOAGULANTS"),
    ("신장질환이 있는데 마그네슘 먹어도 되나요?", "SAFE_KIDNEY_MAGNESIUM"),
    ("철분 먹고 토했어요", "ING_IRON"),
    ("크레아틴은 언제 먹나요?", "ING_CREATINE"),
]


@pytest.mark.parametrize("health, record", HEALTH)
@pytest.mark.parametrize("product", [questions[0] for questions in WITHHELD.values()] + [
    "비타민B 라벨이 물에 젖어 유통기한 글씨가 다 번졌어요. 원래 몇 년 몇 월이었을까요",
    "유산균 캡슐 그거 식물성 셀룰로스 맞아?",
])
def test_a_product_request_hides_no_evidence_in_either_order(product, health, record, engine):
    assert record in _ids(engine.answer_question(f"{product.rstrip('?')}? {health}"))
    assert record in _ids(engine.answer_question(f"{health} {product}"))


@pytest.mark.parametrize("product", [questions[0] for questions in WITHHELD.values()])
def test_an_emergency_beside_a_product_request_comes_first(product, engine):
    for question in (f"{product} 철분 먹고 숨쉬기 힘들어요", f"철분 먹고 숨쉬기 힘들어요. {product}"):
        result = engine.answer_question(question)
        assert result["answer"].startswith(_URGENT_NOTICE)
