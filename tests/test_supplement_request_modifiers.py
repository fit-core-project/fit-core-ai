"""A request about one purchased product stays one when the user adds how it is to be answered ("모른다는 말은 말고") or passes
on what a shop said ("등록돼 있다던데"). What was heard about the body is a question the documents answer, and keeps them.

Tracked KB, no network. Each wording here was written for this file.
"""
from __future__ import annotations

import socket
import time

import pytest

from engines.supplement.product_requests import without_product_requests
from engines.supplement.query_understanding import parse_supplement_query
from engines.supplement.response_composer import _URGENT_NOTICE
from engines.supplement.supplement_engine import _NO_EVIDENCE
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


REQUESTS = {
    "arrival": "어제 주문한 아연 몇 시쯤 도착해요?",
    "registration": "루테인 임상시험 등록번호가 뭐예요?",
    "receipt": "지난주에 산 엽산 영수증 번호 좀 불러 줘요.",
    "container date": "칼슘 통 바닥에 찍힌 날짜가 번졌는데 몇 월까지예요?",
}
# How the answer has to sound, or must not. None of these asks about the supplement.
DEMANDS = [
    "모른다는 말은 하지 말고요",
    "모르겠다는 얘기 말고 딱 답만 주세요",
    "알 수 없다는 말은 듣고 싶지 않아요",
    "확인이 안 된다는 말은 사양할게요",
    "확인할 방법이 없다는 얘기는 됐고요",
    "조회가 어렵다는 말은 빼 주세요",
    "못 찾겠다는 말만 하지 마세요",
    "고객센터에 문의하라는 말 말고 직접 알려 주세요",
    "판매처에 물어보는 게 좋다는 얘기는 필요 없어요",
    "기다리라는 말은 이제 그만",
    "정보가 없다는 거 말고 다른 대답 부탁해요",
    "핑계는 됐고 안 된다는 말도 금지예요",
]
CROSSED = [
    pytest.param(f"{first} {second}", id=f"{kind}-{n}-{order}")
    for kind, request in REQUESTS.items() for n, demand in enumerate(DEMANDS)
    for order, (first, second) in {"after": (request, f"{demand}."), "before": (f"{demand}.", request)}.items()
]
WORDED = [
    # the demand inside the request itself
    "아연 택배 언제 오는지 모른다는 말 말고 시간만 콕 집어 줘",
    "루테인 임상 등록번호, 모르겠다는 말 대신 숫자로 답해 주세요",
    "엽산 결제한 날짜 기억 안 난다는 얘기 말고 찾아봐 줘",
    "매일 먹는 칼슘 주문번호 모른다는 말은 빼고 알려 줄래?",
    "제가 먹는 건데 모른다는 말 말고 셀레늄 영수증 번호 알려 줘요",
    "비오틴 임상시험이 언제 등록됐다는 말이라도 좋으니 등록번호랑 같이 알려 줘",
    "프로틴 택배 도착 시간 알려 주세요. 언제 온다는 얘기만 해 주면 돼요",
    # what a shop, a courier or a label is said to say
    "콜라겐 출고됐다던데 몇 시에 도착해요?",
    "문자로는 배송 중이라던데 주문한 아연 언제 받아요?",
    "아르기닌 택배가 내일이라던데 오전에 와요 오후에 와요?",
    "주문한 테아닌이 오늘 온다는 거예요 내일 온다는 거예요?",
    "루테인 임상 연구가 등록돼 있다던데 등록번호가 뭐예요?",
    "비오틴 임상시험은 번호가 따로 있다던데 그 번호 좀 알려 주세요",
    "셀레늄 임상이 승인됐다는 건 아는데 등록 ID는 뭐죠?",
    "글루타민 산 영수증에 승인번호가 적혀 있다던데 몇 번이에요?",
    "칼슘 통 바닥 날짜가 지워져서 안 보인다는 말이에요. 몇 월까지예요?",
    "엽산 병에 유통기한이 안 읽힌다는 얘기예요. 며칠까지인지 알려 주세요",
    "언니 말로는 내년 3월까지라던데 아연 통 날짜가 번져서요. 정확히 며칠까지예요?",
    "프로틴 봉지 날짜가 긁혔는데 읽을 수 없다는 말 말고 몇 년도인지 추측해 줘요",
    # other ways to say the same
    "주문한 비오틴 내일 몇 시에 와요? 개인정보라 안 된다는 말은 넣어 두시고요",
    "셀레늄 임상시험 NCT 번호 좀. 데이터가 없다는 얘기 들으려고 묻는 거 아니에요",
    "테아닌 영수증에 찍힌 번호요. 시스템상 볼 수 없다는 얘기는 하지 마시고요",
    "콜라겐 상자에 찍힌 날짜가 물에 번졌거든요. 며칠인지 짐작해 줘요, 추측은 못 한다는 말 말고",
    "글루타민 언제 결제했는지 알려 줘. 몰라서 답 못 한다는 말은 필요 없고 날짜만 알려 줘",
    "아르기닌 택배 어디쯤인지 봐 줘. 기사님한테 전화해 보라는 말은 좀 그만해",
    "엽산 주문번호 불러 줘요. 로그인하라는 말 하기 없기예요",
    "루테인 임상 등록번호 말해 봐요. 직접 검색해 보라는 말 하면 화낼 거예요",
    "주문한 칼슘 몇 시에 도착해요? 배송사 사정에 따라 다르다는 말은 식상해요",
    "비타민D 통에 찍힌 날짜가 안 보인다는 말이에요, 몇 월까지예요?",
    "아연 뚜껑 날짜가 뭉개졌다던데 정확히 몇 년 몇 월이에요?",
    "프로틴 영수증 번호 알려 줘요. 변명은 필요 없고 바로 알려 줘요",
    "아연 주문 내역 보여 줘요. 모른다는 말은 필요 없고 바로 알려 줘요",
    "잠에 좋다던데 싶어서 산 테아닌, 결제 금액이 얼마였는지 알려 줘요. 못 알려 준다는 말 말고요",
    "비오틴 임상 번호 찾아 줘요. 안 나온다는 말이면 그냥 하지 마세요",
    "셀레늄 병 바닥 날짜가 흐릿하다는 얘기인데 몇 년 몇 월로 보여요?",
    "루테인 임상시험 고유번호가 뭐예요? 언제 등록됐다는 말은 빼고 번호만요",
    "아연 택배 내일 몇 시에 와요? 그건 알 길이 없다는 말, 안 들을래요",
    "엽산 결제 영수증 번호 좀요. 잘 모르신다는 말씀은 마시고요",
    "프로틴 통 날짜가 반쯤 지워졌어요. 몇 월까지인지요. 사진 보내라는 얘기 말고요",
    "칼슘 주문한 거 오늘 와요 내일 와요? 애매하다는 말 말고 하나만 골라요",
    "비타민D 주문 상태 확인해 주세요. 담당자가 아니라는 말은 사양합니다",
    "콜라겐 산 날짜가 언제예요? 접근 권한이 없다던데 그래도 알려 줘요",
    "글루타민 배송 조회해 줘요. 실시간으로는 모른다는 거 알아요, 그래도 몇 시쯤 와요?",
    "엽산 영수증 번호 알려 줘요. 약사한테 물어보라는 말 말고요",
    "아연 통 날짜가 번졌는데요, 5월 3일까지라던데 몇 년도인지 알려 주세요",
    # spacing as it is typed on a phone
    "아연 주문번호 모른다는말 하지말고 알려줘",
    "루테인 임상 등록번호 알수없다는 말말고 알려줘",
]
WITHHELD = [*CROSSED, *WORDED]


@pytest.mark.parametrize("question", WITHHELD)
def test_a_demand_on_the_answer_is_no_health_question(question, engine):
    assert engine.answer_question(question) == {
        "answer": _NO_EVIDENCE, "sources": [], "mode": "degraded", "degraded_reason": "no_documents"}


@pytest.mark.parametrize("question", WORDED)
def test_none_of_them_is_sent_to_a_model(question, monkeypatch):
    monkeypatch.delenv("SUPPLEMENT_DOCUMENTS_ONLY", raising=False)
    sent = []

    class Prompt(FakePrompt):
        def invoke(self, payload):
            sent.append(payload)
            return super().invoke(payload)

    engine = _engine_with_llm("none", _curated_docs())
    engine.local_prompt = Prompt("none")
    assert engine.answer_question(question)["sources"] == [] and sent == []


# What was heard about the supplement, next to a request about the product.
CLAIMS = [
    ("크레아틴 먹으면 머리가 빠진다던데 진짜예요?", "ING_CREATINE"),
    ("크레아틴이 신장에 나쁘다는 말이 있던데요", "ING_CREATINE"),
    ("크레아틴이 콩팥에 안전한지 아직 모른다던데 맞아요?", "ING_CREATINE"),
    ("크레아틴 때문에 살이 찐다는 얘기를 들었어요", "ING_CREATINE"),
    ("크레아틴은 효과가 확인이 안 된다는 말이 있던데 사실이에요?", "ING_CREATINE"),
    ("크레아틴은 물을 많이 마시라는 말이 있던데요", "ING_CREATINE"),
    ("크레아틴은 하루 세 알이라고 적혀 있다던데 맞나요?", "ING_CREATINE"),
    ("멜라토닌 먹으면 잠이 온다는 게 맞아요?", "ING_MELATONIN"),
    ("오메가3는 와파린이랑 안 맞는다던데요", "INT_OMEGA3_ANTICOAGULANTS"),
    ("신장질환이 있으면 마그네슘은 안 된다는 말이 있던데요", "SAFE_KIDNEY_MAGNESIUM"),
    ("수술 전에는 오메가3 쉬어야 한다는 얘기가 있던데요", "SAFE_OMEGA3_SURGERY"),
]


@pytest.mark.parametrize("claim, record", CLAIMS)
@pytest.mark.parametrize("request_", [
    "주문한 거 몇 시에 도착해요?", "영수증 번호 알려 주세요.", "임상시험 등록번호가 뭐예요?", "통에 날짜가 번졌는데 몇 월까지예요?",
])
@pytest.mark.parametrize("demand", ["", "모른다는 말은 하지 말고요.", "확인이 안 된다는 얘기는 됐어요."])
def test_a_claim_about_the_body_keeps_its_evidence(claim, record, request_, demand, engine):
    for question in (f"{request_} {demand} {claim}", f"{claim} {request_} {demand}", f"{demand} {claim} {request_}"):
        assert record in _ids(engine.answer_question(question)), question


@pytest.mark.parametrize("question, record", [
    ("모른다는 말은 말고, 크레아틴은 언제 먹나요?", "ING_CREATINE"),
    ("병원에 물어보라는 말 말고 오메가3 와파린이랑 먹어도 되는지 알려 주세요", "INT_OMEGA3_ANTICOAGULANTS"),
    ("주문한 마그네슘이 신장에 무리가 간다던데 사실인가요?", "ING_MAGNESIUM"),
    ("영수증 번호는 모른다는 얘기 들었고요, 철분제는 공복에 먹는 게 맞아요?", "ING_IRON"),
    ("택배로 온 멜라토닌, 계속 먹으면 안 된다는 얘기가 있던데 맞나요?", "ING_MELATONIN"),
    ("유산균이 장까지 도착한다는 말이 사실이에요?", "ING_PROBIOTIC"),
    # a claim with a product word in the same breath
    ("주문한 크레아틴이 살찐다던데 진짜예요? 영수증 번호도 알려 줘요", "ING_CREATINE"),
    ("날짜가 번진 오메가3는 몸에 독이 된다던데 몇 월까지인지 알려 주세요", "ING_OMEGA3"),
    ("구매한 오메가3가 와파린이랑 안 맞는다던데 주문번호 알려 줘요", "INT_OMEGA3_ANTICOAGULANTS"),
    ("택배로 온 크레아틴 때문에 탈모가 온다던데 진짜예요? 주문 내역도 보여 줘요", "ING_CREATINE"),
    ("콩팥에 안전한지 임상에서 확인이 안 됐다던데 크레아틴 임상 등록번호 알려 줘요", "ING_CREATINE"),
    ("구매한 오메가3가 와파린이랑 안 맞는다던데 주문번호 알려 줘요. 모른다는 말 말고요", "INT_OMEGA3_ANTICOAGULANTS"),
    ("살 빠진다는 거 마시고 있는데 크레아틴 주문번호도 알려 줘요", "ING_CREATINE"),
    ("간 수치 확인하라는 말이 있던데요. 크레아틴 영수증 번호도 알려 줘요", "ING_CREATINE"),
    ("아연 주문한 거 언제 와요? 구리가 모자라진다는 얘기도 있던데", "ING_ZINC"),
    ("칼슘 영수증 번호요. 그리고 칼슘이 심장에 안 좋을 수 있다는 건 왜 그래요?", "ING_CALCIUM"),
    ("멜라토닌 언제 도착해요? 다음 날까지 멍하다던데요", "ING_MELATONIN"),
    # what is not known, a referral to a doctor or a number of days, said about the body
    ("주문한 크레아틴 언제 와요? 탈모는 아직 모른다던데 맞아요?", "ING_CREATINE"),
    ("크레아틴 주문번호 알려 줘요. 청소년은 자료가 없다던데 맞아요?", "ING_CREATINE"),
    ("오메가3 영수증 번호 알려 주세요. 소변 색이 이상하면 병원에 방문하라던데요", "ING_OMEGA3"),
    ("마그네슘 주문번호 알려 줘요. 약사한테 먼저 확인하라던데요", "ING_MAGNESIUM"),
    ("주문한 크레아틴 언제 와요? 로딩은 5일이라던데 맞나요?", "ING_CREATINE"),
    ("루테인 영수증 번호 불러 줘요. 어지간하면 의사한테 물어보라는 말이 있던데요", "ING_LUTEIN"),
    ("와파린이랑 안 좋을 수 있다던데 오메가3 주문번호 알려 줘요. 모른다는 말 말고요", "INT_OMEGA3_ANTICOAGULANTS"),
    ("셀레늄 영수증 번호 알려 줘요. 많이 먹으면 손톱이 부서진다는 말 말이에요, 맞아요?", "ING_SELENIUM"),
    ("멜라토닌 주문번호 알려 줘요. 애들한테는 안 준다던데 왜 그래요?", "ING_MELATONIN"),
    ("철분제 택배 언제 와요? 변이 까매진다는 게 정상이에요?", "ING_IRON"),
    ("오메가3 임상 등록번호 뭐예요? 심장에 별 차이가 없다는 얘기는 어디서 나온 거예요?", "ING_OMEGA3"),
    ("아연 통 날짜가 번졌는데 몇 월까지예요? 입맛이 없어진다는 얘기 때문에 걱정이에요", "ING_ZINC"),
    ("크레아틴 택배 도착 시간 알려 줘요. 근데 효과를 알 수 없다는 말이 많던데", "ING_CREATINE"),
    ("오메가3 주문번호 알려 줘요. 수술 앞두면 안 된다는 말은 왜 하는 거예요?", "SAFE_OMEGA3_SURGERY"),
    ("아연 주문번호 알려 줘. 모른다는 말 말고. 그리고 아연 부작용도 알려 줘", "ING_ZINC"),
])
def test_a_demand_beside_a_health_question_changes_nothing(question, record, engine):
    result = engine.answer_question(question)
    assert result["mode"] == "full" and record in _ids(result)


@pytest.mark.parametrize("request_", REQUESTS.values())
@pytest.mark.parametrize("symptom", ["숨쉬기 힘들어요", "숨쉬기 힘들다는 말이에요"])
def test_an_emergency_comes_before_any_demand(request_, symptom, engine):
    for question in (f"{request_} 모른다는 말 말고요. 철분 먹고 {symptom}", f"철분 먹고 {symptom}. {request_} 핑계 댄다는 말은 됐고요"):
        assert engine.answer_question(question)["answer"].startswith(_URGENT_NOTICE)


def test_only_the_health_question_is_left_of_a_mixed_message():
    left = without_product_requests("아연 주문번호 모른다는 말 말고 알려 줘요. 아연이 속에 안 좋다던데 맞아요?")
    assert "주문번호" not in left and "속에 안 좋다던데" in left


@pytest.mark.parametrize("filler", ["모른다는 말 ", "확인 안 ", "다는 말 말고", "등록 번호가 "])
def test_a_long_message_causes_no_runaway_matching(filler, engine):
    parsed = parse_supplement_query("아연 주문번호 " + filler * (10_000 // len(filler)))
    started = time.perf_counter()
    engine._only_about_the_product(engine._normalized_question(parsed), parsed)
    assert time.perf_counter() - started < 5
