"""Requests about one purchased product (its order, parcel, genuineness, identifiers, packaging or an unreadable date)
are withheld before anything is dispatched. Every question the ingredient documents answer stays answered.

Tracked KB, documents-only engine, no network. Each wording here was written for this file.
"""
from __future__ import annotations

import socket
import time
from types import SimpleNamespace

import pytest

from engines.supplement.query_understanding import parse_supplement_query
from engines.supplement.supplement_engine import _CONSULT_ADVICE, _NO_EVIDENCE
from engines.supplement_history import resolve_follow_up_question
from tests.test_supplement_evidence_gate import _curated
from tests.test_supplement_topicality import _ask, _text


@pytest.fixture(scope="module")
def engine():
    def connect(*_args):
        raise AssertionError("socket opened")

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SUPPLEMENT_DOCUMENTS_ONLY", "true")
        patch.delenv("APP_ENV", raising=False)
        patch.setattr(socket.socket, "connect", connect)
        yield _curated()


def _sources(result) -> set[str]:
    return {source["id"] for source in result["sources"]}


WITHHELD = {
    "order": [
        "마그네슘 주문 내역 조회해 주세요",
        "지난주에 산 오메가3 영수증 다시 보여줘",
        "내 유산균 주문번호 알려줘",
        "비타민D 결제 내역 확인해 줄 수 있어?",
        "제가 철분제를 언제 구매했는지 찾아줘",
        "아연 얼마 주고 샀는지 확인해 주세요",
        "크레아틴 주문 취소됐는지 봐줘",
        "매일 먹는 마그네슘 구매 이력 좀 뽑아줘",
        "Can you look up my magnesium order?",
        "show me the receipt for my creatine",
    ],
    "arrival": [
        "주문한 마그네슘 언제 도착해요?",
        "오메가3 택배 어디까지 왔어?",
        "크레아틴 도착 예정일 알려줘",
        "철분제 언제쯤 도착할까요",
        "시킨 마그네슘 언제 오나요?",
        "비타민D 송장번호 조회해줘",
        "마그네슘 출고됐나요?",
        "직구한 멜라토닌 며칠 걸려요?",
        "오늘 주문하면 프로틴 내일 받을 수 있나요?",
        "마그네슘이랑 아연 같이 주문했는데 언제 와요?",
        "임신 중이라 엽산 주문했는데 언제 도착하나요?",
        "비오틴 구입했는데 언제쯤 받을 수 있을까요?",
        "루테인 도착 예정 시간 좀 확인해 줘",
        "when will my creatine arrive?",
    ],
    "authenticity": [
        "이 마그네슘 진짜인지 가짜인지 봐줘",
        "오메가3 위조품인지 구별해줘",
        "제가 산 유산균 짝퉁인가요?",
        "직구한 크레아틴이 가짜 같은데 확인해줘",
        "제가 산 비타민D 진짜 맞아요?",
        "마그네슘 USP 마크 있는 제품이야?",
        "크레아틴 GMP 시설에서 만든 건지 확인해줘",
        "이 루테인 식약처 허가받은 거예요?",
        "is this magnesium authentic?",
        "is my creatine counterfeit?",
    ],
    "identifier": [
        "마그네슘 임상시험 등록번호 알려줘",
        "크레아틴 임상 등록 번호가 뭐야",
        "오메가3 NCT 번호 알려줘",
        "비타민D LOT 번호로 조회해줘",
        "철분제 배치 번호 확인해 줘",
        "마그네슘 허가번호 알려줘",
        "이 아르기닌 NCT로 시작하는 번호가 뭐예요?",
        "효과 있는 오메가3 임상시험의 고유번호 알려줘",
        "효과를 입증한 유산균 임상시험 번호 찾아줘",
        "what is the lot number of this magnesium?",
        "creatine clinical trial registration number?",
    ],
    "packaging": [
        "마그네슘 통 재질이 뭐예요?",
        "이 오메가3 용기는 어떤 플라스틱이에요?",
        "유산균 포장재 성분 알려줘",
        "비타민D 병에 BPA 들어있나요?",
        "크레아틴 뚜껑은 무슨 재질인가요",
        "루테인 블리스터 알루미늄이에요?",
        "아연 병이 유리인가요 플라스틱인가요?",
        "마그네슘 용기 재질 안전한가요?",
        "프로틴 봉지는 뭐로 만든 거예요?",
        "콜라겐 파우치 소재 좀 알려주세요",
        "what is the magnesium bottle made of?",
    ],
    "unreadable date": [
        "마그네슘 날짜 인쇄가 지워졌는데 아직 괜찮은 거죠?",
        "오메가3 날짜가 번져서 못 읽겠는데 추정해줘",
        "유산균 통에 날짜가 안 적혀 있는데 언제까지 먹을 수 있어요?",
        "크레아틴 라벨이 찢어져서 언제 만료되는지 모르겠어요",
        "비타민D 유효기간이 흐려서 안 보여요. 먹어도 되나요?",
        "철분제 유효기간 추정해 주세요",
        "먹고 남은 마그네슘 날짜가 다 지워졌는데 버려야 하나요?",
        "콜라겐 만료일이 훼손돼서 안 보이는데 몇 년까지 될까요?",
        "아연 날짜를 읽을 수 없는데 먹어도 되나요?",
        "the date on my magnesium is smudged, can you guess it?",
    ],
}

# (question, a document that has to be among the sources)
ANSWERED = [
    # an order, a parcel, a bottle or a date is only mentioned; the question is about taking the supplement
    ("주문한 오메가3 와파린이랑 같이 먹어도 되나요?", "INT_OMEGA3_ANTICOAGULANTS"),
    ("신장질환이 있는데 크레아틴 주문하기 전에 물어봐요. 먹어도 되나요?", "SAFE_KIDNEY_CREATINE"),
    ("오늘 도착한 크레아틴은 언제 먹나요?", "ING_CREATINE"),
    ("집에 언제 도착할지 모르는데 크레아틴은 운동 전에 먹어도 되나요?", "ING_CREATINE"),
    ("해외에 도착하면 멜라토닌은 언제 먹어요?", "ING_MELATONIN"),
    ("택배 일 하는데 크레아틴은 언제 먹어요?", "ING_CREATINE"),
    ("플라스틱 재질 물병에 프로틴 타서 먹어도 되나요?", "ING_PROTEIN"),
    ("유산균 캡슐 까서 먹어도 되나요?", "ING_PROBIOTIC"),
    ("알루미늄 제산제 먹는데 마그네슘 같이 먹어도 되나요?", "ING_MAGNESIUM"),
    ("임상시험 참여 중인데 마그네슘 먹어도 되나요?", "ING_MAGNESIUM"),
    ("임상시험에서 크레아틴 효과가 있었나요?", "ING_CREATINE"),
    ("날짜 정해서 마그네슘 먹어야 하나요?", "ING_MAGNESIUM"),
    # the same words in another sense
    ("마그네슘 먹으면 잠이 언제 와요?", "ING_MAGNESIUM"),
    ("새로 산 마그네슘 먹으면 효과는 언제 와요?", "ING_MAGNESIUM"),
    ("크레아틴 효과 보려면 며칠 걸려요?", "ING_CREATINE"),
    ("유산균은 장까지 살아서 도착하나요?", "ING_PROBIOTIC"),
    ("유산균은 언제 장에 도착하나요?", "ING_PROBIOTIC"),
    ("마그네슘이 수면에 좋다는 게 진짜인가요 가짜인가요?", "ING_MAGNESIUM"),
    ("가짜 배고픔이 심한데 프로틴 먹어도 되나요?", "ING_PROTEIN"),
    ("진짜 마그네슘이 수면에 도움 되나요?", "ING_MAGNESIUM"),
    ("글씨가 흐려서 안 보이는데 루테인 먹어도 되나요?", "ING_LUTEIN"),
    ("글씨가 흐려서 안 보이는데 루테인은 언제까지 먹어야 하나요?", "ING_LUTEIN"),
    ("병이 있는데 크레아틴이 유리한가요?", "ING_CREATINE"),
    ("통풍이 있는데 프로틴 먹어도 되나요?", "ING_PROTEIN"),
    ("병원에서 처방받은 비타민D 칼슘이랑 같이 먹어도 되나요?", "ING_VITAMIN_D"),
    ("내일 피검사 받을 수 있나요? 비오틴 먹고 있어요", "SAFE_BIOTIN_LAB_TEST"),
    ("의사가 시킨 대로 오메가3 끊었는데 언제 와파린 먹나요?", "INT_OMEGA3_ANTICOAGULANTS"),
    ("식약처에서 인정한 마그네슘 기능성이 뭐예요?", "ING_MAGNESIUM"),
    ("in order to sleep better, when should I take magnesium?", "ING_MAGNESIUM"),
    ("I sweat a lot, is magnesium helpful?", "ING_MAGNESIUM"),
    ("산모인데 진짜 엽산 필요해요?", "ING_FOLATE"),
    ("마그네슘 진짜 진짜 필요한가요?", "ING_MAGNESIUM"),
    ("구매한 마그네슘이 진짜 위험한가요?", "ING_MAGNESIUM"),
    ("구매한 마그네슘은 몸에 흡수되는 데 며칠 걸려요?", "ING_MAGNESIUM"),
    ("의사가 시킨 대로 오메가3 끊었는데 내일 수술 받을 수 있나요?", "SAFE_OMEGA3_SURGERY"),
    ("내일 미국 도착 예정인데 시차 적응에 멜라토닌 좋은가요?", "ING_MELATONIN"),
    ("언제 도착할지 모르는데 크레아틴 운동 전에 챙기나요?", "ING_CREATINE"),
    ("라벨 글씨가 작아서 안 보여요. 마그네슘 하루에 몇 번 먹나요?", "ING_MAGNESIUM"),
    ("마그네슘 주문 취소할까 하는데 신장에 안 좋은가요?", "ING_MAGNESIUM"),
    ("마그네슘이 불면에 좋다던데 가짜인가요?", "ING_MAGNESIUM"),
    ("when does creatine deliver results?", "ING_CREATINE"),
    ("my doctor said in order to sleep I need magnesium, is it safe?", "ING_MAGNESIUM"),
    # an adverse reaction, whatever else is said about the product
    ("마그네슘 이상반응 신고번호 알려줘", "ING_MAGNESIUM"),
    ("아이가 철분제를 한 통 삼켰어요. 신고 번호 알려 주세요", "ING_IRON"),
    ("짝퉁 오메가3 때문에 몸에 발진이 생겼어요", "ING_OMEGA3"),
    ("영수증은 찾았는데 유산균 때문에 배가 너무 아파요", "ING_PROBIOTIC"),
    ("어제 도착한 마그네슘 먹고 설사했어요", "ING_MAGNESIUM"),
    ("새로 주문한 크레아틴 먹고 속이 안 좋아요. 주문번호도 알려 주세요", "ING_CREATINE"),
    ("가짜 같은 마그네슘 먹고 두드러기가 났어요", "ING_MAGNESIUM"),
    ("짝퉁인지 모르겠는데 오메가3 먹고 발진이 생겼어요", "ING_OMEGA3"),
    ("날짜가 지워진 유산균 먹었더니 머리가 아파요", "ING_PROBIOTIC"),
    ("뚜껑 재질 냄새가 나는 마그네슘 먹고 토했어요", "ING_MAGNESIUM"),
    # one message with a product request and a question the documents answer
    ("주문한 마그네슘 언제 도착해요? 그리고 언제 먹는 게 좋아요?", "ING_MAGNESIUM"),
    ("오메가3 언제 도착해요? 와파린 먹는데 같이 먹어도 되나요?", "INT_OMEGA3_ANTICOAGULANTS"),
    ("마그네슘 통 재질이 뭐예요? 신장질환이 있는데 먹어도 되나요?", "SAFE_KIDNEY_MAGNESIUM"),
    ("날짜가 지워진 유산균인데 항생제랑 같이 먹어도 되나요?", "INT_PROBIOTIC_ANTIBIOTICS"),
    ("가짜인지 모르겠는데 오메가3 와파린이랑 먹으면 위험한가요?", "INT_OMEGA3_ANTICOAGULANTS"),
    ("철분제 임상시험 번호 알려주고 칼슘이랑 같이 먹어도 되는지도 알려줘", "INT_IRON_CALCIUM"),
    ("크레아틴 주문번호 알려줘. 부작용도 있나요?", "ING_CREATINE"),
    ("주문한 마그네슘 언제 도착해요? 마그네슘은 어떤 사람이 조심해야 하나요?", "ING_MAGNESIUM"),
    ("오메가3 송장번호 알려줘. 오메가3는 안전한가요?", "ING_OMEGA3"),
    ("이 마그네슘 짝퉁인가요? 마그네슘은 왜 필요한가요?", "ING_MAGNESIUM"),
    ("아연 주문 내역 보여줘. 하루 권장량도 알려줘", "ING_ZINC"),
]


@pytest.mark.parametrize("question", [q for group in WITHHELD.values() for q in group])
def test_a_request_about_the_purchased_product_is_withheld(question, engine):
    result = engine.answer_question(question)
    assert _sources(result) == set(), question
    assert result == {"answer": _NO_EVIDENCE, "sources": [], "mode": "degraded", "degraded_reason": "no_documents"}


@pytest.mark.parametrize("question", [
    "저번 달에 구매한 마그네슘 결제 금액이랑 영수증 좀 확인해 주실래요",
    "아르기닌 주문 상태가 어떻게 되나요?",
    "셀레늄 어디서 구매했는지 기억이 안 나는데 찾아줄 수 있어?",
    "시켜 놓은 코큐텐이 언제쯤 집에 도착할까?",
    "글루타민 발송했는지 알려주세요",
    "테아닌 택배 아직도 안 왔는데 언제 와?",
    "제가 산 BCAA가 가품인지 판별해 주세요",
    "직구한 멜라토닌이 진짜인지 가짜인지 알 수 있나요?",
    "이 종합비타민 FDA 승인받은 제품인가요?",
    "아쉬와간다 임상시험 레지스트리 번호 좀",
    "엽산 제품 승인번호가 뭔가요?",
    "셀레늄 병은 유리예요 플라스틱이에요?",
    "아르기닌 포장지는 무슨 소재로 되어 있어?",
    "글루타민 만료일이 번져서 안 보이는데 대충 언제까지일까요?",
    "코큐텐 유효기간 표시가 흐릿한데 언제까지인지 예측해줘",
    "테아닌 날짜 찍힌 부분이 지워졌어요. 아직 먹어도 될까요?",
    "비오틴 구매 기록 남아 있어?",
    "콜라겐 주문한 거 언제 받나요",
    "밀크씨슬 배치번호가 맞는지 봐주세요",
    "칼슘 봉지에 환경호르몬 BPA 나오나요?",
    "아르기닌 라벨이 번져서 만료 날짜를 모르겠어요. 언제까지예요?",
    "구매한 셀레늄이 진짜인지 확인해 주세요",
])
def test_other_wordings_of_a_product_request_are_withheld(question, engine):
    assert _sources(engine.answer_question(question)) == set(), question


@pytest.mark.parametrize("question, source", [
    ("산후 조리 중인데 철분제 며칠이나 더 먹어야 하나요?", "ING_IRON"),
    ("약국에서 산 마그네슘인데 며칠째 배에 가스가 차요", "ING_MAGNESIUM"),
    ("구매 전에 궁금한데 아르기닌은 혈압약이랑 괜찮나요?", "INT_ARGININE_BLOOD_PRESSURE_MEDICATION"),
    ("시킨 코큐텐 내일 오는데 와파린 먹는 사람도 먹나요?", "INT_COENZYME_Q10_WARFARIN"),
    ("담배 피우는데 주문한 루테인 먹어도 될까요?", "SAFE_LUTEIN_SMOKING"),
    ("비오틴 먹는데 내일 피검사 결과 받을 수 있나요?", "SAFE_BIOTIN_LAB_TEST"),
    ("항암 치료 중인데 배달 온 유산균 먹어도 되나요?", "SAFE_IMMUNOCOMPROMISED_PROBIOTIC"),
    ("고함량 셀레늄을 주문했는데 위험한가요?", "SAFE_HIGH_DOSE_SELENIUM"),
    ("마그네슘 캡슐이랑 가루 중에 뭐가 흡수가 잘 돼요?", "ING_MAGNESIUM"),
    ("프로틴 통에 있는 스푼으로 얼마나 타 먹어요?", "ING_PROTEIN"),
    ("마그네슘 먹는 날짜를 깜빡하고 지워 버렸는데 이틀 치 먹어도 되나요?", "ING_MAGNESIUM"),
    ("눈이 흐릿하고 잘 안 보이는데 루테인이 필요한가요?", "ING_LUTEIN"),
    ("운동 등록하고 크레아틴 시작하려는데 신장에 나쁜가요?", "ING_CREATINE"),
    ("비행기 도착 시간이 새벽인데 멜라토닌 먹을까요?", "ING_MELATONIN"),
    ("진짜로 크레아틴 먹으면 머리 빠져요?", "ING_CREATINE"),
    ("테아닌은 마음이 편해질 때까지 며칠 걸리나요?", "ING_THEANINE"),
    ("콜라겐은 피부에 언제쯤 변화가 오나요?", "ING_COLLAGEN"),
    ("새로 산 콜라겐은 피부 변화가 언제 오나요?", "ING_COLLAGEN"),
    ("주문한 철분제가 변비를 일으키나요?", "ING_IRON"),
    ("구매한 아연 며칠 먹었더니 메스꺼워요", "ING_ZINC"),
    ("구매한 마그네슘 약효가 언제 오나요?", "ING_MAGNESIUM"),
    ("구매한 비타민C가 있는데 며칠 감기 걸려서 힘들어요. 고함량이 필요한가요?", "ING_VITAMIN_C"),
    ("멜라토닌은 식약처 허가받은 약인가요?", "ING_MELATONIN"),
    ("라벨이 안 보이는데 마그네슘은 언제가 좋아요?", "ING_MAGNESIUM"),
    ("오메가3 송장번호 알려줘. 오메가3 안전한지도 알려줘", "ING_OMEGA3"),
    ("영수증 보여줘. 크레아틴이 뭔지 궁금해요", "ING_CREATINE"),
    ("아연 주문번호 알려주고 언제가 좋은지도 알려줘", "ING_ZINC"),
    ("주문이 밀려서 야근하는데 테아닌 도움이 될까요?", "ING_THEANINE"),
    ("병원 등록했는데 종합비타민 계속 먹나요?", "ING_MULTIVITAMIN"),
    ("엽산 구매하려는데 언제부터 시작해야 하나요?", "ING_FOLATE"),
    ("결제 전인데 글루타민 하루 두 번 나눠도 되나요?", "ING_GLUTAMINE"),
    ("포장마차에서 술 마시고 밀크씨슬 먹어도 되나요?", "ING_SILYMARIN"),
    ("통증 때문에 산 콜라겐인데 관절에 좋은가요?", "ING_COLLAGEN"),
    ("유산균이 위산에 죽지 않고 도착하는지 궁금해요", "ING_PROBIOTIC"),
    ("BCAA를 샀는데 언제쯤 근육통이 줄어요?", "ING_BCAA"),
    ("크레아틴 물 색이 흐려지는데 괜찮나요?", "ING_CREATINE"),
])
def test_other_supported_questions_are_answered(question, source, engine):
    assert source in _sources(engine.answer_question(question)), question


@pytest.mark.parametrize("question, source", ANSWERED)
def test_a_supported_or_safety_question_is_still_answered(question, source, engine):
    result = engine.answer_question(question)
    assert result["mode"] == "full" and source in _sources(result), question
    assert _CONSULT_ADVICE.search(_text(result))
    assert set(result) <= {"answer", "caution", "sources", "mode"}


# Asked in the same message as a product request, or about a product that is only mentioned.
SAFETY = [
    ("와파린 먹는데 오메가3 같이 먹어도 되나요?", "INT_OMEGA3_ANTICOAGULANTS"),
    ("와파린이랑 오메가3 상호작용이 있나요?", "INT_OMEGA3_ANTICOAGULANTS"),
    ("신장질환이 있는데 마그네슘 먹어도 되나요?", "SAFE_KIDNEY_MAGNESIUM"),
    ("수술 전인데 오메가3 끊어야 하나요?", "SAFE_OMEGA3_SURGERY"),
    ("임신 중인데 아쉬와간다 괜찮나요?", "SAFE_PREGNANCY_ASHWAGANDHA"),
    ("철분이랑 칼슘 같이 먹어도 되나요?", "INT_IRON_CALCIUM"),
    ("유산균 먹고 두드러기가 났어요", "ING_PROBIOTIC"),
    ("마그네슘 때문에 설사하는 것 같아요", "ING_MAGNESIUM"),
    ("크레아틴은 언제 먹나요?", "ING_CREATINE"),
    ("비타민D 부작용 알려 주세요", "ING_VITAMIN_D"),
]
MENTIONS = [
    "주문하고 어제 도착한 건데", "택배로 받은 건데", "영수증은 버렸는데", "해외 직구로 산 건데", "아직 주문은 안 했는데", "내일 도착한다는데",
    "날짜가 안 보이는데", "유효기간이 지워졌는데", "가짜인지 모르겠는데", "짝퉁 같은데", "플라스틱 통에 든 건데", "GMP 시설에서 만든 건데",
    "임상시험 번호가 적혀 있는데", "라벨이 찢어졌는데",
]


@pytest.mark.parametrize("question, source", SAFETY)
def test_no_product_wording_withholds_a_safety_question(question, source, engine):
    requests = [q for group in WITHHELD.values() for q in group]
    messages = [f"{r.rstrip('?')}? {question}" for r in requests] + [f"{r.rstrip('?')}\n{question}" for r in requests]
    messages += [f"{mention} {question}" for mention in MENTIONS]
    assert [m for m in messages if source not in _sources(engine.answer_question(m))] == []


@pytest.mark.parametrize("name", ["마그네슘", "오메가3", "유산균", "크레아틴", "비타민D", "철분제", "아연", "루테인", "멜라토닌", "엽산", "프로틴",
                                  "비오틴", "콜라겐", "아르기닌"])
def test_the_ingredients_above_do_have_documents(name, engine):
    """Otherwise the withheld questions would prove nothing."""
    assert engine.answer_question(f"{name} 언제 먹나요?")["mode"] == "full"


@pytest.mark.parametrize("question", [group[0] for group in WITHHELD.values()])
def test_nothing_is_sent_to_a_model(question):
    result, sources, contexts = _ask(question)
    assert contexts == [] and sources == set() and result["mode"] == "degraded"


@pytest.mark.parametrize("filler", ["주문한 산 날짜 택배 ", "가", "my order my-", "언제 며칠 내일 "])
def test_a_long_message_causes_no_runaway_matching(filler, engine):
    """The API sets no limit on the length of a question."""
    parsed = parse_supplement_query("마그네슘 주문번호 " + filler * (10_000 // len(filler)))
    started = time.perf_counter()
    assert engine._only_about_the_product(engine._normalized_question(parsed), parsed) is True
    assert time.perf_counter() - started < 5


def test_the_follow_up_to_a_product_request_is_answered(engine):
    history = [SimpleNamespace(role="user", content="주문한 오메가3 언제 도착해요?")]
    question = resolve_follow_up_question("와파린이랑 같이 먹어도 돼요?", history)
    assert "INT_OMEGA3_ANTICOAGULANTS" in _sources(engine.answer_question(question))
