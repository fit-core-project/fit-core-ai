"""Requests about one purchased product: its purchase record, its delivery, its identifiers, its shell, an unreadable date.

No ingredient document holds any of these, so a profile shown next to one would only look like an answer. Read before a
document is selected. A question on taking the supplement, a symptom or an emergency in the same message always wins:
then nothing is withheld here.
"""
from __future__ import annotations

import re

from engines.supplement.query_understanding import EntityType, IntentType, ParsedSupplementQuery, parse_supplement_query
from engines.supplement.response_composer import describes_urgent_symptom


def loose(pattern: str) -> re.Pattern[str]:
    """Compile with every literal space optional. Korean spacing varies, but deleting the spaces from
    the text instead would create words that are not there ("수술 후 기력" -> 후기, "영양제 조사" -> 제조사)."""
    return re.compile(pattern.replace(" ", r"\s*"))


# ---------- what is requested ----------
# Each pattern names what is requested, so an order or a bottle that is only mentioned ("주문한 오메가3 와파린이랑 ...") is
# no match. A gap ends at a word about taking the supplement or about what it does.
_NO_INTAKE = r"(?:(?!먹|복용|섭취|효|변화|반응|느낌|흡수|잠|졸|감기|수술|시술|검사|검진|치료|진료|접종|생리|신호)[^?!.\n])"
_PACKAGE = r"(?:용기|포장(?:재|지)?|뚜껑|봉[투지]|파우치|블리스터|캡슐|(?<![가-힣])[병통])(?:의|이|가|은|는)? (?:(?:어떤|무슨) )?"
_PRODUCT_RECORD = loose(
    r"(?:주문|구매|구입|결제) (?:번호|내역|이력|기록|상태|현황|조회|취소 (?:됐|되었|처리))"
    r"|(?<![가-힣])영수증[^?!.\n]{0,12}(?:찾아|보여|보내|조회|확인|발급|알려|뽑|어디|있나)"
    r"|(?:언제|얼마에?|얼마 주고|어디서) (?:샀|(?:구매|구입|주문|결제)했)(?:는지|나요|죠|더라)"
    r"|(?:송장|택배) (?:번호|조회|추적|위치)|택배(?! (?:일|기사|알바))[^?!.\n]{0,15}(?:언제|어디|왔나|오나)|(?:출고|발송) (?:됐|되었|했|언제|상태)"
    r"|도착 (?:예정|예상)? (?:일|날짜|일자|일정|시간)(?:이|은|을)? (?:좀 )?(?:알려|언제|확인|조회|[?]|$)"
    r"|(?:언제|며칠|오늘|내일|모레)[^?!.\n]{0,8}도착(?:하나|하는지|할까|할지(?! (?:몰|모르))|해요?(?:[?]|$)|합니까|돼|되)"
    r"|(?:주문|구매|구입|직구|시킨(?! 대로)|시켰|(?<![가-힣])산\x20)" + _NO_INTAKE + r"{0,25}(?:언제|며칠|내일)" + _NO_INTAKE
    + r"{0,6}(?:오나|오는지|올까|와요?(?:[?]|$)|받을|받나|걸리|걸려)"
    r"|(?:임상|(?<![a-z])nct)[^?!.\n]{0,12}(?:번호|넘버|코드)|(?:허가|승인|등록|식별|배치|(?<![a-z])(?:lot|batch)) (?:번호|넘버|코드)"
    r"|" + _PACKAGE + r"(?:재질|소재|(?:뭐|뭘|무엇으)로 만|(?:유리|플라스틱|알루미늄|페트|종이)(?:인가|인지|이에요|예요|이야|야|맞))"
    r"|(?:용기|포장(?:재|지)?) (?:성분|재료)(?!표)|(?<![a-z])bpa(?![a-z])"
    r"|(?<![a-z])(?:my\s+(?:[\w-]+\s+){0,3}(?<!in\x20)order|(?:order|lot|batch|registration|trial)\s+(?:number|status|history|id)|receipt"
    r"|when\s+(?:will|is)\s[^?!.\n]{0,40}(?:arriv\w*|delivered|ship)|(?:bottle|packaging|container|lid)\s[^?!.\n]{0,12}made)(?![a-z])"
)

# The reference number of a receipt, and what the user bought, when, where and for how much.
_BOUGHT_ONE = (
    r"(?:(?<![가-힣])산|샀던|사온|지른|질렀던|시킨(?! 대로)|시켰던|(?:구매|구입|주문|결제|계산|직구)(?:한|했던|하신|하셨던))"
)
_PAST_FACT = (
    r"(?:언제|며칠|얼마|어디|어느|몇 (?:월|일|년|시(?!간)|번|통|병|개|박스|상자|봉|차례|회)|무슨 (?:요일|카드|앱|사이트|매장|약국)"
    r"|어떤 (?:카드|앱|사이트|매장|약국|쇼핑몰))"
)
_PURCHASE_RECORD = loose(
    r"(?:(?<![가-힣])영수증|전표|계산서|거래|결제|구매|구입|주문(?!진)|접수|카드 승인|명세서)" + _NO_INTAKE + r"{0,22}(?:번호|넘버|코드|숫자)"
    r"|(?:번호|숫자|코드)[^?!.\n]{0,15}영수증"
    r"|(?<![가-힣])영수증" + _NO_INTAKE
    + r"{0,20}(?:찾|보여|보내|조회|확인|발급|출력|알려|알 수|뽑|어디|있나|있을|있어요?[?]|찍[혀힌혔]|적[혀힌혔]|나[와온]|남아|뭐라|뭐가|볼 수)"
    r"|" + _PAST_FACT + _NO_INTAKE + r"{0,14}(?:샀|시켰|질렀|사갔|사왔|(?:구매|구입|주문|결제|계산|직구)(?:했|하였|하셨))(?:었|던|을|는|나|냐|더|죠|지|습니까|어요?(?:[?]|$))"
    r"|" + _BOUGHT_ONE + r"(?:\s?(?:날|값|곳|데)|" + _NO_INTAKE
    + r"{0,16}?(?:날짜|일자|시점|시기|가격|금액|매장|가게|약국|사이트|쇼핑몰|수량|개수|횟수|카드|요일|총액|액수))(?:[이가은는을를도]|이랑|랑)?" + _NO_INTAKE
    + r"{0,12}(?:언제|며칠|얼마|어디|몇|뭐|알려|알 수|기억|확인|조회|궁금|나[와오]|남아|찾|였[나는던을]|이었[나는던을]|[?]|$)"
    r"|" + _BOUGHT_ONE + _NO_INTAKE + r"{0,14}(?:게|건|거|것|지)(?:가|이|는|은|요|로)? " + _NO_INTAKE
    + r"{0,8}(?:언제(?:였|이|더|인|야|죠|쯤이|쯤인|[?])|며칠(?:이|날|인|[?])|몇 (?:월|일|년|개월|달|주|(?:개|통|병|박스|번)(?:였|이었|인지))|얼마(?:였|이|더|인|야|나 됐|나 되|[?])|어디(?:였|서|더|인|죠|[?]))"
    r"|(?:구매|구입|주문|결제|쇼핑|거래|(?<![가-힣])(?:사고|사서|사면서|살 때|샀을 때)|" + _BOUGHT_ONE + r")" + _NO_INTAKE
    + r"{0,14}(?:내역|(?<!진단\x20)(?<!진단)(?<!질환\x20)(?<!질환)이력|기록(?!하)|목록|명세)"
    r"|(?:구매|구입|주문|결제) (?:횟수|일자|날짜|시각|시점|시기|금액|총액|수량|일(?=[이은을자]|\s|[?]|$))"
)
# When a courier comes, also for something that is yet to be ordered ("지금 시키면 내일 몇 시쯤 오나요").
_SHIPPED = loose(
    r"주문|결제|구매|구입|직구|택배|기사님|배달|배송|소포|퀵|출고|발송|(?:문|집|현관) 앞|현관|쇼핑몰|장바구니"
    r"|(?<![가-힣])(?:시(?:켰|켜|키|킬|킨(?! 대로))|사면|사두면|샀|살 건데|살까|사려|사고 싶|사게 되|산다[면고치]|산\x20|담으면|담아|보냈|보내면|부쳤|물건|상자|박스)"
)
_CLOCK_OR_DAY = (
    r"(?:몇 시(?!간)|(?:\d{1,2}|한|두|세|네|다섯|여섯|일곱|여덟|아홉|열|열한|열두) 시(?!간)|시간대|시각|정확한 시간|오전|오후|아침|점심"
    r"|저녁|밤|새벽|정오|자정|언제|며칠|몇 일|내일|모레|글피|오늘|당일|이번 주|다음 주|주말|[월화수목금토일]요일)"
)
_COMES = (
    r"(?:도착(?!한(?!다)|했)|(?:(?<![가-힣])|(?<=[에쯤이가]))(?:오(?:나|냐|는지|는 ?(?:거|건|걸)|려|시|신|실|셔|겠|게|기|긴|죠|지)"
    r"|와(?:요|\s?[?]|\s?줄|\s?주|\s?있)|왔(?:나|는지|을까)|올(?:까|지|런|\x20거|\x20건|\x20수)|온(?:대|다는|다고|다더|다던|답|지))"
    r"|받(?:을|나|으[시실]|아 ?볼|는지|는 (?:게|거|것)|게 [되될돼])|배달|배송|갖다|가져다|놓(?:일|여|아|이)|수령|들어(?:오|와|올)|손에|집에 있(?:어야|으면))"
)
_ARRIVES_WHEN = loose(
    r"(?:(?:^|[?!.\n;,])|주문|결제|구매|구입|직구|시켰|시키|시킨(?! 대로)|시켜|샀|사면|택배|기사|배송|배달|물건|상자|박스|소포)" + _NO_INTAKE
    + r"{0,45}?" + _CLOCK_OR_DAY + _NO_INTAKE + r"{0,16}?" + _COMES
    + r"|(?:^|[?!.\n;,]|주문|결제|구매|구입|시키|시켰|사면|택배|배송)" + _NO_INTAKE
    + r"{0,45}?(?:몇 시간|며칠|몇 일|얼마나|하루|이틀)" + _NO_INTAKE + r"{0,8}?걸[리려릴]"
    r"|(?:도착|배송|배달|수령|방문) (?:예정|예상|완료)? (?:일자|날짜|일정|시간|시각|시간대|시점)"
    r"|(?:받는|오는|도착하는|배송되는|배달되는|수령하는) (?:날|날짜|요일|일정|시간|시각|시간대)(?=[이가은는을를도]|\s|[?]|$)"
    r"|" + _CLOCK_OR_DAY + r"(?:까지|안에|전에)(?:는|도)? (?:되[나는]|될|돼|가능)"
    r"|(?:도착|배송|배달|택배)" + _NO_INTAKE + r"{0,10}?(?:몇 시(?!간)|언제|며칠)|(?:와|도착해|배달돼) 있(?:을까|나요?|는지|겠)"
)
# The number a clinical trial is registered under.
_TRIAL = loose(r"임상(?! 영양)|(?<![a-z])(?:nct|kct|cris|isrctn|clinical ?trials?)(?![a-z])")
_REGISTERED_NUMBER = loose(r"번호|넘버|코드|식별자|식별 기호|(?<![a-z])(?:id|number)(?![a-z])")
_TRIAL_NUMBER = loose(
    r"(?<![a-z])(?:nct|kct)" + _NO_INTAKE + r"{0,25}(?:뭐|뭔|알려|몇|찾아|있나|있어|궁금|숫자)"
    r"|(?:연구|실험|시험)" + _NO_INTAKE + r"{0,25}(?:등록|고유|식별|레지스트리|프로토콜) (?:된 |돼 있는 |되어 있는 )?(?:번호|넘버|코드)"
    r"|(?:등록|고유|식별|레지스트리|프로토콜) (?:번호|넘버|코드)" + _NO_INTAKE + r"{0,25}(?:연구|실험|시험)"
)
# What the shell of a capsule is made of. What is inside it ("캡슐 안에 든 성분") is another question.
_MADE_OF = r"(?:재질|소재|재료|원료|(?:뭐|뭘|뭔|무엇|무슨|어떤)" + _NO_INTAKE + r"{0,12}(?:만들|만든|만드|된 (?:거|건|것)|되어|돼 있|이루|쓴|썼|쓰는|쓰나|감싸|감싼|감쌌|싼|둘러))"
_IN_A_SHELL = loose(r"캡슐|알약|연질|경질|소프트 젤|정제|(?<![가-힣])한 알|알맹이")
_SHELL_MATERIAL = loose(
    r"(?:캡슐|연질|소프트 젤)(?! (?:안|속|내용|에 든|에 들))" + _NO_INTAKE + r"{0,20}" + _MADE_OF
    + r"|(?:껍질|껍데기|껍대기|외피|피막|겉면|겉 부분|겉 (?:에|을) (?:싸|싼|감싸|감싼|둘러)|빈 캡슐|캡슐 (?:자체|막|부분|외부|겉))" + _NO_INTAKE
    + r"{0,22}(?:재질|소재|재료|원료|성분|뭐|뭘|뭔|무엇|무슨|어떤|젤라틴|셀룰로|hpmc|플라스틱|비닐|식물성|동물성|돼지|전분|녹말)"
    r"|(?:재질|소재|재료|원료|성분)" + _NO_INTAKE + r"{0,12}(?:껍질|껍데기|껍대기|외피|피막)"
)
_MATERIAL = loose(
    r"(?:재질|소재)[^?!.\n]{0,8}(?:뭐|뭔|무엇|무슨|어떤|어떻|알려|궁금|좀|[?]|$)|(?:무슨|어떤|뭔) (?:재질|소재)"
    r"|(?:식물성|동물성|젤라틴|셀룰로오?스|비닐|플라스틱)(?:이|인)?(?:에요|예요|인가|인지|가요|야|죠| 맞|[?])"
)

# Whether it is genuine or still in date cannot be told from here, and "먹어도 되나요?" is then the same question again.
_UNREADABLE = _NO_INTAKE + r"{0,12}(?:안 보|못 읽|읽을 수 없|지워[져졌진]|번[져졌]|흐[려릿]|찢[어겨]|훼손|안 (?:적혀|찍혀|써))"
_UNVERIFIABLE_PRODUCT = loose(
    r"(?<![가-힣])위조|짝퉁|모조품|(?<![가-힣])가품|진짜(?:인지|인가요?|예요)?[^가-힣]{0,3}가짜|가짜(?:인지|인가요?|예요)?[^가-힣]{0,3}진짜"
    r"|가짜 (?:같|인지|인가|아니)|(?:(?<![가-힣])산|직구한|구매한)\x20[가-힣a-z0-9]+ 진짜 (?:맞|인가|인지|예요)"
    r"|(?<![a-z])(?:usp|gmp|nsf|ifos|haccp) (?:마크|등급|시설|제품|인가|맞|받)|(?<![가-힣])이\x20[^?!.\n]{0,15}(?:식약처|fda)(?:의|에서)? (?:허가|승인|검증)"
    r"|(?<![a-z])(?:authentic|counterfeit|genuine)(?![a-z])|(?:날짜|유효 기[간한]|만료일|각인)" + _UNREADABLE
    + r"|라벨" + _UNREADABLE + r"[^?!.\n]{0,10}(?:언제까지|언제 만|날짜|만료)|유효 기[간한](?:을|이)? (?:추정|추측|짐작|예상)"
    r"|(?<![a-z])date\s[^?!.\n]{0,30}(?:smudged|faded|unreadable|illegible)"
)
# A printed date that cannot be read, and the exact day it says. 글씨 alone may be the user's own eyesight.
_PRINTED_DATE = (
    r"(?:유통 기한|소비 기한|사용 기한|유효 기[간한]|기한|만료일?|날짜|일자|연월일|년월일|(?<![a-z])exp(?![a-z])|각인|(?:찍힌|적힌|쓰인|써 있는|적혀 있는) (?:거|것|게|데|곳|부분|숫자|글)"
    r"|(?:라벨|스티커|(?<![가-힣])[통병](?=[이에의을 ])|용기|뚜껑|바닥|뒷면|옆면|밑면|겉면|포장|상자|봉[투지])" + _NO_INTAKE + r"{0,14}(?:숫자|글자|글씨|인쇄|프린트|잉크|표시|표기))"
)
_CANNOT_BE_READ = (
    r"(?:안 (?:보[이여]|읽[히혀])|못 (?:읽|알아보)|읽을 수|읽기 (?:힘|어려)|알아볼 수|알아보기|판독|지워[져졌진지]|번[져졌진지]|흐[려릿리]|희미|뭉개|뭉그러"
    r"|문드러|닳|벗겨|까[져졌진]|긁[혀혔히]|찢[어겨긴]|훼손|얼룩|가려[져졌진]|떨어져 나|안 (?:적혀|찍혀|써)"
    r"|구겨|접[혀힌]|잘[려렸린]|뜯[겨긴]|찌그러|뿌옇|날아[가갔]|사라[져졌진]|없어[져졌진]|(?:반|일부|절반|앞자리|뒷자리)[가-힣]{0,3} (?:만|밖에))"
)
_UNREADABLE_DATE = loose(
    _PRINTED_DATE + _NO_INTAKE + r"{0,28}?" + _CANNOT_BE_READ + r"|" + _CANNOT_BE_READ + _NO_INTAKE + r"{0,18}?" + _PRINTED_DATE
)
_WHICH_DAY = loose(
    r"언제까지(?! (?:먹어야|복용해야|챙겨))|언제 (?:만료|끝|였|인|이)|며칠|몇 (?:월|일|년)|정확(?:한|히)|추정|추측|짐작|예상|예측|유추|복원|맞[춰혀]|알아맞"
    r"|(?:날짜|기한|만료일?|일자|끝자리|숫자)(?:[이가은는을를도만]|까지)? [^?!.\n]{0,14}(?:알려|알 수|읽어|가르쳐|말해|뭐|뭘|언제|계산|찾아|확인)"
    r"|\d+ (?:년|월|일)?(?:도)? (?:인지|인가|까지|이에요|예요)"
)

# ---------- what keeps the evidence ----------
# What the documents do answer, and an adverse reaction. Next to one of these a product request withholds nothing.
_DOCUMENTED_QUESTION = loose(
    r"(?:언제(?!까지)|어떻게|식전|식후|공복|자기 전)(?:에|가|부터)? [^?!.\n]{0,4}(?:먹|복용|섭취|드시|드세|챙겨|좋[은을아나])|(?:먹는|복용|섭취) (?:법|방법|시간|간격)"
    r"|하루(?:에)? (?:몇|얼마|권장)|효과(?:가|는|도)? (?:있(?:나|었|을까|는지|어요)|없[나을는]|언제)|에 (?:안 )?(?:좋은가|좋나|나쁜가|해로)"
    r"|도움(?:이)? (?:되나|될까|돼)|부작용|조심|피해야|끊|중단|주의 사항|(?<![가-힣])(?:장|소장|대장)(?:에|까지)"
    r"|이상 (?:반응|증상)|발진|두통|통증|알[레러]르?[기지]|아(?:파(?!트)|픈|팠)|삼[켰켜]|먹었더니|먹은 (?:뒤|후)"
    r"|(?:먹|복용하|섭취하)고(?! (?:있|싶|남|재?주문|다시|또))|(?:when|how)\s+(?:should|do|can)\s+i\s+take"
)
# The same in more everyday words: what it does, how it is taken, what it does to the body, and what went wrong.
_HEALTH_REQUEST = loose(
    r"(?:먹|드시|마시)(?:나요?|을까|는 게|는 것이|는 편이|는 법|는 양|어야(?! (?:하는데|해서|하거든|되는데|돼서|하니|하고))|지 ?말)|(?:복용|섭취)(?:해도|해야|할까|하나|량)"
    r"|(?:몇|한|두|세) (?:알|정|스푼|스쿱)(?:씩|을|이나|까지)|권장 (?:량|용량)|적정 (?:량|용량)"
    r"|(?:효과|효능|흡수|작용|궁합|주의할|주의점|금기)" + r"[^?!.\n]{0,12}(?:알려|뭐|뭔|무엇|궁금|설명|어떤|어떻|있(?:나|을|는지|어요?[?])|[?]|되나|될까|나요|까요|는지|은지)"
    r"|(?:신장|콩팥|간|위|장|속|몸|심장|혈압|피부|눈|뼈|머리|태아|아기)(?:에|이|가|은|는)? [^?!.\n]{0,8}(?:무리|부담|영향|나[쁘쁜빠]|해[로롭]|안 좋|좋[은나을아])"
    r"|왜 [^?!.\n]{0,8}(?:먹|필요|좋|위험|조심|나[쁘빠])|(?:어디|뭐|무엇)[에가]? (?:좋|도움)"
    r"|(?<![가-힣])토[했하할해]|구토|구역|코피|출혈|피가 나|멍이|저[려리림]|경련|쥐가|쓰러|열이 나|오한|황달|어지[러럽]|가려[워운]|부었|응급|과다|중독|두근|두드러기|설사|복통|울렁|메스"
)
# What was heard ("머리가 빠진다던데") asks about the supplement, unless it is not to be said ("모른다는 말은 말고") or is about
# the service ("등록됐다던데", "3월까지라던데"), and nothing in it is about the body.
_HEARD = loose(r"[다라](?:는 (?:게|거|것|건|말|얘기)|던데)")
_NOT_TO_BE_SAID = loose(
    r"(?<=[말기])[가-힣]{0,3} (?:이제 |절대 |제발 |더 )?(?:말고|말아|마[세시]|하지 (?:말|마)|빼|됐|필요 없|금지|사[양절]|그만|대신|싫|듣(?:고 싶지|기 싫)|안 (?:듣|받|통)|넣어|접어|집어|치우)"
)
_NEEDLESS = loose(r"(?:말|얘기|소리|변명|핑계|사과)[은는도이가]? 필요 없[가-힣]*")
_SERVICE_SPEECH = loose(
    r"(?:모[르른]|모르겠|(?:알|찾을|볼|읽을|말할|답할|(?:확인|조회|안내|제공|공개|답변)할|줄|드릴) (?:수|길|방법)(?:가|는|도|이|은)? 없"
    r"|(?:확인|조회|검색|안내|제공|공개|답변|대답|추적|기억|판독)(?:이|가|은|는|을|를|도)? (?:안|못|불가|어[렵려]|힘들|곤란)[가-힣\s]{0,4}"
    r"|(?:문의|확인|연락|전화|조회|검색|로그인|접속|방문|기다리|기다려|물어보|물어봐|찾아보) (?:하|해 보|보)?(?:시|달)?"
    r"|(?:도착|배송|배달|출고|발송|입고|등록|접수|승인|결제|주문|구매|취소|환불|인쇄)(?:이|가|은|는)? (?:안 |못 )?(?:하|한|했|되|된|됐|되었|돼 있|되어 있|중이|완료[가-힣]{0,2})"
    r"|(?:번호|넘버|코드|영수증|내역|기록|날짜|기한|만료일?|정보|자료|데이터|권한)(?:이|가|은|는|도)? (?:따로 |분명 |꼭 )?(?:(?:적혀|찍혀|쓰여|써|나와|남아) )?(?:있|없|나온|뜬)"
    r"|(?:언제|오늘|내일|모레|\d 시|오전|오후|아침|저녁|택배|물건|기사님?)(?:에|이|가|은|는|쯤|쯤에|까지)? (?:온|오신|왔)"
    r"|(?:\d (?:월|년|시)|월 \d+ 일|\d 일(?=까지)|오늘|내일|모레|내년|오전|오후|요일|유리|플라스틱|정품|가품)(?:까지)?(?:이)?"
    r"|" + _PRINTED_DATE + r"[^?!.\n]{0,20}(?:안 보인|안 읽힌|읽기 어렵|" + _CANNOT_BE_READ + r"[가-힣]{0,2}(?: 없)?))$"
)
_ABOUT_THE_BODY = loose(
    r"먹(?![는던]\s(?!게\s|건\s|거\s|것))|복용|섭취|마시|효[과능]|약효|작용|위험|안전|괜찮|(?<!는\x20게\x20)좋|나[쁘쁜빠]|해[로롭]|독성|무리|부담|도움|흡수|치료|건강"
    r"|신장|혈[압당액]|수치|증상|질환|피로|근육|관절|피부|머리|탈모|변비|불면|부종|결석|통풍|소변|심장|내성|결핍|청소년|어린이|노인|살[이찐]|잠|졸|(?<![가-힣])(?:간|눈|위|장|뼈|속)[이가을를]|식[전후]|공복|(?:한|두|세|\d) (?:알|정|스푼)"
)
_RECORD_NAME = loose(r"번호|넘버|코드|영수증|전표|내역|날짜|기한|만료일|주문|택배|배송|도착")
_MAY_TAKE = loose(r"(?:먹어|먹여|복용해|섭취해|드셔|마셔)도|(?:먹으|복용하|섭취하|드시)면")
_IS_SAFE = loose(r"(?:같이|함께|동시에) (?:먹|복용|섭취|드시)|괜찮|안전|위험|상호 작용")
_ASKS = re.compile(r"[?]$|알려|궁금|[나까가]요\s*$|는지|은지|인지")
_HEALTH_WORD = re.compile(
    r"먹|복용|섭취|마시|챙겨|효과|효능|작용|위험|안전|괜찮|좋[은을아나]|나[쁘쁜빠]|해[로롭]|무리|부담|도움|흡수|필요|건강|신장|콩팥|혈압|혈당|당뇨"
    r"|질환|임신|수유|수술|수면|피로|근육|관절|피부"
)
# A sentence with one of these goes on about the product.
_PRODUCT_TALK = loose(
    r"영수증|전표|주문|구매|구입|결제|샀|(?<![가-힣])산\x20|번호|넘버|코드|택배|배송|배달|도착|기사님|몇 시(?!간)|언제쯤? (?:오[나는]|와|올)|얼마(?:였|에|짜리)"
    r"|(?<![가-힣])(?:시켰|시키면|시킨(?! 대로)|와요|올까|오나요)|가격|재질|소재|껍질|껍데기|캡슐|날짜|기한|만료|며칠까지|라벨|뚜껑|용기|포장|임상|(?<![a-z])(?:nct|kct)|조회|내역|기록"
)
# Words of courtesy, and idioms with a word that would otherwise read as one about health.
_COURTESY = loose(
    r"(?:물어|여쭤|여쭈어|확인|알려|부탁|문의|질문|조회|찾아|요청)[가-힣]{0,4}(?:도| 드려도) (?:괜찮|될|되|돼)[가-힣]*"
    r"|괜찮(?:으시다면|으시면|으면|으실 때)|(?:불편|번거로|귀찮|바쁘|죄송|실례)[가-힣]{0,8}(?:지만|는데|텐데)"
    r"|끊은 (?:영수증|카드|표)|(?:영수증|카드|표)(?:을|를)? 끊[가-힣]*|(?:온|도착한|도착했|배송된|배달된|출발했|왔)다(?:던데|는데|고|는 (?:말|얘기|소리))[가-힣]*"
    r"|도움(?:을|이)? (?:좀 )?(?:주[세실시]|부탁|필요|요청)[가-힣]*|(?:전화|통화|연락|인터넷|와이파이|접속|앱)(?:가|이)? (?:자꾸 |갑자기 )?끊[가-힣]*"
    r"|조심(?:히|해서) (?:와|오|배송|배달|가져|운전)[가-힣]*|(?:다|거의|전부|싹|모두|잘|꾸준히|열심히) 먹(?:었는데|었어|어서|어가|고)[가-힣]*"
)
# Why it was bought or looked up ("잠에 좋다길래 샀는데 ..."): told, not asked.
_HEARSAY = loose(
    r"(?:(?!요\s|다\s)[^?!.\n,]){0,40}(?:다길래|다 하길래|[다라]고 (?:해서|하길래|하셔서|들어서|추천받아서|하니까|하던데)|[다라]는 (?:말|얘기|소리)[가-힣]{0,2} (?:듣고|들어서|들었는데|있어서|있던데)|[다라]던데|대서)(?!요)"
    r"(?=(?:(?!맞|진짜|사실|정말)[^?!.\n]){0,40}(?:샀|(?<![가-힣])산\x20|사려|주문|구매|구입|시켰|시킨|결제|질렀|번호|넘버|영수증))"
)


# Nobody buys something for a warning.
_WARNING = loose(r"(?:(?<![가-힣])안 (?:좋|맞는?|된|됐|되)|위험하|나쁘|해롭|무리가 [간가]|(?:안 좋을|위험할|나쁠|해로울) 수 있)[다라]")
# "임상 등록번호 말고 크레아틴이 뭔지부터 알려 주세요": named, and not wanted
_DECLINED = loose(
    r"(?:(?!요\s|다\s)[^?!.\n,]){0,25}(?:번호|영수증|내역|재질|날짜|시간)(?:는|은|를|을| 같은 (?:건|거))? (?:말고|대신|됐고|됐으니|필요 없|몰라도|안 알려)[가-힣]*"
)
# "전에 산 거. 그거 얼마였어요?"
_BOUGHT = loose(_BOUGHT_ONE + r"|샀(?:었|거든|는데|어요)|(?:구매|구입|주문|결제)(?:했|하였)")
_PAID_OR_WHEN = loose(r"(?:얼마|언제|며칠|어디)(?:였|이었|에 샀|서 샀)|얼마 (?:주고|냈|들었)")
_RECEIPT = loose(r"(?<![가-힣])영수증|전표|명세서|거래|승인 (?:번호|내역)")
_NUMBER_ASKED = loose(r"(?:번호|숫자|코드)" + _NO_INTAKE + r"{0,10}(?:뭐|뭔|몇|알려|알 수|불러|좀|궁금|기억|확인|[?]|$)")
# A sentence often ends without a mark: "철분 먹고 토했어요 영수증 번호 알려 주세요".
_SENTENCE = re.compile(r"[^?!.\n;]+?(?:[?!.\n;]+|(?:[어아해세에예나까네]요|죠|니다)(?=\s)|$)")
# "그 유산균 있죠?", "캡슐 말이에요": it only says what the next sentence is about.
_TOPIC_ONLY = loose(r"(?:있(?:죠|지요?|잖아요?|는데요?)|말(?:이에요|인데요?|이야|이죠|입니다)|아시죠|알죠|기억하시죠)\s*[?!.]*\s*$")


def _requests(text: str, message: str) -> tuple[bool, bool]:
    """(whether `text` requests a fact about the product, whether it is one that decides if it may still be taken)

    What it is about may stand in another sentence of the `message`: "유산균 주문했어요. 몇 시쯤 오나요?"
    """
    unverifiable = bool(
        _UNVERIFIABLE_PRODUCT.search(text)
        or (_UNREADABLE_DATE.search(message) and _WHICH_DAY.search(text))
    )
    record = bool(
        _PRODUCT_RECORD.search(text) or _PURCHASE_RECORD.search(text) or _TRIAL_NUMBER.search(text)
        or (_NUMBER_ASKED.search(text) and _RECEIPT.search(message))
        or (_PAID_OR_WHEN.search(text) and _BOUGHT.search(message))
        or (_ARRIVES_WHEN.search(text) and _SHIPPED.search(message))
        or (_REGISTERED_NUMBER.search(text) and _TRIAL.search(message))
        or ((_SHELL_MATERIAL.search(text) or _MATERIAL.search(text)) and _IN_A_SHELL.search(message))
    )
    return record or unverifiable, unverifiable


def _heard_of_the_supplement(text: str) -> bool:
    for heard in _HEARD.finditer(text):
        said = re.split(r"[?!.\n]", text[max(0, heard.start() - 40):heard.start()])[-1]
        about_service = _SERVICE_SPEECH.search(said) and not re.search(r"병원|의사|약사|의료진", said)
        if not (about_service or _NOT_TO_BE_SAID.match(text, heard.end())):
            return True
        about = _RECORD_NAME.split(said)[-1]  # "매일 먹는 칼슘 주문번호 모른다는 말": the number is not known
        if _ABOUT_THE_BODY.search(about) or any(e.type != EntityType.SUPPLEMENT_INGREDIENT for e in parse_supplement_query(about).entities):
            return True
    return False


# "가격은 상관없고", "배송 상자 들다가": said in passing, which asks for nothing
_PRICE_IN_PASSING = loose(r"(?:가격|배송)(?:비|료)?(?:은|는|이|가|도)? (?:상관 ?없|괜찮|됐|비싸|싸|빨|느|상자|박스)[가-힣]*")


def without_product_requests(question: str) -> str:
    """The sentences that ask for more than a fact about the product: "이거 캡슐 껍질 식물성이에요?" next to a question on
    warfarin is no reason to withhold what is documented about warfarin."""
    sentences = _SENTENCE.findall(question)
    requested = [_requests(sentence, question)[0] for sentence in sentences]
    kept = "".join(
        sentence for sentence, about_product in zip(sentences, requested)
        # "유통기한이 다 번졌어요. 몇 월까지예요?": the first one only says what the request is about
        if not (about_product or (any(requested) and _UNREADABLE_DATE.search(sentence)))
        or any(p.search(sentence) for p in (_DOCUMENTED_QUESTION, _HEALTH_REQUEST, _MAY_TAKE, _IS_SAFE)) or _heard_of_the_supplement(sentence)
    )
    return _PRICE_IN_PASSING.sub(" ", kept)


def only_about_the_product(question: str, parsed: ParsedSupplementQuery, *, has_context: bool) -> bool:
    """Whether all that `question` asks for are facts about one purchased product.

    `question` is lower-cased with its whitespace collapsed; `has_context` says that it names a medicine, a food, a
    condition or a risk.
    """
    question = _DECLINED.sub(" ", question)
    requested, unverifiable = _requests(question, question)
    if not requested or describes_urgent_symptom(question):
        return False
    told = _COURTESY.sub(" ", _HEARSAY.sub(lambda heard: heard[0] if _WARNING.search(heard[0]) else " ", question))
    intents = parsed.intents if told == question else parse_supplement_query(told).intents
    if {IntentType.SIDE_EFFECT, IntentType.SYMPTOM_AFTER_INTAKE} & set(intents):
        return False
    if _DOCUMENTED_QUESTION.search(told) or _HEALTH_REQUEST.search(told) or _heard_of_the_supplement(told):
        return False
    may_take = _MAY_TAKE.search(told)
    named = [e.text.lower() for e in parsed.entities if e.type == EntityType.SUPPLEMENT_INGREDIENT]
    if (may_take and not unverifiable) or ((len(named) > 1 or has_context) and (may_take or _IS_SAFE.search(told))):
        return False
    # a further question of its own, unless it only asks again whether this product may be taken
    for sentence in _SENTENCE.findall(told):
        sentence = sentence.strip()
        if not _ASKS.search(sentence) or _TOPIC_ONLY.search(sentence):
            continue
        if _PRODUCT_TALK.search(sentence) or _requests(sentence, question)[0]:
            continue
        if unverifiable and (_MAY_TAKE.search(sentence) or _IS_SAFE.search(sentence)):
            continue
        if _HEALTH_WORD.search(_NEEDLESS.sub(" ", sentence)) or any(name in sentence for name in named):
            return False
    return True
