"""Whose portion a written count is, said in the words `diet_parser` already reads.

The parser divides "둘이서 피자 1판 나눠 먹었어" and keeps "나는 3조각" and "1캔씩" whole. People also write "남편이랑 피자
1판 나눠", "3조각은 내가 먹었어" or "콜라 4캔" for a table of four. This module only restates such a log. It never
touches an amount, so amount and nutrition still change once and together, by the parser's own rules.
What it cannot place ("친구들이랑", three cans for two people) stays as it was written.
Without an LLM it also keeps a dish that is named again ("아니 콜라는 내 거였어") from being listed twice, and tells the
items of the regex parse which meal they belong to and which of them were eaten alone (`keep_meals_apart`).
"""
from __future__ import annotations

import re
from functools import lru_cache
from itertools import accumulate
from types import SimpleNamespace

_WITH = r"(?:이랑|랑|하고|과|와)"
_PERSON = (r"(?:(?:내|제|우리)\s*)?(?:(?:여자|남자|회사|직장)\s*)?"
           r"(?:와이프|아내|남편|친구|동생|언니|오빠|누나|형|엄마|아빠|애인|여친|남친|동료|아들|딸)")
_LEFT_OVER_RE = re.compile(r"남[기긴겼김]|버[리림렸]")
# to whom and how something was given away; any name will do in front of 한테
_ANYBODY, _TO = r"(?!우리|저희|자신|본인|누구)[가-힣]{2,4}?", r"(?:한테|에게|께(?!서))"
_GAVE = r"(?:(?:나눠|갖다|가져다|덜어|떼어)\s*)?(?:(?:줬|드렸)[가-힣]*|(?:(?:주|드리)고|줌|드림)(?![가-힣])(?!\s*싶))"


@lru_cache(maxsize=1)
def _parser():
    """diet_parser and the patterns made of its own ones. Imported late: diet_parser imports this module. The list of
    units is slow to compile, so it is only in these patterns and never in one made for the foods of a log."""
    from engines.quicklog import diet_parser as dp

    qty, people = dp._QTY_PLAIN, rf"{dp._PEOPLE_WORD}(?:랑)?"
    company = rf"(?:엄마\s*아빠|아빠\s*엄마|{_PERSON})"
    again_tail = r"(?P<tail>(?:였|었|야|에요|예요)[가-힣]*|\s*(?:(?:같이|함께|나눠)\s*)?(?:먹(?:었|음)|마셨|마심)[가-힣]*)?"
    marker = rf"(?:{dp._RETRACTION}){dp._SPOKEN_SEP}"
    ate = (r"(?:먹(?:었|음|고(?!\s*싶))|마(?:셨|심|시고(?!\s*싶))"
           r"|(?:먹은|마신)\s*(?:거|것)(?:였|이었|이?야|이?에요|예요|이?고|임))[가-힣]*")
    all_of_it, shared = r"(?:다|모두|전부|혼자서?)", r"(?:같이|함께|나눠서?|나누어|반씩)"
    own, is_it = r"(?:내|제)\s*(?:거|것|꺼|몫)", r"(?:였|이었|이?야|이?고|임|이?에요|예요|입니다)[가-힣]*"
    ends = r"(?=\s*(?:$|[,.!?~]))"
    my_share = r"(?<![가-힣])(?:내\s*|제\s+)(?:거|것|꺼|몫|쪽|차지)(?:은|는|이|가)\s+"
    me_or_mine = (r"(?<![가-힣])(?:(?:(?:나|저)(?:는|도|만)?|난|내가|제가)(?=[\s,.!?~]|$)"
                  r"|(?P<whose>(?:나|저)(?:한테|에게)|[내제]게(?=\s)|(?:내\s*|제\s+)(?:거|것|꺼|껀|몫|쪽|차지|앞|접시|그릇|자리)))")
    left = r"(?:남[기긴겼김]|버[리림렸])[가-힣]*"
    ordered = (r"(?:(?:시켰|시킴|주문(?:했|함)|포장(?:했|해\s?왔)|사\s?왔|샀)[가-힣]*"
               rf"|(?:시킨|주문한|포장한|사\s?온|산)\s*(?:거|것){is_it})")
    i_did = rf"(?:(?:나는|내가|난|저는|제가)\s*)?(?:{all_of_it}\s*)?"
    # a part said without a verb: "내가 먹은 건 만두 4개", "내 몫은 6개", "동생 몫은 만두 6개"
    dish, share = r"[가-힣A-Za-z]+(?:\s+[가-힣A-Za-z]+){0,2}?", r"(?:거|것|꺼|몫|쪽|차지)"
    with_whom = rf"(?<![가-힣])(?:{company}(?:{_WITH}|\s*,)\s*)*{company}{_WITH}\s+"
    promised, did = r"기로\s*(?:하고|해서|했[가-힣]*)", r"(?:하고|해서?|했[가-힣]*|함)"
    paid = (rf"(?:(?:내(?:고서?|서|면서|{promised})|냈[가-힣]*|낸|냄)(?![가-힣])"
            rf"|(?:계산|결제|부담|지불)(?:(?:하(?:고|면서|{promised})|해서?|했[가-힣]*|한|함)(?![가-힣])|{ends}))")
    what_ate, my_own = r"\s*(?:먹은|마신)\s*(?:건|거는|거|것은|게)", rf"(?:내\s*|제\s+){share}"
    i_ate, i = rf"(?:내가|제가|나는|난|저는){what_ate}", r"(?:나는|난(?!\s+\d)|저는|내가|제가)"
    patterns = dict(
        # what a count tells: "(10개) 시켜서", "(4개) 먹고", "(3개) 남겼어", and the same of a count said again behind a marker
        told=rf"\s*(?:만|정도|쯤)?\s*(?:을|를|은|는)?\s*{i_did}(?:(?P<ordered>{dp._ORDER_VERB_RE.pattern})|(?P<left>{left})"
             rf"|(?P<ate>{dp._ATE_RE.pattern}))",
        listed=rf"\s*(?:{_WITH}|,)",
        left_word=left,
        unit_or_left=rf"{dp._UNIT_WORDS}|{left}",
        eaten_was=r"(?:먹은|마신)\s*(?:건|거는|거|것은|게)\s*$",  # "아니 내가 먹은 건 (5개였어)"
        aside=rf"{dp._SPOKEN_SEP}{dp._ASIDE}",
        recount=rf"\s*(?:은|는|을|를|이|가)?\s*(?P<me>(?:나는|내가|난|저는|제가)\s*)?(?:(?:총|도합|모두|전부|다\s*해서)\s*)?"
                rf"(?P<qty>{qty})\s*(?:만|정도|쯤)?\s*(?:을|를)?\s*(?:{all_of_it}\s*)?"
                rf"(?:(?P<ordered>{ordered})|(?P<left>{left})|(?P<ate>{ate})|(?P<was>{is_it}))",
        # the number of people
        persons=r"(?<![가-힣\d])(?P<n>\d{1,2}|두|세|네|다섯|여섯|일곱|여덟|아홉|열)\s*(?:사람|인)이서?(?![가-힣])",
        respectively=rf"(?P<people>{dp._PEOPLE_WORD})\s*각각(?=\s)",
        per_head=r"(?<![가-힣])(?:사람\s*마다\s+|한\s*(?:사람|명)(?:에|이)?\s+(?=(?:\d+|[가-힣]{1,3})\s*[가-힣]{1,3}씩))",
        total_word=r"(?<![가-힣])(?:총|도합|합쳐서?|합해서?|따로)\s+(?!국밥)",
        sum_of=rf"(?<![가-힣])(?:총|도합|합계|합쳐서?|합해서?|통틀어서?|다\s*해서|모두|전부)\s*(?P<qty>{qty})",
        person=_PERSON,
        somebody=rf"(?<![가-힣]){_PERSON}들?(?:\s*[둘셋넷](?=이))?(?:은|는|이|가)?\s*",
        company=rf"(?<![가-힣])(?:{company}(?:{_WITH}|\s*,)\s*)*{company}{_WITH}(?![가-힣])",
        shared_dish=r"(?:나눠|나누어)(?!\s*(?:내|냈|계산|부담))|노나|반띵"
                    r"|(?<![가-힣])(?:반|하나|(?:반|한|두|세|네|\d+(?:\.\d+)?)\s*[가-힣]{1,2})씩\s*(?:먹|마)",
        sentence_end=r"[!?\n]|\.(?!\d)",
        people=people,
        # "아니 셋이서", "아니 셋이었어", "아니다 넷이서 먹었어"
        people_again=rf"(?:{dp._RETRACTION}){dp._SPOKEN_SEP}(?P<now>{people}){again_tail}",
        people_of_food=rf"(?:은|는)?\s*(?P<now>{people}){again_tail}",
        marker=marker,
        # "아니 나 혼자 먹었어", "아니 내가 다 먹었어", "아니 둘 다 내 거였어"
        alone_again=rf"{marker}{dp._ASIDE}(?P<said>(?:(?:(?:나는|난|내가|저는|제가|나|저)\s*)?혼자서?(?:\s*(?:다|모두|전부))?"
                    rf"|(?:나는|난|내가|저는|제가)\s*(?:다|모두|전부))\s*{ate}"
                    rf"|(?:[둘셋넷]\s*)?(?:다|모두|전부)\s*(?:(?:나\s*혼자|내가|제가)\s*{ate}|{own}{is_it}))",
        said_all=r"\s*(?:$|[.,!?~)…ㅋㅎㅠ])",
        food_count=rf"\s*(?:\S+\s+)?\S*?\s*{qty}",
        workout=rf"{dp._WORKOUT_WORD}[^.!?\n]{{0,12}}?(?:하고|했|하다|끝|타고|치고|갔다|다녀)\S*|(?:뛰|달리|달렸|걸었|걷)\S*",
        workout_done=rf"{dp._WORKOUT_QTY_RE.pattern}\s*(?:(?:정도|쯤|동안)\s*)?(?:뛰고|달리고|걷고|하고|타고)(?:\s*나서)?\s+",
        # counts, read from one place in the text
        count=rf"\s*{qty}",
        count_end=rf"{qty}\s*$",
        count_again=rf"(?:{dp._RETRACTION}){dp._SPOKEN_SEP}(?P<qty>{qty})\s+",
        ahead=rf"(?P<qty>{qty}(?:\s*씩)?)\s+",
        name_end=r"(?:은|는|을|를|이|가|만|도)(?![가-힣])|이?[였었야]|[\s,.!?~)]|$",
        object_end=rf"(?:은|는|을|를)?(?=[\s,.!?~)]|{_WITH}|[도만](?![가-힣])|$)",
        # the eater's dish and part
        my=r"(?<![가-힣])(?:내|제|(?P<each>각자))\s+",
        is_mine=r"\s*(?:은|는|이|가)?\s*(?:내|제)\s*(?:거|것|꺼|몫|차지)"
                r"(?P<is>(?:였|이었|이?야|이?고|임|이?에요|예요|입니다)(?!나|을|던)[가-힣]*)",  # not "내 거였나"
        my_share_of=rf"{my_share}(?={qty})",
        my_share_was=rf"{my_share}(?P<part>{dp._PART_WORD})\s*(?:정도|쯤)?\s*{is_it}",
        # what a number the model logged is compared with (`confirms_part`)
        me_or_mine=me_or_mine,
        mine_behind=rf"\s*(?:이나|나|정도|쯤|만|은|는|이|가|을|를)?\s*{me_or_mine}",
        own_count=rf"{dp._QTY}(?:(?=뿐)|{dp._UNIT_END})",
        part_word=dp._PART_WORD,
        next_part=rf"나머지|남은|[,!?\n]|\.(?!\d)|{qty}",
        # a guess, a bill, who cooked: not who ate
        not_who_ate=r"생각|기억|보기[에엔]|알기로|세어|세[보봤]|계산|결제|(?<![가-힣])(?:산|사\s?온|만든|시킨|구운|빚은|찐|삶은)(?=\s)",
        than=r"\S+보다(?=\s)",
        # a clause that only tells who had a food: "(콜라 1캔)은 내 거였어", "(만두)는 내가 4개 먹었어", "(피자)만 나눠 먹었어"
        who_had=rf"(?P<qty>{qty})?\s*(?P<topic>은|는|이|가|을|를|만|중에서?|중)?\s*(?P<who>"
                rf"(?:(?<=[은는에서중]\s)(?P<some>{qty})\s*(?:만|은|는)?\s*)?(?:(?<![가-힣])(?:다|모두|전부)\s*)?(?P<mine>"
                rf"(?<![가-힣])(?:(?:나|저)\s*혼자서?|혼자서?|내가|나는|난|제가|저는|나만|저만)(?:\s*{all_of_it})*"
                rf"(?:\s*(?P<part>{qty})\s*(?:만|정도|쯤|다)?)?(?:\s*(?P<more>더|또))?\s*{ate}"
                rf"|(?P<own>{own})(?:\s*(?:이|가|는)?\s*(?P<no>아[니닌][가-힣]*)|{is_it}(?:\s*(?P<was>{qty}){is_it})?|{ends}))"
                rf"|(?P<other>(?<![가-힣]){_PERSON}(?:(?:이|가)\s*(?:{all_of_it}\s*)*{ate}|\s*(?:거|것|꺼|몫){is_it}))"
                rf"|{people}(?:\s*{shared})*\s*(?:{ate}|{ends})|(?:다\s*)?{shared}(?:\s*{shared})*\s*{ate}"
                rf"|(?:(?:각자|각각|1인당)\s*)?{qty}\s*씩\s*{ate}|{dp._PART_WORD}\s*(?:정도|쯤)?\s*만\s*{ate})",
        solo_meal=rf"{dp._MEAL_WORD_RE.pattern}\s*(?:(?:나는|내가|나|저)\s*)?혼자서?(?![가-힣])",
        i_had=rf"{marker}{dp._ASIDE}(?P<me>(?:내가|나는|난|제가|저는|나|저)\s+)"
              rf"(?P<food>[가-힣A-Za-z]+?(?:\s+[가-힣A-Za-z]+?){{0,2}}?)\s*(?P<qty>{qty})?\s*(?:은|는|을|를)?"
              rf"\s*(?:{all_of_it}\s*)*(?P<who>{ate})",
        clause_open=rf"(?:^|(?P<marker>{dp._RETRACTION})|[,.!?~\n(]|(?:었|았|셨|였|먹|마시|시키)[가-힣]{{0,3}}(?=\s)|는데"
                    rf"|(?:거|것|꺼|몫)이?고|(?:시켜|주문해|나눠)서)"
                    rf"(?P<aside>{dp._SPOKEN_SEP}(?:(?:아|앗|엇)[\s,.~…!]+)?{dp._ASIDE}(?:(?:그리고|하지만)\s*)?"
                    rf"(?P<meal>{dp._MEAL_WORD_RE.pattern}\s*)?)$",
        last_words=r"(?<![가-힣A-Za-z\d.])[가-힣A-Za-z]+(?:\s+[가-힣A-Za-z]+){0,2}\s*$",
        unclear=r"(?:나요?|까요?|걸요?|던가요?|는지|어야|으면)$",
        asked=r"\s*\?",
        after_it=r"[\s.,!?~…ㅋㅎㅠ]*",
        and_before=r"(?:이랑|랑|하고|과|와)\s*$",
        one_more=rf"({qty})\s*더\s*(?=먹|마[셨시심])",
        joined=rf"(?:은|는|을|를|도)?\s*(?P<with>{_WITH}(?=\s)|,)?\s*",
        me=r"(?<![가-힣])(?:나는|내가|난|나|저는|제가|저)\s*",
        mine_after=rf"(?P<qty>{qty})\s*(?:은|는|을|를)?\s*(?:내가|나는|난|제가|저는|나만)\s*(?:다\s*)?(?=먹(?!을|으)|마[셨시신심])",
        owned_after=rf"\s*(?:{qty})?\s*(?:은|는|을|를)?\s*(?:{dp._EATER_RE.pattern})",
        # what may stand before a count that is a part of the order, and not the count of a dish of its own
        after_order=r"(?:^|[켜눠사와어]서|는데|[먹키었켰]고|중(?:에서?)?|[,.!?~(])\s*$",
        into=r"\s*(?:으로|로)\s*나눠서?",
        others_part=rf"(?:{qty}|나머지|남은\s*(?:거|건|것))\s*(?:은|는|을|를)?\s*{_PERSON}(?:이|가)\s*(?:다\s*)?먹[가-힣]*[\s,]*",
        others_count=rf"(?<![가-힣]){_PERSON}(?:은|는|이|가)?\s*{qty}"
                     r"(?:\s*(?:으로|로)\s*나눠서?|(?=\s*(?:$|[,.!?~]|나\s|나는|내가|먹)))[\s,]*",
        shared_and_had=rf"(?:나눠서|나눠\s*(?:먹|마)[가-힣]*(?:는데|서)|나눴는데)[\s,]*"
                       rf"(?=(?P<qty>{qty})\s*만?\s*(?:먹(?!을|으)|마[셨신심]))",
        # somebody else's count: "동생이 (만두) 6개 먹었어", "(만두) 6개는 동생이 먹었어". A bare "엄마 김밥 2줄" may be her cooking
        someone=rf"(?<![가-힣])(?P<who>{_PERSON})(?P<more>들|\s*[둘셋넷](?=이))?(?:은|는|이|가)\s*",
        they_had=rf"\s*(?:만|정도|쯤)?\s*(?:{all_of_it}\s*)?(?P<ate>{ate}|드(?:셨|시고)[가-힣]*)"
                 rf"|\s*(?=,|(?<=\s){_PERSON}(?:은|는|이|가))",
        someone_had=rf"\s*(?:은|는|을|를)?\s*(?P<who>{_PERSON})(?P<more>들|\s*[둘셋넷](?=이))?(?:은|는|이|가)\s*"
                    rf"(?:{all_of_it}\s*)?(?P<ate>{ate}|드(?:셨|시고)[가-힣]*)",
        somebody_named=rf"(?:^|\s){_PERSON}들?(?:은|는|이|가)(?:\s|$)|^{_PERSON}들?$",
        only_somebody=rf"{_PERSON}들?(?:은|는|이|가)?",
        left_over=rf"[\s,]*(?P<qty>{qty})\s*(?:만|정도|쯤|을|를|은|는)?\s*(?:남[기김겼긴]|버[리림렸])[가-힣]*",
        # given away: "동생한테 (만두) 4개 줬어", "(4개)는 동생 줬어". A bare "친구 4개 줬어" may be a present from them
        receiver=rf"(?<![가-힣])(?:{_PERSON}들?|{_ANYBODY}){_TO}\s*",
        gave=rf"\s*(?:만|정도|쯤)?\s*(?:을|를)?\s*(?:{all_of_it}\s*)?(?P<gave>{_GAVE})",
        given_after=rf"\s*(?:만|정도|쯤)?\s*(?:은|는|을|를)?\s*(?:{_PERSON}들?(?:{_TO})?|{_ANYBODY}{_TO})\s*"
                    rf"(?:{all_of_it}\s*)?(?P<gave>{_GAVE})",
        gift_talk=rf"(?:^|\s)(?:(?:{_PERSON}들?|{_ANYBODY}){_TO}|{_GAVE}|나머지)(?:\s|$)",  # no name of a food
        rest_ahead=r"[\s,]*(?:나머지|남은)\s*(?=\d)",
        rest_word=r"나머지|남은",
        then_ate=rf"[\s,.]*(?P<me>(?:나는|난|내가|저는|제가)\s*)?(?P<rest>(?:나머지|남은\s*(?:거|건|것))\s*(?:은|는|을|를)?\s*)?"
                 rf"(?P<i>(?:나는|난|내가|저는|제가)\s*)?(?:{all_of_it}\s*)*(?P<ate>{ate})",
        topic_end=r"(?:은|는)?\s*$",
        particle=r"\s*(?:은|는|을|를)?\s*",
        # the eater's count by where it lay, or by how much they ate: "내 접시에 (7개)", "내가 제일 많이 먹어서 (6개)"
        came_to_me=r"(?<![가-힣])(?:(?:(?:나|저)(?:한테|에게)|[내제]게(?=\s)|(?:내\s*|제\s+)(?:앞|접시|그릇|자리))(?:에는|에|엔|으로|로)?\s*"
                   r"(?:(?:온|놓인|담긴|담은|돌아온|올라온|떨어진)\s*(?:건|거|것은|게)?\s*)?"
                   r"|(?:나는|내가|난|저는|제가)\s*(?:(?:제일|가장|훨씬|좀|조금|더|덜|많이|적게)\s+)+(?:먹어|마셔)서\s*)",
        got=rf"(?:\s*(?:만|정도|쯤|뿐))?(?:을|를|이|가)?\s*"
            rf"(?:{is_it}|(?:(?:담|덜|놓|놔|왔|올라|받|먹|마[셨시])[가-힣]*\s*){{1,3}}){ends}",
        # the eater's and another diner's count in a clause that may have no verb (`_say_whose_count`)
        my_count=rf"(?<![가-힣])(?:(?P<said>{i_ate}|{my_own}(?:은|는|이|가)?)|{i})\s+(?=(?P<food>{dish}\s*)?{qty})",
        their_count=rf"(?<![가-힣])(?:(?P<known>{_PERSON}들?)(?:\s*{share}(?:은|는|이|가)?|(?=[은는이가도]))"
                    r"|(?P<name>(?!우리|저희|가족|나머지|모두|전부|다들|각자|서비스|사이드|추가|후식|디저트|안주|먹은|마신)"
                    rf"[가-힣]{{2,4}}?(?<![있없같하되먹에로때서]))(?:\s*(?:몫|차지)(?:은|는|이|가)?|(?=[은는이가도])))(?:(?:이|가){what_ate}|은|는|이|가|도)?\s+"
                    rf"(?:(?P<food>(?!외계인){dish})\s*)??(?P<qty>{qty})(?:\s*{_WITH}\s*{dish}\s*{qty})*(?P<verb>(?:{dp._COPULA}|\s*(?:{all_of_it}\s*)?{ate})(?![가-힣]))?"
                    rf"(?=\s*(?:$|[,.!?~)])|(?<=[고데])\s|\s+(?:{my_own}|{i}|{_PERSON}들?(?:은|는|이|가|도|\s*{share}))(?![가-힣]))[\s,]*",
        left_of_mine=rf"(?<![가-힣])(?:(?P<ate>{i_ate})|{my_own}(?:은|는|이|가)?|(?P<me>{i}))\s+(?:(?P<food>{dish})\s*)??(?P<got>{qty})"
                     rf"(?:(?P<took>\s*(?:을|를)?\s*(?:받|가져|챙|덜|담|집|얻)[가-힣]*(?:서|는데|고|지만)|\s*중(?:에서?)?|(?:이었|였)는데)|{dp._COPULA})?"
                     rf"(?:[\s,.]*(?P<of>(?:그\s*중|거기|{my_own})(?:\s*중)?(?:에서?|서)?)\s+|[\s,]*)(?:(?P=food)\s*)?(?P<left>{qty})"
                     rf"\s*(?:만|정도|쯤)?\s*(?:을|를|은|는)?\s*(?P<verb>{dp._LEFT_SOME})(?:\s*(?:{i}\s*)?(?P<rest>{qty})\s*만?\s*{ate})?",
        a_clause_in_it=r"(?:[서고데]|니까|지만|다가)\s",  # "동생이 안 먹어서 만두 (6개)"
        listed_next=rf"(?P<food>{dish})\s*(?P<qty>{qty})[\s,]*",
        # short spoken forms (`spell_out_shares`): "내 건" but not "내 건포도", "하나 남겼어" but not "하나도 안 남겼어", "반반 나눠" but not "반반 치킨"
        contracted=rf"(?<![가-힣])(?P<whose>내|제|{_PERSON}들?)\s*[건껀](?![가-힣])",
        bare_left=rf"(?<![가-힣])(?P<n>하나|둘|셋|넷|다섯|여섯|일곱|여덟|아홉|열)(?=\s*(?:만|정도|쯤)?\s*(?:을|를|은|는)?\s*(?!남김\s*없이){left})",
        allotted=rf"(?<![가-힣])(?:{my_own}(?:은|는|이|가)?|{i})\s+(?:{dish}\s*)?$",
        was=dp._COPULA,
        half_each=r"(?<![가-힣])(?:반반(?:씩|으로)?|반씩\s?반씩|반\s반(?:으로)?)(?=\s*(?!(?:나눠\s?)?먹는(?![가-힣]))"
                  r"(?:(?P<split>나[눠눴누눈눌]|노나|갈[라랐]|쪼[개갰])|먹|마[시셨신심셔]|하[고자]|했|해서?(?![가-힣])))",
        # only the bill: "(친구랑) 반반 나눠 냈어", "밥값은 반씩 부담하고", "계산은 반반 했어", "계산은 내가 했어"; not "반반 나눴고 계산했어", "반반 나눠 먹고"
        bill=rf"(?P<before>{with_whom})?(?P<bill>(?<![가-힣\d])(?:(?:(?P<dish>[가-힣]{{1,6}}?)(?:(?<![고서데어랑요])\s)?)?값|(?:음식|식사|배달|술)?비용"
             rf"|(?:배달|식사?|음식|회|술)비|가격|금액|돈|계산|결제|\d[\d,.]*\s*[십백천만]*\s*원씩?)(?:은|는|을|를|이|가|도)?\s*)?(?P<behind>{with_whom})?"
             r"(?:(?P<half>(?<![가-힣])(?:반반(?:씩|으로)?|절?반씩(?:\s?절?반씩)?|반\s반(?:으로)?))\s*"
             rf"(?:(?:(?:나눠|나누어|노나)서?\s*)?(?:돈을?\s*)?{paid}"
             rf"|(?(bill)(?:(?:나눠서?|나누고|나눴[가-힣]*|{did})(?![가-힣])(?!\s*(?:먹|마[시셨신심셔]))|{ends})|(?!)))"
             rf"|(?(bill)(?<![가-힣])(?:내|제|{_PERSON}|[가-힣]{{2,4}}?)(?:이|가)\s*(?:다\s*)?(?:{paid}|{did}(?![가-힣]))|(?!)))",
        bill_end=r"\s*(?:$|[!?~\n)…ㅋㅎㅠ]|\.(?!\d))",
        after_a_dish=r"(?<!은)(?<!는)(?<!을)(?<!를)(?<!랑)(?<!하고)$",
        **_measure_patterns(dp, qty, left),
        **_order_free_patterns(dp, qty, dish, ate),
    )
    return dp, SimpleNamespace(**{name: re.compile(pattern, re.IGNORECASE) for name, pattern in patterns.items()})


def _measure_patterns(dp, qty: str, left: str) -> dict[str, str]:
    """The patterns of `spell_out_measures`. Whether a count is a weight or volume is checked in the code."""
    end, about = dp._UNIT_END, r"(?:정도|쯤)"
    had = r"(?:먹(?!으려|을)|마[시셨신심셔])"
    nutrient = r"(?<![가-힣])(?:단백질|탄수화물|지방|당류?|식이섬유|나트륨|카페인|콜레스테롤|칼슘)(?:은|는|이|가|을)?\s*(?:약\s*)?"
    weight = r"(?P<content>\d+(?:\.\d+)?\s*(?:mg|g|㎎|밀리그램|그램|그람))(?![A-Za-z])"
    per = r"(?<![\d.])\d+(?:\.\d+)?\s*(?:g|ml|그램)\s*당\s*"
    also = r"(?:(?:또|다시|나중에|이따가?|조금|좀|바로)\s*)*"
    either = rf"(?:이?나|인지|\s*(?:아니면|또는|혹은)|\s*(?:을|를)?\s*{had}[가-힣]*(?:나|는지|던가))\s*,?\s*"
    numbers = "|".join(sorted(dp._KOREAN_NUMBERS, key=len, reverse=True))
    counted = rf"(?:{qty}|(?:{numbers})\s*(?:{dp._UNIT_WORDS})){end}"
    return dict(
        # "닭가슴살로 180g", "두유로 두 팩", and what tells that the count is of another food (`without_food_particle`)
        by_food=rf"(?P<by>으로|로)\s*(?=(?:(?:약|총|딱|한|각각|각자|각)\s*)?(?P<qty>{counted}))",
        of_dish=r"(?:은|는|을|를)\s*$",
        in_dish=r"\s*(?P<of>(?:의|짜리)(?![가-힣]))?\s*",
        beside_it=rf"\s*(?:도(?![가-힣])|(?:이랑|랑|하고|과|와)\s*(?:같이|함께|{had})|(?:은|는|을|를|으로|로)?\s*{counted})",
        # what is in the food, not how much of it was eaten: "단백질 30g 들어있는 쉐이크", "(단백질 20g)", "100g당 165kcal인"
        content=rf"(?:{per})?{nutrient}{weight}\s*(?:{about}\s*)?"
                r"(?:(?:이|가)?\s*(?:들어\s?있는|들어간|들은|든|함유된?|포함된)|인|짜리)(?![가-힣])\s*",
        content_aside=rf"\s?\(\s*{nutrient}{weight}[^()\d]{{0,8}}\)",
        content_per=rf"{per}(?:약\s*)?\d[\d,.]*\s*(?:kcal|칼로리|[백천만]*\s*원)\s*(?:이?고|인|짜리|하는)?(?![가-힣])\s*",
        nutrient_end=rf"{nutrient}$",
        roughly=rf"(?<![가-힣])(?:약|대략|대충|거의|얼추)\s*(?=(?P<qty>{qty}))",
        # "연어 무게는 180g", "내가 먹은 양은 180g"; a bare 양 may be lamb
        weight_label=rf"(?<=[가-힣A-Za-z,.!?)]\s)(?:(?<=(?P<ate>먹은|마신)\s)|(?:총\s*)?)(?:(?:무게|중량|분량)(?:은|는|이|가|로)?|양(?:은|이|으로))\s*"
                     rf"(?=(?:각각?\s*)?(?P<qty>{qty}))",
        labelled=rf"(?<=[가-힣A-Za-z])[^\S\n]{{0,3}}[:：][^\S\n]{{0,3}}(?=(?P<qty>{qty}){end})",
        in_brackets=rf"(?<=[가-힣A-Za-z])\s?\(\s*(?:(?:약|대략|총)\s*)?(?P<qty>{qty})\s*{about}?\s*\)(?P<verb>(?=먹|마))?",
        weighed_piece=rf"(?:(?:(?<![A-Za-z\d.])1|(?<![가-힣])한)\s*(?:{dp._UNIT_WORDS})|(?<![가-힣])하나)"
                      rf"\s?\(\s*(?:(?:약|대략|총)\s*)?(?P<qty>{qty})\s*{about}?\s*\)(?P<verb>(?=먹|마))?",
        # "350g짜리 (비빔밥) 1그릇": all that was had weighs that; not "120g짜리 2개", nor a part of a 판 or 마리
        sized_one=r"(?<![A-Za-z\d.])(?P<size>\d+(?:\.\d+)?\s*(?:kg|g|그램|그람|킬로그램|킬로|키로))\s*짜리(?:로|의)?\s*"
                  r"(?P<what>(?:[가-힣A-Za-z]+\s+){0,3}?)1\s*(?:개|그릇|접시|공기|대접|사발|덩이|덩어리|조각|토막|팩|봉지|봉)"
                  rf"(?!도){dp._UNIT_END}",
        apart=r"(?<=[은는]\s)따로(?=\s*(?:먹|마[시셨신심]))",  # "맥주 1병은 따로 마셨어"
        # the amount written down first, then the right one
        arrow=rf"(?P<old>{qty})\s*(?:→|➡️?|⇒|-{{1,2}}>|=>)\s*(?=(?P<new>{qty}){end})",
        said_as=rf"(?P<old>{qty})\s*(?:(?:이?라고|으로|로)\s*(?:적었|썼|말했|입력했|기록했|적어\s?놨)|(?:인|먹은|마신)\s*줄\s*알았)"
                rf"(?:는데|지만|다가?)[\s,.]*(?=(?P<marked>아니\s)?{dp._ASIDE}(?P<new>{qty}))",
        checked=r"(?<![가-힣])(?:(?:근데|그런데)\s*)?(?:(?:다시\s*)?(?:재|달아|확인해|계산해|측정해)\s?(?:보니까?|봤더니|보았더니)"
                r"|다시\s*(?:보니까?|봤더니)|사실은?|실은|실제로는?|정확히는?|정확하게는?)[\s,]+"
                rf"(?:{dp._SUBJECT}\s*)?(?=(?:[가-힣A-Za-z]+\s+){{0,2}}(?P<new>{qty}){dp._COPULA}(?![가-힣]))",
        marker_end=rf"(?:{dp._RETRACTION}){dp._SPOKEN_SEP}$",
        # a part of that amount
        out_of=rf"(?P<of>{qty})에서\s*(?=(?P<part>{qty})\s*(?:(?:만|을|를)|{about}만?)?\s*(?:다\s*)?{had})",
        of_which_left=rf"(?P<of>{qty})(?:인데|이?였(?:는데|고)|이었(?:는데|고)|이?고)[\s,]*(?:그\s?중에?서?\s*)?(?=(?P<part>{qty})\s*(?:은|는|을|를|만|{about})?\s*{left})",
        less=rf"(?P<of>{qty})\s*(?:에서|중에?서?)\s*(?P<part>{qty})\s*(?:은|는|을|를|만|{about})?\s*"
             r"(?:덜\s*(?:먹었|마셨)(?P<told>[가-힣]*)|(?:덜어\s?(?:내|놓|두)|덜)고(?:\s*(?:먹었|마셨)[가-힣]*)?)",
        # more of it
        times=rf"(?P<qty>{qty})\s*씩\s*(?P<n>\d{{1,2}}|두|세|네|다섯)\s*(?:번|회|차례|끼)(?:에)?(?![가-힣])",
        and_more=rf"(?P<qty>{qty})\s*(?:을|를)?\s*(?:먹|마시|먹었|마셨)(?:고|는데|다가)\s*(?:나서\s*)?{also}(?P<more>{qty})\s*(?:을|를)?\s*(?:더|추가로)\s*(?={had})",
        # no single amount: "100~150g", "150g인지 200g인지", "150g이나 200g", "몇백 g"
        between=rf"(?<![A-Za-z\d./])(?P<low>\d+(?:\.\d+)?)\s*(?P<unit>{dp._UNIT_WORDS})?\s*{about}?\s*(?:[~∼〜～–]|-(?!>))\s*(?P<high>{qty})(?={end})",
        either_or=rf"(?P<low>{qty}){either}(?P<high>{qty})(?:인지(?:\s*(?:잘\s*)?(?:모르|헷갈)[가-힣]*)?|(?:\s*(?:을|를)?\s*{had}[가-힣]*(?:나|는지|던가)(?![가-힣])))?",
        total=rf"(?<![가-힣])(?:총|도합|합계|합쳐서?|합해서?|통틀어서?|다\s*해서)\s*(?:약\s*)?(?P<qty>{qty})(?={end})",
        listed_and=r"(?:이랑|랑|하고|과|와)\s+(?=\S)|\s*,\s*|\s+및\s+",
        some=rf"(?<![가-힣])(?:몇\s*[십백천]?|수[십백천])\s*{dp.MEASURE_UNIT_PATTERN}(?![A-Za-z])",
        corrected_next=rf"{dp._RETRACTED_TAIL}(?:{dp._RETRACTION}){dp._SPOKEN_SEP}{dp._ASIDE}{qty}",
        each=r"[\s,]*(?:은|는|을|를|도)?\s*(?:(?P<each>각각|각자|각|\d개\s*다)\s*)?(?P<qty>" + qty + r")\s*(?P<per>씩)?",
        next_food=r"(?:이랑|랑|하고|과|와|및|,|\s?/)\s*",
        between_words=r"(?:은|는|이|가|을|를|도)?(?P<gap>[\s,]+)(?P<words>[가-힣]+(?:\s+[가-힣]+){0,3})",
        put_or_given=r"(?:에|에다가?|에게|께|한테)(?:는|도|만)?$",
        # "친구네 (집에서)", "엄마가 구워줘서": whose place it was and who cooked, not who ate
        host_or_cook=rf"(?<![가-힣])(?:{dp._OTHER_PERSON_RE.pattern})(?:네\s+(?=집|가게|식당)|(?:이|가|께서)?\s+[가-힣]*(?:줘서|주셔서)(?:\s+|$))",
        of_what_follows=r"\s*(?:의|짜리)(?![가-힣])",
        # "(연어, 두부) 먹었는데 순서대로 (180g, 90g)"
        in_order=rf"[\s,:]*(?:은|는|을|를|도)?\s*(?:{had}[가-힣]*(?:고|는데|다|어)[\s,.]*)?(?:(?:각각|각자|순서대로|차례(?:대)?로)\s*)?"
                 rf"(?P<counts>{qty}(?:\s*(?:,|/|이랑|랑|하고|과|와)\s*{qty})+)",
    )


def _order_free_patterns(dp, qty: str, dish: str, ate: str) -> dict[str, str]:
    """The patterns for what may be told in any order: an amount called a mistake, the rest behind what another person took, a leftover,
    and a drink in the sentence after the sharing."""
    told, thing = r"(?:말|적|쓴|썼|한|했|입력|기록)[가-힣]*", r"(?:거|건|것|게)(?:은|는|이)?"
    # "200g은 실수로 적었어" but not "200g은 실수로 먹었어"
    wrong = (rf"(?:실수(?!로)[가-힣]*|(?:실수로\s*)?잘못\s*(?:{told}|이[가-힣]*|(?:잰|쟀|봤|본)[가-힣]*)"
             rf"|실수로\s*{told}|(?:틀[려렸린]|착각|오타)[가-힣]*)(?:\s+(?:거|것|건)[가-힣]*)?")
    really = (rf"(?:(?:실제론|(?:실제로?|진짜로?|정말로?)\s*(?:(?:먹은|마신)\s*)?(?:(?:양|무게)(?:은|는)|건|거는|것은|는)"
              rf"|맞는\s*(?:건|양은))\s+|{dp._ASIDE}){{0,2}}")
    right = rf"(?=\s*(?:(?:이|가)\s*(?:맞|정확)|(?:을|를|만)?\s*(?:다\s*)?(?P<ate>{ate})|{dp._COPULA}(?![가-힣])))"
    now = rf"{dp._SPOKEN_SEP}{really}(?:(?P<again>{dish})\s*)??(?P<new>{qty}){right}"
    every = r"(?:(?:싹|다|모두|전부|몽땅|마저|혼자서?|남김없이|깨끗이|깨끗하게)\s*)*"
    i = r"(?<![가-힣])(?:내가|제가|나는|난|저는|(?:나|저)(?=\s*혼자))\s*"
    rest = (r"(?<![가-힣])(?:나머진|(?:나머지(?:\s*(?:거|건|것)(?![가-힣]))?|남은\s*(?:거|건|것|걸|게)(?![가-힣])"
            r"|남은\s+(?P<{0}>[가-힣A-Za-z]+?))(?:은|는|을|를)?)\s+")
    gone = rf"(?P<{{0}}>{ate}|(?:먹어|해)\s?치(?:웠[가-힣]*|우고))"
    who = (rf"(?<![가-힣])(?:{_PERSON}들?(?:은|는|이|가|께서)|(?!우리|저희|모두|전부|각자|나머지)[가-힣]{{2,4}}(?<![있없하되먹에로때])(?:이|가))"
           r"\s+(?:먼저\s+)?")
    took = (r"(?:먼저\s*)?(?:(?:가져|덜어|떼어|떼|챙겨|집어)\s?(?:갔[가-힣]*|가고|가서)|덜(?:었[가-힣]*|고|어서)"
            r"|(?:(?:덜어|떼어|집어)\s?)?(?:먹(?:었[가-힣]*|고|어서)|드(?:셨[가-힣]*|시고|셔서)|마(?:셨[가-힣]*|시고|셔서)))(?![가-힣])")
    part = rf"{qty}\s*(?:만|정도|쯤)?\s*(?:을|를)?\s*{took}"
    return dict(
        wrong_word=r"실수|잘못|틀[려렸린]|착각|오타",
        # "200g은 실수고 실제로는 150g 먹었어", "200g이라고 한 건 실수야. 150g이야"
        called_wrong=rf"(?:(?:(?:아까|방금|처음에?)\s+)?(?:말한|적은|쓴|입력한)\s+)?(?P<was>{qty})\s*(?:(?:(?:을|를)?\s*(?:먹었|마셨)다고|이?라고|으로|로)\s*{told}\s*{thing}|은|는|이|가)?\s*{wrong}{now}",
        # "200g 먹었어. 실수야, 150g 먹었어"
        mistaken=rf"(?P<was>{qty})\s*(?:을|를)?\s*(?:먹었|마셨)[가-힣]*[\s.,!~]+(?:아|앗|엇)?[\s.,!~]*(?:(?:이건|그건|방금\s*건)\s*)?"
                 rf"실수(?:야|예요|에요|였[가-힣]*|네|다)(?![가-힣]){now}",
        rest_said=r"나머지|나머진|남은",
        my_rest=rf"{rest.format('again')}{every}{i}{every}{gone.format('ate')}",
        i_had_rest=rf"{i}{every}{rest.format('again')}{every}{gone.format('ate')}",
        # "동생이 200g 먼저 먹고 (나는) 불고기 600g 중 나머지는 (내가) 다 먹었어": the order is said behind the part taken of it
        taken_first=rf"(?P<taken>{who}{part}(?:[\s,.]*{who}{part})*)[\s,.]*(?:(?:그리고|그래서|근데)\s*)?(?P<i>{i})?(?P<food>{dish})\s*"
                    rf"(?P<of>{qty})\s*(?:중(?:에서?)?|에서)\s*{rest.format('again')}{every}(?P<me>{i})?{every}{gone.format('ate')}",
        # what somebody else took, in a verb that the rules for the rest read
        they_took=rf"(?P<who>{who})(?:(?P<food>{dish})\s*(?:(?P<of>{qty})\s*(?:중(?:에서?)?|에서)\s*)?)??(?P<qty>{qty})\s*(?:만|정도|쯤)?\s*(?:을|를)?\s*(?P<took>{took})",
        # "10개 중에 3개가 남았어", "10개 시켜서 남긴 건 3개야"
        some_left=rf"(?P<of>{qty}\s*(?:중(?:에서?)?|에서)\s*)(?P<part>{qty})\s*(?:이|가|은|는)?\s*남았(?P<end>어요?|고|는데|지만|다|음|네요?|습니다)(?![가-힣])",
        left_was=rf"남긴\s*(?:건|거는|것은|게|양은)\s*(?P<part>{qty})\s*(?P<is>{dp._COPULA})(?![가-힣])",
        # a drink that is one person's, alone in its sentence
        own_drink=rf"\s*(?:(?:그리고|그\s?다음에?|그\s?후에?|그러고|이어서|나중에|또)[\s,]*)*(?P<drink>[가-힣A-Za-z]+(?:\s[가-힣A-Za-z]+)?)\s*"
                  rf"(?P<qty>{qty})\s*(?:을|를|은|는)?\s*(?:다\s*)?마(?:셨[가-힣]*|심)[\sㅋㅎㅠ~]*",
        fizzy=r"탄산|콜라|사이다|소다|환타|펩시|스프라이트|밀키스|웰치스|닥터\s?페퍼|에이드|토닉워터|코크",
        not_one_persons=r"페트|대용량|대형|큰|소주|맥주|하이볼|칵테일|막걸리",
    )


def _bodies(dp, names) -> dict[str, str]:
    """`_food_bodies` without the "내" that the regex parse leaves in a name ("내 김밥"), and without the food called "개" or "버렸어"
    that it makes of "3개 남겼어 아니 5개" or "3개 버렸어": every count would be one of that food."""
    no_food = _parser()[1].unit_or_left
    return dp._food_bodies(re.sub(r"^(?:내|제)\s+", "", name) for name in names if not no_food.fullmatch(name.strip()))


def _any_food(dp, names) -> re.Pattern:
    bodies = _bodies(dp, names)
    return re.compile("|".join(bodies[key] for key in sorted(bodies, key=len, reverse=True)) or r"(?!)", re.IGNORECASE)


def _food_before(text: str, end: int, foods: re.Pattern) -> re.Match | None:
    """The food named right before `end`."""
    return next((food for food in foods.finditer(text, 0, end) if not text[food.end():end].strip()), None)


def _food_behind(text: str, start: int, foods: re.Pattern) -> re.Match | None:
    """The food named right behind `start`."""
    return foods.match(text, re.compile(r"\s*").match(text, start).end())


def _number(qty: str) -> float:
    return float(re.match(r"[\d.]+", qty.strip())[0])


def _last(matches) -> re.Match | None:
    return next(reversed(list(matches)), None)


# ---------- short spoken forms ----------

def spell_out_shares(text: str) -> str:
    """"내 건 네 개" -> "내 거는 네 개", "내 몫은 다섯 조각, 하나 남겼어" -> "…, 1조각 남겼어", "반반 나눠" -> "반씩 나눠", "콜라는 따로 마셨어" ->
    "콜라는 혼자 마셨어". Read from the log as it was written, before 하나 becomes "1개"; whose count it is and what is divided stays with
    the rules for the longer forms."""
    _dp, p = _parser()
    text = _say_what_is_left(_give_me_the_rest(text or ""))
    text = p.bill.sub(_without_the_bill, p.contracted.sub(r"\g<whose> 거는", p.apart.sub("혼자", text)))
    text = p.half_each.sub(lambda m: m.group() if _is_a_half_and_half_dish(m) else "반씩", text)
    return p.bare_left.sub(_in_the_unit_of_the_share, text)


def _give_me_the_rest(text: str) -> str:
    """"내가 나머지를 싹 다 먹었어" -> "나머지는 내가 다 먹었어", and "동생이 200g 먼저 먹고 불고기 600g 중 나머지는 내가 먹었어" -> "불고기 600g 중에 동생이
    200g 먹고 나머지는 내가 다 먹었어": the order and words in which the parser subtracts what the others took. Only where the eater says
    that the rest was theirs; "동생이랑 내가 나머지를 먹었어" was shared and stays."""
    dp, p = _parser()
    if not p.rest_said.search(text):
        return text
    said = now = dp._normalize_number_words(text)

    def is_told(m: re.Match) -> bool:
        return not (p.unclear.search(m["ate"]) or p.asked.match(m.string, m.end()) or p.and_before.search(m.string, 0, m.start()))

    def mine(m: re.Match) -> str:
        return f"나머지는 내가 다 {m['ate'] if m['ate'][0] in '먹마' and '치' not in m['ate'] else '먹고' if m['ate'].endswith('고') else '먹었어'}"

    def named_before(m: re.Match) -> bool:
        return not m["again"] or dp._compact_name(m["again"]) in dp._compact_name(m.string[:m.start()])

    def order_first(m: re.Match) -> str:
        parts = [part.group().strip() for part in p.count.finditer(m["taken"])]
        food, of = m["food"], m["of"]
        if (not (m["i"] or m["me"]) or not is_told(m) or {dp._unit_of(part) for part in parts} != {dp._unit_of(of)}
                or sum(map(_number, parts)) >= _number(of) or dp._MEAL_TIME_RE.search(food) or p.somebody_named.search(food)
                or m["again"] and dp._compact_name(m["again"]) not in dp._compact_name(food)):
            return m.group()
        known = re.search(rf"{re.escape(food)}\s*{re.escape(of)}", m.string[:m.start()])
        return f"{'' if known else f'{food} {of} 중에 '}{m['taken'].strip(' ,.')} {mine(m)}"

    def their_part(m: re.Match) -> str:
        """"동생이 불고기 600g 중에 200g 덜어 먹고" -> "불고기 600g 중에 동생이 200g 먹고": else 200g reads like the eater's part of the 600g."""
        food, of = m["food"], m["of"]
        if food and (" " in food and (ord(food.split()[0][-1]) - 0xAC00) % 28 in (4, 8) or dp._MEAL_TIME_RE.search(food)):
            return m.group()  # "동생이 사온 불고기 600g 중에 200g 먹고": who had the 200g
        orders = [of] if of else [count.group() for count in p.count.finditer(m.string, 0, m.start())]
        if not any(dp._unit_of(order) == dp._unit_of(m["qty"]) and _number(order) > _number(m["qty"]) for order in orders):
            return m.group()  # nothing it was taken of
        lead = f"{food} {of} 중에 {m['who']}" if of else f"{m['who']}{f'{food} ' if food else ''}"
        return f"{lead}{m['qty']} {'먹고' if m['took'].endswith(('고', '서')) else '먹었어'}"

    now = p.taken_first.sub(order_first, now)
    for pattern in (p.my_rest, p.i_had_rest):
        now = pattern.sub(lambda m: mine(m) if is_told(m) and named_before(m) else m.group(), now)
    rest = p.my_rest.search(now)
    if rest and is_told(rest) and named_before(rest):
        now = p.they_took.sub(their_part, now[:rest.start()]) + now[rest.start():]
    return text if now == said else now


def _say_what_is_left(text: str) -> str:
    """"만두 10개 중에 3개가 남았어" / "만두 10개 시켜서 남긴 건 3개야" -> "… 3개 남겼어". The latter only when a single count before can be the
    one it was left of: next to "만두 10개랑 귤 5개" it does not tell which."""
    dp, p = _parser()
    if "남았" not in text and "남긴" not in text:
        return text
    said = dp._normalize_number_words(text)

    def left(m: re.Match) -> str:
        orders = [count for count in p.count.finditer(said, 0, m.start()) if dp._unit_of(count.group()) == dp._unit_of(m["part"])]
        if len(orders) != 1 or _number(orders[0].group()) <= _number(m["part"]) or p.asked.match(said, m.end()):
            return m.group()
        return f"{m['part']} {'남기고' if m['is'].endswith('고') else '남겼어'}"

    now = p.left_was.sub(left, said)
    now = p.some_left.sub(lambda m: m.group() if p.asked.match(m.string, m.end()) else f"{m['of']}{m['part']} 남겼{m['end']}", now)
    return text if now == said else now


def _without_the_bill(bill: re.Match) -> str:
    """"친구랑 반반 나눠 내고 만두 4개" -> "친구랑 만두 4개": who paid tells nothing about who ate. The company stays, as it may share what
    follows, unless the sentence ends here; so does the price of a dish that is named nowhere else ("만두값은 반반 내고 4개 먹었어")."""
    text, dish = bill.string, bill["dish"]
    if _in_the_name_of_a_chicken(text, *bill.span("half")):
        return f"{text[bill.start():bill.end('half')]} "
    company = "" if _parser()[1].bill_end.match(text, bill.end()) else (bill["before"] or "") + (bill["behind"] or "")
    named = not dish or dish in ("밥", "술", "음식", "식사") or dish in text[:bill.start()] or dish in text[bill.end():]
    return company + ("" if named else bill["bill"])


def _in_the_name_of_a_chicken(text: str, start: int, end: int) -> bool:
    return any(dish.start() < end and start < dish.end() for dish in _parser()[0]._HALF_HALF_CHICKEN_RE.finditer(text))


def _is_a_half_and_half_dish(half: re.Match) -> bool:
    """"치킨 반반 먹었어": right behind the bare name of a dish 반반 is a part of its name, unless the dish is divided."""
    dp, p = _parser()
    if _in_the_name_of_a_chicken(half.string, *half.span()):
        return True
    before = half.string[:half.start()].rstrip()
    word = before.split()[-1] if before else ""
    return not (half["split"] or not word or dp._names_no_food(word) or p.count_end.search(dp._normalize_number_words(before[-40:]))
                or p.company.search(f"{word} ") or not p.after_a_dish.search(word))


def _in_the_unit_of_the_share(bare: re.Match) -> str:
    """The leftover counted like the share it comes out of: the count last said of the eater, or the one order that was shared.
    As written when that is not clear, or when it may be a piece of something counted whole ("1판", "2인분")."""
    dp, p = _parser()
    before = bare.string[:bare.start()]
    before = dp._normalize_number_words(before if len(before) <= 300 else before[-300:].partition(" ")[2])  # whole words only
    counts = [count for count in p.count.finditer(before) if not dp._LEFT_AFTER_RE.match(before, count.end())]
    if not counts:
        return bare.group()
    share, number = counts[-1], dp._KOREAN_NUMBERS[bare["n"]]
    unit, mine = dp._unit_of(share.group()), p.allotted.search(before[:share.start()] + " ")
    of_order = (dp._TOGETHER_RE.search(before) and (len(counts) == 1 or dp._EACH_AFTER_RE.match(before, share.end()))
                and unit not in dp._TABLE_UNITS)
    between = p.was.sub(" ", before[share.end():], count=1) if p.was.match(before, share.end()) else before[share.end():]
    if (not (mine or of_order) or number >= _number(share.group()) or unit in dp.GRAM_LIKE_UNITS or unit in dp._SERVING_COUNT_UNITS
            or dp._MEAL_TIME_RE.search(between)
            or not dp._names_no_food(p.me_or_mine.sub(" ", dp._SHARED_OUT_RE.sub(" ", dp._ATE_RE.sub(" ", between))))):
        return bare.group()
    return f"{number}{unit}"


# ---------- weights and volumes ----------

def _take_back_the_mistake(text: str) -> str:
    """"연어 200g 먹었어. 200g은 실수고 실제로는 150g 먹었어" -> "… 200g이 아니라 150g 먹었어", which the parser's corrections read. It is the
    amount that has to be called a mistake, not the eating ("5개 먹은 건 실수였어", "실수로 먹었어"), and the new one has to be stated as
    eaten or right, in the same unit and of the same food; else the log stays as it was written."""
    dp, p = _parser()
    if not p.wrong_word.search(text):
        return text
    said = dp._normalize_number_words(text)

    def corrected(m: re.Match) -> str:
        was, new, again = m["was"], m["new"], m["again"]
        one, other = (dp._measure(_number(qty), dp._unit_of(qty)) for qty in (was, new))
        alike = one[0] == other[0] if one and other else dp._unit_of(was) == dp._unit_of(new)
        same_food = not again or re.search(rf"{re.escape(again)}\s*{re.escape(was)}", said[:m.end("was")])
        if not (alike and same_food) or m["ate"] and p.unclear.search(m["ate"]) or p.asked.match(said, m.end("ate") if m["ate"] else m.end()):
            return m.group()
        return f"{was} 먹었어. 아니 {new}" if m.re is p.mistaken else f"{was}이 아니라 {new}"

    now = p.mistaken.sub(corrected, p.called_wrong.sub(corrected, said))
    return text if now == said else now


def spell_out_measures(text: str, *, add_up: bool = True) -> str:
    """A written weight or volume in the words the parser reads: "연어(180g)" / "연어 약 180g" -> "연어 180g", "200g → 170g" /
    "200g 먹었어. 다시 보니 170g이었어" -> "200g … 아니 170g", "500ml에서 200ml만" -> "500ml 중에서 200ml만", "100g 먹고 50g 더" -> "150g".
    A text without such wording is returned as it is. `add_up`: False when the log already lists the servings one by one."""
    text = _take_back_the_mistake(text or "")
    if not re.search(r"\d|[십백천]", text or ""):
        return text or ""
    dp, p = _parser()
    said = dp._measures_in_digits(text)

    def measured(qty: str) -> tuple[str, float] | None:
        return dp._measure(_number(qty), dp._unit_of(qty))

    def alike(a: str, b: str) -> bool:
        one, other = measured(a), measured(b)
        return one[0] == other[0] if one and other else dp._unit_of(a) == dp._unit_of(b)

    def bracketed(m: re.Match) -> str:
        if not measured(m["qty"]) or p.count_end.search(dp._normalize_number_words(said[max(0, m.start() - 24):m.start()])):
            return m.group()  # "2팩(200g)": each of them or both
        return f" {m['qty']}{' ' if m['verb'] is not None else ''}"

    def corrected(m: re.Match) -> str:
        if not alike(m["old"], m["new"]) or dp._METRIC_RE.search(said, max(0, m.start() - 16), m.start()):
            return m.group()  # "체중 72kg → 71kg"
        return f"{m['old']} {'' if m.groupdict().get('marked') else '아니 '}"

    def checked(m: re.Match) -> str:
        before = [count.group() for count in p.count.finditer(said, 0, m.start())]
        if not any(alike(count.strip(), m["new"]) for count in before) or p.marker_end.search(said, max(0, m.start() - 16), m.start()):
            return m.group()
        return "아니 "

    def added(m: re.Match) -> str:
        first, more = measured(m["qty"]), measured(m["more"])
        if not (first and more and first[0] == more[0]):
            return m.group()
        return f"{dp._fmt_number(first[1] + more[1])}{first[0]} "

    said = p.content_per.sub("", p.content.sub("", p.content_aside.sub("", said)))
    said = p.roughly.sub(lambda m: "" if measured(m["qty"]) else m.group(), said)
    said = p.weight_label.sub(lambda m: m.group() if not measured(m["qty"]) else "건 " if m["ate"] else "", said)
    said = p.labelled.sub(lambda m: m.group() if p.nutrient_end.search(said[max(0, m.start() - 8):m.start()]) else " ", said)
    said = p.weighed_piece.sub(lambda m: f"{m['qty']}{' ' if m['verb'] is not None else ''}" if measured(m["qty"]) else m.group(), said)
    said = p.in_brackets.sub(bracketed, said)
    said = p.arrow.sub(corrected, said)
    said = p.checked.sub(checked, said)
    said = p.said_as.sub(corrected, said)
    said = p.out_of.sub(lambda m: f"{m['of']} 중에서 " if alike(m["of"], m["part"]) else m.group(), said)
    said = p.of_which_left.sub(lambda m: f"{m['of']} 중에 " if alike(m["of"], m["part"]) else m.group(), said)
    said = p.less.sub(lambda m: f"{m['of']} 중에 {m['part']} {'남기고' if (m['told'] or '고').endswith('고') else '남겼어'}"
                      if alike(m["of"], m["part"]) else m.group(), said)
    if add_up:
        said = p.times.sub(lambda m: f"{dp._fmt_number(_number(m['qty']) * (dp._KOREAN_NUMBERS.get(m['n']) or int(m['n'])))}"
                           f"{dp._unit_of(m['qty'])}씩" if dp._unit_of(m["qty"]) in _FINE_UNITS else m.group(), said)  # not "60kg씩 10회"
        said = p.and_more.sub(added, said)
    return said


def without_food_particle(text: str, names=None) -> str:
    """"닭가슴살로 180g" -> "닭가슴살 180g", "우유로 1컵" -> "우유 1컵": the count right behind 로 / 으로 is of the food in front of it. A name may
    end in 로 itself ("콜라 제로", "빼빼로"), so only the logged `names` lose it, or without an LLM (None) the foods the tables know.
    The text stays as it is where the count may be of another logged food: "라떼를 두유로 300ml", "두부로 200g의 스테이크", "연어로 200g 스테이크",
    or "두부랑 순두부로 250g" with only 두부 logged."""
    dp, p = _parser()
    text, foods = text or "", None if names is None else _any_food(dp, names)

    def cut(by: re.Match) -> str:
        if foods is None:
            words = re.search(r"(?:[가-힣A-Za-z]+ )?([가-힣A-Za-z]*)$", text[:by.start()])  # "닭 가슴살"
            is_food = any(map(dp._is_known_food, words.group(0, 1))) and not dp._is_known_food(words[1] + by["by"])
            return " " if is_food else by.group()
        food = _food_before(text, by.start(), foods)
        if food is None:
            return by.group()
        dish, behind = p.of_dish.search(text, 0, food.start()), p.in_dish.match(text, by.end("qty"))
        ahead = foods.match(text, behind.end())
        alone = re.compile(rf"(?<![가-힣A-Za-z]){re.escape(food.group())}")
        of_another = (dish and _food_before(text, dish.start(), foods) or behind["of"] or ahead and not p.beside_it.match(text, ahead.end())
                      or alone.search(text) and not alone.match(text, food.start()))
        return by.group() if of_another else " "

    return p.by_food.sub(cut, text)


def is_nutrient_count(text: str, start: int, food: str | None) -> bool:
    """The count at `start` is of a nutrient ("연어 먹었어 단백질 23g"), unless the `food` before it is called that ("단백질 30g")."""
    dp, p = _parser()
    nutrient = p.nutrient_end.search(text, max(0, start - 16), start)
    return bool(nutrient) and not (food and dp._compact_name(text[:start]).rstrip("은는이가을").endswith(food))


def weighed_pieces(text: str) -> set[str]:
    """The weights written of one piece: "200g" of "1팩(200g)" and of "200g짜리 1팩"."""
    dp, p = _parser()
    return ({dp._compact_name(m["qty"]) for m in p.weighed_piece.finditer(dp._measures_in_digits(text or ""))}
            | {dp._compact_name(m["size"]) for m in p.sized_one.finditer(dp._normalize_number_words(text or ""))})


def _weigh_the_one_serving(text: str, foods: re.Pattern) -> str:
    """"350g짜리 비빔밥 1그릇" / "비빔밥 350g짜리 1그릇" -> "비빔밥 350g". Not with more of it behind ("… 하나 먹고 하나 더")."""
    dp, p = _parser()

    def weighed(m: re.Match) -> str:
        what = m["what"].strip()
        food = _food_before(what, len(what), foods) if what else None
        if dp._ONE_MORE_RE.search(text, m.end()) or what and not (
                food and re.fullmatch(rf"(?:{dp._DESCRIBING}){{0,2}}", what[:food.start()])):
            return m.group()
        return f"{what} {m['size']}".lstrip()

    return p.sized_one.sub(weighed, text)


def without_unclear_counts(text: str, names=()) -> tuple[str, set[str]]:
    """The text without the counts that give no single amount ("100~150g", "150g인지 200g인지", "몇백 g", or "연어랑 두부 합쳐서 300g" for
    either food), and the compact `names` they were about: how much of those was eaten stays open. A count corrected right
    behind it is no loss: the last one is left for the correction."""
    dp, p = _parser()
    said, spans, bodies, together = dp._normalize_number_words(text or ""), [], _bodies(dp, names), {}
    for m in p.total.finditer(said):
        summed = _foods_of_total(said, m, bodies) if dp._measure(_number(m["qty"]), dp._unit_of(m["qty"])) else None
        if summed is not None and (summed or not names):
            again = p.corrected_next.match(said, m.end())  # "… 아니 400g" is a total too
            spans.append((m.start(), (again or m).end(), ""))
            together[m.start()] = summed
    for m in p.between.finditer(said):
        if m["unit"] in (None, "") or dp._same_unit(m["unit"], dp._unit_of(m["high"])):
            if float(m["low"]) < _number(m["high"]):
                spans.append((m.start(), m.end(), m["high"]))
    spans += [(m.start(), m.end(), m["high"]) for m in p.either_or.finditer(said)]
    spans += [(m.start(), m.end(), "") for m in p.some.finditer(said)]
    if not spans:
        return text, set()
    out, end, foods = [], 0, set()
    for start, stop, last in sorted(spans):
        if start < end:
            continue
        settled = last and p.corrected_next.match(said, stop)
        if start in together:
            foods |= together[start]
        elif not settled:
            before = [(hit.end(), key) for key, body in bodies.items() for hit in re.finditer(body, said[:start], re.IGNORECASE)]
            ahead = [key for key, body in bodies.items() if re.compile(rf"\s*(?:의|짜리)?\s*{body}", re.IGNORECASE).match(said, stop)]
            listed = not before or re.compile(r"(?:랑|고|와|과|[,.!?\n])\s*$").search(said, max(before)[0], start)
            foods.update(ahead[:1] if ahead and listed else [max(before)[1]] if before else [])
        out += [said[end:start], last if settled else ", " if start in together else " "]  # "두부 (합쳐서 300g) 먹었는데 연어는 …"
        end = stop
    return "".join([*out, said[end:]]), foods


def _foods_of_total(text: str, total: re.Match, bodies: dict[str, str]) -> set[str] | None:
    """The foods without a count of their own among those listed right before the `total`; None when it is not a total of
    several foods ("연어 총 300g", "친구랑 연어 합쳐서 300g", or every food has its count)."""
    dp, p = _parser()
    begin = max([m.end() for m in dp._ATE_RE.finditer(text, max(0, total.start() - 80), total.start())]
                + [m.end() for m in dp._HARD_BREAK_RE.finditer(text, max(0, total.start() - 80), total.start()) if "," not in m.group()],
                default=max(0, total.start() - 80))
    listed = text[begin:total.start()].strip()
    parts = [part for part in p.listed_and.split(listed)
             if part.strip() and not dp._names_no_food(p.count.sub(" ", part)) and not dp._OTHER_PERSON_RE.search(part)]
    if len(parts) < 2 or all(p.count.search(part) for part in parts):
        return None
    return {key for key, body in bodies.items()
            if (named := re.search(body, listed, re.IGNORECASE)) and not p.count.match(listed[named.end():].lstrip())}


def restate_measures(text: str, names) -> str:
    """With the foods known: "연어랑 두부 각각 150g" -> "연어 150g이랑 두부 150g", "연어랑 두부 180g, 90g" -> "연어 180g이랑 두부 90g", and an
    order in kg or L in the g or ml of what is told of it at the same meal ("우유 1L 사서 300ml 남겼어" -> "우유 1000ml …"), so that the
    two can be subtracted."""
    dp, p = _parser()
    said = dp._normalize_number_words(text or "")
    names = [name for name in names if not p.only_somebody.fullmatch(name.strip())]  # "친구가 600g": still of the food before
    foods, bodies = _any_food(dp, names), _bodies(dp, names)
    now = _give_in_order(_next_to_the_food(said, foods), foods)
    now = _give_each(now, foods, shared=dp._share_divisor(now) != 1.0)
    counts = [(qty, food, dp._measure(_number(qty.group()), dp._unit_of(qty.group()))) for qty, food in dp._counted_foods(now, bodies)]
    for n in reversed(range(len(counts))):
        qty, food, size = counts[n]
        if food and size and dp._unit_of(qty.group()) not in _FINE_UNITS and not dp._ATE_AFTER_RE.match(now, qty.end()) and any(
                other == food and part and part[0] == size[0] and dp._unit_of(later.group()) in _FINE_UNITS
                and not dp._MEAL_TIME_RE.search(now, qty.end(), later.start()) for later, other, part in counts[n + 1:]):
            now = f"{now[:qty.start()]}{dp._fmt_number(size[1])}{size[0]}{now[qty.end():]}"
    return text if now == said else now


_FINE_UNITS = frozenset({"g", "그램", "그람", "ml", "cc", "미리", "밀리", "밀리리터"})


def _next_to_the_food(text: str, foods: re.Pattern) -> str:
    """"연어 집에서 180g" / "연어, 구운 거 180g" -> "연어 180g": where and how it was eaten hides from the later rules whose weight that is, and
    what a correction or a leftover changes. Who ate, a meal and what was put or given somewhere ("냉장고에 180g 넣고") stay, and so
    does a weight in front of its own food ("연어, 구운 80g의 두부")."""
    dp, p = _parser()
    for count in reversed(list(p.count.finditer(text))):
        qty = count.group().strip()
        food = _last(foods.finditer(text, 0, count.start())) if dp._measure(_number(qty), dp._unit_of(qty)) else None
        between = p.between_words.fullmatch(text, food.end(), count.start()) if food else None
        if (between and not p.of_what_follows.match(text, count.end()) and not _food_behind(text, count.end(), foods)
                and all(dp._only_describes(word) and not p.put_or_given.search(word)
                        for word in p.host_or_cook.sub("", between["words"]).split())):
            text = f"{text[:between.start('gap')]} {qty}{text[count.end():]}"
    return text


def _listed_foods(text: str, first: re.Match, foods: re.Pattern) -> list[re.Match]:
    """`first` and the foods joined to it without a count between them."""
    listed = [first]
    while (joint := _parser()[1].next_food.match(text, listed[-1].end())) and (food := foods.match(text, joint.end())):
        listed.append(food)
    return listed


def _give_in_order(text: str, foods: re.Pattern) -> str:
    """As many weights as foods listed before them: each food's own. What follows them must be no further food."""
    dp, p = _parser()
    out, end = [], 0
    for first in foods.finditer(text):
        listed = _listed_foods(text, first, foods)
        if first.start() < end or len(listed) < 2 or not (told := p.in_order.match(text, listed[-1].end())):
            continue
        counts = [count.group().strip() for count in p.count.finditer(told["counts"])]
        after = p.marker.split(re.compile(r"[^,.!?\n]*").match(text, told.end()).group())[0]
        if (len(counts) != len(listed) or not all(dp._measure(_number(count), dp._unit_of(count)) for count in counts)
                or not dp._names_no_food(dp._ATE_RE.sub(" ", p.was.sub(" ", after, count=1)))):
            continue
        out += [text[end:first.start()], "이랑 ".join(f"{food.group()} {count}" for food, count in zip(listed, counts))]
        end = told.end()
    return "".join([*out, text[end:]])


def _give_each(text: str, foods: re.Pattern, *, shared: bool) -> str:
    """The weight said for each of the foods listed before it. In a `shared` log "각각" and "씩" may mean the people; "둘 다" does not."""
    dp, p = _parser()
    out, end = [], 0
    for first in foods.finditer(text):
        listed = _listed_foods(text, first, foods)
        count, in_order = p.each.match(text, listed[-1].end()), p.in_order.match(text, listed[-1].end())
        if (first.start() < end or len(listed) < 2 or count is None or not (count["each"] or count["per"])
                or (shared and not (count["each"] or "").endswith("다"))
                or (in_order and not _food_behind(text, in_order.end(), foods))  # "각각 150g, 90g", not "각각 150g, 190ml 두유"
                or not dp._measure(_number(count["qty"]), dp._unit_of(count["qty"]))):
            continue
        out += [text[end:first.start()], "이랑 ".join(f"{food.group()} {count['qty']}" for food in listed)]
        end = count.end()
    return "".join([*out, text[end:]])


# ---------- who was at the table ----------

def restate_people(text: str, names=()) -> str:
    """The number of people, and their correction, as "둘이서". Read before the parser's own corrections.
    With the logged `names`, "아니 3개 만두" is put in the usual order too."""
    dp, p = _parser()
    names = [name for name in names if not p.gift_talk.search(name)]  # the regex parse lists "동생한테", "줬어"
    text = text or ""
    if not dp._RETRACTION_RE.search(text):  # "동생은 만두 6개 아니 5개": first the correction, then `restate_portions`
        text = _say_whose_count(text)
    text = p.persons.sub(lambda m: _together(dp._people_count(m["n"])), text)
    text = p.respectively.sub(r"\g<people> 각자", text)
    text = _count_company(_one_each(_without_sums(p.per_head.sub("1인당 ", text))))
    if not dp._RETRACTION_RE.search(text):
        return _say_my_part(text, names)
    text, foods = _correct_to_alone(text), _any_food(dp, names)
    for _ in range(4):  # "둘이서 … 아니 셋이서 … 아니 넷이서"
        before, text = text, _correct_people_of_food(_correct_people(text), foods)
        if text == before:
            break
    return _say_my_part(_correct_the_count_told(_count_behind_corrected_food(text, foods), foods, _bodies(dp, names)), names)


def _say_whose_count(text: str) -> str:
    """The eater's part said without a verb, in the words the other rules read: "내가 먹은 건 만두 4개, 동생은 만두 6개" -> "나는
    만두 4개, ", "내 몫은 6개, 2개 남겼어" -> "내가 4개 먹었어"."""
    said = _parser()[0]._normalize_number_words(text)
    now = _without_their_counts(_without_what_i_left(said))
    return text if now == said else now


def _without_what_i_left(text: str) -> str:
    """The leftover is taken off a part that was only allotted ("내 몫은 6개, 2개 남겼어", "나는 6개, 그중 2개 남겼어"), never off one that
    was eaten ("내가 먹은 건 6개, 2개 남겼어"). "나는 6개, 2개 남겼어" may be either and stays as it is."""
    dp, p = _parser()

    def restated(part: re.Match) -> str:
        food, got, left, rest = part["food"] or "", part["got"], part["left"], part["rest"]
        if p.asked.match(text, part.end()) or p.not_who_ate.search(food) or part["me"] and not (part["took"] or part["of"]):
            return part.group()
        if part["ate"]:
            return part.group() if rest else f"나는 {food} {got} 먹고 {left} {part['verb']}"
        eaten = _number(got) - _number(left)
        if dp._unit_of(got) != dp._unit_of(left) or eaten <= 0 or rest and abs(_number(rest) - eaten) > 0.01:
            return part.group()  # what they say they ate does not add up either
        return dp._i_ate(food, eaten, re.sub(r"^[\d.\s]+", "", got), part.group())

    return p.left_of_mine.sub(restated, text)


def _without_their_counts(text: str) -> str:
    """Next to a count of the eater, "동생은 만두 6개" or "언니 몫은 약과 7개" is no intake, with or without a verb. A bare "나는 만두 4개"
    counts only when the log has no verb of eating, or one at its end; the parser's rules read the others."""
    dp, p = _parser()
    out, end, ate = [], 0, list(dp._ATE_RE.finditer(text))
    one_verb = not ate or len(ate) == 1 and p.after_it.fullmatch(text, ate[0].end())
    mine = [m for m in p.my_count.finditer(text) if m["said"] or one_verb]
    for theirs in p.their_count.finditer(text) if mine else ():
        food, unit, verb = theirs["food"] or "", dp._unit_of(theirs["qty"]), theirs["verb"] or ""
        rest = f"{text[:theirs.start()]}\n{text[theirs.end():]}"
        if theirs["name"]:  # any other name only with the eater's dish, or with what is left of the order: it may be a food
            counts = set() if food else {_number(qty.group()) for qty in p.count.finditer(rest) if dp._unit_of(qty.group()) == unit}
            is_theirs = ((_counts_dish(rest, food, unit) or counts & {_number(theirs["qty"]) + count for count in counts})
                         and not (dp._is_known_food(theirs["name"]) or dp._names_no_food(theirs["name"]) or dp._MEAL_TIME_RE.search(theirs["name"])))
        else:  # not "동생이 사준 만두 6개"
            is_theirs = _counts_dish(rest, food, unit) or not (
                " " in food and ((ord(food.split()[0][-1]) - 0xAC00) % 28 in (4, 8) or p.a_clause_in_it.search(food)))
        if (is_theirs and p.my_count.search(rest) and not dp._MEAL_WORD_RE.search(food)
                and not p.asked.match(text, theirs.end()) and not p.unclear.search(verb)):
            out.append(text[end:theirs.start()])
            end = theirs.end()
            while (not verb or verb.endswith("고")) and (more := p.listed_next.match(text, end)) and _counts_dish(
                    text[:theirs.start()], more["food"], dp._unit_of(more["qty"])):
                end = more.end()  # "나는 만두 4개, 김밥 1줄, 동생은 만두 6개, 김밥 2줄"
    # "내가 먹은 건 만두 4개" alone leaves the regex parse a food called "먹 건 만두"
    return p.my_count.sub(lambda m: "나는 " if out or m["said"] and m["food"] and not p.a_clause_in_it.search(m["food"]) else m.group(),
                          "".join([*out, text[end:]]))


def _counts_dish(text: str, food: str, unit: str) -> bool:
    """`text` counts that very dish in `unit`."""
    body = r"\s*".join(map(re.escape, _parser()[0]._compact_name(food)))
    return bool(food) and bool(re.search(rf"(?<![가-힣A-Za-z]){body}\s*\d[\d.]*\s*{re.escape(unit)}", text, re.IGNORECASE))


def _together(people: int) -> str:
    return {2: "둘이서", 3: "셋이서", 4: "넷이서"}.get(people, f"{people}명이서")


def _without_sums(text: str) -> str:
    """"각자 5개씩 합쳐서 15개", "점심에 3개 저녁에 4개 합쳐서 7개": the sum of the counts just said is no further count. Any other
    total ("나는 총 7개") is one, and only loses the word."""
    dp, p = _parser()
    said, out, end = dp._normalize_number_words(text), [], 0
    totals = list(p.sum_of.finditer(said))
    written = [(count, dp._unit_of(count.group())) for count in p.count.finditer(said)] if totals else []
    for total in totals:
        unit, number = dp._unit_of(total["qty"]), _number(total["qty"])
        counts = [count for count, its_unit in written if count.end() <= total.start() and its_unit == unit]
        if not counts:
            continue
        last, before = counts[-1], counts[-2].end() if len(counts) > 1 else 0
        each = dp._EACH_AFTER_RE.match(said, last.end()) or dp._EACH_WORD_RE.search(said, before, last.start())
        sums = accumulate(_number(count.group()) for count in reversed(counts))
        between = dp._ONE_MORE_RE.sub(" ", dp._ATE_RE.sub(" ", said[last.end():total.start()]))
        if ((each and number > _number(last.group()) or any(abs(part - number) < 0.01 for part in sums))
                and dp._names_no_food(between) and not dp._EATER_RE.search(between) and not dp._MEAL_TIME_RE.search(between)):
            out.append(said[end:total.start()])
            end = (dp._COUNT_TAIL_RE.match(said, total.end()) or total).end()
    return p.total_word.sub("", "".join([*out, said[end:]]) if out else text)


def _one_each(text: str) -> str:
    """"콜라 2캔 하나씩" -> "콜라 2캔 1캔씩": 하나 alone would be a piece, which weighs something else than a can. In "콜라 2캔
    시켜서 나는 만두 7개, 콜라는 하나씩" it is the unit of 콜라, not the last one."""
    dp, p = _parser()
    hit = re.search(r"(?<![가-힣])하나씩", text)
    said = dp._normalize_number_words(text[:hit.start()]) if hit else ""
    word, counts = re.search(r"([가-힣A-Za-z]+?)(?:은|는|도|을|를)?\s*$", said), list(p.count.finditer(said))
    counted = next((count for count in reversed(counts) if word and said.endswith(word[1], 0, count.start())), _last(counts))
    if counted is None or _number(counted.group()) <= 1 or dp._unit_of(counted.group()) in dp.GRAM_LIKE_UNITS:
        return text
    return f"{text[:hit.start()]}1{dp._unit_of(counted.group())}씩{text[hit.end():]}"


def _count_company(text: str) -> str:
    """"남편이랑 피자 1판 나눠 먹었어" -> "둘이서 피자 1판 나눠 먹었어", only when a dish was shared in that very clause and
    nothing else tells the number of people."""
    dp, p = _parser()

    def counted(company: re.Match) -> str:
        before = text[:company.start()]
        rest = p.sentence_end.split(text[company.end():], maxsplit=1)[0]
        share = p.shared_dish.search(rest)
        if share is None or dp._ATE_RE.search(rest, 0, share.start()) or dp._PERSON_JUST_BEFORE_RE.search(before):
            return company.group()  # "동생 친구랑": one person or two
        clause = before[max((ate.end() for ate in dp._ATE_RE.finditer(before)), default=0):] + rest[:share.start()]
        people = len(p.person.findall(company.group())) + 1
        if people > 10 or "혼자" in clause or p.people.search(clause) or dp._COMPANIONS_RE.search(clause):
            return company.group()
        return _together(people)

    return p.company.sub(counted, text)


def _correct_people(text: str) -> str:
    """"피자 1판 둘이서 먹었어 아니 셋이서" -> "피자 1판 셋이서 먹었어". Food said along with it is corrected by the parser."""
    _dp, p = _parser()
    for again in p.people_again.finditer(text):
        was = _last(p.people.finditer(text, 0, again.start()))
        if was is None:
            continue
        now = again["now"] + ("서" if again["now"].endswith("이") else "")
        between, rest = text[was.end():again.start()], text[again.end():]
        if re.fullmatch(r"\s*(?:가|은|는)?\s*", between):  # "둘이서가 아니라 셋이서 만두 9개"
            return f"{text[:was.start()]}{now}{text[again.end('now'):]}"
        if again["tail"] or p.said_all.match(rest):
            return f"{text[:was.start()]}{now}{between}{rest}"
        if p.food_count.match(rest):  # "아니 셋이서 만두 9개 먹었어"
            return f"{text[:was.start()]}{now}{between}{text[again.start():again.start('now')]}{rest}"
    return text


def _correct_to_alone(text: str) -> str:
    """"둘이서 피자 1판 먹었어 아니 나 혼자 먹었어" -> "피자 1판 먹었어": nobody shared that meal."""
    dp, p = _parser()
    alone = p.alone_again.search(text)
    was = _last(p.people.finditer(text, 0, alone.start())) if alone else None
    if (was is None or alone["said"].endswith("고") or p.unclear.search(alone["said"]) or p.asked.match(text, alone.end())
            or dp._MEAL_WORD_RE.search(text, was.end(), alone.start())):
        return text
    return f"{text[:was.start()]}{text[was.end():alone.start()]} {text[alone.end():]}"


def _correct_people_of_food(text: str, foods: re.Pattern) -> str:
    """"피자 1판은 둘이서 먹고 만두는 셋이서 먹었어 아니 피자는 넷이서": the phrase that stands right behind that food."""
    _dp, p = _parser()
    for marker in p.marker.finditer(text):
        food = foods.match(text, marker.end())
        again = p.people_of_food.match(text, food.end()) if food else None
        if again is None or not (again["tail"] or p.said_all.match(text, again.end())):
            continue
        for named in foods.finditer(text, 0, marker.start()):
            count = p.count.match(text, named.end()) or named
            was = p.people_of_food.match(text, count.end(), marker.start())
            if was and named.group() == food.group():
                return f"{text[:was.start('now')]}{again['now']}{text[was.end('now'):marker.start()]}{text[again.end():]}"
    return text


def _count_behind_corrected_food(text: str, foods: re.Pattern) -> str:
    """"아니 3개 만두" -> "아니 만두 3개": the parser takes a count without a food in front of it for the last food."""
    dp, p = _parser()
    said = dp._normalize_number_words(text)
    for again in p.count_again.finditer(said):
        food = foods.match(said, again.end())
        if food and p.name_end.match(said, food.end()):
            return f"{said[:again.start('qty')]}{food.group()} {again['qty']}{said[food.end():]}"
    return text


def _correct_the_count_told(text: str, foods: re.Pattern, bodies: dict) -> str:
    """"만두 10개 시켜서 4개 먹고 3개 남겼어 아니 5개 먹었어" -> "만두 10개 시켜서 5개 먹고 3개 남겼어", "… 4개 먹었어 아니 12개 시켰어" -> "만두 12개
    시켜서 4개 먹었어". The parser puts a corrected count in the place of the last one of that food; here its verb tells
    whether the order, the eater's part or the leftover is meant. Where the last one is meant, the parser reads it."""
    dp, _p = _parser()
    said = now = dp._normalize_number_words(text)
    for _ in range(4):  # "… 아니 5개 먹었어 아니 12개 시켰어"
        before, now = now, _correct_one_count_told(now, foods, bodies)
        if now == before:
            break
    return text if now == said else now


def _correct_one_count_told(text: str, foods: re.Pattern, bodies: dict) -> str:
    dp, p = _parser()
    every_count = None
    for marker in p.marker.finditer(text):
        swaps, elsewhere, end = {}, False, marker.end()
        while True:  # "아니 5개 먹고 2개 남겼어"
            lead = p.aside.match(text, end)
            food = foods.match(text, lead.end())
            new = p.recount.match(text, (food or lead).end())
            if new is None or new["was"] and not p.eaten_was.search(lead.group()):
                break  # "아니 5개였어" does not tell which count it is
            every_count = dp._counted_foods(text, bodies) if every_count is None else every_count
            counts = [(qty, name) for qty, name in every_count if qty.end() <= marker.start()]
            says_me = bool(new["me"] or p.me_or_mine.search(lead.group()))
            old, is_last = _count_told_before(text, marker.start(), counts, food, new, says_me)
            if old is None or old.start() in swaps or p.unclear.search(new.group()) or p.asked.match(text, new.end()):
                swaps = {}
                break
            swaps[old.start()] = old, new["qty"]
            elsewhere, end = elsewhere or not is_last or bool(new["left"]), new.end()  # the parser corrects no leftover
            if not new.group().endswith("고"):
                break
        if swaps and elsewhere:
            return dp._with_counts(text, list(swaps.values()), marker.start(), end)
    return text


def _count_told_before(text: str, until: int, counts: list, food: re.Match | None, new: re.Match,
                       says_me: bool) -> tuple[re.Match | None, bool]:
    """(the count before `until` that tells the same as `new`, whether it is the last one of its food). None when no count
    does, when another meal lies between, or when it may as well be somebody else's."""
    dp, p = _parser()
    told = [_told_by(text, counts, n) for n in range(len(counts))]
    if not counts or told[-1] is None or dp._OTHER_DENIAL_RE.search(text, counts[-1][0].end(), until):
        return None, False
    key, unit = dp._compact_name(food.group()) if food else counts[-1][1], dp._unit_of(new["qty"])
    of_food = [n for n, (_qty, name) in enumerate(counts) if name and name == key]
    tells = "ate" if new["was"] else new.lastgroup
    alike = [n for n in of_food if told[n] == tells and dp._unit_of(counts[n][0].group()) == unit]
    if tells == "ate":
        alike = [n for n in alike if n != of_food[0] and _is_the_eaters(text, counts, n)]  # the first one is the order
        if not says_me and not (told[-1] != "ate" or _is_the_eaters(text, counts, len(counts) - 1)):
            return None, False  # "나는 4개 먹고 친구는 6개 먹었어 아니 5개 먹었어": who had 5
    if new["ordered"] and not alike and of_food:  # "둘이서 만두 10개 먹었는데 나는 4개 먹었어 아니 12개 시켰어": the table's 10
        first = counts[of_food[0]][0]
        if (told[of_food[0]] == "ate" and dp._unit_of(first.group()) == unit and dp._share_divisor(text[:first.start()]) != 1.0
                and not p.me_or_mine.search(text, 0, first.start())):
            alike = of_food[:1]
    if not alike or dp._MEAL_TIME_RE.search(text, counts[alike[-1]][0].end(), until):
        return None, False
    return counts[alike[-1]][0], alike[-1] == of_food[-1]


def _told_by(text: str, counts: list, n: int) -> str | None:
    """Whether the count was "ordered", "ate" or "left", by the verb behind it or behind the list it stands in."""
    _dp, p = _parser()
    for qty, _food in counts[n:]:
        if told := p.told.match(text, qty.end()):
            return told.lastgroup
        if not p.listed.match(text, qty.end()):
            return None
    return None


def _is_the_eaters(text: str, counts: list, n: int) -> bool:
    """Nobody else is named with that count: neither a person nor a name that is no food."""
    dp, p = _parser()
    (qty, food), begin = counts[n], counts[n - 1][0].end() if n else 0
    lead = dp._ATE_RE.sub(" ", dp._ORDER_VERB_RE.sub(" ", p.left_word.sub(" ", text[begin:qty.start()])))
    lead = re.sub(r"\s*".join(map(re.escape, food or "")), " ", lead, flags=re.IGNORECASE)
    return dp._names_no_food(lead) and not dp._ANOTHERS_AFTER_QTY_RE.match(text, qty.end())


# ---------- the eater's part, told by somebody else's count or in looser words ----------

def _say_my_part(text: str, names) -> str:
    """"둘이서 만두 10개 먹었는데 친구가 6개 먹었어" -> "… 아니 내가 만두 4개 먹었어", which the rules for a dish named again read. Only
    for a counted order that everybody shared; what the text does not settle stays as it was written. Read before
    the parser's corrections, which take "아니 동생이 6개 먹었어" for a new count of the order."""
    dp, p = _parser()
    names, people = [name for name in names if not p.somebody_named.search(name)], int(dp._share_divisor(text))
    text = _without_gifts(text, names, people)
    if not names or people < 2 or any(int(dp._share_divisor(m.group())) != people for m in dp._SHARE_RE.finditer(text)):
        return text
    said, foods, bodies = dp._normalize_number_words(text), _any_food(dp, names), _bodies(dp, names)
    now = _count_that_came_to_me(_what_others_left(said, foods, bodies, people), foods, bodies)
    return text if now == said else now


def _without_gifts(text: str, names, people: int) -> str:
    """"만두 10개 시켜서 4개는 동생 줬어" -> "만두 10개 시켜서 아니 내가 만두 6개 먹었어". Next to a count the eater had ("나는 5개 먹고 3개는
    동생 줬어") the gift is only taken out. A gift that does not settle who had the rest stays as it was written."""
    dp, p = _parser()
    said = now = dp._normalize_number_words(text)
    if not names or not (p.receiver.search(said) or p.given_after.search(said)):
        return text
    foods, bodies = _any_food(dp, names), _bodies(dp, names)
    for _ in range(4):  # one food at a time, the last one first
        before, now = now, _without_last_gift(now, foods, bodies, people)
        if now == before:
            break
    return text if now == said else now


def _without_last_gift(text: str, foods: re.Pattern, bodies: dict, people: int) -> str:
    dp, p = _parser()
    counts, gifts = dp._counted_foods(text, bodies), {}  # end of the count -> (start, end, count, food)
    for who in p.receiver.finditer(text):
        food, topic = foods.match(text, who.end()), _topic_before(text, who.start(), foods)
        count = p.count.match(text, p.particle.match(text, food.end()).end() if food else who.end())
        if count and (gave := p.gave.match(text, count.end())):
            gifts[count.end()] = (topic or who).start(), gave, count, food or topic
    for count, _food in counts:
        if gave := p.given_after.match(text, count.end()):
            food = _topic_before(text, count.start(), foods)
            gifts[count.end()] = (food or count).start(), gave, count, food
    if not gifts or any(p.unclear.search(gave["gave"]) or p.asked.match(text, gave.end()) for _start, gave, _count, _food in gifts.values()):
        return text

    def given_food(start: int, count: re.Match, food: re.Match | None) -> str | None:
        if food:
            return dp._compact_name(food.group())
        ordered = [(qty, name) for qty, name in counts if name and qty.end() <= start and qty.end() not in gifts]
        alike = {name for qty, name in ordered if dp._unit_of(qty.group()) == dp._unit_of(count.group())}
        alike = alike or {name for _qty, name in ordered}
        return alike.pop() if len(alike) == 1 else None

    spans = sorted(((start, gave.end(), count, given_food(start, count, food)) for start, gave, count, food in gifts.values()),
                   key=lambda span: span[:2])
    key = spans[-1][3]
    given = [span for span in spans if span[3] == key]
    order = next((qty for qty, name in counts if name == key and qty.end() <= given[0][0]), None)
    if (key is None or order is None or not re.fullmatch(r"[가-힣A-Za-z]+", key) or dp._EACH_AFTER_RE.match(text, order.end())
            or dp._MEAL_TIME_RE.search(text, order.end(), given[-1][1])):
        return text
    meal = dp._MEAL_TIME_RE.search(text, given[-1][1])
    until, unit = meal.start() if meal else len(text), dp._unit_of(order.group())

    # the other counts of that food: the eater's own, a leftover, or somebody else's
    parts, own = [span[:3] for span in given], False
    ends = [qty.end() for qty, _name in counts] + [end for _start, end, _count, _key in spans]
    for qty, name in counts:
        if name != key or not order.end() <= qty.start() < until or qty.end() in gifts:
            continue
        lead = p.rest_word.sub(" ", text[max(end for end in ends if end <= qty.start()):qty.start()])
        if (dp._OTHER_PERSON_RE.search(lead) or dp._ANOTHERS_AFTER_QTY_RE.match(text, qty.end())
                or dp._EACH_AFTER_RE.match(text, qty.end())):
            return text
        if left := p.left_over.match(text, qty.start()):
            parts.append((qty.start(), left.end(), qty))
        elif dp._names_no_food(re.sub(bodies[key], " ", dp._ATE_RE.sub(" ", lead), flags=re.IGNORECASE)):
            own = True
    parts.sort(key=lambda part: part[0])
    begin, stop = parts[0][0], parts[-1][1]
    ate_before = dp._ATE_RE.search(text, order.end(), begin)
    if own or ate_before and _marker_before(text, begin) == begin:  # "만두 10개 먹고 동생한테 4개 줬어": the 10 were eaten
        if people > 1 and not p.me_or_mine.search(text, order.end()):
            return text
        for start, end, _count, _key in reversed(given):
            rest = p.rest_ahead.match(text, end)  # "(4개는 동생 주고) 나머지 6개는 내가 먹었어"
            text = f"{text[:start]} {text[rest.end() if rest else end:]}"
        return text

    mine = p.then_ate.match(text, stop, until)  # "(4개 주고) 먹었어", "(4개 주고) 나머지는 내가 먹었어"
    stop = mine.end() if mine else stop
    around, end = [], order.end()
    for start, gift_end, _count, _key in spans:  # what is told besides the gifts
        around.append(text[end:max(end, start)])
        end = max(end, gift_end)
    sentence = p.sentence_end.search(text, stop)
    around.append(text[max(end, stop):sentence.start() if sentence else len(text)])
    rest = _number(order.group()) - sum(_number(count.group()) for _start, _end, count in parts)
    if (rest < 0.001 or any(dp._unit_of(count.group()) != unit for _start, _end, count in parts)
            or any(text[a[1]:b[0]].strip(" ,") for a, b in zip(parts, parts[1:]))
            or (people > 1 or p.company.search(text)) and not (mine and mine["rest"] and (mine["me"] or mine["i"]))
            or not (mine or ate_before or dp._ORDER_VERB_RE.search(text, order.end(), begin))  # it was only cooked
            or mine and p.unclear.search(mine["ate"]) or p.asked.match(text, stop)
            or p.rest_word.search(text, stop, until) or any(map(dp._OTHER_PERSON_RE.search, around))):
        return text
    ate = "먹고" if text[:stop].endswith("고") else "먹었어"
    return f"{text[:_marker_before(text, begin)]} 아니 내가 {key} {dp._fmt_number(rest)}{unit} {ate}{text[stop:]}"


def _what_others_left(text: str, foods: re.Pattern, bodies: dict, people: int) -> str:
    """The order without what each of the others had and what was left over. When only some of them are counted, the
    rest is for several people: their counts are taken out and the order is shared evenly, as without them."""
    dp, p = _parser()
    counts, theirs = dp._counted_foods(text, bodies), []  # (start, count, how it goes on, food, who)
    for who in p.someone.finditer(text):
        food = foods.match(text, who.end())
        count = p.count.match(text, p.particle.match(text, food.end()).end() if food else who.end())
        if count:
            topic = _topic_before(text, who.start(), foods)
            theirs.append(((topic or who).start(), count, p.they_had.match(text, count.end()), food or topic, who))
    for count, _food in counts:
        if had := p.someone_had.match(text, count.end()):
            food = _food_before(text, count.start(), foods)
            theirs.append(((food or count).start(), count, had, food, had))
    theirs.sort(key=lambda part: part[0])
    if not theirs or any(had is None or who["more"] or had["ate"] and (p.unclear.search(had["ate"]) or p.asked.match(text, had.end()))
                         for _start, _count, had, _food, who in theirs):
        return text  # "친구가 4개 남겼어", "친구들이 6개", "친구가 6개 먹었나"
    of_order: dict[int, tuple] = {}
    for part in theirs:
        order = _order_before(dp, counts, theirs[0][0], part[3], part[1])
        if order is None:
            return text
        of_order.setdefault(order[0].start(), (*order, []))[2].append(part)
    out, end = [], 0
    for order, food, parts in sorted(of_order.values(), key=lambda group: group[2][0][0]):
        begin, stop, had = parts[0][0], parts[-1][2].end(), parts[-1][2]
        sentence = p.sentence_end.search(text, stop)
        until = sentence.start() if sentence else len(text)
        if (had["ate"] is None or len({dp._compact_name(part[4]["who"]) for part in parts}) < len(parts) or len(parts) >= people
                or any(text[a[2].end():b[0]].strip(" ,") for a, b in zip(parts, parts[1:]))
                or any(name == food and order.end() <= qty.start() < begin for qty, name in counts)
                or p.me_or_mine.search(text, order.end(), until) or dp._MEAL_TIME_RE.search(text, order.end(), stop)):
            return text
        rest = _number(order.group()) - sum(_number(part[1].group()) for part in parts)
        known, unit = len(parts) == people - 1, dp._unit_of(order.group())
        left = p.left_over.match(text, stop) if known else None
        if left and dp._unit_of(left["qty"]) == unit:
            rest, stop = rest - _number(left["qty"]), left.end()
        goes_on = text[:stop].endswith("고")
        told = {part[1].end() for part in theirs}
        if abs(rest) < 0.001 or goes_on and known and any(qty.end() not in told for qty in p.count.finditer(text, stop, until)):
            return text  # nothing was left for the eater; "친구가 6개 먹고 콜라 1캔 마셨어": whose can
        out.append(text[end:_marker_before(text, begin)])
        if known and rest > 0:
            out.append(f" 아니 내가 {food} {dp._fmt_number(rest)}{unit} {'먹고' if goes_on else '먹었어'}")
        end = stop
    return "".join([*out, text[end:]])


def _count_that_came_to_me(text: str, foods: re.Pattern, bodies: dict) -> str:
    """"내 접시에 7개 담아 먹었어", "내가 제일 많이 먹어서 6개 먹었어": the eater's count, when it is a part of one order."""
    dp, p = _parser()
    found = [(mine, count, got) for mine in p.came_to_me.finditer(text) if (count := p.count.match(text, mine.end()))
             and (got := p.got.match(text, count.end()))]
    if len(found) != 1 or _my_count(text, foods):
        return text
    (mine, count, got), = found
    topic = _topic_before(text, mine.start(), foods)
    begin = (topic or mine).start()
    order = _order_before(dp, dp._counted_foods(text, bodies), begin, topic, count)
    if (order is None or _number(count.group()) >= _number(order[0].group()) or p.unclear.search(got.group())
            or p.asked.match(text, got.end()) or dp._MEAL_TIME_RE.search(text, order[0].end(), got.end())):
        return text
    return f"{text[:_marker_before(text, begin)]} 아니 내가 {order[1]} {count.group().strip()} 먹었어{text[got.end():]}"


def _topic_before(text: str, end: int, foods: re.Pattern) -> re.Match | None:
    """The food of "만두는 (친구가 6개 먹었어)"."""
    return _food_before(text, _parser()[1].topic_end.search(text, max(0, end - 40), end).start(), foods)


def _order_before(dp, counts: list, until: int, food: re.Match | None, part: re.Match) -> tuple[re.Match, str] | None:
    """(count, food) of the one order before `until` that `part` is a part of: of that food, or else in that unit."""
    key, unit = food and dp._compact_name(food.group()), dp._unit_of(part.group())
    orders = [(qty, name) for qty, name in counts if name and qty.end() <= until
              and (name == key if key else dp._unit_of(qty.group()) == unit)]
    if (len(orders) != 1 or dp._unit_of(orders[0][0].group()) != unit or not re.fullmatch(r"[가-힣A-Za-z]+", orders[0][1])
            or dp._EACH_AFTER_RE.match(orders[0][0].string, orders[0][0].end())):
        return None
    return orders[0]


def _marker_before(text: str, begin: int) -> int:
    """Where the "아니" right before the clause at `begin` stands, or `begin`."""
    opened = _clause_open(text, begin)
    return opened.start("marker") if opened and opened["marker"] else begin


# ---------- a food of the log named again, only to tell who had it ----------

def restate_who_had(text: str, names=None, *, listed: bool = False) -> str:
    """"아니 콜라는 내 거였어" / "콜라 1캔은 내 거였어" as "콜라는 내가 먹었어" / "내가 콜라 1캔 먹었어", which the parser's own rules
    give to the eater. Such a clause is no second portion, but the regex parse would log one: `listed` is the text for
    that parse, without these clauses. Before the foods are known (no `names`), any word said twice may be one."""
    dp, p = _parser()
    said = dp._normalize_number_words(text or "")
    now = p.one_more.sub(r"\g<1> 또 ", said)  # 또 is known to be no food
    out, end = [], 0
    for start, stop, again, wording in _who_had(now, names):
        if start < end:
            continue
        if listed and again:  # "아니 사실 콜라는 …": 사실 goes with it
            opened, stop, wording = _clause_open(now, start), p.after_it.match(now, stop).end(), " "
            start = max(end, opened.start("aside")) if opened else start
        out += [now[end:start], wording]
        end = stop
    now = "".join([*out, now[end:]])
    return text if now == said else now


def _who_had(text: str, names) -> list[tuple[int, int, bool, str]]:
    """(start, end, names a logged food again, its new wording) of these clauses. A clause of another meal, or one that is
    neither a correction nor about a shared dish ("콜라 1캔 마셨어. 콜라는 내가 마셨어"), is not among them."""
    dp, p = _parser()
    found, after, corrects = [], -1, False  # `after`: the end of the clause before, which may have had the marker
    for who in sorted([*p.who_had.finditer(text), *p.i_had.finditer(text)], key=lambda m: m.start()):
        get, i_first = who.groupdict().get, who.re is p.i_had  # "콜라는 내가 먹었어" / "아니 내가 콜라 먹었어"
        start, stop, topic = who.start("me") if i_first else who.start(), who.end(), get("topic")
        mine, count = i_first or get("mine"), get("some") or get("part") or get("was") or get("qty")
        ate = "먹고" if who["who"].endswith("고") else "먹었어"
        unclear = bool(get("no") or get("other") or p.unclear.search(who["who"]) or p.asked.match(text, stop))
        opened = _clause_open(text, start)
        if mine and not i_first and opened and opened["marker"]:  # "아니 내 거였어": no food is named
            if get("qty") and get("own") and not unclear:
                found.append((start, stop, False, f" {count}는 내가 {ate}"))
            elif not (count or get("more") or opened["meal"]):
                only = len({dp._compact_name(name) for name in names or ()}) == 1 and not unclear
                found.append((start, stop, True, f" {names[0]}는 내가 {ate}" if only else ""))
            continue
        # "떡볶이 내가 먹었어": 이 may be a particle or the end of the name
        ends = [who.end("food")] if i_first else [who.end("topic"), start] if topic and not get("qty") else [start]
        begin, name = _named_before(text, ends, names)
        if name is None:
            begin = next((at for at in _word_starts(text, start) if (m := _clause_open(text, at)) and m["marker"]), None)
            if begin is not None and get("own") and not (count or unclear) and topic in (None, "은", "는"):
                # "아니 콜라는 내 거였어", and no 콜라 before: a food of its own
                found.append((begin, stop, False, f", {text[begin:start].strip()}는 내가 {ate}"))
            continue
        begin, called, together = start if i_first else begin, text[begin:start], [name]
        while not (count or i_first) and (joint := p.and_before.search(text, max(0, begin - 5), begin)):
            first, other = _named_before(text, [joint.start() + joint.group().startswith("이"), joint.start()], names)
            if not other:
                break
            begin, together = first, [other, *together]  # "피자랑 콜라는 내 거였어"
        opened, joined = _clause_open(text, begin), after >= 0 and not text[after:begin].strip(" ,")
        marked = bool(i_first or opened and opened["marker"] or joined and corrects)
        if not (marked or opened or joined):
            continue
        if names is not None:
            about_it = topic[0] in "은는만중" if topic else get("own")
            if get("other") and count or not marked and (
                    not about_it or dp._share_divisor(text[:begin]) == 1.0
                    or count and dp._compact_name(name) not in dp._compact_name(called) or get("qty") and not mine):
                continue
            if name and not get("more") and (not marked or opened and opened["meal"]):
                body = r"\s*".join(map(re.escape, dp._compact_name(name)))
                meals = {dp._meal_before(text, m.start()) for m in re.finditer(body, text[:begin], re.IGNORECASE)}
                if dp._meal_before(text, begin) not in meals:
                    continue
        again, wording = True, " ".join(f"{each}는 {'내가 ' + ate if mine else who['who']}" for each in together)
        if unclear or not name:  # a question, a denial, the dish of another person, one of two dishes: nothing is given
            wording = ""
        elif get("more"):  # "만두 2개는 내가 더 먹었어"
            again, wording = names is None, f"내가 {name} {count or ''} 또 {ate}"
        elif mine:
            wording = f"내가 {name} {count} {ate}" if count else wording
        elif get("qty"):  # "아니 피자 2판은 셋이서": the count is corrected first
            again, wording = names is None, f"{name} {count}였어. {wording}"
        found.append((begin, stop, again, wording))
        after, corrects = stop, marked
    return found


def _clause_open(text: str, at: int) -> re.Match | None:
    """What opens the clause that begins at `at`: a marker, a verb, punctuation, maybe a meal; None in "집에 와서 콜라는 …"."""
    return _parser()[1].clause_open.search(text, max(0, at - 40), at)


def _word_starts(text: str, end: int) -> list[int]:
    """Where the last three, two and one words before `end` begin."""
    words = _parser()[1].last_words.search(text, max(0, end - 40), end)
    return [words.start() + word.start() for word in re.finditer(r"\S+", words.group())] if words else []


def _named_before(text: str, ends: list[int], names) -> tuple[int, str | None]:
    """(start, logged name) of the food right before one of `ends`, when the text has named it before; the name is "" when
    it may be one of several ("만두" next to 김치 만두 and 고기 만두)."""
    dp, _p = _parser()
    for end in ends:
        for begin in _word_starts(text, end):
            called = dp._compact_name(text[begin:end])
            body = r"\s*".join(map(re.escape, called))
            if called in dp._CHATTER_WORDS or not re.search(rf"(?<![가-힣A-Za-z]){body}", text[:begin], re.IGNORECASE):
                continue
            if names is None:
                return begin, called
            exact = [name for name in names if dp._compact_name(name).lower() == called.lower()]
            longer = {name for name in names if len(called) > 1 and dp._is_short_for(called, dp._compact_name(name))}
            if exact or longer:  # "콜라" for "제로 콜라"
                return begin, exact[0] if exact else longer.pop() if len(longer) == 1 else ""
    return -1, None


def keep_meals_apart(parsed, text: str):
    """The regex parse gives every item the first meal of the log. A food eaten at two meals gets its own, so that a shared
    lunch does not divide the same food eaten alone at dinner, nor lend it a count nobody wrote. What follows
    "저녁에 혼자" is the eater's, up to the next meal. "친구가 계산했어" leaves the regex parse a food called "친구가"."""
    dp, p = _parser()
    parsed = dp.ParsedDietLog(items=[item for item in parsed.items if not p.only_somebody.fullmatch(item.food_name or "")])
    if dp._share_divisor(text) == 1.0:
        return parsed
    view, items = dp._TextView(parsed.items, text), list(parsed.items)
    for key in {key for _start, _end, key in view.mentions}:
        spots = [n for n, mention in enumerate(view.mentions) if mention[2] == key]
        eaten = [n for n, item in enumerate(items) if dp._compact_name(item.food_name) == key]
        if len(eaten) != len(spots) or len({view.meals[n] for n in spots}) < 2:
            continue
        for index, n in zip(eaten, spots):
            clause = view.text[view.clause_start(view.mentions[n][0]):view.clause_end(view.mentions[n][1])]
            items[index] = items[index].model_copy(update={"meal_type": view.meals[n]})
            if items[index].amount is None and dp._share_divisor(clause) == 1.0:
                items[index] = dp._settle(items[index], "count")
    view = dp._TextView(items, text)
    for solo in p.solo_meal.finditer(view.text):
        following = dp._MEAL_WORD_RE.search(view.text, solo.end())
        until = following.start() if following else len(view.text)
        if dp._share_divisor(view.text[solo.end():until]) != 1.0:
            continue
        for mention, index in zip(view.mentions, view.owners):
            if solo.end() <= mention[0] < until and items[index]._settled is None:
                items[index] = dp._settle(items[index], "own")
    return dp.ParsedDietLog(items=items)


# ---------- who had how much ----------

def restate_portions(text: str, names) -> str:
    """The parts of the eater as "나는 3조각" / "1캔씩". Read after the corrections, so on the final counts only."""
    dp, p = _parser()
    said = dp._normalize_number_words(text or "")
    foods, bodies = _any_food(dp, names), _bodies(dp, names)
    out = _without_workout_company(_say_whose_count(_weigh_the_one_serving(said, foods)), foods, bodies)
    if dp._share_divisor(out) != 1.0:  # the count of a shared dish is not read from a sentence with a run in it
        out = p.workout_done.sub("", out)
    out = _own_part_first(_own_dishes(out, foods), foods)
    if dp._share_divisor(out) != 1.0:
        out = _count_behind_food(_split_evenly(_own_drink_after_sharing(out, foods), foods, bodies), foods)
    return text if out == said else out


def _own_drink_after_sharing(text: str, foods: re.Pattern) -> str:
    """"둘이서 피자 1판 나눠 먹었어. 탄산수 1병 마셨어" -> "…. 나는 탄산수 1병 마셨어": the sharing ended with its sentence. Only for a soft drink of
    one person's size in a sentence of its own, behind a sentence that tells what was shared and eaten, and when nothing later is shared.
    "콜라 2병", "콜라 1.5L" and "소주 1병" may be the table's, and so may what follows "둘이서 저녁 먹었어."."""
    dp, p = _parser()
    ends = [*(stop.end() for stop in p.sentence_end.finditer(text)), len(text)]
    sentences = list(zip([0, *ends], ends))
    shared = [n for n, (begin, end) in enumerate(sentences) if dp._TOGETHER_RE.search(text, begin, end) or p.company.search(text, begin, end)]
    if len(shared) != 1:
        return text
    begin, end = sentences[shared[0]]
    if not (foods.search(text, begin, end) and p.count.search(text, begin, end) and dp._ATE_RE.search(text, begin, end)):
        return text
    for begin, end in reversed(sentences[shared[0] + 1:]):
        drink = p.own_drink.fullmatch(text[begin:end].rstrip(".!\n"))
        if drink is None or not p.fizzy.search(drink["drink"]) or p.not_one_persons.search(drink["drink"]):
            continue
        food, number, unit = foods.search(drink["drink"]), _number(drink["qty"]), dp._unit_of(drink["qty"])
        size = dp._measure(number, unit)
        if food and food.end() == len(drink["drink"]) and (size[1] <= 500 if size else number == 1 and unit in ("캔", "병", "잔", "컵")):
            at = begin + drink.start("drink")
            text = f"{text[:at]}나는 {text[at:]}"
    return text


def _without_workout_company(text: str, foods: re.Pattern, bodies: dict) -> str:
    """"둘이서 헬스하고 닭가슴살 200g 먹었어": they trained together. A dish for a table ("등산하고 피자 1판") is still
    shared, by the parser's rule for food eaten in another clause than the sharing."""
    dp, p = _parser()
    company = dp._SHARE_RE.search(text)
    if company is None or re.search(r"먹|나눠|노나|반", company.group()):
        return text
    food = foods.search(text, company.end())
    until = food.start() if food else len(text)
    workout = _last(p.workout.finditer(text, company.end(), until))
    if workout is None or dp._ATE_RE.search(text, company.end(), until) or dp._TOGETHER_RE.search(text, workout.end()):
        return text
    portions = (dp.DietParseItem(food_name=name or "", amount=_number(qty.group()), unit=dp._unit_of(qty.group()))
                for qty, name in dp._counted_foods(text, bodies))
    return text[:company.start()] + text[workout.end():] if all(map(dp._could_be_one_persons, portions)) else text


def _own_dishes(text: str, foods: re.Pattern) -> str:
    """"샐러드는 내 거였어" -> "샐러드는 내가 먹었어"; "내 라면 1개랑 떡볶이는 둘이서" -> "나는 라면 1개 먹고 떡볶이는 둘이서"."""
    dp, p = _parser()

    def mine(m: re.Match) -> str:
        named = _food_before(text, m.start(), foods) or p.count_end.search(text[:m.start()])
        return f"는 내가 {'먹고' if m['is'].endswith('고') else '먹었어'}" if named else m.group()

    # "내 쪽은 6개였어" -> "나는 6개였어", "내 몫은 1/4이었어" -> "나는 1/4 먹었어"
    text = p.my_share_was.sub(r"나는 \g<part> 먹었어", p.my_share_of.sub("나는 ", p.is_mine.sub(mine, text)))
    if dp._share_divisor(text) == 1.0:
        return text
    out, end = [], 0
    for my in p.my.finditer(text):
        food = foods.match(text, my.end())
        if food is None:
            continue
        dish = p.count.match(text, food.end()) or food
        tail, ate = p.joined.match(text, dish.end()), dp._ATE_RE.search(text, dish.end())
        shared = dp._TOGETHER_RE.search(text, tail.end(), ate.end() if ate else len(text))
        # "내 떡볶이 1인분 둘이서 나눠 먹었어" is shared. The parser reads 각자, except before a shared dish
        # ("각자 콜라 1캔이랑 피자 1판은 둘이서")
        if (not tail["with"] and shared) or (my["each"] and not (tail["with"] and shared)):
            continue
        out += [text[end:my.start()], f"나는 {text[food.start():dish.end()]} 먹고 "]
        end = tail.end()
    return "".join([*out, text[end:]])


def _own_part_first(text: str, foods: re.Pattern) -> str:
    """"3조각은 내가 먹고 나머지는 동생이 먹었어" -> "내가 3조각 먹고", "나 4개 동생 5개로 나눠" -> "나 4개"."""
    _dp, p = _parser()
    out, end = [], 0
    for part in p.mine_after.finditer(text):
        food = _food_before(text, part.start(), foods)
        start = food.start() if food else part.start()
        if start < end or not (food.group() in text[:start] if food else p.after_order.search(text[:start])):
            continue  # "라면 1개는 내가 먹었어": a dish of the eater's own
        out += [text[end:start], f"내가 {text[start:part.end('qty')]} "]
        end = part.end()
    text = "".join([*out, text[end:]])
    if not _LEFT_OVER_RE.search(text):  # "나눠서 15개 먹고 5개 남겼어" tells what the whole table had
        text = p.shared_and_had.sub(lambda m: m.group() if _is_all_of_it(text, m) else f"{m.group().rstrip(' ,')} 나는 ", text)
    if _my_count(text, foods) is None:
        return text
    text = _people_before_counts(text, foods)
    text = p.others_part.sub(lambda m: "" if p.after_order.search(text[:m.start()]) else m.group(), text)
    text = p.others_count.sub("", text)
    mine = _my_count(text, foods)
    into = p.into.match(text, mine.end()) if mine else None
    return text[:into.start()] + text[into.end():] if into else text


def _people_before_counts(text: str, foods: re.Pattern) -> str:
    """"나는 7개, 동생은 5개 먹었어 둘이서" -> "둘이서 나는 7개, 동생은 5개 먹었어": both counts are said, so 둘이서 divides neither, only
    what else was on the table. Read while the count of the other person is still there to tell."""
    dp, p = _parser()
    for people in dp._TRAILING_SHARE_RE.finditer(text):
        end = people.start()
        begin = max((stop.end() for stop in p.sentence_end.finditer(text, 0, end)), default=0)
        mine, theirs = (_counts_of(who, text, foods, begin, end) for who in (p.me, p.somebody))
        ends = [count.end() for _start, count in mine + theirs]
        given = [part.end() for part in p.others_part.finditer(text, begin, end)]  # "5개는 동생이 먹고"
        if mine and (theirs or given) and dp._names_no_food(dp._ATE_RE.sub(" ", text[max(ends + given):end])):
            start = min(start for start, _count in mine + theirs)
            return f"{text[:start]}{people.group().strip(' ,(')} {text[start:end]}{text[people.end():]}"
    return text


def _counts_of(who: re.Pattern, text: str, foods: re.Pattern, begin: int, end: int) -> list[tuple[int, re.Match]]:
    """(start, count) of every "나는 3조각" / "동생은 만두 4개"."""
    _dp, p = _parser()
    said = ((m.start(), p.count.match(text, (foods.match(text, m.end()) or m).end(), end)) for m in who.finditer(text, begin, end))
    return [(start, count) for start, count in said if count]


def _my_count(text: str, foods: re.Pattern) -> re.Match | None:
    """The first count right behind "나는" / "내가 만두"."""
    return next((count for _start, count in _counts_of(_parser()[1].me, text, foods, 0, len(text))), None)


def _is_all_of_it(text: str, had: re.Match) -> bool:
    dp, p = _parser()
    ordered = [qty.group() for qty in p.count.finditer(text, 0, had.start())
               if dp._unit_of(qty.group()) == dp._unit_of(had["qty"])]
    return bool(ordered) and _number(had["qty"]) >= _number(ordered[-1])


def confirms_part(view, markers: list[re.Match], index: int, amount: float | None, unit: str | None) -> bool:
    """The model logged `amount` `unit` for item `index`, less than the order, and the text confirms it as the eater's part:
    a later count or fraction said about them ("내 접시에 7개", "내가 제일 많이 먹어서 6개") or what everybody else left ("친구가 6개
    먹었어" of 10). Such wording is too loose to read a count from, but a number that agrees with it is not put back to the
    order and divided once more."""
    dp, p = _parser()
    spots = [n for n, owner in enumerate(view.owners) if owner == index]
    if amount is None or not spots:
        return False
    first = next((n for n in spots if view.quantity_after(n)), spots[0])
    text, order, key = view.text, view.quantity_after(first), view.mentions[first][2]
    whole, begin = (float(order["n"]), order.end()) if order else (1.0, view.mentions[first][1])
    of_order = order is None or dp._same_unit(order["unit"], unit)
    if order and of_order and amount >= whole:
        return False
    meal = dp._MEAL_TIME_RE.search(text, begin)
    until = meal.start() if meal else len(text)
    others, left, unclear = 0, whole, False
    for qty in p.own_count.finditer(text, begin, until):
        number, alike = float(qty["n"]), dp._same_unit(qty["unit"], unit)
        uneaten = bool(dp._LEFT_AFTER_RE.match(text, qty.end()))
        if alike and (uneaten or dp._anothers_count(view, markers, qty)):
            others, left = others + (not uneaten), left - number
        elif alike and abs(number - amount) > 0.01:
            unclear = True
        elif alike:
            food = max(n for n, mention in enumerate(view.mentions) if mention[1] <= qty.start())
            its_own = view.mentions[food][2] == key or not dp._same_unit(view.items[view.owners[food]].unit, unit)
            if its_own and _is_said_mine(view, begin, qty.start(), qty.end(), order is None):
                return True
    if of_order and any(abs(_value_of(part.group()) * whole - amount) <= dp._EQUAL_SHARE_TOLERANCE * whole
                        and _is_said_mine(view, begin, part.start(), part.end(), order is None)
                        for part in p.part_word.finditer(text, begin, until)):
        return True
    return bool(order and of_order and not unclear and others >= max(1, dp._share_divisor(view.source) - 1)
                and abs(left - amount) <= 0.01)


def _value_of(part: str) -> float:
    """"1/4", "4분의 1", "절반"."""
    numbers = [int(number) for number in re.findall(r"\d+", part)] or [1, 2]
    eaten, of = numbers if "분" not in part else reversed(numbers)
    return eaten / of if of else 0.0


def _is_said_mine(view, begin: int, start: int, end: int, strict: bool) -> bool:
    """The words since `begin` or right behind it give the count at `start` to the eater, and to nobody along with them.
    `strict`: nor may they name what could be another food ("떡볶이 나눠 먹고 나는 김말이 1인분")."""
    dp, p = _parser()
    text, clause_end = view.text, view.clause_end(end)
    if (any(regex.match(text, end) for regex in (dp._NOT_EATEN_QTY_RE, dp._LEFT_AFTER_RE, dp._MORE_EATEN_RE, dp._ANOTHERS_AFTER_QTY_RE))
            or dp._TRAILING_SHARE_RE.match(text, clause_end)):
        return False
    following = p.next_part.search(text, end)
    stop = min([clause_end, following.start() if following else len(text), *(s for s, _e, _key in view.mentions if s >= end)])
    ahead, behind = _last(p.me_or_mine.finditer(text, begin, start)), p.mine_behind.match(text, end, stop)
    last_word = bool(behind) and not text[behind.end():stop].strip()  # "반은 내가, 반은 친구가 먹었어"
    if last_word and stop < len(text) and text[stop] not in ",.!?\n":
        behind = None  # "8개 내가 5개": it opens the next count
    for me, lead in ((ahead, text[ahead.end():start] if ahead else ""), (behind, "")):
        said = f"{lead} {text[end:stop]}"
        if (me and (me["whose"] or me is behind and last_word or dp._ATE_RE.search(said))
                and not any(regex.search(said) for regex in (dp._TOGETHER_RE, dp._COMPANY_RE, p.not_who_ate))
                and not p.sentence_end.search(lead) and not dp._OTHER_PERSON_RE.search(p.than.sub(" ", lead))
                and not (strict and not dp._names_no_food(lead))):
            return True
    return False


def _split_evenly(text: str, foods: re.Pattern, bodies: dict) -> str:
    """"셋이서 삼겹살 3인분이랑 공기밥 3공기" -> "공기밥 1공기씩". The parser never divides a bowl, glass or can next to a shared
    dish: one of them is one person's. As many as there are people (or twice as many) are the table's."""
    dp, p = _parser()
    phrases, people = list(dp._SHARE_RE.finditer(text)), int(dp._share_divisor(text))
    if {int(dp._share_divisor(phrase.group())) for phrase in phrases} != {people} or _LEFT_OVER_RE.search(text):
        return text
    phrase = phrases[0]
    topic = re.search(r"(?:은|는)\s*$", text[:phrase.start()])
    if topic and (_food_before(text, topic.start(), foods) or p.count_end.search(text[:topic.start()])):
        return text  # "피자 1판은 둘이서": the phrase is about that dish
    counts = dp._counted_foods(text, bodies)
    counted = [food for _qty, food in counts]
    out = text
    for qty, food in reversed(counts):
        number, unit = _number(qty.group()), dp._unit_of(qty.group())
        if (food is None or unit not in dp._PERSONAL_UNITS or number < people or number % people
                or counted.count(food) > 1 or dp._EACH_AFTER_RE.match(text, qty.end())
                or any(p.owned_after.match(text, name.end()) for name in re.finditer(bodies[food], text, re.IGNORECASE))):
            continue
        if phrase.start() < qty.start():  # "셋이서 …" goes on over "먹고", but not into another meal
            between = text[phrase.end():qty.start()]
            other = dp._MEAL_WORD_RE.search(between)
        else:
            between = text[max((ate.end() for ate in dp._ATE_RE.finditer(text, 0, qty.start())), default=0):phrase.start()]
            other = dp._ATE_RE.search(between)
        # "나는 3조각, 콜라 3캔은 나눠 마셨어": said to be shared, whoever was named before
        own = not dp._SHARED_JUST_AFTER_RE.match(text, qty.end()) and dp._EATER_RE.search(between)
        if not (other or own or dp._PER_HEAD_RE.search(between)):
            out = f"{out[:qty.start()]}{dp._fmt_number(number / people)}{unit}씩{out[qty.end():]}"
    return out


def _count_behind_food(text: str, foods: re.Pattern) -> str:
    """"둘이서 1개씩 햄버거" -> "둘이서 햄버거 1개씩", "2인분 떡볶이랑" -> "떡볶이 2인분이랑"."""
    dp, p = _parser()
    out, end = [], 0
    for ahead in p.ahead.finditer(text):
        food, last = foods.match(text, ahead.end()), text[:ahead.start()].split()[-1:]
        name_end = p.object_end.match(text, food.end()) if food else None
        if (name_end is None or p.count.match(text, name_end.end())
                # "김밥 1줄씩 떡볶이 2인분": the count of the food before it
                or last and not (re.search(rf"(?:{_WITH}|,)$", last[0]) or dp._ATE_RE.match(last[0]) or dp._names_no_food(last[0]))):
            continue
        out += [text[end:ahead.start()], f"{food.group()} {ahead['qty']}"]
        end = name_end.end()
    return "".join([*out, text[end:]])
