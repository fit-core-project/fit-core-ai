"""Whose food it was: "친구는 라면 먹고 나는 김밥 먹었어" logs no 라면.

The model sometimes lists what a friend or the family ate. `drop_others_items` takes an item out only when every place the
log names it gives it to somebody else alone: they ate it ("친구는 라면 먹고", "라면은 친구가 먹었어"), it was fed to them ("애 밥
먹이고"), or they stand next to the user with a dish each ("남편은 냉면, 나는 비빔밥 먹었어"). What was shared, tasted, made or bought
for the user, or is unclear ("엄마가 해준", "나눠", "한입", "나도 먹었어", "엄마 김치찌개 먹었어") stays.
"""
from __future__ import annotations

import re
from functools import cached_property

_SOMEBODY = (
    r"(?<![가-힣])(?:(?:우리|내|제|큰|작은|첫째|둘째|막내|여자|남자|회사|직장)\s?)*"
    r"(?:[가-힣]{0,3}(?:친구|동생)|언니|오빠|누나|형|남편|신랑|아내|와이프|(?:시|친정\s?)?(?:엄마|아빠|어머니|아버지|부모)|할머니|할아버지"
    r"|이모|고모|삼촌|조카|사촌|손자|손녀|애인|여친|남친|동료|선배|후배|룸메(?:이트)?|아들|딸|아이|아기|애기|애|막내|강아지|고양이)"
    r"(?:님|분)?들?(?:\s?(?:\d+|[한두세네])\s?명)?")
# The latest of these before a food is its eater. Whoever eats "같이" or "나랑" eats with the user.
_WHO_RE = re.compile(
    rf"(?P<other>{_SOMEBODY}(?:(?P<topic>은|는|께서는)|이|가|께서)(?=[\s,])(?!\s*외계인))"  # "엄마는 외계인" is an ice cream
    r"|(?<![가-힣])(?:(?P<me>(?:나|저)(?:는|만)|난|내가|제가|나(?=\s))"
    r"|(?:나|저|우리|저희)(?:는|가|도|두|만|까지|이?랑|하고|와|를|한테|에게)?(?![가-힣])|날(?=\s)|[내제](?=\s)"
    r"|(?:가족|식구|부부|다들|다\s?같이|같이|함께|서로|[둘셋넷]이|\d+명이)[가-힣]*)")
_WITH_ME_RE = re.compile(  # "나랑 (친구는)", "나랑 엄마랑 (아빠는)"
    r"(?<![가-힣])(?:나|저|우리|저희)(?:랑|와|하고|,)\s*(?:[가-힣]+(?:랑|와|과|하고|,)\s*)*$")
_WHILE = r"(?:{}\s?때|{}\s?(?:동안|사이))"
_STOP_RE = re.compile(  # where a clause ends; "먹은", "먹던" describe what follows
    r"(?P<ate>(?<![안못])(?<![안못]\s)(?:먹(?:었(?!으면)|음|습|고(?!\s*(?:싶|파|[가오]라|[가오]래))|는데|길래|" + _WHILE.format("을", "는")
    + r")|(?:마(?=[셨심시실])|드(?=[셨심시실]))(?:셨(?!으면)|심|시고(?!\s*싶)|시는데|시길래|" + _WHILE.format("실", "시는") + r"))[가-힣]*)"
    r"|(?P<fed>먹(?:였|이고|이느라|이는데|임(?![가-힣]))[가-힣]*)"
    r"|(?P<gave>(?:(?:해|만들어|끓여|구워|사|시켜|차려|챙겨)\s?)?(?:줬|주고(?!\s*싶)|줌(?![가-힣]))[가-힣]*)"
    r"|(?:먹[은는던]|마[신시]는?|드신)[가-힣]*|[.!?;\n…](?!\d)")
_ORDERED_RE = re.compile(r"\s*(?:시켰|시키고|주문했|주문하고|골랐|고르고)[가-힣]*[\s,]*$")
_FED_TO_RE = re.compile(rf"{_SOMEBODY}(?P<to>한테|에게|께)?(?:은|는|을|를)?(?=\s)")
_FED_BY_RE = re.compile(  # "엄마가 (죽 먹여줬어)", "나 (죽 먹였어)"
    rf"{_SOMEBODY}(?:이|가|께서)(?=\s)|(?<![가-힣])(?:나|날|저|우리|저희)(?:를|한테|에게)?(?=\s)(?!\s*{_SOMEBODY})")
_COOKED_FOR = r"(?:(?:사|만들어|해|끓여|구워|데워|볶아|시켜)서\s*)?"
# What the user may still have had of it.
_TASTED_RE = re.compile(r"뺏|얻어|한\s?입|1\s?입|한\s?젓가락|맛만|맛\s?봤|국물|남긴|남은\s?(?:거|건|것|걸)|나머지|거들|둘\s?다|2개\s?다|바꿔")
_SHARED_RE = re.compile(r"나[눔눠누]|노나|반반|반씩|반띵|같이|함께|서로")
_ME_TOO_RE = re.compile(r"(?<![가-힣])(?:나|저|우리|저희)(?:도|두|까지)(?![가-힣])")
# A verb between the eater and the food may change who ate: "친구가 (사준) 빵", "엄마가 (끓여줘서)".
_PAST, _N, _L = ("".join(map(chr, range(0xAC00 + final, 0xD7A4, 28))) for final in (20, 4, 8))
_VERB_RE = re.compile(rf"[{_PAST}]|(?:[{_N}{_L}서고데며라래니까만게아어여워와파해줘져켜려자줌심옴함임됨다]|^안|^못)$")
_NO_VERB = frozenset("하고 와 과 랑 이랑 만 은 는 이 가 을 를 도 에 나 이나 씩 정도 쯤 또 맛있게 배부르게 든든하게 늦게 간단하게 매운 시원한 뜨거운 "
                     "따뜻한 차가운 어제 오늘 주말 아까 방금 다 혼자 혼자서 그만".split())
_COOKED_AND_ATE = frozenset("시켜 끓여 구워 해 볶아 비벼 데워 만들어".split())  # "라면 끓여 먹고": one and the same person
_ALL_OF_IT_RE = re.compile(r"\s*(?:(?:혼자서?|다|모두|전부|맛있게|이미|벌써|먼저|결국|그냥)\s*)*")


def _parser():
    from engines.quicklog import diet_parser  # it imports this module

    return diet_parser


def drop_others_items(parsed, user_text: str):
    """`parsed` without the items that only somebody else ate. Reads the log as it was written."""
    if not parsed.items or not re.search(_SOMEBODY, user_text or ""):
        return parsed
    dp = _parser()
    view = dp._TextView(parsed.items, user_text)
    log = _Log(view)
    theirs = {n for n in range(len(view.mentions)) if log.is_theirs(n)}
    not_mine, kept = theirs | (dp._unconsumed_mentions(view) if theirs else set()), []  # "나는 라면 안 먹었어"
    for index, item in enumerate(parsed.items):
        own = ({n for n, owner in enumerate(view.owners) if owner == index}
               or {n for n, mention in enumerate(view.mentions) if mention[2] == dp._compact_name(item.food_name)})
        if not (own & theirs and own <= not_mine):
            kept.append(item)
    return dp.ParsedDietLog(items=kept) if theirs else parsed


class _Log:
    def __init__(self, view):
        self.text, self.mentions, self.stops = view.text, view.mentions, list(_STOP_RE.finditer(view.text))
        self.who = [who for who in _WHO_RE.finditer(view.text)
                    if not any(start < who.end() and who.start() < end for start, end, _key in view.mentions)]

    @cached_property
    def my_dishes(self) -> set[str]:
        return {key for start, _end, key in self.mentions if (eater := self._eater_of(start)[0]) and eater["me"]}

    def is_theirs(self, n: int) -> bool:
        text, (start, end, key) = self.text, self.mentions[n]
        stop = next((s for s in self.stops if s.start() >= end), None)
        until, kind = (stop.start(), stop.lastgroup) if stop else (len(text), None)
        if kind in ("fed", "gave"):
            return self._is_fed(n, stop)
        later = next((who for who in self.who if end <= who.start() < until), None)
        if (later and later["other"] and not later["topic"] and kind == "ate" and self._is_bare(end, later.start())
                and _ALL_OF_IT_RE.fullmatch(text, later.end(), until)):
            return not self._may_be_mine_too(key, stop.end())  # "라면은 친구가 먹었어"
        eater, chained = self._eater_of(start)
        if not (eater and eater["other"]) or _WITH_ME_RE.search(text, max(0, eater.start() - 40), eater.start()):
            return False
        if chained:  # "친구는 치킨 먹고 (맥주 마셨고) 나는 …"
            following = next((who for who in self.who if stop and who.start() >= stop.end()), None)
            if not (following and following["me"] and not text[stop.end():following.start()].strip(" ,")):
                return False
        elif not self._is_plain(eater.end(), start):
            return False
        mine = bool(self.my_dishes - {key})
        if kind == "ate" and later is None:
            # "동생이 시험 끝나 피자 먹었어": who ate is only clear next to a dish of the user's
            clear = eater["topic"] or mine or self._is_plain(eater.end(), start, strict=True) and self._is_plain(end, until, _COOKED_AND_ATE, True)
            return bool(clear) and self._is_plain(end, until, _COOKED_AND_ATE) and not self._may_be_mine_too(key, stop.end())
        # no verb of their own: only with a dish of the user's next to it
        until = later.start() if later else until
        ordered = _ORDERED_RE.search(text, end, until)
        ended = (later["me"] or later["topic"]) if later else kind is None and not chained
        return bool(eater["topic"] and ended and mine and self._is_plain(end, ordered.start() if ordered else until)
                    and not any(told.search(text, end) for told in (_SHARED_RE, _TASTED_RE, _ME_TOO_RE)))

    def _eater_of(self, start: int):
        """(the last one named before `start` in its clause, whether that is an earlier clause: "친구는 치킨 먹고 맥주")."""
        before, chained = [s for s in self.stops if s.end() <= start], False
        while True:
            stop = before.pop() if before else None
            begin = stop.end() if stop else 0
            eater = next((who for who in reversed(self.who) if begin <= who.start() and who.end() <= start), None)
            if eater or stop is None or stop.lastgroup != "ate" or not stop.group().endswith("고") or not self._is_plain(begin, start):
                return (None, False) if chained and not (eater and eater["topic"]) else (eater, chained)
            start, chained = stop.start(), True

    def _is_fed(self, n: int, stop: re.Match) -> bool:
        """"애 밥 먹이고", "볶음밥 만들어서 애들 먹이고"; "애들한테 볶음밥 해주고" only next to a dish of the user's."""
        start, end, key = self.mentions[n]
        begin = max((s.end() for s in self.stops if s.end() <= start), default=0)
        to = next(reversed(list(_FED_TO_RE.finditer(self.text, begin, stop.start()))), None)
        if (to is None or _FED_BY_RE.search(self.text, begin, stop.start())
                or stop["gave"] and not (to["to"] and self.my_dishes - {key})):
            return False
        if to.end() <= start:
            fed = self._is_plain(to.end(), start) and self._is_plain(end, stop.start())
        else:
            fed = self._is_bare(end, to.start(), _COOKED_FOR) and _ALL_OF_IT_RE.fullmatch(self.text, to.end(), stop.start())
        return bool(fed) and not self._may_be_mine_too(key, stop.end())

    def _is_bare(self, begin: int, end: int, more: str = "") -> bool:
        """Only the count and the particle of a food."""
        return bool(re.fullmatch(rf"\s*(?:은|는|을|를|도)?\s*{more}", _parser()._QTY_RE.sub("", self.text[begin:end], count=1)))

    def _is_plain(self, begin: int, end: int, also: frozenset = frozenset(), strict: bool = False) -> bool:
        """No verb in it, so that the eater named before it is the eater of what stands behind it. `strict`: nor a word that
        may be a clipped one ("끝나", "데려가")."""
        dp, said = _parser(), self.text[begin:end]
        for start, stop, _key in reversed(self.mentions):
            if begin <= start and stop <= end:
                said = f"{said[:start - begin]} {said[stop - begin:]}"
        return all(word in _NO_VERB or word in also or word.endswith("에서") or not _VERB_RE.search(word) and (
            not strict or word.endswith(("에", "랑", "과")) or dp._MEAL_WORD_RE.fullmatch(word) or dp._is_known_food(word))
            for word in re.findall(r"[가-힣]+", dp._QTY_RE.sub(" ", said)))

    def _may_be_mine_too(self, key: str, begin: int) -> bool:
        """What follows may be about the same food: "나도 먹었어", "한입 뺏어 먹었어", "나는 조금 먹었어"."""
        if self.last_taste >= begin:
            return True
        following = next((s.start() for s in self.stops if s.start() >= begin and s["ate"]), None)
        if following is None:
            return False
        theirs = any(who["other"] and begin <= who.start() < following for who in self.who)
        return bool(_ME_TOO_RE.search(self.text, begin, following) or not theirs and not self._names_another(key, begin, following)
                    or any(end > begin and not self._names_another(key, max(start, begin), end) for start, end in self.shared))

    @cached_property
    def last_taste(self) -> int:
        return max((taste.start() for taste in _TASTED_RE.finditer(self.text)), default=-1)

    @cached_property
    def shared(self) -> list[tuple[int, int]]:
        """The clauses that say something was eaten together."""
        eaten = [stop for stop in self.stops if stop["ate"]]
        clauses = zip([0, *(stop.end() for stop in eaten)], (stop.start() for stop in eaten))
        return [clause for clause in clauses if _SHARED_RE.search(self.text, *clause)]

    def _names_another(self, key: str, begin: int, end: int) -> bool:
        return any(food != key and begin <= start and stop <= end for start, stop, food in self.mentions) or any(
            _parser()._is_known_food(re.sub(r"[은는을를도만]$", "", word)) for word in self.text[begin:end].split())
