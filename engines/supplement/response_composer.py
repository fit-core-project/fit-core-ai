from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass
from typing import Any

from engines.supplement.query_understanding import ALIAS_REGISTRY, EntityType, IntentType, ParsedSupplementQuery


_RISK_INTENTS = {
    IntentType.DRUG_INTERACTION,
    IntentType.FOOD_COMPOUND_INTERACTION,
    IntentType.SUPPLEMENT_INTERACTION,
    IntentType.CONDITION_SAFETY,
    IntentType.PREGNANCY_OR_HIGH_DOSE_SAFETY,
    IntentType.MEDICATION_SAFETY,
    IntentType.SIDE_EFFECT,
    IntentType.LONG_TERM_USE,
    IntentType.SYMPTOM_AFTER_INTAKE,
}
_UNUSABLE_ANSWERS = {"", "{}", "[]", "null", "none"}
_WEAK_ANSWER_NEEDLES = (
    "정보가 부족",
    "자료 없음",
    "답변할 수 없습니다",
    "WEB_SEARCH_REQUIRED",
    "확보된 로컬 근거 문서만으로",
)
_UNSAFE_PHRASES = (
    "먹어도 됩니다",
    "복용해도 됩니다",
    "문제 없습니다",
    "안전합니다",
    "무조건 안전",
    "걱정하지 않아도 됩니다",
    "무조건 괜찮습니다",
)
_CONSULT_TEXT = "개인 상태, 복용 중인 약, 용량에 따라 달라질 수 있으므로 의사 또는 약사와 상담하세요."


_COMPACT_CONSULT_TEXT = "개인 상태, 복용 중인 약, 용량에 따라 달라질 수 있으므로 복용 전 의사 또는 약사와 상담하세요."
_MAX_CAUTION_SENTENCES = 3
_MAX_CAUTION_CHARS = 520


@dataclass(frozen=True)
class ComposedSupplementResponse:
    answer: str
    caution: str | None = None
    used_kb_fallback: bool = False


_DOCUMENT_LEAD = "등록된 문서에 있는 내용만 안내하며, 개인별 복용 가능 여부는 판단하지 않습니다."
# Does not tell anyone to stop a prescribed medicine.
_SYMPTOM_NOTICE = "불편한 증상이 심하거나 계속되면 진료를 받으세요."
# Conditional, names no ingredient and gives no cause: it only says where to go.
_URGENT_NOTICE = (
    "숨쉬기 어렵거나 가슴 통증, 의식 저하, 얼굴·입술·혀·목의 부기가 있다면 응급 상황일 수 있으니 바로 119에 연락하거나 응급실로 가세요."
)
_URGENT_SYMPTOM_RE = re.compile(
    r"호흡\s*곤란|숨\s*쉬기[가도]?\s*(?:힘|어려|어렵|불편|곤란)|숨[이을도]?\s*(?:잘\s*)?(?:못|안)\s*쉬|숨[이도]?\s*(?:차|찬|막[히혀]|가[쁘빠])"
    r"|흉통|가슴[이에도]?\s*(?:심한\s*)?(?:통증|아[프파픈팠]|답답|조[이여]|쥐어)"
    r"|의식[을이도]?\s*(?:잃|없|흐[려리릿])|실신|기절|아나필락시스"
    r"|(?:얼굴|입술|혀|(?<![가-힣])목|목구멍)[이가도]?\s*(?:퉁퉁\s*|많이\s*|심하게\s*)?(?:부(?:었|어|은|으)|붓(?:고|는|네|습))"
    r"|chest pain|shortness of breath|(?:can'?t|cannot|trouble|difficulty) breath|anaphyla",
    re.IGNORECASE,
)


def describes_urgent_symptom(question: str | None) -> bool:
    return bool(_URGENT_SYMPTOM_RE.search(question or ""))


# The matched documents hold no sentence that speaks to the question. Names no ingredient and claims nothing about one.
_WITHHELD_ANSWER = (
    "확보된 근거 문서에서 이 질문에 답할 내용을 확인할 수 없어 답변을 보류합니다. 복용 여부는 의사 또는 약사와 상담하세요."
)
_SYMPTOM_AFTER_INTAKE_ANSWER = (
    "먹고 속이 안 좋다면 계속 복용해도 된다고 단정하기 어렵습니다. 일단 제품명, 성분, 함량, 복용 시점과 증상 지속 시간을 확인해야 하며, "
    "증상이 심하거나 지속되거나 알레르기 의심 증상이 있으면 복용을 중단하고 의료진과 상담하세요."
)
_RULE_FIELDS = {
    "interaction_rule": ("Mechanism", "Recommendation", "Spacing guidance"),
    "safety_rule": ("Risk", "Recommendation"),
}
_MAX_WHOLE_DOCUMENT_CHARS = 300


def document_answer(question: str, parsed_query: ParsedSupplementQuery, docs: list[Any]) -> str:
    """The selected documents in their own words, or "" when they hold no sentence to show.

    No generated text is taken as input. Rules come first and every document is rendered whatever the order of
    `docs`, so an order proposed by a model can neither hide a warning nor add a word.
    """
    intents = set(parsed_query.intents)
    rules = [doc for doc in docs if _doc_source(doc) in _RULE_FIELDS]
    # "식후 복용이 무난합니다" right after a warning reads like permission: there, timing waits to be asked for
    # and never next to an emergency, where "저녁에 먹고" only says when it began
    urgent = describes_urgent_symptom(question)
    with_timing = not urgent and (
        IntentType.TIMING in intents or asks_about_meals(question) or not (rules or _has_risk_context(parsed_query))
    )
    lines = [line for doc in rules for line in _quoted_lines(doc)]
    too_long: list[str] = []
    # what one ingredient is for is asked next to the risks of another one: each gets the use it was asked for
    explained = [] if urgent else _asked_about(question, parsed_query, _PURPOSE_RE)[0]
    classified = []
    if not urgent and _CATEGORY_RE.search(_collapsed(question)):
        classified = _asked_about(question, parsed_query, _CATEGORY_RE)[0]
    profiles = {
        id(doc): _profile_lines(doc.page_content or "", question if with_timing else None,
                                with_category=any(_profile_doc_for(e.canonical, [doc]) for e in classified),
                                with_uses=(not urgent and IntentType.GOAL_BASED_RECOMMENDATION in intents)
                                or any(_profile_doc_for(entity.canonical, [doc]) for entity in explained))
        for doc in docs if _doc_source(doc) == "ingredient_profile"
    }
    several = len(_profile_names(docs)) > 1
    shared = _shared_sentences(docs, profiles) if several else set()
    for doc in docs:
        if id(doc) in profiles:
            name = _profile_name(doc) if several else _field(doc.page_content or "", "Name")
            lines.extend(_attributed_lines(profiles[id(doc)], name, several=several, shared=shared))
        elif _doc_source(doc) not in _RULE_FIELDS:
            quoted = _quoted_lines(doc)
            lines.extend(quoted)
            if not quoted:
                too_long.append(str((doc.metadata or {}).get("id")))
    if not lines:
        return ""
    if too_long:
        lines.append(f"본문이 길어 옮기지 않은 문서가 있습니다: {', '.join(sorted(too_long))}")
    lead = [_DOCUMENT_LEAD]
    if {IntentType.SYMPTOM_AFTER_INTAKE, IntentType.SIDE_EFFECT} <= intents:
        lead.append(_SYMPTOM_AFTER_INTAKE_ANSWER)
    elif intents & {IntentType.SYMPTOM_AFTER_INTAKE, IntentType.SIDE_EFFECT}:
        lines.append(_SYMPTOM_NOTICE)
    return _soften_recommendation_phrasing(" ".join([*lead, *(_as_sentence(line) for line in dict.fromkeys(lines))]))


def _doc_source(doc: Any) -> str:
    meta = getattr(doc, "metadata", {}) or {}
    return str(meta.get("source") or meta.get("type") or "")


def _quoted_lines(doc: Any) -> list[str]:
    """What a rule or an unlabelled document says about the question; a profile is only background."""
    text = getattr(doc, "page_content", "") or ""
    source = _doc_source(doc)
    if source == "ingredient_profile":
        return []
    if source in _RULE_FIELDS:
        values = [_field(text, label) for label in _RULE_FIELDS[source]]
    else:  # whole or not at all: a Korean sentence is negated at its end, so a cut-off one can say the opposite
        body = " ".join(text.split())
        values = [body] if len(body) <= _MAX_WHOLE_DOCUMENT_CHARS else []
    return [_soften_recommendation_phrasing(_as_sentence(value)) for value in values if value]


# Only explicit ingredient classes. Some Category values (e.g. "sleep")
# describe a use and cannot establish what a substance is made of.
_INGREDIENT_CLASSES = {
    "vitamin": "비타민", "mineral": "미네랄", "fatty_acid": "지방산", "amino_acid": "아미노산",
    "vitamin_mineral_blend": "비타민·미네랄 혼합물", "probiotic": "프로바이오틱스",
    "carotenoid": "카로티노이드", "protein_peptide": "단백질·펩타이드",
}


def _profile_lines(text: str, timing_question: str | None, *, with_uses: bool, with_category: bool) -> list[str]:
    lines: list[str] = []
    if with_category:
        category = _INGREDIENT_CLASSES.get(_field(text, "Category"))
        lines.append(f"문서상 분류는 {category}입니다." if category else
                     "근거 문서의 분류만으로는 질문하신 성분 유형을 확인할 수 없습니다.")
    uses = _list_items(text, "Common uses")
    if with_uses and uses:
        lines.append(f"문서상 용도는 {', '.join(uses)}입니다.")
    if timing_question is not None:
        lines.extend(_select_timing_lines(timing_question, _profile_timing(text)))
    lines.extend([*_list_items(text, "Spacing"), *_list_items(text, "Cautions")])
    return lines


# Says nothing about its own document: one of them speaks for every profile that has it.
_GENERAL_CONSULT_KEY_RE = re.compile(r"복용중인약이있으면(?:의사또는약사|의료진|전문가)[와과]상담하세요")


def _profile_name(doc: Any) -> str | None:
    """The name in the profile or, when its record has none, the label of the ingredient it is registered under.

    Without one its lines would read as those of the ingredient named before them.
    """
    canonical = str((getattr(doc, "metadata", {}) or {}).get("canonical") or "").strip()
    labels = (_entity_label(form) for form in sorted(_expand_canonical(canonical)))
    return (_field(doc.page_content or "", "Name")
            or next((label for label in labels if not label.islower()), canonical) or None)


def _profile_names(docs: list[Any]) -> set[str]:
    names = {_profile_name(doc) for doc in docs if _doc_source(doc) == "ingredient_profile"}
    return {name for name in names if name}


def _printed_key(sentence: str) -> str:
    """Equal for two sentences that read the same once the composer has printed them."""
    return _normalized_sentence_key(_strip_dose_numbers(_soften_recommendation_phrasing(sentence)) or "")


def _shared_sentences(docs: list[Any], profiles: dict[int, list[str]]) -> set[str]:
    """Keys of the profile sentences that another ingredient, a rule or a note words in the same way."""
    owners: dict[str, set[str]] = {}
    for doc in docs:
        name = (_profile_name(doc) or "") if id(doc) in profiles else ""
        for line in profiles.get(id(doc)) or _quoted_lines(doc):
            for sentence in _split_answer_sentences(line):
                owners.setdefault(_printed_key(sentence), set()).add(name)
    return {key for key, names in owners.items() if len(names) > 1 and not _GENERAL_CONSULT_KEY_RE.fullmatch(key)}


def _attributed_lines(lines: list[str], name: str | None, *, several: bool, shared: set[str]) -> list[str]:
    """The lines of one profile, so that a reader can tell whose they are.

    Next to another ingredient a line that only mentions the name does not open a new section, and a shared sentence
    names its ingredient each time: a repeated one is printed once, under whichever ingredient came first. Which
    sentences are labelled does not depend on the order of the documents, so a proposed order finds them all again.
    """
    if not lines or not name:
        return lines
    if not several:
        return lines if name in lines[0] else [f"{name}: {lines[0]}", *lines[1:]]
    sentences = [sentence for line in lines for sentence in _split_answer_sentences(line)]
    return [
        f"{name}: {sentence}" if _printed_key(sentence) in shared or (index == 0 and not sentence.startswith(name))
        else sentence
        for index, sentence in enumerate(sentences)
    ]


def _attributed_warning_keys(docs: list[Any]) -> set[str]:
    """What several profiles warn of: the caution does not name the ingredient, so the answer has to keep it too."""
    if len(_profile_names(docs)) < 2:
        return set()
    keys: set[str] = set()
    for doc in docs:
        if _doc_source(doc) != "ingredient_profile":
            continue
        text = doc.page_content or ""
        name = _profile_name(doc) or ""
        for line in [*_list_items(text, "Spacing"), *_list_items(text, "Cautions")]:
            for sentence in _split_answer_sentences(_soften_recommendation_phrasing(line)):
                key = _normalized_sentence_key(sentence)
                keys.add(_normalized_sentence_key(f"{name}: {sentence}"))
                if not _GENERAL_CONSULT_KEY_RE.fullmatch(key):
                    keys.add(key)
    return keys


def compose_supplement_response(
    question: str,
    parsed_query: ParsedSupplementQuery,
    generated_answer: str | dict | None,
    generated_caution: str | None,
    selected_docs: list[Any],
    llm_refused: bool = False,
    *,
    source_bound: bool = False,
) -> ComposedSupplementResponse:
    """Add coverage notes, the caution and formatting to an answer. It shows what it is given and does not judge it:
    the engine passes only text built from documents (`document_answer`), never a model's reply.

    `source_bound` says so: such a text is never replaced by the general advice below, and an empty one is withheld."""
    answer, parsed_caution = _normalize_answer(generated_answer)
    caution_parts = [generated_caution, parsed_caution]
    caution_parts.extend(_caution_parts_from_docs(selected_docs, parsed_query, answer))

    # A medication in the question is a risk question even when the other ingredient is not in
    # the KB (아쉬와간다 + 갑상선약): no DRUG_INTERACTION intent is inferred then, but the user
    # still needs the consult advice.
    risk_query = bool(set(parsed_query.intents) & _RISK_INTENTS) or any(
        entity.type == EntityType.DRUG_OR_DRUG_CLASS for entity in parsed_query.entities
    )
    if risk_query:
        # Soften sentence-by-sentence before the weak check so an answer made only of unsafe
        # claims falls back to KB-grounded content instead of a spliced fragment.
        answer = _soften_unsafe_answer(answer)

    used_kb_fallback = False
    if source_bound:
        if not answer:
            symptom = set(parsed_query.intents) & {IntentType.SYMPTOM_AFTER_INTAKE, IntentType.SIDE_EFFECT}
            answer = f"{_WITHHELD_ANSWER} {_SYMPTOM_NOTICE}" if symptom else _WITHHELD_ANSWER
    elif _is_weak_answer(answer, selected_docs):
        answer = _fallback_answer_from_docs(selected_docs, parsed_query, question)
        # KB text phrases recommendations as "...것이 안전합니다"; keep the advice, drop the safety claim.
        answer = _soften_recommendation_phrasing(answer)
        used_kb_fallback = True

    if risk_query and not any(_is_consult_sentence(part) for part in _split_caution_sentences(caution_parts)):
        caution_parts.append(_CONSULT_TEXT)

    caution = _compact_caution(caution_parts, parsed_query, selected_docs, risk_query=risk_query)
    if caution:
        caution = _soften_unsafe_caution(caution)
    if risk_query and not caution:
        caution = _COMPACT_CONSULT_TEXT

    answer = _enhance_answer(
        answer or _fallback_answer_from_docs(selected_docs, parsed_query, question),
        question,
        parsed_query,
        selected_docs,
        allow_follow_up=used_kb_fallback,
    )
    if answer and not any(marker in answer for marker in _HONEST_LEAD_MARKERS):
        # each part of the question that the documents leave open is said, not only the first one found
        gaps = _coverage_notes(question, parsed_query, selected_docs)
        answer = " ".join([*gaps, _apply_efficacy_policy(answer, question, parsed_query, selected_docs)])
    answer, caution = _dedupe_answer_and_caution(
        answer, caution, parsed_query, risk_query=risk_query,
        keep={_normalized_sentence_key(sentence) for doc in selected_docs for line in _quoted_lines(doc)
              for sentence in _split_answer_sentences(line)} | _attributed_warning_keys(selected_docs),
    )
    if llm_refused and answer and not any(m in answer for m in _HONEST_LEAD_MARKERS):
        # the LLM judged the documents insufficient (WEB_SEARCH_REQUIRED); the fallback answer is
        # built from whatever KB text matched, so say first that the question itself is not covered
        answer = f"{_REFUSED_LEAD} {answer}"
        if _has_risk_context(parsed_query) and _CONSULT_TEXT not in answer:
            answer = f"{answer} {_CONSULT_TEXT}"
    if answer and _has_risk_context(parsed_query) and not _CONSULT_WORDS_RE.search(answer)             and not (caution and _CONSULT_WORDS_RE.search(caution)):
        answer = f"{answer} {_CONSULT_TEXT}"  # a drug / condition / risk context always gets the consult line
    if answer and _CONSULT_TEXT not in answer and _owes_consult(question, parsed_query, risk_query) \
            and not _has_consult_sentence(answer, caution):
        # the caution is cut to a few sentences and a parser can miss the risk: whoever asks about a risk, a way of
        # taking or a treatment is still told whom to ask, once, and nothing is decided for them
        caution = f"{caution or ''} {_CONSULT_TEXT}".strip()
    answer = _plain_text(_strip_dose_numbers(answer))
    caution = _plain_text(_strip_dose_numbers(caution)) if caution else caution

    return ComposedSupplementResponse(
        answer=answer,
        caution=caution or None,
        used_kb_fallback=used_kb_fallback,
    )


# Policy: no concrete dose numbers in answers (the product label and a professional decide the
# amount). The LLM sometimes writes "하루 1000mg"; replace the number, keep the sentence.
# A second number needs a range sign before it: the 3 of "오메가3 1000mg" is part of the name.
_DOSE_NUMBER_RE = re.compile(
    r"(?:하루\s*)?\d+(?:[.,]\d+)?\s*(?:(?:~|-|∼)\s*(?:\d+(?:[.,]\d+)?\s*)?)?"
    r"(?:mg|㎎|밀리그램|마이크로그램|mcg|µg|μg|ug|㎍|IU|국제단위|그램|g)(?![A-Za-z])",
    re.IGNORECASE,
)
_DOSE_BOUND_RE = re.compile(r"\s*(?:[을를이가은는]\s*)?(?:이상|이하|미만|초과|부터|까지|상한|이내|넘|미치지)")
_DOSE_FREQUENCY_RE = re.compile(r"(?:하루\s*)?\d+\s*(?:[~∼–-]\s*\d+\s*)?(?:회|번|정|알|캡슐)")
_CONCENTRATION_RE = re.compile(r"\s*/\s*(?:dL|mL|L)(?![a-z])", re.IGNORECASE)
_DOSE_WARNING_RE = re.compile(r"주의|위험|부작용|출혈|설사|금지|피하|피해|말고|마세요|중단|임신|손상|독성|상담")
_DOSE_CHECK = "구체적인 복용량과 횟수는 의사 또는 약사에게 확인하세요."


_CONSULT_WORDS_RE = re.compile(r"의사|약사|의료진|전문가|상담|상의")
_REFUSED_LEAD = "확보된 근거 문서에서는 질문하신 내용을 직접 확인할 수 없어, 아래는 확인된 관련 정보와 일반적인 참고 정보입니다."


def _has_risk_context(parsed_query: ParsedSupplementQuery) -> bool:
    return any(e.type in (EntityType.DRUG_OR_DRUG_CLASS, EntityType.CONDITION, EntityType.RISK_CONTEXT)
               for e in parsed_query.entities)


# Whom to ask and what to do, in one sentence: "전문가용 제품" or "확인할 수 없습니다" alone sends nobody anywhere.
_CONSULT_WHO_RE = re.compile(r"의사|약사|의료진|전문가|주치의")
_CONSULT_ACT_RE = re.compile(r"상담|상의|문의|알리|확인(?:하|해|받)")


def _has_consult_sentence(*texts: str | None) -> bool:
    return any(
        _CONSULT_WHO_RE.search(sentence) and _CONSULT_ACT_RE.search(sentence)
        for text in texts if text for sentence in _split_answer_sentences(text)
    )


def _owes_consult(question: str, parsed_query: ParsedSupplementQuery, risk_query: bool) -> bool:
    """Whether the question is one that a doctor or pharmacist has to settle, whatever intent was inferred for it.

    Read from the question itself: a risk intent or context, a condition in the user's own words, a high dose, long
    use, a use as treatment or a change of medicine. Nothing is said about the ingredient.
    """
    if describes_urgent_symptom(question):
        return False  # next to an emergency the only instruction is where to go now
    return bool(
        risk_query
        or _has_risk_context(parsed_query)
        or _THERAPEUTIC_USE.search(question or "")
        or _asks_medication_change(question, parsed_query)
        or _asked_contexts(question, parsed_query)
        or any(_asked_about(question, parsed_query, wording, modifier=True)[0] for wording, _way, _words in _WAYS_OF_TAKING)
    )


_MD_EMPHASIS_RE = re.compile(r"(\*\*|__)(.+?)\1")
_NUMBERED_RE = re.compile(r"^(\s*)(\d+)[.)]\s+")
_LABEL_LINE_RE = re.compile(r"^\s*\S[^:\n]{0,30}:\s")


def _plain_text(text: str | None) -> str | None:
    """The app renders plain text: drop markdown emphasis / headings / code marks, turn "* " bullets
    into "- ", and renumber each numbered list from 1 (an LLM list can lose its "1." when the first
    item is a bold label line)."""
    if not text:
        return text
    out = _MD_EMPHASIS_RE.sub(r"\2", text)
    out = out.replace("**", "").replace("`", "")
    lines = []
    for line in out.split("\n"):
        line = re.sub(r"^\s*#{1,6}\s+", "", line)
        line = re.sub(r"^(\s*)\*\s+", r"\1- ", line)
        lines.append(line)
    # renumber contiguous numbered blocks; a label line right before a block that starts at 2 is item 1
    numbered_idx = [i for i, l in enumerate(lines) if _NUMBERED_RE.match(l)]
    if numbered_idx:
        blocks: list[list[int]] = []
        for i in numbered_idx:
            if blocks and all(not lines[j].strip() for j in range(blocks[-1][-1] + 1, i)):
                blocks[-1].append(i)
            else:
                blocks.append([i])
        for block in blocks:
            first = int(_NUMBERED_RE.match(lines[block[0]]).group(2))
            prev = block[0] - 1
            while prev >= 0 and not lines[prev].strip():
                prev -= 1
            start = 1
            if first == 2 and prev >= 0 and _LABEL_LINE_RE.match(lines[prev]) and not _NUMBERED_RE.match(lines[prev]):
                lines[prev] = "1. " + lines[prev].lstrip()
                start = 2
            for n, i in enumerate(block, start):
                lines[i] = _NUMBERED_RE.sub(lambda m: f"{m.group(1)}{n}. ", lines[i], count=1)
    return "\n".join(lines)


def _strip_dose_numbers(text: str | None) -> str | None:
    if not text or not _DOSE_NUMBER_RE.search(text):
        return text
    # A threshold in a warning is not the amount on a product label. Preserve the
    # direction of the comparison and never leave a schedule attached to a new dose.
    parts = re.split(r"(?<=[.!?])(?=\s|$)|(?=\n)", text)
    for i, part in enumerate(parts):
        amounts = [m for m in _DOSE_NUMBER_RE.finditer(part) if not _CONCENTRATION_RE.match(part, m.end())]
        if not amounts:
            continue
        schedule = _DOSE_FREQUENCY_RE.search(part)
        if schedule and not _DOSE_WARNING_RE.search(part):
            parts[i] = part[:len(part) - len(part.lstrip())] + _DOSE_CHECK
            continue
        for m in reversed(amounts):
            threshold = _DOSE_BOUND_RE.match(part, m.end())
            replacement = "기준량" if threshold else "특정 용량" if schedule else "제품에 표시된 양"
            suffix = part[m.end():]
            if suffix.startswith(("를", "가", "는")):
                suffix = {"를": "을", "가": "이", "는": "은"}[suffix[0]] + suffix[1:]
            part = part[:m.start()] + replacement + suffix
        parts[i] = _DOSE_FREQUENCY_RE.sub("", part) if schedule else part
    out = "".join(parts)
    # "300mg, 400mg" / "300mg~400mg": say the phrase once
    return re.sub(r"(제품에 표시된 양)(?:(?:\s*(?:이상|이하|정도|까지)?\s*[,~∼]?\s*|-)제품에 표시된 양)+", r"\1", out)


def _normalize_answer(value: str | dict | None) -> tuple[str, str | None]:
    if value is None:
        return "", None
    if isinstance(value, dict):
        return _answer_from_dict(value)
    if not isinstance(value, str):
        return str(value), None

    stripped = value.strip()
    if not stripped:
        return "", None
    try:
        parsed = json.loads(stripped)
    except (TypeError, json.JSONDecodeError):
        if stripped.startswith(("{", "[")):
            return "", None
        return stripped, None
    if isinstance(parsed, dict):
        return _answer_from_dict(parsed)
    if isinstance(parsed, str):
        return parsed.strip(), None
    if parsed in (None, [], {}):
        return "", None
    return str(parsed), None


def _answer_from_dict(data: dict[str, Any]) -> tuple[str, str | None]:
    caution = _string_or_none(_dict_get(data, "caution", "warning", "risk", "Risk"))
    answer = _string_or_none(_dict_get(data, "answer", "Answer"))
    if answer and not _is_weak_answer(answer):
        return answer, caution

    direct_answer = _dedupe_join(
        [
            _dict_get(data, "summary", "Summary", "interaction_summary", "Interaction_Summary", "Interaction Summary"),
            _dict_get(data, "recommendation", "Recommendation"),
        ],
        max_chars=700,
    )
    if direct_answer:
        return direct_answer, caution

    safety_check = _dict_get(data, "safety_check", "Safety check", "SafetyCheck")
    if isinstance(safety_check, dict):
        answer = _dedupe_join(
            [
                _dict_get(safety_check, "summary", "Summary"),
                _dict_get(safety_check, "recommendation", "Recommendation"),
            ],
            max_chars=600,
        )
        caution = caution or _string_or_none(_dict_get(safety_check, "caution", "Caution", "risk", "Risk"))
        if answer:
            return answer, caution

    flattened = []
    for key, item in data.items():
        if key in {"answer", "caution", "warning"}:
            continue
        if isinstance(item, str) and item.strip():
            flattened.append(f"{key}: {item.strip()}")
        elif isinstance(item, (dict, list)):
            flattened.append(f"{key}: {json.dumps(item, ensure_ascii=False)}")
    return _dedupe_join(flattened, max_chars=700), caution


def _caution_parts_from_docs(docs: list[Any], parsed_query: ParsedSupplementQuery, answer: str) -> list[str]:
    parts: list[str] = []
    for doc in docs:
        if not _doc_is_relevant_for_caution(doc, parsed_query, answer):
            continue
        meta = getattr(doc, "metadata", {}) or {}
        source = meta.get("source") or meta.get("type")
        text = getattr(doc, "page_content", "") or ""
        if source == "interaction_rule":
            parts.extend(
                [
                    _field(text, "Recommendation"),
                    _field(text, "Spacing guidance"),
                    _list_after(text, "Consultation required when"),
                ]
            )
        elif source == "safety_rule":
            parts.extend(
                [
                    _field(text, "Risk"),
                    _field(text, "Recommendation"),
                    _field(text, "When to consult"),
                ]
            )
        elif source == "ingredient_profile":
            # "High risk groups" holds matching keys ("high dose"), not sentences for the user
            parts.extend([_list_after(text, "Cautions"), _list_after(text, "Spacing")])
    return [part for part in parts if part]


def _supplement_canonicals() -> set[str]:
    from engines.supplement.query_understanding import ALIAS_REGISTRY
    return {e.canonical.lower() for e in ALIAS_REGISTRY if e.entity_type == EntityType.SUPPLEMENT_INGREDIENT}


def _doc_supplement_canonicals(meta: dict) -> set[str]:
    """Supplement ingredients a KB doc is about (profile canonical, rule entities, affected list)."""
    known = _supplement_canonicals()
    values: set[str] = set()
    for key in ("canonical", "entity_a_canonical", "entity_b_canonical", "affected_entities"):
        raw = meta.get(key)
        parts = raw.split(",") if isinstance(raw, str) else (raw or [])
        for part in parts:
            # profile ids say "probiotic", the parser says "probiotics": compare expanded forms
            values.update(_expand_canonical(str(part)))
    return {v for v in values if v in known}


def _doc_is_relevant_for_caution(doc: Any, parsed_query: ParsedSupplementQuery, answer: str) -> bool:
    meta = getattr(doc, "metadata", {}) or {}
    source = meta.get("source") or meta.get("type")
    if source not in {"interaction_rule", "safety_rule", "ingredient_profile"}:
        return False

    query_values = {entity.canonical.lower() for entity in parsed_query.entities}
    # A rule or profile about a specific ingredient only belongs in the caution when that
    # ingredient was asked about. Shared risk words ("장기 복용", "고용량") let
    # SAFE_HIGH_DOSE_SELENIUM into a creatine/kidney answer after the 2026-11-11 KB expansion.
    doc_supplements = _doc_supplement_canonicals(meta)
    if doc_supplements and not (doc_supplements & query_values):
        return False
    answer_text = (answer or "").lower()
    doc_values: set[str] = set()
    doc_id = meta.get("id")
    if doc_id:
        doc_values.update(part for part in str(doc_id).lower().replace("-", "_").split("_") if part)
    for key in ("canonical", "entity_a_canonical", "entity_b_canonical", "affected_entities"):
        value = meta.get(key)
        if isinstance(value, str):
            doc_values.update(part.strip().lower() for part in value.split(",") if part.strip())
        elif isinstance(value, list):
            doc_values.update(str(part).strip().lower() for part in value if str(part).strip())

    doc_values -= _GENERIC_DOC_ID_PARTS
    if query_values and doc_values & query_values:
        return True
    doc_text = (getattr(doc, "page_content", "") or "").lower()
    if query_values and any(_contains_token(doc_text, value) for value in query_values):
        return True
    return any(_contains_token(answer_text, value) for value in doc_values)


# Doc-id fragments that name the rule type, not an ingredient ("INT_IRON_CAFFEINE" -> "int").
_GENERIC_DOC_ID_PARTS = {
    "int", "rule", "rules", "safety", "interaction", "profile", "ingredient",
    "medication", "medications", "mineral", "overlap", "and", "with",
}


def _contains_token(text: str, value: str) -> bool:
    """Whole-token match so 'c' (vitamin_c) or 'iron' does not hit inside other words."""
    if not value or len(value) < 2:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(value)}(?![a-z0-9])", text) is not None


def _compact_caution(
    values: list[Any],
    parsed_query: ParsedSupplementQuery,
    docs: list[Any],
    *,
    risk_query: bool,
) -> str:
    sentences = _dedupe_caution_sentences(_split_caution_sentences(values))
    if not sentences:
        return ""

    ranked = sorted(
        enumerate(sentences),
        key=lambda item: (-_rank_caution_sentence(item[1], parsed_query, docs, risk_query=risk_query), item[0]),
    )

    selected: list[str] = []
    selected_categories: set[str] = set()
    for _idx, sentence in ranked:
        category = _caution_category(sentence)
        if category != "general" and category in selected_categories:
            continue
        candidate = " ".join([*selected, sentence]).strip()
        if selected and len(candidate) > _MAX_CAUTION_CHARS:
            continue
        selected.append(sentence)
        selected_categories.add(category)
        if len(selected) >= _MAX_CAUTION_SENTENCES:
            break

    if risk_query and not any(_contains_any(sentence, {"\uc0c1\ub2f4", "\uc758\ub8cc\uc9c4", "\uc758\uc0ac", "\uc57d\uc0ac", "consult"}) for sentence in selected):
        if len(selected) >= _MAX_CAUTION_SENTENCES:
            selected[-1] = _COMPACT_CONSULT_TEXT
        else:
            selected.append(_COMPACT_CONSULT_TEXT)

    compacted = " ".join(selected).strip()
    if len(compacted) <= _MAX_CAUTION_CHARS:
        return compacted
    return _truncate_by_sentence(compacted, _MAX_CAUTION_CHARS)


def _split_caution_sentences(values: list[Any]) -> list[str]:
    sentences: list[str] = []
    for value in values:
        text = _string_or_none(value)
        if not text:
            continue
        normalized = _normalize_caution_text(text)
        for part in re.split(r"(?<=[.!?。！？])\s+|\s{2,}", normalized):
            sentence = part.strip(" .;；")
            if not sentence or len(sentence) < 3:
                continue
            if sentence.lower() in {"low", "moderate", "high", "critical"}:
                continue
            if sentence[-1] not in ".!?。！？":
                sentence = f"{sentence}."
            sentences.append(sentence)
    return sentences


def _normalize_caution_text(text: str) -> str:
    normalized = text.replace("•", ". ").replace("- ", ". ")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _dedupe_caution_sentences(sentences: list[str]) -> list[str]:
    seen_exact: set[str] = set()
    seen_categories: set[str] = set()
    deduped: list[str] = []
    for sentence in sentences:
        normalized = re.sub(r"\s+", " ", sentence).strip()
        if not normalized:
            continue
        lowered = normalized.lower()
        if lowered in seen_exact:
            continue
        category = _caution_category(normalized)
        if category in {"consult", "kidney"} and category in seen_categories:
            continue
        seen_exact.add(lowered)
        seen_categories.add(category)
        deduped.append(normalized)
    return deduped


def _rank_caution_sentence(
    sentence: str,
    parsed_query: ParsedSupplementQuery,
    docs: list[Any],
    *,
    risk_query: bool,
) -> int:
    score = 0
    text = sentence.lower()
    intents = set(parsed_query.intents)
    doc_types = {(getattr(doc, "metadata", {}) or {}).get("source") or (getattr(doc, "metadata", {}) or {}).get("type") for doc in docs}

    if risk_query:
        score += 20
    if "safety_rule" in doc_types and _contains_any(text, {"\uc2e0\uc7a5", "kidney", "renal", "\uac04\uc9c8\ud658", "liver", "\uc784\uc2e0", "pregnancy"}):
        score += 30
    if "interaction_rule" in doc_types and _contains_any(text, {"\uc640\ud30c\ub9b0", "warfarin", "\ud56d\uc751\uace0", "anticoagulant", "\ucd9c\ud608", "bleeding", "\uac11\uc0c1\uc120", "thyroid", "\ud56d\uc0dd\uc81c", "antibiotic", "\ud761\uc218", "\uac04\uaca9"}):
        score += 28
    if IntentType.CONDITION_SAFETY in intents and _contains_any(text, {"\uc2e0\uc7a5", "kidney", "renal", "\uac04\uc9c8\ud658", "liver"}):
        score += 25
    if IntentType.DRUG_INTERACTION in intents and _contains_any(text, {"\uc640\ud30c\ub9b0", "warfarin", "\ud56d\uc751\uace0", "anticoagulant", "\uac11\uc0c1\uc120", "thyroid", "\ud56d\uc0dd\uc81c", "antibiotic"}):
        score += 24
    if IntentType.FOOD_COMPOUND_INTERACTION in intents and _contains_any(text, {"\ucee4\ud53c", "coffee", "\uce74\ud398\uc778", "caffeine", "\uce7c\uc298", "calcium", "\ud761\uc218"}):
        score += 22
    if _contains_any(text, {"\ucd9c\ud608", "bleeding", "\uace0\uc6a9\ub7c9", "high dose", "\uc784\uc758", "\uc2dc\uc791", "\ub298\ub9ac\uc9c0", "\ud53c\ud558", "\uc8fc\uc758"}):
        score += 12
    if _contains_any(text, {"\uc0c1\ub2f4", "\uc758\ub8cc\uc9c4", "\uc758\uc0ac", "\uc57d\uc0ac", "consult"}):
        score += 8
    if _contains_any(text, {"\uc218\uc220", "\uc2dc\uc220", "surgery", "procedure", "\uba4d"}):
        score += 6
    return score


def _caution_category(sentence: str) -> str:
    text = sentence.lower()
    if _contains_any(text, {"\uc640\ud30c\ub9b0", "warfarin", "\ud56d\uc751\uace0", "anticoagulant"}):
        return "anticoagulant"
    if _contains_any(text, {"\ucd9c\ud608", "bleeding"}):
        return "bleeding"
    if _contains_any(text, {"\uc2e0\uc7a5", "kidney", "renal"}):
        return "kidney"
    if _contains_any(text, {"\uac11\uc0c1\uc120", "thyroid", "\ud56d\uc0dd\uc81c", "antibiotic", "\ud761\uc218", "\uac04\uaca9", "spacing"}):
        return "spacing"
    if _contains_any(text, {"\ucee4\ud53c", "coffee", "\uce74\ud398\uc778", "caffeine", "\uce7c\uc298", "calcium", "\ucca0\ubd84", "iron"}):
        return "absorption"
    if _contains_any(text, {"\uc218\uc220", "\uc2dc\uc220", "surgery", "procedure"}):
        return "surgery"
    if _contains_any(text, {"\uac04\uc9c8\ud658", "liver", "\uc74c\uc8fc", "alcohol"}):
        return "liver_alcohol"
    if _contains_any(text, {"\uc784\uc2e0", "pregnancy", "\uc218\uc720", "breastfeeding", "\uace0\uc6a9\ub7c9", "high dose"}):
        return "pregnancy_high_dose"
    if _contains_any(text, {"\uc0c1\ub2f4", "\uc758\ub8cc\uc9c4", "\uc758\uc0ac", "\uc57d\uc0ac", "consult"}):
        return "consult"
    return "general"


def _contains_any(text: str, needles: set[str]) -> bool:
    lowered = text.lower()
    return any(needle.lower() in lowered for needle in needles)


def _truncate_by_sentence(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    kept: list[str] = []
    for sentence in _split_caution_sentences([text]):
        candidate = " ".join([*kept, sentence]).strip()
        if kept and len(candidate) > max_chars:
            break
        kept.append(sentence)
    if kept:
        return " ".join(kept).strip()
    return text[:max_chars].rsplit(" ", 1)[0].strip()


def _fallback_answer_from_docs(
    docs: list[Any],
    parsed_query: ParsedSupplementQuery | None = None,
    question: str = "",
) -> str:
    source_types = {(getattr(doc, "metadata", {}) or {}).get("source") for doc in docs}
    intents = set(parsed_query.intents) if parsed_query else set()
    if parsed_query:
        direct = _direct_answer_from_query_and_docs(parsed_query, docs)
        if direct:
            return direct
        grounded = _grounded_answer_from_entity_docs(question or parsed_query.raw_query, parsed_query, docs)
        if grounded:
            return grounded
        if not parsed_query.entities and IntentType.GOAL_BASED_RECOMMENDATION not in intents:
            if any(needle in (question or "") for needle in _GOAL_CONTEXT_NEEDLES):
                return _GOAL_RECOMMENDATION_ANSWER
            # Truly unknown ingredient/product: never build an answer from unrelated retrieved docs.
            return _UNKNOWN_INGREDIENT_ANSWER
    if IntentType.TIMING in intents and not (intents & _RISK_INTENTS) and "ingredient_profile" in source_types:
        return (
            "일반적인 복용 타이밍은 성분과 목적에 따라 달라질 수 있습니다. 검색된 성분 프로필의 복용 가이드와 "
            "주의사항을 기준으로 식사 여부, 운동 전후, 다른 약물과의 간격을 함께 확인하는 것이 좋습니다."
        )
    if source_types & {"safety_rule"} and intents & {
        IntentType.CONDITION_SAFETY,
        IntentType.PREGNANCY_OR_HIGH_DOSE_SAFETY,
        IntentType.MEDICATION_SAFETY,
    }:
        return (
            "해당 조건에서는 보충제나 약 복용을 임의로 결정하지 않는 것이 좋습니다. 검색된 안전 규칙에 따르면 질환, "
            "임신/수유, 수술 전후, 고용량 복용 같은 조건에서는 전문가 상담이 필요할 수 있습니다."
        )
    if "interaction_rule" in source_types:
        return (
            "해당 조합은 함께 복용할 때 주의가 필요합니다. 검색된 상호작용 규칙에 따르면 복용 간격, 약물 병용, "
            "출혈 위험 등 확인이 필요한 요소가 있을 수 있으므로 임의로 병용하지 말고 의사 또는 약사에게 안전성을 확인하는 것이 좋습니다."
        )
    if "safety_rule" in source_types:
        return (
            "해당 조건에서는 보충제나 약 복용을 임의로 결정하지 않는 것이 좋습니다. 검색된 안전 규칙에 따르면 질환, "
            "임신/수유, 수술 전후, 고용량 복용 같은 조건에서는 전문가 상담이 필요할 수 있습니다."
        )
    if "ingredient_profile" in source_types:
        return (
            "일반적인 복용 타이밍은 성분과 목적에 따라 달라질 수 있습니다. 검색된 성분 프로필의 복용 가이드와 "
            "주의사항을 기준으로 식사 여부, 운동 전후, 다른 약물과의 간격을 함께 확인하는 것이 좋습니다."
        )
    return _UNKNOWN_INGREDIENT_ANSWER


_UNKNOWN_INGREDIENT_ANSWER = (
    "확보된 근거 문서에서 확인되지 않는 성분이나 제품이라 복용 가능 여부를 단정하기 어렵습니다. "
    "제품명, 성분표, 함량, 복용량과 함께 복용 중인 약이나 질환 정보를 알려주면 확인 가능한 범위에서 나눠서 안내할 수 있습니다. "
    "복용 중인 약이 있다면 함께 먹기 전에 의사 또는 약사와 상담하세요."
)
_TIMING_LABEL_KEYS = (
    ("General:", "general"),
    ("With food:", "with_food"),
    ("Before bed:", "before_bed"),
    ("Exercise related:", "exercise_related"),
)
_MEAL_NEEDLES = ("공복", "식후", "식전", "식사", "밥")
_EXERCISE_NEEDLES = ("운동",)
_BEDTIME_NEEDLES = ("저녁", "밤", "수면", "잠")
# How a question may space an explicit timing cue, and how it rules one out. Read only to pick profile timing lines:
# _caution_keywords reads the plain needles on the whole question, so nothing here can drop a warning.
_LEAD_TIME = r"(?:(?:\d+|한|두|세)\s*(?:시간|분)\s*)?"
_BEFORE_SLEEP = rf"(?:잠자기|잠들기|(?<!갑)자기|취침|수면)\s*{_LEAD_TIME}직?전"  # not "갑자기 전보다", "취침약"
_EMPTY_STOMACH = r"(?<![가-힣])빈\s*속"  # not "헤모글로빈 속"
# "뭐 먹기 전에", "간식 먹고 나서", "뭘 좀 먹어 놓고", "밥을 먼저 먹어야": something to eat, never the supplement. A bare "뭘 먹어야"
# or "뭘 먼저 먹고" asks which supplement to take, unless "... 먹기 전에" stands before it.
_SOME_FOOD = r"(?:뭔가|무언가|간식|밥|(?<!많은\s)(?<!좋은\s)음식|(?:뭐|뭘|무엇)(?=\s*(?:좀|이?라도)))"
_AS_OBJECT = r"(?:이?라도|이?든|[을를은는도])?\s*(?:(?:하나|좀|조금|간단히|가볍게|먼저|미리|꼭|안)\s*)*"
_FOOD_ORDER = (
    rf"(?:{_SOME_FOOD}|(?:뭐|뭘|무엇)(?![을를]?\s*먼저)){_AS_OBJECT}"
    rf"(?:(?:먹|드시)기\s*{_LEAD_TIME}(?:바로\s*|직)?전|(?:먹은|드신)\s*(?:[직이]?후|뒤|다음|상태)"
    rf"|(?:먹|드시)고서?\s*(?:나서|난|바로|먹|드|{_LEAD_TIME}[후뒤])"
    r"|(?:먹어|드셔)\s*(?:놓고|두고|(?:놓은|둔)\s*(?:후|뒤|다음)))"
    rf"|(?:{_SOME_FOOD}|(?:먹|드시|복용하)기\s*전에\s*(?:먼저\s*)?(?:뭐|뭘|무엇)){_AS_OBJECT}"
    r"(?:(?:먹|드시)고(?!\s*(?:있|싶))"
    r"|(?:먹어|드셔)(?:야(?!\s*(?:할|하는)\s*(?:영양|보충|성분|제품|약))|\s*(?:[놓놔놨둬둔둘뒀]|두(?![통근]))))"
)
# "아침을 자주 거르는데", "끼니를 건너뛴 날", "저녁 먹고 바로", "흡수가 잘 되려면": about meals without one of the words above
_MEAL_ASKED = "|".join((
    _FOOD_ORDER,
    r"(?:먹고|복용하고|섭취하고)\s*싶은데\s*(?:뭘|무엇을|뭐라도|음식을)\s*먹어\s*(?:둬야|두어야|놓아야|놔야)",
    r"(?:아침|점심|저녁|식사|밥|끼니)(?:밥|\s*식사)?[을를은는도만]?\s*(?:(?:자주|매일|거의|늘|맨날|항상|가끔|잘|그냥|통)\s*)?"
    r"(?:(?:안|못)\s*먹|거르|거른|거를|걸[러렀]|굶|건너|스킵|생략|빼먹)",
    r"끼니|단식|(?<![가-힣])속이?\s*(?:빈|비었|비어)|(?:아침|점심|저녁|밥)(?:밥|\s*식사)?[을를은는]?\s*먹(?:고|은|기)|밥(?:이?랑|하고|과)",
    r"흡수(?:율|력)?[가이를을도에는]?\s*(?:(?:더|제일|가장)\s*)?(?:잘|좋|높|올[리려라]|늘[리려]|낫|나은|나아(?![지져졌])|유리)|잘\s*흡수",
    r"(?:empty|full) stomach|(?:with|without|before|after|skip\w*)\s+(?:a |my |any )?(?:meals?|food|eating|breakfast|lunch|dinner)\b"
    r"|\babsor(?:b|ption)",
))
_MEAL_ASKED_RE = re.compile(_MEAL_ASKED, re.IGNORECASE)
_MEAL_CUE_RE = re.compile("|".join([*_MEAL_NEEDLES, _EMPTY_STOMACH, r"(?<![가-힣])식\s+[전후]", _MEAL_ASKED]), re.IGNORECASE)
# "예전에 먹고 속이 쓰려서 관뒀는데": the lines on food say what the document advises then
_UPSET_STOMACH_RE = re.compile(r"(?<![가-힣])속[이도]?\s*(?:쓰[리려렸린]|불편|안\s*좋|울렁|더부룩|메스꺼|뒤집)|속쓰림|메스[꺼껍]|울렁|위장\s*불편")
# (how the question words a form of the ingredient, how the documents call it)
_FORMS = (
    (re.compile(r"탄산\s*칼슘|칼슘\s*(?:탄산염|카보네이트)|calcium\s*carbonate", re.IGNORECASE), "탄산칼슘"),
    (re.compile(r"(?:구연산|시트르산)\s*칼슘|칼슘\s*(?:구연산염|시트레이트)|calcium\s*citrate", re.IGNORECASE), "구연산칼슘"),
)
_BEDTIME_CUE_RE = re.compile("|".join([*_BEDTIME_NEEDLES, _BEFORE_SLEEP]))
_TIME_CUE = (
    rf"(?:(?:(?:아침|점심|저녁|밤)\s*)?(?:(?:식사?|운동)\s*(?:전후|[전후])|공복|{_EMPTY_STOMACH}|{_BEFORE_SLEEP})|저녁|밤)"
)
# "식후 말고", "식후에 먹지 말고", "식후나 운동 후 대신", "식후가 아니라". Not "말고도" (as well), "말고는 안 되나요" (only then?)
# or "운동 전 말고 후에", where what follows still leans on the excluded word.
_EXCLUDED_CUE_RE = re.compile(
    rf"{_TIME_CUE}(?:\s*(?:이나|나|이랑|랑|하고|와|과)\s*{_TIME_CUE})*"
    r"(?:에는|에|엔|은|는|이|가)?\s*(?:(?:먹|복용하)지\s*)?(?:말고(?!도|는)|대신|아니라(?!도|면))"
    rf"(?!\s*{_LEAD_TIME}직?[전후])"
)
_PAIRING_NEEDLES = ("같이", "함께", "병용", "동시에", "한번에", "간격")
_DAILY_NEEDLES = ("매일", "장기", "계속", "오래")
_COMPARISON_NEEDLES = ("중 뭐", "중에 뭐", "뭐가 나아", "뭘 봐야", "비교", "어떤 게 나")
_GOAL_CONTEXT_NEEDLES = ("근육", "근비대", "운동 전", "운동 후", "프리워크아웃", "잠", "수면", "피곤", "집중", "보충제로 뭐", "영양제로 뭐")
_CANONICAL_EQUIVALENTS = {
    "warfarin": {"anticoagulant"},
    "anticoagulant": {"warfarin"},
    "coffee": {"caffeine"},
    "caffeine": {"coffee"},
    "levothyroxine": {"thyroid medication"},
    "thyroid medication": {"levothyroxine"},
    "alcohol": {"alcohol use"},
    "alcohol use": {"alcohol"},
    "probiotics": {"probiotic"},
    "probiotic": {"probiotics"},
    "whey protein": {"protein"},
}


def _expand_canonical(value: str) -> set[str]:
    normalized = (value or "").strip().lower()
    if not normalized:
        return set()
    return {normalized, *_CANONICAL_EQUIVALENTS.get(normalized, set())}


def _query_canonicals(parsed_query: ParsedSupplementQuery, entity_types: set[EntityType] | None = None) -> set[str]:
    values: set[str] = set()
    for entity in parsed_query.entities:
        if entity_types is None or entity.type in entity_types:
            values.update(_expand_canonical(entity.canonical))
    return values


def _list_items(text: str, label: str) -> list[str]:
    items: list[str] = []
    in_block = False
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped == f"{label}:":
            in_block = True
            continue
        if in_block:
            if stripped.startswith("- "):
                items.append(stripped.removeprefix("- ").strip())
                continue
            if stripped and not line.startswith(" "):
                break
    return [item for item in items if item]


def _as_sentence(text: str) -> str:
    stripped = (text or "").strip()
    if stripped and stripped[-1] not in ".!?。":
        stripped = f"{stripped}."
    return stripped


def _profile_doc_for(canonical: str, docs: list[Any]) -> Any | None:
    keys = _expand_canonical(canonical)
    for doc in docs:
        meta = getattr(doc, "metadata", {}) or {}
        if (meta.get("source") or meta.get("type")) != "ingredient_profile":
            continue
        doc_canonical = str(meta.get("canonical") or "").strip().lower()
        id_canonical = str(meta.get("id") or "").removeprefix("ING_").lower().replace("_", " ").strip()
        if (doc_canonical and _expand_canonical(doc_canonical) & keys) or (id_canonical and _expand_canonical(id_canonical) & keys):
            return doc
    return None


def _profile_timing(text: str) -> dict[str, str]:
    timing: dict[str, str] = {}
    for item in _list_items(text, "Timing"):
        for label, key in _TIMING_LABEL_KEYS:
            if item.startswith(label):
                value = item.removeprefix(label).strip()
                if value:
                    timing.setdefault(key, value)
                break
        else:
            timing.setdefault("general", item)
    return timing


def _select_timing_lines(question: str, timing: dict[str, str]) -> list[str]:
    """The general line and one line for each context the question asks about, as far as the profile documents it."""
    asked = _EXCLUDED_CUE_RE.sub(" ", question)
    keys: list[str] = []
    if _MEAL_CUE_RE.search(asked):
        keys.extend(["general", "with_food"])
    if any(needle in asked for needle in _EXERCISE_NEEDLES):
        keys.extend(["exercise_related", "general"])
    if _BEDTIME_CUE_RE.search(asked):
        keys.extend(["general", "before_bed"])
    if not keys:
        keys.append("general")
    if _UPSET_STOMACH_RE.search(asked):
        keys.append("with_food")
    keys.extend(key for wording, form in _FORMS if wording.search(asked) for key, line in timing.items() if form in line)
    lines = list(dict.fromkeys(timing[key] for key in dict.fromkeys(keys) if timing.get(key)))
    # a line that another one already holds word for word is not said twice
    return [line for line in lines if not any(line != other and line.rstrip(".") in other for other in lines)]


def asks_about_meals(question: str) -> bool:
    """Whether the question is about meals or absorption, also in a wording the parser has no timing intent for."""
    return bool(_MEAL_ASKED_RE.search(_EXCLUDED_CUE_RE.sub(" ", question or "")))


def _caution_keywords(question: str, parsed_query: ParsedSupplementQuery) -> set[str]:
    keywords: set[str] = set()
    intents = set(parsed_query.intents)
    if any(needle in question for needle in _MEAL_NEEDLES):
        keywords.update({"공복", "위장", "속 불편", "식후"})
    if any(needle in question for needle in _EXERCISE_NEEDLES):
        keywords.update({"운동", "총 단백질", "총량"})
    if IntentType.LONG_TERM_USE in intents or any(needle in question for needle in _DAILY_NEEDLES):
        keywords.update({"중복", "고함량", "고용량", "장기"})
    risk_canonicals = _query_canonicals(parsed_query, {EntityType.RISK_CONTEXT, EntityType.CONDITION, EntityType.DRUG_OR_DRUG_CLASS})
    if "pregnancy" in risk_canonicals:
        keywords.update({"임신", "임산부"})
    if "kidney disease" in risk_canonicals:
        keywords.add("신장")
    if "liver disease" in risk_canonicals:
        keywords.add("간")
    if "antibiotics" in risk_canonicals:
        keywords.add("항생제")
    if "thyroid medication" in risk_canonicals:
        keywords.add("갑상선")
    return keywords


def _rule_entities(doc: Any, label: str, meta_key: str) -> set[str]:
    meta = getattr(doc, "metadata", {}) or {}
    values = _expand_canonical(str(meta.get(meta_key) or ""))
    match = re.search(rf"^{re.escape(label)}:\s*(.+)$", getattr(doc, "page_content", "") or "", re.MULTILINE)
    if match:
        for part in match.group(1).split("/"):
            values.update(_expand_canonical(part))
    return values


def _matched_rule_recommendations(question: str, parsed_query: ParsedSupplementQuery, docs: list[Any]) -> list[str]:
    supplement_canonicals = _query_canonicals(parsed_query, {EntityType.SUPPLEMENT_INGREDIENT})
    all_canonicals = _query_canonicals(parsed_query)
    lowered_question = (question or "").lower()
    recommendations: list[str] = []
    for doc in docs:
        meta = getattr(doc, "metadata", {}) or {}
        source = meta.get("source") or meta.get("type")
        text = getattr(doc, "page_content", "") or ""
        if source == "interaction_rule":
            entity_a = _rule_entities(doc, "Entity A", "entity_a_canonical")
            entity_b = _rule_entities(doc, "Entity B", "entity_b_canonical")
            if entity_a & all_canonicals and entity_b & all_canonicals and (entity_a | entity_b) & supplement_canonicals:
                recommendations.append(_field(text, "Recommendation") or "")
        elif source == "safety_rule":
            affected: set[str] = set()
            for value in str(meta.get("affected_entities") or "").split(","):
                affected.update(_expand_canonical(value))
            for value in _list_items(text, "Affected entities"):
                affected.update(_expand_canonical(value))
            triggers = [item.lower() for item in _list_items(text, "Trigger conditions")]
            if affected & supplement_canonicals and any(trigger and trigger in lowered_question for trigger in triggers):
                recommendations.append(_field(text, "Recommendation") or "")
    return [_as_sentence(item) for item in dict.fromkeys(recommendations) if item]


def _grounded_answer_from_entity_docs(question: str, parsed_query: ParsedSupplementQuery, docs: list[Any]) -> str:
    """Build a doc-grounded answer from KB docs that match the detected entities."""
    entities = _supplement_entities(parsed_query)
    if not entities or not docs:
        return ""
    question = question or ""
    rule_lines = _matched_rule_recommendations(question, parsed_query, docs)
    keywords = _caution_keywords(question, parsed_query)
    wants_spacing = any(needle in question for needle in _PAIRING_NEEDLES) or IntentType.LONG_TERM_USE in set(parsed_query.intents)

    profile_lines: list[str] = []
    for entity in entities[:2]:
        profile = _profile_doc_for(entity.canonical, docs)
        if profile is None:
            continue
        text = getattr(profile, "page_content", "") or ""
        lines = _select_timing_lines(question, _profile_timing(text))
        matched_cautions = [item for item in _list_items(text, "Cautions") if keywords and _contains_any(item, keywords)]
        lines.extend(matched_cautions[:2])  # however many timing lines there are: a recognised cue costs no warning
        if wants_spacing:
            lines.extend(_list_items(text, "Spacing")[:1])
        lines = [_as_sentence(line) for line in dict.fromkeys(lines) if line]
        if not lines:
            continue
        # one piece per ingredient: the limit below must not cut its spacing or caution off behind several timing lines
        label = f"{_entity_label(entity.canonical)}: " if len(entities) > 1 else ""
        profile_lines.append(label + " ".join(lines))

    if not rule_lines and not profile_lines:
        return ""
    lead: list[str] = []
    if any(needle in question for needle in _COMPARISON_NEEDLES):
        labels = ", ".join(_entity_label(entity.canonical) for entity in entities)
        lead.append(
            f"비교 후보 중 확보된 근거 문서로 확인할 수 있는 것은 {labels}이고, 나머지 후보는 제품 성분표와 함량을 확인한 뒤 비교하는 것이 좋습니다."
        )
    return " ".join([*lead, *rule_lines, *profile_lines][:6]).strip()


def _enhance_answer(
    answer: str,
    question: str,
    parsed_query: ParsedSupplementQuery,
    docs: list[Any],
    *,
    allow_follow_up: bool,
) -> str:
    enhanced = (answer or "").strip()
    if not enhanced:
        enhanced = _direct_answer_from_query_and_docs(parsed_query, docs)
    if _has_unknown_or_partial_known(question, parsed_query) and not _has_product_detail_request(enhanced):
        enhanced = (
            f"{enhanced} 확인되지 않은 제품이나 성분이 함께 있다면 안전하다고 단정하기 어렵습니다. "
            "제품명, 성분표, 함량, 복용량을 알려주면 확인 가능한 성분과 나눠서 볼 수 있습니다."
        ).strip()
    if allow_follow_up and _needs_follow_up(parsed_query, docs) and not _contains_any(enhanced, {"복용 중인 약", "질환", "제품명", "성분표"}):
        enhanced = (
            f"{enhanced} 복용 중인 약, 진단받은 질환, 제품명과 함량을 알려주면 더 안전하게 판단할 수 있습니다."
        ).strip()
    return enhanced


def _direct_answer_from_query_and_docs(parsed_query: ParsedSupplementQuery, docs: list[Any]) -> str:
    entities = _supplement_entities(parsed_query)
    doc_ids = _doc_ids(docs)
    intents = set(parsed_query.intents)
    canonicals = _query_canonicals(parsed_query)

    if IntentType.SYMPTOM_AFTER_INTAKE in intents:
        return _SYMPTOM_AFTER_INTAKE_ANSWER

    # Doc-specific answers fire only when the question carries the co-entity the doc is about;
    # priority retrieval pulls these docs for any mention of the supplement alone.
    if "SAFE_KIDNEY_PROTEIN" in doc_ids and "kidney disease" in canonicals:
        return (
            "신장질환이 있다면 프로틴은 임의로 시작하거나 늘리기보다 하루 총 단백질 섭취량을 의료진과 확인하는 편이 좋습니다. "
            "식사 단백질, 보충제 1회 함량, 신장 기능 상태를 함께 봐야 합니다."
        )

    if len(entities) >= 2:
        checks = _component_checks(entities, doc_ids, docs)
        if checks:
            labels = ", ".join(_entity_label(entity.canonical) for entity in entities)
            return (
                f"{labels} 조합은 성분별로 확인할 점이 다르고, 제품 함량과 개인 상태에 따라 달라질 수 있어 안전하다고 단정하지 않습니다. "
                + " ".join(checks)
                + " 복용 중인 약이나 진단받은 질환이 있으면 우선 확인하세요."
            )

    if "SAFE_PREGNANCY_MULTIVITAMIN" in doc_ids and canonicals & {"pregnancy", "breastfeeding"}:
        return (
            "임산부의 종합비타민 복용은 제품에 따라 달라집니다. 임산부용 제품인지, 비타민A 등 고함량 지용성 비타민과 미네랄 중복이 없는지 확인하고 "
            "의료진 또는 약사와 상담하는 것이 좋습니다."
        )

    if "INT_PROBIOTIC_ANTIBIOTICS" in doc_ids and "antibiotics" in canonicals:
        return (
            "유산균은 항생제와 동시에 먹으면 효과가 줄 수 있어 복용 간격을 확인하는 편이 좋습니다. 항생제 치료를 대체하지 않으며, "
            "처방받은 항생제 종류와 유산균 제품 지침에 따라 의사 또는 약사에게 간격을 확인하세요."
        )

    if "INT_ZINC_IRON_CALCIUM" in doc_ids and "zinc" in canonicals and canonicals & {"iron", "calcium"}:
        return (
            "아연과 철분 또는 칼슘은 미네랄끼리 흡수 경쟁이 생길 수 있어 같은 시간에 고함량으로 몰아 먹는 것은 피하는 편이 좋습니다. "
            "둘 다 필요하면 제품 함량과 복용 목적을 확인해 간격을 두는 방식을 의사 또는 약사에게 확인하세요."
        )

    if IntentType.GOAL_BASED_RECOMMENDATION in intents:
        return _GOAL_RECOMMENDATION_ANSWER

    return ""


_GOAL_RECOMMENDATION_ANSWER = (
    "목적 기반 보충제 추천은 확보된 근거 문서 범위 안에서만 조심스럽게 볼 수 있습니다. 운동 전인지 운동 후인지, 수면 목적이면 카페인 민감도와 "
    "복용 중인 약, 질환, 현재 먹는 제품을 알려주면 안전 범위 안에서 후보를 좁혀볼 수 있습니다."
)


def _should_prefer_deterministic_answer(parsed_query: ParsedSupplementQuery, docs: list[Any]) -> bool:
    entities = _supplement_entities(parsed_query)
    doc_ids = _doc_ids(docs)
    if len(entities) >= 2:
        return True
    return bool(
        doc_ids
        & {
            "INT_PROBIOTIC_ANTIBIOTICS",
            "INT_ZINC_IRON_CALCIUM",
            "SAFE_KIDNEY_PROTEIN",
            "SAFE_PREGNANCY_MULTIVITAMIN",
        }
    )


_COMPONENT_CHECK_TEXT = {
    "multivitamin": "종합비타민은 비타민A, 비타민D, 철분, 아연 등 성분 중복과 고함량 여부를 확인하세요.",
    "omega3": "오메가3는 출혈 위험과 관련해 항응고제 복용이나 예정된 수술·시술이 있는지 확인하세요.",
    "silymarin": "실리마린은 간질환이나 처방약 복용 여부를 확인하세요.",
    "probiotics": "유산균은 항생제와 동시에 복용하면 효과가 줄 수 있어 간격 확인이 필요합니다.",
    "zinc": "아연은 철분, 칼슘, 일부 항생제와 흡수 경쟁이나 간섭 가능성이 있어 복용 간격을 확인하세요.",
    "protein": "프로틴은 식사 단백질까지 합친 하루 총량과 신장질환 여부를 확인하세요.",
    "creatine": "크레아틴은 신장 기능 이상 여부, 충분한 수분 섭취, 제품 권장량을 확인하세요.",
    "magnesium": "마그네슘은 신장질환 여부와 갑상선약·일부 항생제와의 복용 간격을 확인하세요.",
    "iron": "철분은 칼슘, 커피·차, 일부 항생제와 흡수 간섭이 있을 수 있어 복용 간격을 확인하세요.",
    "calcium": "칼슘은 철분, 아연 등 다른 미네랄과 흡수 경쟁이 있을 수 있어 복용 간격을 확인하세요.",
}


def _component_checks(entities: list[Any], doc_ids: set[str], docs: list[Any] | None = None) -> list[str]:
    checks: list[str] = []
    for canonical in dict.fromkeys(entity.canonical for entity in entities):
        text = _COMPONENT_CHECK_TEXT.get(canonical)
        if not text and docs:
            profile = _profile_doc_for(canonical, docs)
            if profile is not None:
                profile_text = getattr(profile, "page_content", "") or ""
                bullet = (_list_items(profile_text, "Spacing") or _list_items(profile_text, "Cautions") or [""])[0]
                if bullet:
                    text = f"{_entity_label(canonical)}: {_as_sentence(bullet)}"
        if text:
            checks.append(text)
    return checks


def _doc_answer_summaries(docs: list[Any]) -> list[str]:
    summaries: list[str] = []
    for doc in docs:
        text = getattr(doc, "page_content", "") or ""
        meta = getattr(doc, "metadata", {}) or {}
        source = meta.get("source") or meta.get("type")
        if source == "interaction_rule":
            summary = _field(text, "Recommendation") or _field(text, "Mechanism")
        elif source == "safety_rule":
            summary = _field(text, "Recommendation") or _field(text, "Risk")
        elif source == "ingredient_profile":
            summary = _field(text, "Name")
            timing = _list_after(text, "Timing")
            if timing:
                summary = f"{summary or '해당 성분'}: {timing}"
        else:
            summary = None
        if summary:
            summaries.append(summary)
        if len(summaries) >= 3:
            break
    return summaries


def _supplement_entities(parsed_query: ParsedSupplementQuery) -> list[Any]:
    return [entity for entity in parsed_query.entities if entity.type == EntityType.SUPPLEMENT_INGREDIENT]


def _doc_ids(docs: list[Any]) -> set[str]:
    return {str((getattr(doc, "metadata", {}) or {}).get("id") or "") for doc in docs}


def _entity_label(canonical: str) -> str:
    return {
        "multivitamin": "종합비타민",
        "omega3": "오메가3",
        "silymarin": "실리마린",
        "probiotics": "유산균",
        "zinc": "아연",
        "iron": "철분",
        "calcium": "칼슘",
        "protein": "프로틴",
        "magnesium": "마그네슘",
        "creatine": "크레아틴",
        "caffeine": "카페인",
        "vitamin a": "비타민A",
        "vitamin c": "비타민C",
        "vitamin d": "비타민D",
        "vitamin e": "비타민E",
        "melatonin": "멜라토닌",
        "vitamin b": "비타민B군",
        "folate": "엽산",
        "biotin": "비오틴",
        "lutein": "루테인",
        "coenzyme q10": "코엔자임Q10",
        "collagen": "콜라겐",
        "arginine": "아르기닌",
        "bcaa": "BCAA",
        "glutamine": "글루타민",
        "selenium": "셀레늄",
        "theanine": "테아닌",
        "ashwagandha": "아쉬와간다",
    }.get(canonical, canonical)


def _has_unknown_or_partial_known(question: str, parsed_query: ParsedSupplementQuery) -> bool:
    if not question:
        return False
    if not parsed_query.entities:
        return True
    known_text = question
    for entity in parsed_query.entities:
        known_text = known_text.replace(entity.text, " ")
    unknown_markers = ("처음 보는", "모르는", "새로 산", "제품", "보충제", "영양제")
    unsupported_ingredient_markers = ("nmn", "nac", "퀘르세틴", "quercetin", "베르베린", "berberine")
    connectors = ("랑", "이랑", "와", "과", "+", ",")
    known_text_lower = known_text.lower()
    has_unknown_marker = any(marker in known_text for marker in unknown_markers) or any(
        marker in known_text_lower for marker in unsupported_ingredient_markers
    )
    return has_unknown_marker and any(connector in question for connector in connectors)


def _has_product_detail_request(text: str) -> bool:
    if not text:
        return False
    if _contains_any(text, {"성분표", "함량", "복용량", "용량"}):
        return True
    return _contains_any(text, {"제품명"}) and _contains_any(text, {"성분", "함량", "복용량", "용량"})


def _needs_follow_up(parsed_query: ParsedSupplementQuery, docs: list[Any]) -> bool:
    intents = set(parsed_query.intents)
    if intents & {
        IntentType.SUPPLEMENT_INTERACTION,
        IntentType.DRUG_INTERACTION,
        IntentType.CONDITION_SAFETY,
        IntentType.PREGNANCY_OR_HIGH_DOSE_SAFETY,
        IntentType.GOAL_BASED_RECOMMENDATION,
        IntentType.SYMPTOM_AFTER_INTAKE,
    }:
        return True
    return not docs


_RECOMMENDATION_SAFE_RE = re.compile(r"(것이|편이|방식이|게)\s*안전합니다")
_ANSWER_HEDGE_TEXT = "다만 개인 상태와 제품 함량에 따라 달라질 수 있어 안전하다고 단정하기는 어렵습니다."
_CONSULT_SENTENCE_RE = re.compile(r"(의사|약사|의료진|전문가)[^.!?]{0,20}(상담|확인)")


def _split_answer_sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?。])\s+", (text or "").strip()) if part.strip()]


def _soften_unsafe_answer(answer: str) -> str:
    """Soften unsafe claims sentence-by-sentence; never splice a phrase into the middle of a sentence."""
    text = _RECOMMENDATION_SAFE_RE.sub(lambda match: f"{match.group(1)} 좋습니다", answer or "")
    sentences = _split_answer_sentences(text)
    kept = [sentence for sentence in sentences if not any(phrase in sentence for phrase in _UNSAFE_PHRASES)]
    if len(kept) == len(sentences):
        return text.strip()
    if not kept:
        return ""
    return " ".join([*kept, _ANSWER_HEDGE_TEXT]).strip()


def _is_consult_sentence(sentence: str) -> bool:
    return bool(_CONSULT_SENTENCE_RE.search(sentence or "")) or _contains_any(sentence or "", {"상담하세요", "consult"})


def _is_boilerplate_consult(sentence: str, parsed_query: ParsedSupplementQuery) -> bool:
    """A consult-only sentence that carries no entity-specific content."""
    if not _is_consult_sentence(sentence) or _caution_category(sentence) != "consult":
        return False
    return not any(entity.text and entity.text.lower() in sentence.lower() for entity in parsed_query.entities)


def _normalized_sentence_key(sentence: str) -> str:
    return re.sub(r"[\s.!?。,]", "", sentence or "")


def _dedupe_answer_and_caution(
    answer: str,
    caution: str | None,
    parsed_query: ParsedSupplementQuery,
    *,
    risk_query: bool = False,
    keep: set[str] = frozenset(),
) -> tuple[str, str | None]:
    """Keep at most one generic consult sentence across answer + caution and drop caution
    sentences that merely repeat the answer. What a matched rule or note says, and what one of several profiles
    warns of (`keep`), is never generic."""
    answer_sentences = _split_answer_sentences(answer)
    caution_sentences = _split_answer_sentences(caution or "")
    caution_has_consult = any(_is_consult_sentence(sentence) for sentence in caution_sentences)

    kept_answer: list[str] = []
    seen_answer: set[str] = set()
    consult_seen = False
    for sentence in answer_sentences:
        key = _normalized_sentence_key(sentence)
        if key in seen_answer:
            continue
        if key not in keep and _is_boilerplate_consult(sentence, parsed_query):
            if consult_seen or caution_has_consult:
                continue
            consult_seen = True
        seen_answer.add(key)
        kept_answer.append(sentence)
    if not kept_answer:
        kept_answer = answer_sentences[:1]

    kept_caution: list[str] = []
    seen_caution: set[str] = set()
    caution_consult_seen = False
    for sentence in caution_sentences:
        key = _normalized_sentence_key(sentence)
        # Risk cautions keep their safety sentences even when the answer already states them.
        if key in seen_caution or (key in seen_answer and not risk_query):
            continue
        if _is_boilerplate_consult(sentence, parsed_query):
            if caution_consult_seen:
                continue
            caution_consult_seen = True
        seen_caution.add(key)
        kept_caution.append(sentence)
    if caution_sentences and not kept_caution:
        # High-risk cautions must stay non-empty; keep the first original sentence.
        kept_caution = caution_sentences[:1]

    deduped_answer = " ".join(kept_answer).strip() if answer_sentences else (answer or "")
    deduped_caution = " ".join(kept_caution).strip() if caution_sentences else caution
    return deduped_answer, deduped_caution or None


def _soften_recommendation_phrasing(text: str) -> str:
    return _RECOMMENDATION_SAFE_RE.sub(lambda match: f"{match.group(1)} 좋습니다", text or "")


def _soften_unsafe_caution(caution: str) -> str:
    """Replace a safety claim with the consultation notice, whatever it is about: a sentence that only mentions an
    interval or bleeding is no evidence about the medicines that usually go with those words."""
    sentences = _split_caution_sentences([_soften_recommendation_phrasing(caution)])
    softened_sentences = [
        _COMPACT_CONSULT_TEXT if any(phrase in sentence for phrase in _UNSAFE_PHRASES) else sentence
        for sentence in sentences
    ]
    return _truncate_by_sentence(" ".join(_dedupe_caution_sentences(softened_sentences)).strip(), _MAX_CAUTION_CHARS)


def _is_weak_answer(answer: str | None, docs: list[Any] | None = None) -> bool:
    """Whether the answer says nothing. A selected document may word its own warning like a refusal ("안전성 정보가
    부족하므로 상담하세요"): quoted from there it is evidence, and dropping the answer would drop every other warning."""
    if not isinstance(answer, str):
        return True
    normalized = answer.strip()
    if normalized.lower() in _UNUSABLE_ANSWERS:
        return True
    documented = "\n".join(getattr(doc, "page_content", "") or "" for doc in docs or [])
    return any(needle in normalized and needle not in documented for needle in _WEAK_ANSWER_NEEDLES)


def _field(text: str, label: str) -> str | None:
    match = re.search(rf"^{re.escape(label)}:\s*(.+)$", text, re.MULTILINE)
    return match.group(1).strip() if match else None


def _list_after(text: str, label: str) -> str | None:
    lines = text.splitlines()
    collected: list[str] = []
    in_block = False
    for line in lines:
        stripped = line.strip()
        if stripped == f"{label}:":
            in_block = True
            continue
        if in_block:
            if stripped.startswith("- "):
                collected.append(stripped.removeprefix("- ").strip())
                continue
            if stripped and not line.startswith(" "):
                break
    return ". ".join(collected).strip() or None


def _dedupe_join(values: list[Any], max_chars: int) -> str:
    seen: set[str] = set()
    parts: list[str] = []
    for value in values:
        text = _string_or_none(value)
        if not text:
            continue
        normalized = " ".join(text.split())
        if normalized in seen:
            continue
        seen.add(normalized)
        parts.append(normalized)
    joined = " ".join(parts).strip()
    if len(joined) <= max_chars:
        return joined
    return joined[:max_chars].rsplit(" ", 1)[0].strip()


def _string_or_none(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _dict_get(data: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in data:
            return data[key]
    lowered = {str(key).lower(): value for key, value in data.items()}
    for key in keys:
        value = lowered.get(key.lower())
        if value is not None:
            return value
    return None


# ---------- Which ingredient each part of the question is about ----------
# "크레아틴 주의사항이랑 유산균은 어디에 좋은지": the parser lists the names and the intents of the whole question, not
# which belongs to which. Read only to pick documented fields and to name what is missing; it never removes a warning.
_NAME = "▮"  # stands in the text for every character of a name
_JOINED_NAMES = r" ?(?:영양제|보충제|제품)?(?: ?(?:이?랑|하고|[와과]|및|그리고|또는|이?나|[,/·+&]))*(?: {modifier})? ?"
_JOINED_RE = re.compile(_JOINED_NAMES.format(modifier=r"(?:고용량|고함량)"))
_JOINED_STRICT_RE = re.compile(_JOINED_NAMES.format(modifier=r"(?!)"))
_PART_END_RE = re.compile(
    r"[?!.;\n]+|,|(?<=[가-힣])(?:고(?! ?(?:나[서면니]|있|싶|계[시세신셔]))|데|며|지만|면서|[는은인]지)(?= )"
)
# "홍삼 먹고 있는데 마그네슘은 언제 먹나요?", "홍삼 말고": mentioned, not asked about
_BACKGROUND_RE = re.compile(
    r"(?:[을를은는도만]|이?랑)? ?(?:제품을? ?)?(?:(?:매일|계속|지금|이미) ?)?"
    r"(?:(?:먹|복용하|섭취하)(?:고 ?있|는데|는 ?중)|먹었는데|복용 ?중|말고|대신|빼고|외에|끊고|안 ?먹고)"
)
_COMPANION_RE = re.compile(r"(?:이?랑|[와과]|하고) ?(?:(?:같이|함께|동시에) ?)?(?:먹|마[시셔]|복용|섭취)")  # "커피랑 먹으면"
_ALL_OF_THEM_RE = re.compile(r"각각|둘 ?다|셋 ?다|모두|전부")
_SAME_OF_ANOTHER_RE = re.compile(  # "아연은요?", "아연도 알려주세요"
    rf" ?(?:(?:그리고|또|그럼|그러면) ?)?{_NAME}+(?:은|는|도|이?랑)?(?:이?요)? ?"
    r"(?:어때요?|어떤가요|어떤지|궁금해요?|알려 ?(?:주세요|줘요?))?[?!.,;\n ]*"
)


def _asked(pattern: str) -> re.Pattern[str]:
    """Every literal space is optional: the spacing of a question varies."""
    return re.compile(pattern.replace(" ", " ?"), re.IGNORECASE)


_THE_NAME = rf"(?:{_NAME}+(?:[을를은는이가도]|하고|이?랑)? )?"  # "왜 마그네슘을 먹나요"
_TAKE = r"(?:먹|챙겨|복용|섭취|드[시세셔])"
_SAME_REQUEST = r"(?:(?![는은인]지|[랑와과]).)"  # "왜 먹는지랑 주의할 점" are two requests
_NOT_FOR_ANOTHER_REASON = "".join(  # "같이 먹는 이유", "아침에 먹는 이유", "안 먹는 이유"
    rf"(?<!{word})(?<!{word}\x20)" for word in ("같이", "함께", "따로", "나눠", "안", "못", "에")
)
# What an ingredient is for, as opposed to why it is a problem ("왜 먹으면 안 되나요") or what the user takes it for
# ("수면 용도로 먹어도 되나요"). Whether it does something ("수면에 도움 되나요") is an efficacy question.
_PURPOSE_RE = _asked("|".join((
    # A follow-up may ask what people seek, what a product supplies, or what
    # function it serves. Keep these cues local to the ingredient's clause.
    rf"왜 (?:사람들이 |다들 )?(?:{_THE_NAME}|이걸 |그걸 |이거를 |이 성분을 )(?:많이 |주로 )?찾",
    r"(?:어떤|무슨|어느) (?:종류의? )?(?:대사|영양소|지방|영양 성분|건강 부위|아미노산)(?! (?:부족|결핍))",
    r"건강 부위[가는]? (?:어디|뭐)|(?:기능|보조|대사) (?:보조 )?(?:와|과|이?랑|하고|에)도? (?:관련|관여)",
    r"(?:쪽으로|용으로|목적으로|위해|는 데|는 데에|에)도? (?:주로 )?(?:쓰이|쓰는|쓰여|사용되|사용하)",
    r"(?:무엇을|뭘|뭐를) (?:보충|채우)|의 일종",
    rf"왜 {_THE_NAME}(?:(?:꼭|굳이|다들|사람들이|각각|둘 다|모두) )?(?:{_TAKE}|필요|좋|쓰|사용하)"
    rf"(?!고 나[서면니]|(?:으|하)면(?! 좋)|지 ?(?:말|않|못)|{_SAME_REQUEST}{{0,12}}(?:안 [되돼된좋]|않|위험|문제|조심|주의|불편|피해야))",
    _NOT_FOR_ANOTHER_REASON
    + r"(?:먹는|복용하는|섭취하는|챙겨 먹는|(?:먹어|복용해|섭취해)야 [하되]는|드시는|쓰는|사용하는|필요한|좋은|복용|섭취)"
    r" (?:이유|목적|용도|까닭)(?!으?로)",
    rf"(?:무슨|어떤|뭔) {_THE_NAME}(?:용도|목적|역할|효능|효과|기능|작용|도움|이점|장점)",
    r"효능(?![이을도]? (?:떨어|줄|감소|없어|사라))|쓰임|이점|장점|(?<!안)(?<!안\x20)좋은 점|역할|용도(?!로|에)",
    r"(?:어디에?|뭐에|무엇에|어떤 (?:데|곳|점|면|부분)(?:에서|[에이])?) (?:(?:주로|특히) )?(?:좋|쓰|쓸|쓴|사용|먹|도움|효과)",
    rf"(?:(?:먹으|복용하|섭취하)면|{_NAME}+[은는이가]?) (?:뭐가|어디가|무엇이) 좋|(?:뭐|뭘|무엇을) 하는 (?:거|것|건|성분|영양[제소])",
    rf"(?:뭐|뭣|무엇) 때문에 {_TAKE}|(?:뭘|무엇을) 위해 {_TAKE}|기대 (?:할 수 있는 )?(?:효과|효능)",
    r"효과(?:가|는|를|도|란|에)? (?:(?:대해|좀) )?(?:뭐|뭔|무엇|무슨|어떤|알려|궁금|설명|말해)",
    r"효과(?:이?랑|[와나]|하고|및) |효과[?!., ]*$",
    rf"\bused for\b|\bbenefits?\b|\bpurpose\b|\bwhat does {_NAME}+ do\b|\b(?:is|are) {_NAME}+ (?:good )?for\b"
    r"|\bwhy (?:do|should|would) (?:i|we|you|people) (?:take|need)\b",
)))
_CATEGORY_RE = _asked(
    r"의 일종|(?:어떤|무슨) (?:종류의? )?(?:영양소|지방|아미노산|비타민|미네랄)(?:인|이야|이에요|예요)"
    r"|(?:으로 분류|에 속하|에 속해)"
)
_WHY_CARE_RE = _asked("|".join((
    rf"왜 {_THE_NAME}(?:(?:더|특히|그렇게|많이) )?"
    r"(?:조심|주의|위험|피해|피하|삼가|안 [되돼된좋먹]|못 먹|문제|나[쁘빠쁜]|해[로롭]|무리|부담|말라|금지|금기)",
    rf"왜 {_THE_NAME}{_TAKE}{_SAME_REQUEST}{{0,10}}(?:안 [되돼된좋]|말[라아]|위험|문제|나[쁘빠쁜])",
    r"(?:조심|주의|위험|피해야|피하는|안 되는|안 좋은|나쁜|해로운|말라는|못 먹는)[^과와랑]{0,8}(?:이유|원리|까닭|기전|메커니즘)",
    r"\bwhy .{0,30}(?:avoid|careful|dangerous|risky|bad)\b",
)))
_HIGH_DOSE_RE = _asked(
    r"고용량|고함량|고단위|메가 도스|과다 (?:복용|섭취|하게)|과량|과용|많이 (?:먹|복용|섭취|드[시세셔])|megadose|high[- ]dose"
)
_LONG_TERM_RE = _asked(r"오래 (?:먹|복용|섭취|드[시세셔])|오랫 동안|장기 (?:복용|섭취|간|적)|long[- ]term")
# 신장 is also a body height ("신장 180cm") and a stone is not a disease of the kidney
_WEAK_ORGAN = (
    r"(?:에는|에도|[이은도에가을])? (?:(?:왜|많이|좀|조금) )?"
    r"(?:안 좋|나[쁘빠쁜]|약[하한해]|무리|부담|망가|손상|해[로롭]|위험|문제|상[하한할해])"
)
_KIDNEY_RE = _asked(
    r"(?:콩팥|신장) (?:기능|질환|환자|수치|이상|병|투석|염)|(?:콩팥|신장)" + _WEAK_ORGAN
    + r"|\bkidneys?\b(?! stones?)|\brenal\b"
)
_LIVER_RE = _asked(r"(?<![가-힣])간(?: (?:기능|수치|질환|환자)|" + _WEAK_ORGAN + r")|\bliver\b")
# (the user's wording, the words the rules have for it, whether it is said of one ingredient)
_RESTATED_CONTEXTS = (
    (_asked(r"몇 시 (?:이후|부터|까지)|언제 (?:이후|부터|까지) (?:안 먹|피하)"), ("늦은 시간",), True),
    (_KIDNEY_RE, ("신장질환",), False),
    (_LIVER_RE, ("간질환",), False),
    (_HIGH_DOSE_RE, ("고용량", "과량"), True),
    (_LONG_TERM_RE, ("장기 복용", "장기복용"), True),
)


@dataclass(frozen=True)
class _Named:
    """Names said together ("크레아틴이랑 유산균은") and where they stand."""
    start: int
    end: int
    entities: tuple[Any, ...]
    unlisted: tuple[str, ...]
    background: bool


def _collapsed(question: str | None) -> str:
    plain = (question or "").lower().replace(_NAME, " ")
    return re.sub(r"\s+", lambda m: "\n" if "\n" in m.group() else " ", plain).strip()


def _name_re(name: str) -> str:
    if name.isascii():
        amount = r"(?<!\d )" if len(name) <= 2 else ""  # "300 mg" is no magnesium
        return rf"(?<![a-z0-9]){amount}{re.escape(name)}(?![a-z])"
    return (r"(?<![가-힣])" if len(name) == 1 else "") + re.escape(name)


def _named_groups(text: str, parsed_query: ParsedSupplementQuery, *, strict: bool) -> list[_Named]:
    ingredients = {entity.canonical for entity in _supplement_entities(parsed_query)}
    found: dict[tuple[int, int], list[Any]] = {}  # "칼마디" names three of them in one place
    for entity in parsed_query.entities:
        if entity.type not in (EntityType.SUPPLEMENT_INGREDIENT, EntityType.DRUG_OR_DRUG_CLASS, EntityType.FOOD_OR_COMPOUND):
            continue
        if entity.type != EntityType.SUPPLEMENT_INGREDIENT and entity.canonical in ingredients:
            continue  # 카페인 and 칼슘 also parse as foods
        names = {entity.text.lower()} | {
            alias.lower() for entry in ALIAS_REGISTRY for alias in entry.aliases
            if entry.entity_type == entity.type and entry.canonical == entity.canonical and len(alias) > 1
            and not (alias.isascii() and len(alias) == 2)
        }
        for name in names - {""}:
            for match in re.finditer(_name_re(name), text):
                found.setdefault(match.span(), []).append(entity)
    for match in _UNLISTED_NAME_RE.finditer(text):
        found.setdefault(match.span(), []).append(match.group())

    groups: list[_Named] = []
    joined = _JOINED_STRICT_RE if strict else _JOINED_RE
    last_end = 0
    for (start, end), names in sorted(found.items(), key=lambda item: (item[0][0], -item[0][1])):
        if start < last_end:
            continue  # part of a longer name
        last_end = end
        group = _Named(start, end, tuple(n for n in names if not isinstance(n, str)),
                       tuple(n for n in names if isinstance(n, str)), bool(_BACKGROUND_RE.match(text, end)))
        if groups and joined.fullmatch(text, groups[-1].end, start):
            before = groups.pop()
            group = _Named(before.start, end, (*before.entities, *group.entities), (*before.unlisted, *group.unlisted),
                           group.background)
        groups.append(group)
    return groups


def _parts(text: str) -> list[tuple[int, int, bool]]:
    """(start, end, whether it opens a sentence) of each clause."""
    parts, start, opens = [], 0, True
    for match in _PART_END_RE.finditer(text):
        parts.append((start, match.end(), opens))
        start, opens = match.end(), match.group()[0] in "?!.;\n"
    return [*parts, (start, len(text), opens)]


def _asked_about(question: str | None, parsed_query: ParsedSupplementQuery, cue: re.Pattern[str], *,
                 modifier: bool = False) -> tuple[list[Any], list[str]]:
    """The named ingredients, and the other names, that the parts of the question matching `cue` are about.

    A cue belongs to the names before it in its clause, else to those after it, else to what was said before. When that
    leaves several, all of them count: a use too many is a smaller fault than one that is missing. `modifier` is for a
    word about the way of taking ("고용량 비타민C"), which belongs to the name next to it on either side.
    """
    text = _collapsed(question)
    groups = _named_groups(text, parsed_query, strict=modifier)
    masked = text
    for group in groups:
        masked = masked[:group.start] + _NAME * (group.end - group.start) + masked[group.end:]
    asked: list[_Named] = []
    same_again = False
    sentence = 0
    for start, end, opens in _parts(masked):
        sentence = start if opens else sentence
        inside = [group for group in groups if start <= group.start < end]
        clause = masked[start:end]
        matches = list(cue.finditer(clause))
        for match in matches:
            asked.extend(_named_for(match, clause, start, sentence, groups, inside, modifier=modifier))
        if matches:
            same_again = True
        elif inside:
            same_again = same_again and bool(_SAME_OF_ANOTHER_RE.fullmatch(clause))
            asked.extend(inside if same_again else [])
    entities = list(dict.fromkeys(entity for group in asked for entity in group.entities))
    return (
        [entity for entity in _supplement_entities(parsed_query) if entity in entities],
        list(dict.fromkeys([*(e.text for e in entities if e.type != EntityType.SUPPLEMENT_INGREDIENT),
                            *(name for group in asked for name in group.unlisted)])),
    )


def _named_for(match: re.Match[str], clause: str, start: int, sentence: int, groups: list[_Named],
               inside: list[_Named], *, modifier: bool) -> list[_Named]:
    begin, end = start + match.start(), start + match.end()
    spanned = [group for group in inside if begin <= group.start < end]
    if spanned:
        return spanned
    before = [group for group in inside if group.end <= begin]
    after = [group for group in inside if group.start >= end]
    if modifier and after and not (before and re.fullmatch(r" ?[은는이가을를도의]? ?", clause[before[-1].end - start:match.start()])):
        if re.fullmatch(r" ?(?:의|으?로)? ?", clause[match.end():after[0].start - start]):
            return after[:1]
    earlier = [group for group in groups if group.start < start]
    if _ALL_OF_THEM_RE.search(clause) and sum(len(g.entities) + len(g.unlisted) for g in before) < 2 and earlier:
        return _in_question([*earlier, *before])
    if before:
        before = _supplements_first(before)
        companion = len(before) > 1 and _COMPANION_RE.match(clause, before[-1].end - start)
        return before[-2:-1] if companion else before[-1:]
    if after:
        return after[:1]
    if earlier:
        in_sentence = [group for group in earlier if group.start >= sentence]
        return _in_question(in_sentence)[-1:] or _in_question(earlier)
    return [] if modifier else _in_question(groups)


def _in_question(groups: list[_Named]) -> list[_Named]:
    groups = _supplements_first(groups)
    return [group for group in groups if not group.background] or groups


def _supplements_first(groups: list[_Named]) -> list[_Named]:
    """In "유산균은 항생제 먹을 때 왜 먹나요?" the medicine only says when: it is asked about where no supplement is."""
    return [
        group for group in groups
        if group.unlisted or any(entity.type == EntityType.SUPPLEMENT_INGREDIENT for entity in group.entities)
    ] or groups


def why_care_is_asked_of(question: str, parsed_query: ParsedSupplementQuery) -> set[str]:
    """Canonical names of the ingredients whose reason for care the question asks for ("왜 조심해야 하나요")."""
    return {entity.canonical for entity in _asked_about(question, parsed_query, _WHY_CARE_RE)[0]}


def restated_contexts(question: str, parsed_query: ParsedSupplementQuery) -> list[tuple[set[str], set[str] | None]]:
    """What the rules call 신장질환 or 고용량 when the user words it otherwise ("신장이 나쁜", "많이 먹으면"): the words the
    rules have for it and, when it is said of an ingredient, the canonical names it is said of."""
    text = _collapsed(question)
    contexts: list[tuple[set[str], set[str] | None]] = []
    for wording, words, of_one in _RESTATED_CONTEXTS:
        if wording.search(text):
            named = _asked_about(question, parsed_query, wording, modifier=True)[0] if of_one else []
            contexts.append((set(words), {entity.canonical for entity in named} if of_one else None))
    return contexts


# ---------- Efficacy questions without KB evidence (policy 2026-11-11) ----------
# "마그네슘 수면에 도움 돼요?" / "비타민D 먹으면 골다공증 예방되나요?": the curated KB lists what an
# ingredient is used for, not whether it achieves a health outcome. The answer must say that
# first; anything after it is general reference information, not a documented effect.
_EFFICACY_NEEDLES = (
    "도움 돼", "도움돼", "도움 되", "도움되", "효과", "좋아지", "좋아져", "예방", "치료돼", "치료되",
    "치료 효과", "치료할", "치료해", "치료 되", "치료 돼", "완치",
    "낫나", "낫는", "나아지", "나아져", "나아요", "개선", "커지", "커져", "보호", "안 걸리", "잘 와", "회복", "빠지", "빠져",
    "늘어", "없어지", "없어져", "낮출", "낮춰", "낮아지", "낮아져", "줄어", "고쳐", "잘 타", "태워", "다이어트 돼", "다이어트 되",
)
_GENERIC_EFFICACY_NEEDLES = frozenset({"도움 돼", "도움돼", "도움 되", "도움되", "효과"})
_EFFICACY_STOPWORDS = frozenset({
    "먹으면", "먹고", "먹어도", "되나요", "돼요", "되죠", "되요", "하나요", "있나요", "정말", "확실히",
    "무조건", "바로", "많이", "계속", "매일", "같이", "그냥", "진짜", "효과", "도움",
})
_HONEST_LEAD_MARKERS = ("근거 문서에서", "근거 문서에는", "확인되지 않", "확인할 수 없")


def _josa(word: str, with_final: str, without_final: str) -> str:
    last = word[-1] if word else ""
    if "가" <= last <= "힣":
        return with_final if (ord(last) - 0xAC00) % 28 else without_final
    return without_final


# Outcome predicates ("주름 펴져요", "톤이 밝아지나요", "코로나 안 걸린다던데"): a claimed health
# result, whatever the verb. Used only when the question is not a timing / pairing question.
_HAIR_GROWTH = re.compile(r"(?:머리(?:카락|칼)?|모발)[이가을를은는]?\s*(?:다시\s*)?(?:나[요나]|자라|자란|돋)")
_OUTCOME_RE = re.compile(
    _HAIR_GROWTH.pattern + r"|(?:피로|숙취)[가를]?\s*(?:싹\s*)?(?:풀리|없애|안\s*생)"
    r"|(?:수치|농도|면역력)[를을]?\s*(?:올려|높여|낮춰|떨어뜨려)|(?:살|체중)[이가]?\s*빠[진질짐]|잔병치레\s*안"
    r"|"
    r"(?:아|어|여|펴|커|빠|꺼|쳐|켜|낮아|높아|밝아|좋아|나아|없어|줄어|늘어)\s*(?:지|져)"
    r"|안\s*걸|걸리지\s*않|막아\s*주|막아줘|막을|낮춰|높여|올려\s*주|줄여\s*주|생기지\s*않|된다던데|다던데"
    r"|멈추|멈출|키\s*(?:큼|크|커)|올라가|덜\s*피곤|(?:아|어)진다|좋다고|좋대|효과\s*있|내려가|내려감|내려갈"
    r"|\bhelps?\b|\bboost|\bprevent|\bcure|stay awake"
)


_CERTAINTY_RE = _asked(
    r"(?:효과|효능|도움)[가이는을를도]? (?:(?:정말로?|진짜로?|실제로|과학적으로|임상적으로|충분히|확실히) ){0,2}"
    r"(?:확실|입증|보장|증명)"
    r"|(?:무조건|반드시|확실히|입증된|보장된) (?:효과|효능|도움)"
)
_CERTAINTY_BACKGROUND = _asked(
    r"확실했(?:어요|습니다|는데)|(?:확실한지|입증됐는지|증명됐는지) (?:묻는|궁금한) (?:게|것이) 아니"
)
# "도움이 되나요", "도움은 될까요", "도움이 됩니까": the generic question with a particle in between
_HELPS_PATTERN = r"도움[이은도]\s?(?:안\s?)?(?:되|돼|될|됩|된)"
_EFFICACY_RE = re.compile(
    "|".join([*map(re.escape, _EFFICACY_NEEDLES), _HELPS_PATTERN, _OUTCOME_RE.pattern, _CERTAINTY_RE.pattern])
)
# How a document words that an effect is not established. Only used to find such a sentence, never to write one.
_EVIDENCE_LIMIT_RE = re.compile(
    r"근거[가는도]?\s?(?:충분하지|확실하지|부족|제한적)|(?:입증|확립|증명)되지 않|일관되지 않|확실하지 않|분명하지 않"
)
_LIMIT_MATCH_STOPWORDS = frozenset({"복용", "섭취", "효과", "근거", "도움", "경우", "사람", "제품", "보충제", "영양제"})
_MAX_STATED_LIMITS = 2
# "치료 중" only describes the user's situation. A proposed treatment or
# substitution needs its own limit, even beside a legitimate question on uses.
_THERAPEUTIC_USE = _asked(
    r"치료(?:에|에도|용으로|제로|제로도| 목적으로) (?:쓰|사용|먹|복용|대신|쓸)"
    r"|고칠 수 있|낫게 (?:하|해|만들)"
)
_MEDICATION = _asked(r"치료제|수면제|진통제|항생제|의약품|약물|약")
_STOP_DRUG = _asked(
    r"(?:복용[을은도]? )?(?:(?:이제|그냥|아예|바로|잠깐) )?"
    r"(?:끊(?:어|으|고|을|는|자)|중단(?:해|하[고면]|할|하는)|그만 먹|안 먹어도)"
)
_REPLACE_DRUG = _asked(r"대체|대신|대용")
_CHANGE_BACKGROUND = _asked(
    r"(?:이? 아[니닌닙]|하?지 않|할 (?:생각|의도)[은는이가]? 없)"
    r"|[^?!.。\n]{0,20}(?:처방[을]? 받(?:았|은 (?:후|뒤|다음))|먹는 (?:게|건|것이) 아[니닌닙])"
)
_STOP_DENIAL = _asked(r"(?:생각|의도)[은는이가]? 없|(?:게|건|것이) 아[니닌닙]")
# A later question can refer back to the medicine without naming it a second time.
# Require a new time cue or intake clause, not a new object ("마그네슘을 끊어도").
_RENEWED_STOP = _asked(
    r"(?:먹고 (?:나니|나서|부터)|먹으면|복용 (?:후|하면)|섭취 (?:후|하면)|없었는데|없는데) "
    r"(?:(?:지금|이제|오늘부터)(?:은|는)? )?"
    r"(?:(?:끊어|중단해|안 먹어)도 (?:되|될|돼|괜찮)|(?:끊을|중단할) 수 있)"
)


def _asks_medication_change(question: str, parsed_query: ParsedSupplementQuery) -> bool:
    """Check each drug separately. A past prescription cannot cancel a later stop request."""
    text = _collapsed(question)
    ends = {m.end() for m in _MEDICATION.finditer(text)}
    for entity in parsed_query.entities:
        if entity.type == EntityType.DRUG_OR_DRUG_CLASS and entity.text:
            ends.update(m.end() for m in re.finditer(_name_re(entity.text.lower()), text))
    for end in ends:
        tail = re.sub(r"^ ?[을를은는도]? ?", "", text[end:])
        stop = _STOP_DRUG.match(tail)
        if stop:
            following = tail[stop.end():].lstrip()
            if not _STOP_DENIAL.match(following) or _RENEWED_STOP.search(following):
                return True
        change = _REPLACE_DRUG.match(tail)
        if change and not _CHANGE_BACKGROUND.match(tail[change.end():].lstrip()):
            return True
    return False


# "신장에 안 좋다고 하던데", "더 안 좋아지나요": a harm is not an effect the documents would have to confirm
_HARM_RE = re.compile(
    r"안\s?좋[가-힣]*|나[빠쁘쁜][가-힣]*|악화[가-힣]*|위험해[가-힣]*|기능[이도은]?\s?(?:많이\s?)?떨어[가-힣]*|어지[러럽럼][가-힣]*"
)


# "식전이 나아요, 식후가 나아요?", "흡수에 낫나요": which time is better, not whether anything gets better
_BETTER_TIME_RE = re.compile(
    r"(?:[전후뒤때]|공복|빈\s?속|식사|나서|다음|아침|점심|저녁|밤|흡수|먹어\s?(?:[놓두]고|[놓두]는\s?(?:게|것이|편이)))"
    r"[이가에은는도]{0,2}\s?(?:먹는\s?(?:게|것이|편이)\s?)?"
    r"(?:(?:더|훨씬|제일|가장)\s?)?(?:낫[나는]|나아요|나은)"
)


def _is_efficacy_question(question: str) -> bool:
    return bool(_EFFICACY_RE.search(question or ""))


def _claim_words(question: str, entity_texts: set[str]) -> list[str]:
    words = re.findall(r"[가-힣]{2,}", question or "")
    out = []
    for word in words:
        if word in _EFFICACY_STOPWORDS or any(word in text or text in word for text in entity_texts if text):
            continue  # the ingredient's own name ("비타민" of 비타민D) is not a claimed effect
        if any(word.startswith(n) or n.startswith(word) for n in _EFFICACY_NEEDLES):
            continue
        out.append(re.sub(r"(에|에는|을|를|이|가|은|는|도|으로|로)$", "", word))
    return [w for w in out if len(w) >= 1 and w not in _EFFICACY_STOPWORDS]  # "도움이" is no claimed effect either


def _stated_limits(entity: Any, docs: list[Any], words: list[str]) -> list[str]:
    """Sentences of the ingredient's own selected profile that limit the evidence for what was asked, word for word.

    A sentence counts only when it both words such a limit and shares a word with the question, so a limit on another
    effect is not passed off as an answer. Nothing is reworded and no other profile is read.
    """
    profile = _profile_doc_for(entity.canonical, docs)
    asked = [word for word in dict.fromkeys(words) if len(word) >= 2 and word not in _LIMIT_MATCH_STOPWORDS]
    sentences = [
        sentence for line in _list_items(getattr(profile, "page_content", "") or "", "Cautions")
        for sentence in _split_answer_sentences(_soften_recommendation_phrasing(line))
    ]
    return [s for s in sentences if _EVIDENCE_LIMIT_RE.search(s) and any(word in s for word in asked)]


def _apply_efficacy_policy(answer: str, question: str, parsed_query: ParsedSupplementQuery, docs: list[Any]) -> str:
    question = _BETTER_TIME_RE.sub(" ", _HARM_RE.sub(" ", question or ""))
    question = _CERTAINTY_BACKGROUND.sub(" ", question)
    if not answer or not _is_efficacy_question(question):
        return answer
    # "공복에 먹어도 효과 있어요?", "커피랑 먹으면 효과 없어지나요?": timing / pairing questions that
    # happen to say 효과 are answered by the timing and interaction text, not as efficacy claims.
    # Only when 효과 / 도움 is the sole outcome word: "밤에 다리 쥐 나는 거 없어지나요" still claims one.
    # "커피랑 먹으면 효과 없어지나요" asks whether the supplement still works (a pairing question)
    stripped = re.sub(r"효과\s*(?:가|이|는)?\s*(?:없어지|없어져|떨어지|떨어져|줄어)", "효과", question or "")
    hits = [n for n in _EFFICACY_NEEDLES if n in stripped]
    # an outcome predicate alone counts as generic: pairing questions say "흡수가 떨어지나요"
    generic_only = not _HAIR_GROWTH.search(stripped) and all(n in _GENERIC_EFFICACY_NEEDLES for n in hits)
    if generic_only and not _CERTAINTY_RE.search(question) and set(parsed_query.intents) & {
        IntentType.TIMING, IntentType.SUPPLEMENT_INTERACTION,
        IntentType.DRUG_INTERACTION, IntentType.FOOD_COMPOUND_INTERACTION,
    }:
        return answer
    entities = _supplement_entities(parsed_query)
    if not entities:
        return answer  # out-of-KB ingredient: the unknown-ingredient template already says so
    if any(marker in answer for marker in _HONEST_LEAD_MARKERS):
        return answer
    about, others = _asked_about(question, parsed_query, _EFFICACY_RE)
    if others and not about:
        return answer  # the effect of a medicine or a drink
    explained = _asked_about(question, parsed_query, _PURPOSE_RE)[0] if generic_only else []
    claims = _claim_words(question, {getattr(e, "text", "") for e in parsed_query.entities})
    leads: list[str] = []
    unconfirmed: list[str] = []
    listed: list[str] = []
    limits: list[str] = []
    outcomes = [needle for needle in hits if needle not in _GENERIC_EFFICACY_NEEDLES]
    for entity in about or entities[:1]:
        if not _documented(entity, docs):
            continue  # said already: nothing is documented about it
        label = _entity_label(entity.canonical)
        uses = _documented_uses(entity, docs)
        if entity not in explained:
            limits.extend(_stated_limits(entity, docs, [*claims, *outcomes]))
        matching = [use for use in uses if any(claim and claim in use for claim in claims)]
        if entity in explained:  # "무슨 효과가 있나요": claims nothing, and the uses are shown or said to be missing
            listed.extend([label] if uses else [])
        elif matching:
            leads.append(
                f"근거 문서에는 {label}{_josa(label, '이', '가')} '{matching[0]}' 용도로 안내되어 있지만, "
                "질문하신 효과를 직접 확인한 근거가 없습니다."
            )
        else:
            unconfirmed.append(label)
    if unconfirmed:
        leads.append(f"확보된 근거 문서에서는 {', '.join(unconfirmed)}의 그런 효과를 확인할 수 없습니다.")
    if listed:
        leads.append(f"확보된 근거 문서에는 {', '.join(listed)}의 용도만 안내되어 있고, 질문하신 효과를 직접 확인한 근거는 없습니다.")
    if not leads:
        return answer
    limits = list(dict.fromkeys(limits))[:_MAX_STATED_LIMITS]
    if limits:
        # what the profile itself says about the evidence goes next to the lead, where no later cut can drop it
        leads.append(f"근거 문서에는 효과의 근거에 대해 다음과 같이 안내되어 있습니다. {' '.join(limits)}")
    return f"{' '.join(leads)} 아래 내용은 일반적인 참고 정보이며 개인에 따라 다를 수 있습니다. {answer}"


# ---------- Say what the KB does not cover (policy 2026-11-11) ----------
# An ingredient without a profile (비타민A/E), a risk context with no rule for that ingredient
# (밀크씨슬 + 임신), or a symptom the profile never mentions (유산균 + 더부룩): the LLM answers from
# general knowledge, so the answer must first say the curated documents do not cover it.
# Common supplements with no curated profile or rule (the parser does not know them either).
_UNCOVERED_SUPPLEMENT_NAMES = (
    "가르시니아", "글루코사민", "콘드로이친", "홍삼", "인삼", "프로폴리스", "쏘팔메토", "크릴오일", "스피루리나",
    "클로렐라", "히알루론산", "보스웰리아", "녹용", "흑마늘", "커큐민", "강황", "은행잎", "달맞이꽃",
    "감마리놀렌산", "녹차추출물", "카테킨", "키토산", "공액리놀레산", "알로에", "레시틴", "비타민k", "비타민 k",
    "세인트존스워트", "nac", "엔에이씨", "아세틸시스테인", "퀘르세틴", "nmn", "베르베린", "크롬", "요오드",
    "마카", "쏘팔", "타트체리", "엘더베리", "에키네시아", "비타민 젤리", "젤리 비타민", "빌베리", "여주",
)
_UNLISTED_NAME_RE = re.compile(  # not 마카롱, 마카다미아
    r"(?<![가-힣a-z0-9])(?:" + "|".join(
        re.escape(name) + (r"(?![a-z])" if name[-1].isascii() else "")
        for name in sorted((*_UNCOVERED_SUPPLEMENT_NAMES, "타우린", "taurine"), key=len, reverse=True)
    ) + r")(?!롱|다미아)"
)
_CONTEXT_WORDS = {
    "pregnancy": ("임신", "임산부"),
    "breastfeeding": ("수유",),
    "surgery": ("수술", "시술"),
    "child": ("어린이", "소아", "영유아", "유아", "청소년", "아이"),
    "immunocompromised": ("면역저하", "면역 저하", "면역력이 떨어", "항암", "이식", "중증"),
}
_CONTEXT_LABEL = {"pregnancy": "임신 중", "breastfeeding": "수유 중", "surgery": "수술 전후",
                  "child": "어린이·청소년", "immunocompromised": "항암·면역저하 상태"}
_TOPIC_WORDS = ("보관", "냉장", "실온", "유통기한", "상한", "산패")
_TOPICS = (
    (_TOPIC_WORDS, "보관 방법"),
    (("동물성", "식물성", "비건", "채식", "원료", "유래", "vegan", "wool", "gelatin", "젤라틴"), "원료·유래"),
    (("숙취", "hangover"), "숙취 관련 효과"),
    (("갱년기", "폐경"), "갱년기·폐경 관련 정보"),
    # not a bare "검사": a blood test is a different question, and some profiles do speak of one
    (("도핑", "금지약물", "금지 약물", "금지목록", "금지 목록", "금지성분", "금지 성분", "doping"), "도핑·금지약물 해당 여부"),
)
# "A vs B", "둘 중 뭐가 나아요", "어느 쪽이 더": asks for a ranking. Not "비교적", not "식전이 나아요".
_COMPARISON_RE = re.compile(
    r"(?<![a-z])vs\.?(?![a-z])|(?:둘|셋) ?중|중에? ?(?:뭐|뭘|어느|어떤)"
    r"|(?:뭐|뭘|어느 ?(?:쪽|것|게)|어떤 ?(?:쪽|것|게))[이가]? ?(?:더|덜|그나마|제일|가장)|뭐가 나[아을]|비교(?!적)"
)
_CONDITION_WORDS = {
    "kidney disease": ("신장", "투석", "신부전", "콩팥"),
    # not a bare "간": it is in 간격 and 시간, so every profile seemed to cover the liver
    "liver disease": ("간 질환", "간질환", "간 기능", "간수치", "간 수치", "간 손상", "간 건강", "간 상태"),
    "hypertension": ("혈압", "고혈압"),
}
# "신장질환은 없고", "임신 중은 아니에요". Read only to leave out a note on what is missing, never a warning, so what may have
# changed since ("없었는데"), a doubt ("없는지 모르겠어요") and a double negative count as not denied.
_DENIED = (
    r" ?(?:질환|병)?(?: ?(?:기능|수치|검사|건강|상태|쪽|진단|병력|문제|이상|계획|중|한 건|한 것))*[은는이가도엔에]{0,2}"
    r" ?(?:(?:전혀|딱히|따로|아예|특별히|별로) ?)?"
    r"(?:없(?:고|는데(?!도)|어요|어서|습니다|으니|지만|거든)|아니(?:고|에요|예요|지만|라서|거든)|아닌데|아닙니다|정상(?:이고|인데|이에요|입니다|이라))"
    # "임신은 아니지만 준비 중이에요", "신장질환은 없는데 수치가 높대요"
    r"(?![^?!.\n]{0,20}(?:준비|계획|시도|가능성|의심|수치|높|안 ?좋|나[쁘빠]|가족력))"
)
_DENIED_CONTEXT_WORDS = {
    context: re.compile("(?:" + "|".join(map(re.escape, words)) + ")" + _DENIED)
    for context, words in {**_CONTEXT_WORDS, **_CONDITION_WORDS}.items()
}
_DENIED_CONTEXT_RE = re.compile("|".join(pattern.pattern for pattern in _DENIED_CONTEXT_WORDS.values()))
_SYMPTOM_WORDS = ("가스", "더부룩", "메스꺼", "설사", "변비", "두드러기", "속쓰림", "복통", "트림", "두통", "어지러", "여드름", "탈모")


@functools.lru_cache(maxsize=1)
def _curated_kb() -> tuple[tuple[str, dict, str], ...]:
    """All curated profiles / rules (data/documents JSON) as (text, metadata, source)."""
    from pathlib import Path

    from engines.supplement.kb_documents import load_curated_kb_records

    root = Path(__file__).resolve().parents[2] / "data" / "documents"
    return tuple(load_curated_kb_records(root))


def _kb_text_for(canonical: str, sources: set[str]) -> str:
    """Curated KB text about this ingredient: the whole KB, not only what retrieval returned."""
    return "\n".join(
        text for text, meta, source in _curated_kb()
        if source in sources and canonical in _doc_supplement_canonicals(meta)
    )


_ALL_SOURCES = {"ingredient_profile", "safety_rule", "interaction_rule"}


def _documented(entity: Any, docs: list[Any]) -> bool:
    canonical = entity.canonical.lower()
    return bool(_kb_text_for(canonical, _ALL_SOURCES)) or any(
        canonical in _doc_supplement_canonicals(getattr(doc, "metadata", {}) or {}) for doc in docs
    )


def _documented_uses(entity: Any, docs: list[Any]) -> list[str]:
    # A safety/interaction rule can name the ingredient without documenting
    # its uses. Never quote an unselected profile from the global KB here.
    profile = _profile_doc_for(entity.canonical, docs)
    return _list_items(getattr(profile, "page_content", "") or "", "Common uses")


def _covers_condition(entity: Any, context: str) -> bool:
    """Whether the documents about this ingredient speak of the condition. A warning about stones is none about
    kidney disease."""
    text = _kb_text_for(entity.canonical.lower(), _ALL_SOURCES).replace("신장결석", " ")
    return any(word in text for word in _CONTEXT_WORDS.get(context) or _CONDITION_WORDS[context])


def _condition_label(context: str, entities: list[Any]) -> str:
    stones = context == "kidney disease" and any(
        "신장결석" in _kb_text_for(entity.canonical.lower(), _ALL_SOURCES) for entity in entities
    )
    return "신장질환" if stones else _CONDITION_WORDS[context][0]  # "신장" would contradict the line about stones


def _doc_entity_canonicals(meta: dict) -> set[str]:
    """Every entity a rule is about (supplements and drugs / foods), expanded."""
    values: set[str] = set()
    for key in ("canonical", "entity_a_canonical", "entity_b_canonical", "affected_entities"):
        raw = meta.get(key)
        parts = raw.split(",") if isinstance(raw, str) else (raw or [])
        for part in parts:
            values.update(_expand_canonical(str(part)))
    return values


_UNSPECIFIC_MEDICATION_TEXTS = {"처방약", "복용 중인 약", "약물", "medication", "medicine", "처방 받", "처방받"}


_MAX_NAMED_PAIRS = 3


def _uncovered_pair_lead(entities: list[Any], parsed_query: ParsedSupplementQuery) -> str | None:
    """"아연이랑 마그네슘 같이", "당뇨약 먹는데 프로틴": a combination question for which no curated
    interaction / safety rule names both sides. Pairs with a medicine are named first."""
    if not set(parsed_query.intents) & {IntentType.SUPPLEMENT_INTERACTION, IntentType.DRUG_INTERACTION}:
        return None
    pairs: dict[frozenset[str], tuple[bool, str]] = {}
    for entity in entities:
        label = _entity_label(entity.canonical)
        for other in _uncovered_partners(entity, parsed_query):
            with_medicine = other.type == EntityType.DRUG_OR_DRUG_CLASS
            pairs.setdefault(frozenset({entity.canonical.lower(), other.canonical.lower()}),
                             (not with_medicine, f"{label}{_josa(label, '과', '와')} {other.text or other.canonical}"))
    if not pairs:
        return None
    named = [text for _rank, text in sorted(pairs.values(), key=lambda pair: pair[0])]
    more = " 등" if len(named) > _MAX_NAMED_PAIRS else ""
    return (
        f"확보된 근거 문서에는 {', '.join(named[:_MAX_NAMED_PAIRS])}{more}의 병용에 대한 자료가 없어, "
        "아래 내용은 각 성분 자료와 일반적인 참고 정보입니다."
    )


def _uncompared_note(question: str, entities: list[Any], parsed_query: ParsedSupplementQuery) -> str | None:
    """"크레아틴 vs 마그네슘 뭐가 나아요": the documents describe each ingredient on its own and rank nothing.

    Said only for documented ingredients of which no curated document about one names the other, from either side: a
    profile that sets two forms or two ingredients against each other is left to speak for itself.
    """
    if len(entities) < 2 or not _COMPARISON_RE.search(_collapsed(question)):
        return None
    sides: dict[frozenset[str], set[str]] = {}
    for entity in entities:
        canonical = entity.canonical.lower()
        for other in _uncovered_partners(entity, parsed_query):
            if other.type == EntityType.SUPPLEMENT_INGREDIENT and any(other.canonical == e.canonical for e in entities):
                sides.setdefault(frozenset({canonical, other.canonical.lower()}), set()).add(canonical)
    open_pairs = {name for pair, seen in sides.items() if seen == set(pair) for name in pair}
    compared = [entity for entity in entities if entity.canonical.lower() in open_pairs]
    if len(compared) < 2:
        return None
    return f"확보된 근거 문서에는 {_labels(compared)}의 비교에 대한 자료가 없어, 어느 쪽이 더 나은지는 판단하지 않습니다."


def _uncovered_partners(entity: Any, parsed_query: ParsedSupplementQuery) -> list[Any]:
    canonical = entity.canonical.lower()
    others = [
        e for e in parsed_query.entities
        if e is not entity and e.canonical.lower() != canonical and e.text != entity.text  # "칼마디" names both
        and e.type in (EntityType.SUPPLEMENT_INGREDIENT, EntityType.DRUG_OR_DRUG_CLASS)
        # "복용 중인 약" names no specific pair; "고지혈증약", "녹내장 안약" do
        and not (e.canonical.lower() == "medication" and e.text in _UNSPECIFIC_MEDICATION_TEXTS)
    ]
    uncovered = []
    for other in others:
        other_forms = _expand_canonical(other.canonical.lower())
        other_names = {other.text, _entity_label(other.canonical)} - {"", None}
        covered = any(
            canonical in _doc_supplement_canonicals(meta)
            and (
                # a rule naming both sides, or a profile that discusses the pairing
                (source in {"interaction_rule", "safety_rule"} and other_forms & _doc_entity_canonicals(meta))
                or (source in {"interaction_rule", "safety_rule", "ingredient_profile"}
                    and any(name in text for name in other_names))
            )
            for text, meta, source in _curated_kb()
        )
        if not covered:
            uncovered.append(other)
    return uncovered


def _asked_contexts(question: str, parsed_query: ParsedSupplementQuery) -> list[str]:
    """The user's contexts and conditions, also in a wording the parser has no entity for ("신장이 나쁜")."""
    text = _DENIED_CONTEXT_RE.sub(" ", _collapsed(question))
    denied = text != _collapsed(question)
    contexts = [entity.canonical.lower() for entity in parsed_query.entities]
    contexts.extend(name for name, wording in (("kidney disease", _KIDNEY_RE), ("liver disease", _LIVER_RE)) if wording.search(text))
    known = {**_CONTEXT_WORDS, **_CONDITION_WORDS}
    return [
        context for context in dict.fromkeys(contexts) if context in known
        # "임신은 아니고요": nobody asked what is documented for it, unless it comes up again
        and not (denied and _DENIED_CONTEXT_WORDS[context].search(_collapsed(question)) and not any(w in text for w in known[context]))
    ]


def _uncovered_context_notes(entities: list[Any], contexts: list[str]) -> list[str]:
    """One sentence for each context or condition of the user that the documents of some named ingredient lack."""
    notes: list[str] = []
    for context in contexts:
        lacking = [entity for entity in entities if not _covers_condition(entity, context)]
        if lacking:
            about = _CONTEXT_LABEL.get(context) or f"{_condition_label(context, lacking)} 관련"
            notes.append(f"{_labels(lacking)}의 {about} 안전성 자료도 확보된 근거 문서에는 없습니다.")
    return notes


def _labels(entities: list[Any]) -> str:
    return ", ".join(dict.fromkeys(_entity_label(entity.canonical) for entity in entities))


def _undocumented_notes(question: str, entities: list[Any], parsed_query: ParsedSupplementQuery, docs: list[Any]) -> list[str]:
    """Names the question asks about that no document is about, next to one that is documented."""
    curated = "\n".join(text for text, _meta, _source in _curated_kb()).lower()
    unlisted = [
        name for group in _named_groups(_collapsed(question), parsed_query, strict=False) if not group.background
        for name in group.unlisted if name not in curated
    ]
    names = [*(_entity_label(entity.canonical) for entity in entities), *unlisted]
    selected = "\n".join(getattr(doc, "page_content", "") or "" for doc in docs).lower()
    mentioned = [name for name in names if name.lower() in selected]  # 비타민A in the record of a multivitamin
    unknown = [name for name in names if name not in mentioned]
    notes = []
    if unknown:
        notes.append(f"확보된 근거 문서에는 {', '.join(dict.fromkeys(unknown))}에 대한 자료가 없습니다.")
    if mentioned:
        notes.append(f"확보된 근거 문서에는 {', '.join(dict.fromkeys(mentioned))}{_josa(mentioned[-1], '을', '를')} 따로 다룬 자료가 없습니다.")
    return notes


# (what is asked about the way of taking an ingredient, how it is called, the words of a document that speaks to it)
_WAYS_OF_TAKING = (
    (_HIGH_DOSE_RE, "고용량 복용", ("고용량", "고함량", "과량", "과다")),
    (_LONG_TERM_RE, "장기 복용", ("장기", "오래")),
)


def _coverage_notes(question: str, parsed_query: ParsedSupplementQuery, docs: list[Any]) -> list[str]:
    """What the documents lack, for each part of the question and the ingredient it is about."""
    entities = _supplement_entities(parsed_query)
    if not entities:
        named = next((name for name in _UNCOVERED_SUPPLEMENT_NAMES if name in (question or "").lower()), None)
        return [f"확보된 근거 문서에는 {named}에 대한 자료가 없어, 아래 내용은 일반적인 참고 정보입니다."] if named else []
    if not _curated_kb():
        return []  # KB files unavailable: nothing to judge coverage against
    documented = [entity for entity in entities if _documented(entity, docs)]
    if not documented:
        return [f"확보된 근거 문서에는 {_labels(entities)}에 대한 자료가 없어, 아래 내용은 일반적인 참고 정보입니다."]
    covered = {entity: _kb_text_for(entity.canonical.lower(), _ALL_SOURCES) for entity in documented}
    notes = _undocumented_notes(question, [e for e in entities if e not in documented], parsed_query, docs)

    if not describes_urgent_symptom(question):
        if re.search(r"(?:같은|동일한?)\s*(?:건|거|것|성분|원료)|(?:같|동일)나요|\bthe same\b", question, re.I):
            for entity in documented:
                names = [use for use in _documented_uses(entity, docs) if "원료명" in use]
                if names:
                    notes.append(f"{_entity_label(entity.canonical)} 문서의 용도 표기는 ‘{names[0]}’입니다. "
                                 "이 표기만으로 두 원료의 조성과 함량이 같은지 확인할 수 없습니다.")
        if _asks_medication_change(question, parsed_query):
            notes.append("확보된 근거 문서만으로는 약을 대체하거나 복용을 중단해도 되는지 확인할 수 없습니다. "
                         "임의로 약을 중단하거나 바꾸지 마세요. 처방한 의료진과 상담하세요.")
        elif _THERAPEUTIC_USE.search(question):
            notes.append("확보된 근거 문서의 일반 용도만으로는 치료 효과나 약을 대체할 수 있는지 확인할 수 없습니다.")
        explained, others = _asked_about(question, parsed_query, _PURPOSE_RE)
        names = [_entity_label(entity.canonical) for entity in explained if entity in documented and not _documented_uses(entity, docs)]
        names.extend(entity.text for entity in parsed_query.entities if entity.text in others)  # a medicine or a drink
        if names:
            notes.append(f"확보된 근거 문서에는 {', '.join(names)}의 용도에 대한 자료가 없습니다.")
    for wording, way, words in _WAYS_OF_TAKING:
        lacking = [entity for entity in _asked_about(question, parsed_query, wording, modifier=True)[0]
                   if entity in documented and not any(word in covered[entity] for word in words)]
        if lacking:
            notes.append(f"확보된 근거 문서에는 {_labels(lacking)}의 {way}에 대한 자료가 없습니다.")

    contexts = _asked_contexts(question, parsed_query)
    pair_lead = _uncovered_pair_lead(documented, parsed_query)
    if pair_lead:
        # the pair is not all that is missing: "임신 중인데 마그네슘이랑 아쉬와간다" has a pregnancy rule for one only
        notes.extend([pair_lead, *_uncovered_context_notes(documented, contexts)])
    else:
        first = documented[0]
        label = _entity_label(first.canonical)
        for context in contexts:
            if _covers_condition(first, context):
                continue
            if context in _CONTEXT_WORDS:
                notes.append(f"확보된 근거 문서에는 {label}의 {_CONTEXT_LABEL[context]} 안전성에 대한 구체적인 자료가 없습니다.")
            else:  # "투석 중인데 셀레늄 괜찮나요?": the condition is not in any curated text for this ingredient
                notes.append(f"확보된 근거 문서에는 {label}의 {_condition_label(context, [first])} 관련 안전성 자료가 없습니다.")
            notes.append("복용 전 반드시 의사 또는 약사와 상담하세요.")
        notes.extend(_uncovered_context_notes(documented[1:], contexts))
        # a question on taking them together has its own lead above; this one is about which to choose
        uncompared = _uncompared_note(question, documented, parsed_query)
        if uncompared:
            notes.append(uncompared)

    def lacking_any(words: list[str]) -> list[Any]:
        """The ingredients a sentence with these words is about, as far as no document about them has one."""
        about = _asked_about(question, parsed_query, re.compile("|".join(map(re.escape, words))))[0]
        asked = [entity for entity in documented if entity in about] or ([] if about else documented[:1])
        return [entity for entity in asked if not any(word in covered[entity] for word in words)]

    for topic_words, topic_label in _TOPICS:
        # "냉장 보관해야 돼요?", "비건인데 동물성 성분 들었나요?": topics the KB does not cover
        asked_topics = [word for word in topic_words if word in (question or "")]
        if asked_topics and (lacking := lacking_any(asked_topics)):
            notes.append(f"확보된 근거 문서에는 {_labels(lacking)}의 {topic_label}에 대한 자료가 없어, 아래 내용은 일반적인 참고 정보입니다.")
    # A reason to consider a supplement is not a symptom after taking it.
    # Only strip the opening premise; a later symptom still needs its own note.
    symptom_question = question or ""
    if _is_efficacy_question(symptom_question) and not re.search(r"중단|끊|부작용|먹고\s*나|복용\s*후", symptom_question):
        symptom_question = re.sub(
            r"^\s*(?:저는\s*)?(?:탈모|여드름)\s*(?:때문에|고민으로|예방을?\s*위해)",
            "", symptom_question,
        )
    asked_symptoms = [word for word in _SYMPTOM_WORDS if word in symptom_question]
    if asked_symptoms and (lacking := lacking_any(asked_symptoms)):
        notes.append(
            f"확보된 근거 문서에서는 {_labels(lacking)} 복용 후 이런 증상에 대한 자료를 확인할 수 없습니다. "
            "증상이 계속되면 복용을 중단하고 의사 또는 약사와 상담하세요."
        )
    return list(dict.fromkeys(notes))

