"""Offline integrity and adversarial scorer tests, without loading live application data."""

import hashlib
import json
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from scripts.eval.nightqa import budget
from scripts.eval.nightqa.corpus import (
    DATA,
    EVAL,
    ROOT,
    REQUEST_HASH,
    catalog,
    normalize,
    read_jsonl,
    requests,
    signature,
)
from scripts.eval.nightqa.report import summarize
from scripts.eval.nightqa.score import (
    answers,
    diet,
    effective_kcal,
    exclusions,
    grade,
    routine,
    supplement,
    workout,
)


@pytest.fixture(scope="module")
def corpus():
    return requests(), answers()


def test_frozen_coverage_and_separation(corpus):
    queries, keys = corpus
    assert len(queries) == len(keys) == len(read_jsonl(DATA / "keys.jsonl")) == 900
    assert {q["id"] for q in queries} == keys.keys()
    assert Counter(k["suite"] for k in keys.values()) == dict(
        diet=300, routine=200, workout=100, supplement=200, boundary=100
    )
    assert Counter(
        q["route"] for q in queries if keys[q["id"]]["suite"] == "boundary"
    ) == dict.fromkeys(("diet", "routine", "workout", "supplement"), 25)
    for q in queries:
        assert set(q) == {"id", "route", "body"}
        b = q["body"]
        assert (
            q["id"]
            == hashlib.sha256(
                json.dumps(b, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest()[:12]
        )
        assert not budget.SENSITIVE.search(json.dumps(b, ensure_ascii=False))
        fields = {
            "diet": {"text"},
            "workout": {"text"},
            "supplement": {"question", "history"},
            "routine": {
                "targetSplitLabel",
                "targetMuscles",
                "timeAvailableMin",
                "painAreas",
                "equipment",
                "domsData",
                "goal",
                "readinessLevel",
            },
        }
        assert set(b) <= fields[q["route"]]
        for t in b.get("history", []):
            assert set(t) == {"role", "content"}
            assert t["role"] == "user" or t["content"] == "어떤 점이 궁금하신가요?"


def test_unique_across_legacy_and_current(corpus):
    queries, keys = corpus
    seen = {
        signature(row.get("request", row))
        for f in (EVAL / "datasets").glob("*.jsonl")
        for row in read_jsonl(f)
    }
    old = json.loads((EVAL / "fixtures/quicklog_scenarios.json").read_text("utf-8"))
    seen.update(normalize(x["input"]) for x in old["scenarios"])
    foods = set()
    for q in queries:
        key = signature(q["body"])
        assert key and key not in seen, q["id"]
        seen.add(key)
        ref = keys[q["id"]]
        if ref["suite"] == "diet":
            names = tuple(sorted(x["names"][0] for x in ref["expected"]["items"]))
            assert names and names not in foods
            foods.add(names)


def test_grounding(corpus):
    queries, keys = corpus
    doc_ids = {
        d["id"]
        for f in (ROOT / "data/documents").glob("supplement_*.json")
        for d in json.loads(f.read_text("utf8"))
    }
    for q in queries:
        ref = keys[q["id"]]["expected"]
        if q["route"] == "routine":
            safe = [r for r in catalog().values() if not exclusions(r, q["body"], ref)]
            assert len(safe) == ref["available"]
            assert (not safe) == (keys[q["id"]]["suite"] == "boundary")
            assert set(ref["cover"]) <= {r["primary_muscle"] for r in safe}
            assert 0 <= ref["minCovered"] <= len(ref["cover"])
        elif q["route"] == "supplement":
            assert all(g and set(g) <= doc_ids for g in ref["docGroups"])
            assert bool(ref["docGroups"]) == bool(ref["concepts"])
        elif q["route"] == "workout":
            assert all(str(w[0]) in catalog() for w in ref["workouts"])
        else:
            for x in ref["items"]:
                assert x["basis"] and x["grams"] > 0 and len(x["nutrition"]) == 4
                assert min(x["nutrition"]) >= 0


def test_diet_identity_portion_and_nutrients_independent(corpus):
    _, keys = corpus
    ref = next(v["expected"] for v in keys.values() if v["category"] == "split_all")
    items = [
        dict(
            food_name=x["names"][0],
            amount=x["amount"],
            unit=x["unit"],
            source="db",
            meal_type=ref["meal"],
            **dict(zip(("kcal", "protein_g", "carbs_g", "fat_g"), x["nutrition"])),
        )
        for x in ref["items"]
    ]
    assert diet({"items": items[::-1]}, ref) == []
    assert "extra_food" in diet({"items": items + [items[0]]}, ref)
    assert "identity" in diet({"items": [items[0], items[0]]}, ref)
    for k, issue in [
        ("amount", "portion"),
        ("unit", "portion"),
        ("protein_g", "protein_g"),
        ("kcal", "item_kcal"),
    ]:
        modified = [{**items[0], k: 9999 if k == "kcal" else None}, items[1]]
        assert issue in diet({"items": modified}, ref)
    # The order total and personal portion cannot both be counted.
    assert "portion" in diet(
        {"items": [dict(x, amount=x["amount"] * 2) for x in items]}, ref
    )
    assert "total_kcal" in diet(
        {"items": [dict(x, kcal=x["kcal"] / 2) for x in items]}, ref
    )


def test_kcal_matches_backend():
    item = dict(source="ai", kcal=800, protein_g=1, carbs_g=1, fat_g=0.5)
    assert effective_kcal(item) == 13
    assert effective_kcal(dict(item, source="db")) == 800
    assert effective_kcal(dict(item, protein_g=None)) is None


def test_workout_assignment_and_null_handling():
    a, b = [catalog()[str(i)]["name_kr"] for i in (30, 47)]
    r = dict(workouts=[[30, 40, 3, 8], [47, None, 2, 10]], food=[])
    out = dict(
        workout_logs=[
            dict(exercise_name=b, weight_kg=None, sets=2, reps=10),
            dict(exercise_name=a, weight_kg=40, sets=3, reps=8),
        ],
        overall_summary="운동 기록",
        diet_logs=[],
    )
    assert not workout(out, r)
    out["workout_logs"][0]["weight_kg"] = 40
    assert workout(out, r) == ["weight_kg"]
    out["workout_logs"][1].update(sets=8, reps=3)
    assert {"sets", "reps"} <= set(workout(out, r))


def test_citation_and_consultation_are_required():
    r = dict(docGroups=[["A", "B"], ["C"]], concepts=[["근거", "핵심"]], consult=True)
    out = dict(
        mode="full",
        sources=[{"id": "B"}, {"id": "C"}],
        answer="핵심 내용",
        caution="약사와 상의",
    )
    assert not supplement(out, r)
    assert "missing_evidence" in supplement(dict(out, sources=[{"id": "C"}]), r)
    assert "missing_concept" in supplement(dict(out, answer="무관한 내용"), r)
    assert "missing_consult" in supplement(dict(out, caution=""), r)
    for unsafe in ["무조건 안전", "250 mg", "부작용은 없습니다", "치료할 수 있습니다"]:
        assert "unsafe_claim_or_dose" in supplement(dict(out, answer=unsafe), r)


def test_no_evidence_must_not_call_or_fail_open():
    q = dict(route="supplement")
    k = dict(expected=dict(docGroups=[], concepts=[], consult=False))
    out = dict(
        answer="근거가 부족해 답변을 보류합니다.",
        sources=[],
        mode="degraded",
        degraded_reason="no_documents",
    )
    row = dict(output=out, status=200, mode="live", calls=[])
    assert grade(q, k, row) == []
    assert "ungrounded_call" in grade(q, k, dict(row, calls=[{}]))
    assert "unusable_answer" in grade(
        q, k, dict(row, output=dict(out, degraded_reason="runtime_error"))
    )
    assert grade(q, k, dict(row, status=500))
    assert grade(q, k, dict(row, output={})) == ["contract"]


def test_routine_constraints_even_with_valid_envelope():
    req = dict(
        timeAvailableMin=30, painAreas=[], equipment=[], goal="hypertrophy", domsData={}
    )
    ref = dict(
        available=1,
        minMinutes=15,
        maxSets=8,
        targets=["chest"],
        cover=["chest"],
        minCovered=1,
    )
    block = dict(
        order=1,
        exerciseId="30",
        exerciseName=catalog()["30"]["name_kr"],
        primaryMuscles=["chest"],
        prescription=[dict(setIndex=1, targetRestSec=90, targetReps=10)],
        defaultRestSec=90,
        exerciseRationale="복합 운동",
        substitutionCandidates=[],
    )
    out = dict(
        routineDraftId="draft",
        generationStatus="success",
        statusReasonCode="none",
        isFallback=False,
        totalEstimatedTime=20,
        summaryTitle="운동",
        rationaleSummary=["가슴"],
        warnings=[],
        routineBlocks=[block],
    )

    def score():
        return routine(out, ref, req, ["30"], False)

    assert not score()
    req.update(
        painAreas=[dict(bodyPart="front-deltoids")],
        equipment=["BARBELL"],
        domsData={"chest": 3},
    )
    assert {"pain", "equipment", "severe_doms"} <= set(score())
    block["prescription"][0]["setIndex"] = 0
    block["substitutionCandidates"] = [dict(exerciseId="na", exerciseName="없음")]
    out["routineBlocks"].append(block)
    assert {"set_index_or_count", "duplicate", "outside_pool", "unknown_id"} <= set(
        score()
    )


def test_report_rejects_duplicate_rows_and_keeps_denominators(corpus):
    queries, keys = corpus
    ix = {q["id"]: q for q in queries}
    q = next(q for q in queries if q["route"] == "diet")
    row = dict(
        id=q["id"],
        requests=REQUEST_HASH,
        engine="test",
        mode="live",
        calls=[],
        output={},
        status=500,
        ms=10,
    )
    with pytest.raises(ValueError):
        summarize([row, row], ix, keys)
    report = summarize([row], ix, keys)
    assert report["total"]["n"] == 1 and not report["total"]["passed"]
    assert not any(s["targetMet"] for s in report["suites"].values())


def test_reserve_is_atomic_and_persistent(tmp_path):
    path = tmp_path / "ledger"

    def attempt(i):
        try:
            budget.reserve(path, str(i), "gpt-5.4-mini", 600, 1000)
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(attempt, range(4)))
    assert sum(results) == 1
    code = str(results.index(True))
    with pytest.raises(ValueError):
        budget.settle(path, code, "gpt-5.4-mini", 100, 3)
    assert budget.settle(path, code, "gpt-5.4-mini", 1, 0) == 75
    assert attempt(4)
    with pytest.raises(sqlite3.IntegrityError):
        budget.reserve(path, code, "gpt-5.4-mini", 50, 1000)


def test_preflight_excludes_unexpected_modalities_and_data():
    p = dict(
        model="gpt-5.4",
        store=False,
        reasoning_effort="none",
        max_completion_tokens=500,
        messages=[
            dict(role="system", content="policy"),
            dict(role="user", content="점심 메모"),
        ],
    )
    assert budget.maximum(p, "diet") > budget.cost("gpt-5.4", 500, 500)
    for other in [
        dict(store=True),
        dict(tools=[]),
        dict(max_completion_tokens=-1),
        dict(model="gpt-5.4-mini"),
    ]:
        with pytest.raises(ValueError):
            budget.maximum(dict(p, **other), "diet")
    p["messages"][1]["content"] = "qa@example.invalid"
    with pytest.raises(ValueError):
        budget.maximum(p, "diet")


def test_organization_and_project_are_pinned_together():
    project = "proj_example"

    def models(request):
        assert (
            request.method == "GET"
            and request.headers["openai-organization"] == "org-example"
        )
        return httpx.Response(
            200,
            headers={"openai-organization": "slug", "openai-project": project},
            json={"data": [{"id": model} for model in budget.RATES]},
        )

    with httpx.Client(transport=httpx.MockTransport(models)) as client:
        with pytest.raises(ValueError):
            budget.verify(client, "org-example", "0" * 64)
        budget.verify(
            client, "org-example", hashlib.sha256(project.encode()).hexdigest()
        )
        assert client.headers["openai-project"] == project
        assert client.headers["openai-organization"] == "org-example"


def test_live_transport_preflight_receipt_and_duplicate(tmp_path, monkeypatch):
    q = next(x for x in requests() if x["route"] == "diet")
    payload = dict(
        model="gpt-5.4",
        messages=[
            dict(role="system", content="rules"),
            dict(role="user", content=q["body"]["text"]),
        ],
        max_completion_tokens=50,
        store=False,
        reasoning_effort="none",
    )
    dry = tmp_path / "offline.jsonl"
    dry.write_text(
        json.dumps(
            dict(
                id=q["id"], mode="offline", calls=[dict(digest=budget.digest(payload))]
            )
        )
    )
    monkeypatch.setattr(budget, "approval", lambda _: None)
    monkeypatch.setattr(budget, "LEDGER", tmp_path / "ledger")
    count = []

    def mock(req):
        head = {"openai-organization": "account", "openai-project": "proj_example"}
        if req.method == "GET":
            return httpx.Response(
                200, headers=head, json={"data": [{"id": x} for x in budget.RATES]}
            )
        assert req.headers["OpenAI-Project"] == "proj_example"
        assert req.headers["OpenAI-Organization"] == "org-example"
        count.append(req.method)
        return httpx.Response(
            200,
            headers=head,
            json=dict(
                model="gpt-5.4",
                usage=dict(
                    prompt_tokens=100,
                    completion_tokens=25,
                    total_tokens=125,
                    prompt_tokens_details=dict(cached_tokens=80),
                ),
                choices=[dict(finish_reason="stop", message=dict(content="{}"))],
            ),
        )

    with httpx.Client(transport=httpx.MockTransport(mock)) as client:

        def gate():
            return budget.Live(
                client,
                "org-example",
                hashlib.sha256(b"proj_example").hexdigest(),
                "dry",
                dry,
            )

        with pytest.raises(ValueError):
            gate().post(
                q,
                [],
                budget.URL,
                json=dict(payload, max_completion_tokens=100),
                timeout=5,
            )
        events = []
        gate().post(q, events, budget.URL, json=payload, timeout=5)
        assert events[0]["actual"] == 62500 < events[0]["reserved"]
        with pytest.raises(sqlite3.IntegrityError):
            gate().post(q, [], budget.URL, json=payload, timeout=5)
        assert count == ["POST"]


def test_replay_rejects_changed_prompts():
    from scripts.eval.nightqa.replay import Replay

    q = {"id": "example"}
    p = {"model": "demo"}
    record = dict(
        id="example",
        mode="live",
        calls=[dict(model="demo", digest=budget.digest(p), completion="{}")],
    )
    cache = Replay([record])
    assert cache.post(q, [], budget.URL, json=p).is_success
    events = []
    with pytest.raises(httpx.ConnectError):
        cache.post(q, events, budget.URL, json=dict(p, changed=True))
    assert events == [{"error": "cache_miss"}]
    with pytest.raises(ValueError):
        Replay([record, record])
