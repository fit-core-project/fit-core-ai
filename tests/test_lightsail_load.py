"""The load trial and its judgement. Synthetic and offline.

Only the last test starts the harness as it is used: the real app in its own process, with every peer simulated.
"""
import json
import math
import os
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock
from uuid import uuid4

import httpx
import pytest

with mock.patch("dotenv.load_dotenv"):  # A developer's .env must not be read or decide a result.
    from engines import ai_budget
    from engines.ai_budget import Reservation
    from engines.openai_runtime import _strict_response_format
    from engines.quicklog.diet_parser import LLMDietLog
    from engines.quicklog.nlp_engine import ParsedDailyLog
    from engines.schemas import LLMRoutineOutput
from scripts.lightsail import load

ROOT = Path(load.__file__).resolve().parents[2]


# Judgement

def samples(seconds, step, **changes):
    return [{"at": 1000.0 + at, "availableMiB": 400, "aiPeakMiB": 480, "oomKills": 2, "swapPages": 70, **changes}
            for at in range(0, seconds + 1, step)]


def evidence():
    """Everything the criteria ask for, just inside each limit."""
    levels = [{"concurrent": n, "seconds": 1800 if n == 12 else 60, "requests": 100, "readinessP95Ms": 1000,
               "readinessFailures": 0, "usage": {"SETTLED": 80, "UNUSED": 20}} for n in load.LEVELS]
    return {"load": {"levels": levels, "warmUp": {"SETTLED": 4, "UNUSED": 1}, "ledger": {"approved": 324, "calls": 324},
                     "samples": samples(1980, 60, availableMiB=250, aiPeakMiB=600)},
            "observed": samples(86400, 60), "direct": {"baselineP95Ms": 100, "loadedP95Ms": 120, "samples": 500}}


def test_complete_evidence_inside_every_limit_passes():
    verdict = load.judge(**evidence())
    assert verdict["result"] == "PASS" and {gate["result"] for gate in verdict["gates"]} == {"PASS"}


def put(*path, value):
    def change(given):
        for key in path[:-1]:
            given = given[key]
        given[path[-1]] = value
    return change


@pytest.mark.parametrize("change,named", [
    (put("load", "levels", 0, "readinessP95Ms", value=1000.1), "readiness p95 ms at 1"),
    (put("load", "levels", 3, "readinessP95Ms", value=1001), "readiness p95 ms at 12"),
    (put("load", "levels", 2, "readinessFailures", value=1), "readiness failures at 8"),
    (put("load", "levels", 1, "usage", value={"SETTLED": 80, "UNUSED": 19, "UNKNOWN": 1}), "requests without"),
    (put("load", "levels", 1, "usage", value={"SETTLED": 80, "UNUSED": 19, "ReadTimeout": 1}), "requests without"),
    (put("load", "ledger", "calls", value=323), "approved claims"),
    (put("load", "ledger", "calls", value=0), "approved claims"),
    (put("load", "ledger", "approved", value=325), "approved claims"),
    (put("load", "samples", 5, "availableMiB", value=249), "load: least MiB"),
    (put("load", "samples", 5, "aiPeakMiB", value=601), "load: AI peak"),
    (put("observed", 700, "availableMiB", value=249), "observation: least MiB"),
    (put("observed", 700, "aiPeakMiB", value=601), "observation: AI peak"),
    (put("observed", 1440, "oomKills", value=3), "observation: out-of-memory"),
    (put("direct", "loadedP95Ms", value=120.04), "direct recording"),
])
def test_one_value_outside_its_limit_fails(change, named):
    given = evidence()
    change(given)
    verdict = load.judge(**given)
    assert verdict["result"] == "FAIL"
    [failed] = [gate for gate in verdict["gates"] if gate["result"] != "PASS"]
    assert failed["result"] == "FAIL" and failed["gate"].startswith(named)


@pytest.mark.parametrize("change", [
    *(put("load", "levels", n, value={}) for n in range(4)),
    put("load", "levels", 0, "readinessP95Ms", value=None), put("load", "levels", 0, "readinessP95Ms", value="1"),
    put("load", "levels", 0, "readinessP95Ms", value=True), put("load", "levels", 3, "seconds", value=1799),
    put("load", "levels", 0, "readinessP95Ms", value=math.nan), put("load", "warmUp", value={}),
    put("load", "ledger", value={}), put("load", "samples", value=[]), put("load", "samples", 9, "swapPages", value=None),
    put("load", "samples", 9, value={}), put("observed", value=[]), put("observed", value=samples(86340, 60)),
    put("observed", value=samples(86400, 120)), put("observed", 9, "oomKills", value=None), put("direct", value={}),
    put("direct", "samples", value=19), put("direct", "baselineP95Ms", value=0),
])
def test_a_missing_or_short_measurement_is_never_a_pass(change):
    given = evidence()
    change(given)
    verdict = load.judge(**given)
    assert verdict["result"] == "NOT_MEASURED" and "FAIL" not in {gate["result"] for gate in verdict["gates"]}


def test_a_lost_receipt_fails_even_when_the_rest_is_missing():
    given = evidence()
    del given["load"]["levels"][:3]
    given["load"]["levels"][0]["usage"]["UNKNOWN"] = 1
    assert load.judge(**given)["result"] == "FAIL"


def test_nothing_measured_is_not_measured():
    assert {gate["result"] for gate in load.judge({}, [], {})["gates"]} == {"NOT_MEASURED"}


@pytest.mark.parametrize("pages,passes", [([0, 0, 0, 0, 0], True), ([0, 9, 9, 9, 9], True), ([0, 9, 99, 99, 999], True),
                                          ([0, 1, 2, 3, 3], False)])
def test_only_sustained_swapping_fails(pages, passes):
    given = evidence()
    for item, value in zip(given["observed"], pages):
        item["swapPages"] = value
    for item in given["observed"][5:]:
        item["swapPages"] = pages[-1]
    assert (load.judge(**given)["result"] == "PASS") is passes


def test_a_percentile_needs_enough_values():
    assert load.percentile95([1.0] * 19) is None
    assert load.percentile95([float(n) for n in range(1, 101)]) == 95.0


@pytest.mark.parametrize("change,code", [(lambda e: None, 0), (put("load", "ledger", "calls", value=1), 1),
                                         (put("direct", value={}), 3)])
def test_the_command_reports_the_result_in_its_exit_code(change, code, tmp_path, capsys):
    given = evidence()
    change(given)
    (tmp_path / "load").write_text(json.dumps(given["load"]))
    (tmp_path / "observed").write_text("\n".join(map(json.dumps, given["observed"])))
    (tmp_path / "direct").write_text(json.dumps(given["direct"]))
    assert load.main(["judge", "--load", str(tmp_path / "load"), "--observed", str(tmp_path / "observed"),
                      "--direct", str(tmp_path / "direct")]) == code
    assert json.loads(capsys.readouterr().out)["result"] == {0: "PASS", 1: "FAIL", 3: "NOT_MEASURED"}[code]
    assert load.main(["judge", "--load", str(tmp_path / "load")]) != 0


# Observation

MEMINFO = "MemTotal:        1953000 kB\nMemFree:  100 kB\nMemAvailable:     972799 kB\n"
VMSTAT = "nr_free_pages 9\npswpin 30\npswpout 12\noom_kill_x 7\noom_kill 1\n"
STATUS = "Name:\tuvicorn\nVmPeak:\t 1163264 kB\nVmHWM:\t  473089 kB\nVmRSS:\t  400000 kB\n"


def test_linux_counters_are_read_and_a_missing_one_is_none(tmp_path):
    (tmp_path / "42").mkdir()
    for name, content in (("meminfo", MEMINFO), ("vmstat", VMSTAT), ("42/status", STATUS)):
        (tmp_path / name).write_text(content)
    found = load.sample(42, tmp_path)
    assert found.pop("at") > 0
    # Never rounded towards a pass: 949.999 available and 462.001 used.
    assert found == {"availableMiB": 949, "aiPeakMiB": 463, "oomKills": 1, "swapPages": 42}
    assert load.sample(43, tmp_path)["aiPeakMiB"] is None
    (tmp_path / "vmstat").write_text("pswpin 30\n")
    found = load.sample(42, tmp_path)
    assert found["oomKills"] is None and found["swapPages"] is None


def test_the_reasons_for_an_immediate_rollback():
    calm = samples(600, 10)
    assert load.rollback_reason(calm) is None
    assert "out-of-memory" in load.rollback_reason([*calm, {**calm[-1], "oomKills": 3}])
    assert "may have ended" in load.rollback_reason([*calm, {**calm[-1], "aiPeakMiB": None}])
    low = [{**item, "availableMiB": 199 if item["at"] >= 1300 else 400} for item in calm]
    assert "300 seconds" in load.rollback_reason(low)
    assert load.rollback_reason(low[:-1]) is None
    low[45]["availableMiB"] = 200  # Recovered once in between.
    assert load.rollback_reason(low) is None


@pytest.mark.parametrize("last,code,lines", [({}, 0, 5), ({"oomKills": 3}, 1, 3), ({"aiPeakMiB": None}, 1, 3)])
def test_observation_stops_at_once_when_the_host_must_be_rolled_back(last, code, lines, capsys):
    taken = samples(40, 10)
    taken[2].update(last)
    waits = []
    assert load.observe(7, 40, 10, take=lambda pid, feed=iter(taken): next(feed), wait=waits.append) == code
    output = capsys.readouterr()
    assert len(output.out.splitlines()) == lines and len(waits) == lines - 1
    assert ("ROLL BACK NOW" in output.err) is bool(code)


def test_observation_without_linux_counters_measures_nothing(capsys):
    assert load.observe(7, 40, 10, take=lambda pid: {"at": 1.0, "availableMiB": None}) == 3
    assert capsys.readouterr().out == ""


# The simulated peers

@pytest.fixture
def ledger(monkeypatch):
    ledger = load.Ledger()
    monkeypatch.setattr(socket, "create_connection", lambda address, *_: load.ClaimSocket(ledger))
    monkeypatch.setenv("FITCORE_AI_CLAIM_URL", "http://{}:{}/internal/ai/reservation".format(*load.CLAIM))
    monkeypatch.setenv("FITCORE_AI_INTERNAL_TOKEN", load.TOKEN)
    return ledger


def claim(reservation):
    try:
        ai_budget.claim_dispatch(Reservation(reservation, "diet", "gpt-5.4", 49152, 2048))
        return True
    except PermissionError:
        return False


def test_parallel_claims_are_signed_and_each_reservation_is_approved_once(ledger, monkeypatch):
    same, others = str(uuid4()), [str(uuid4()) for _ in range(24)]
    with ThreadPoolExecutor(12) as pool:
        assert sum(pool.map(claim, [same] * 24)) == 1
        assert all(pool.map(claim, others))
        assert all(pool.map(ai_budget._may_report_unused, [str(uuid4()) for _ in range(24)]))
        assert not any(pool.map(ai_budget._may_report_unused, others))
    assert ledger.counts() == {"approved": 25, "calls": 0}
    monkeypatch.setenv("FITCORE_AI_INTERNAL_TOKEN", "x" * 40)
    assert claim(str(uuid4())) is False


@pytest.mark.parametrize("schema", [LLMDietLog, ParsedDailyLog, LLMRoutineOutput])
def test_the_simulated_model_answers_in_the_schema_of_the_app(schema):
    listed = "\n".join(f"- 합성 {n} (ID: {n}, score=1, movement_type=COMPOUND, primary=chest, secondary=" for n in "123")
    content = load.reply({"model": "m", "response_format": _strict_response_format(schema),
                          "messages": [{"content": listed}]})["choices"][0]["message"]["content"]
    answer = schema.model_validate_json(content)
    if schema is LLMRoutineOutput:
        assert [plan.exercise_id for plan in answer.exercises] == ["1", "2", "3"]


@pytest.mark.parametrize("name", ["OPENAI_API_KEY", "OPENAI_DIET_MODEL", "FITCORE_AI_INTERNAL_TOKEN", "DATABASE_URL",
                                  "https_proxy", "ALL_PROXY"])
def test_a_trial_refuses_real_settings_without_repeating_them(name, monkeypatch, tmp_path):
    for found in load.real_settings():
        monkeypatch.delenv(found)
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("NO_PROXY", "localhost")
    assert load.refuse_real_settings() is None
    monkeypatch.setenv(name, "hidden-value")
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: pytest.fail("started"))
    for command in (["trial"], ["serve", "--port", "1"]):
        with pytest.raises(SystemExit) as stopped:
            load.main([*command, "--catalog", str(tmp_path / "c")])
        assert name.upper() in str(stopped.value).upper() and "hidden-value" not in str(stopped.value)


@pytest.mark.parametrize("options,expected", [
    ([], (None, None)), (["--preload-products", "247810"], ("true", "247810")),
    (["--preload-products", "0"], ("true", "0"))])
def test_the_product_preload_is_set_in_the_server_process_only_and_after_the_refusal(
        options, expected, monkeypatch, tmp_path):
    names = "FITCORE_AI_PRELOAD_PRODUCTS", "FITCORE_AI_EXPECTED_PRODUCTS"
    for found in load.real_settings():
        monkeypatch.delenv(found)
    monkeypatch.chdir(ROOT)
    (tmp_path / "c").write_bytes(b"synthetic")
    trial, started, seen = ["trial", "--catalog", str(tmp_path / "c"), *options], [], {}

    async def drive(*_):
        return {}

    def stop(*_):  # The first step after the settings: nothing is imported or served.
        seen.update(os.environ)
        raise SystemExit

    monkeypatch.setattr(load, "drive", drive)
    monkeypatch.setattr(load, "go_offline", stop)
    monkeypatch.setattr(subprocess, "Popen", lambda argv, **_: started.append(argv) or mock.Mock())
    monkeypatch.setattr(sys, "path", [*sys.path])
    assert load.main(trial) == 0 and load.real_settings() == []
    [[_, _, *serve]] = started
    with (mock.patch("dotenv.load_dotenv"), mock.patch.dict(sys.modules), mock.patch.dict(os.environ),
          pytest.raises(SystemExit)):
        load.main(serve)
    assert seen["FITCORE_AI_ISOLATED"] == "true" and tuple(map(seen.get, names)) == expected

    monkeypatch.setenv(names[0], "true")  # From outside it stays refused, with the option as well.
    for command in (trial, serve):
        with pytest.raises(SystemExit, match=names[0]):
            load.main(command)
    assert len(started) == 1


def test_the_server_process_reaches_nothing_but_its_simulated_peers(monkeypatch):
    for owner, name in ((socket.socket, "connect"), (socket.socket, "connect_ex"), (socket, "create_connection"),
                        (socket, "getaddrinfo"), (httpx.HTTPTransport, "handle_request")):
        monkeypatch.setattr(owner, name, getattr(owner, name))  # Restored afterwards.
    ledger = load.Ledger()
    load.go_offline(ledger, 0)
    for address in (("192.0.2.1", 443), ("127.0.0.1", 3307), ("100.64.0.7", 443), ("localhost", 11434)):
        with pytest.raises(OSError):
            socket.create_connection(address, timeout=1)
    with socket.socket() as raw:
        for address in (("192.0.2.1", 443), "/var/run/docker.sock"):
            with pytest.raises(ConnectionRefusedError):
                raw.connect(address)
    with pytest.raises(socket.gaierror):
        socket.getaddrinfo("api.openai.com", 443)
    with pytest.raises(httpx.ConnectError):
        httpx.post("https://example.org/", json={}, trust_env=False)
    assert ledger.calls == 0
    answer = httpx.post("https://api.openai.com/v1/responses", trust_env=False,
                        json={"model": "m", "input": [], "tools": [{"name": "GUIDE"}]})
    assert answer.json()["output"][0]["name"] == "GUIDE" and ledger.calls == 1


# As it is used

@pytest.mark.integration
def test_the_whole_ladder_on_the_real_app_settles_every_request_and_is_not_called_a_pass(tmp_path):
    """Isolated mode with real start checks, and with the packages missing that the slim image does not have."""
    from scripts.build_exercise_catalog import spreadsheet_rows, write_catalog

    write_catalog(spreadsheet_rows(), tmp_path / "exercises.sqlite")
    clean = {name: value for name, value in os.environ.items() if not load.REAL.fullmatch(name)}
    done = subprocess.run(
        [sys.executable, str(Path(load.__file__)), "trial", "--catalog", str(tmp_path / "exercises.sqlite"),
         "--seconds", "2", "--delay", "0.1"],
        cwd=ROOT, env=clean, capture_output=True, text=True, encoding="utf-8", timeout=180)
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)
    print(json.dumps({**report, "samples": len(report["samples"])}, indent=1))
    assert [level["concurrent"] for level in report["levels"]] == list(load.LEVELS)
    usage = [report["warmUp"], *(level["usage"] for level in report["levels"])]
    assert set().union(*usage) <= {"SETTLED", "UNUSED"}, usage
    settled = sum(item.get("SETTLED", 0) for item in usage)
    assert report["ledger"] == {"approved": settled, "calls": settled} and settled >= 20
    assert all(level["readinessFailures"] == 0 and level["readinessP95Ms"] for level in report["levels"])

    verdict = load.judge(report, [], {})
    assert verdict["result"] != "PASS"
    receipts = {gate["gate"]: gate["result"] for gate in verdict["gates"]}
    assert receipts["requests without a settled or unused receipt"] == "PASS"
    assert receipts["approved claims, model calls, settled"] == "PASS"
    if sys.platform != "linux":
        assert receipts["load: AI peak MiB"] == receipts["load: least MiB available"] == "NOT_MEASURED"
