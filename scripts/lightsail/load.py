"""Load trial of the slim AI host with synthetic replies, and the judgement of what was measured.

    python load.py trial --catalog FILE                      about a minute: 1, 4, 8, 12 concurrent requests
    python load.py trial --catalog FILE --last-seconds 1800  with the 30 minutes at 12 that the criteria ask for
    python load.py observe --pid PID --seconds 86400         on the server, for the running AI process
    python load.py judge --load load.json [--observed observed.jsonl] [--direct direct.json]

`trial` runs the real app in one process, from the application directory. Only its peers are simulated: the claim service
below http.client and the model below httpx. On the server it runs in the image without a network, see `deploy.py plan`.
It refuses to start where a real key, address or database is configured.

A value that was not measured is reported as NOT_MEASURED and is never a pass. Memory, swapping and out-of-memory kills
can be measured on Linux only. `observe` and `judge` need the standard library only.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import itertools
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
from collections import Counter
from io import BytesIO
from pathlib import Path
from threading import Lock
from uuid import uuid4

LEVELS = (1, 4, 8, 12)
READINESS_P95_MS = 1000
AVAILABLE_MIB = 250
AI_PEAK_MIB = 600
DIRECT_WORSE = 1.2
HOLD_SECONDS, OBSERVE_SECONDS = 1800, 86400
ROLLBACK_MIB, ROLLBACK_SECONDS = 200, 300
SWAPPING_SAMPLES = 3  # In a row. A single page is not sustained swapping.
LEAST_SAMPLES = 20  # Below that a 95th percentile is only the maximum.

TOKEN = "synthetic-load-token-" + "0" * 20
CLAIM = ("100.64.0.7", 18081)
REAL = re.compile(r"OPENAI_\w+|FITCORE_\w+|DATABASE_URL|(?!NO_)\w*_PROXY", re.I)
ABSENT = ("torch", "chromadb", "langchain_chroma", "sentence_transformers", "faster_whisper")  # Not in the slim image.


def percentile95(values: list[float]) -> float | None:
    return sorted(values)[math.ceil(len(values) * 0.95) - 1] if len(values) >= LEAST_SAMPLES else None


# The simulated peers

class Ledger:
    """The backend's side of a claim: signed questions only, and each reservation is approved once."""
    def __init__(self):
        self.lock, self.claimed, self.calls = Lock(), set(), 0

    def answer(self, wire: bytes) -> bytes:
        head, _, body = wire.partition(b"\r\n\r\n")

        def mac(purpose: bytes) -> bytes:
            return b"X-Fitcore-Mac: " + hmac.new(TOKEN.encode(), purpose + body, "sha256").hexdigest().encode()

        kind, _, _, reservation, *_ = body.split(b"|")
        with self.lock:
            approved = mac(b"fitcore-dispatch-v1:") in head.split(b"\r\n") and reservation not in self.claimed
            if approved and kind == b"CLAIM":
                self.claimed.add(reservation)
        if not approved:
            return b"HTTP/1.1 403 Any\r\nContent-Length: 0\r\n\r\n"
        return b"HTTP/1.1 200 OK\r\n" + mac(b"fitcore-approved-v1:") + b"\r\nContent-Length: 2\r\n\r\nOK"

    def called(self) -> None:
        with self.lock:
            self.calls += 1

    def counts(self) -> dict:
        with self.lock:
            return {"approved": len(self.claimed), "calls": self.calls}


class ClaimSocket:
    """One connection of http.client. Requests run in parallel, so nothing is shared but the ledger."""
    def __init__(self, ledger: Ledger):
        self.ledger, self.sent = ledger, b""

    def setsockopt(self, *_):
        pass

    def sendall(self, data):
        self.sent += data

    def makefile(self, *_):
        return BytesIO(self.ledger.answer(self.sent))

    def close(self):
        pass


def _fill(node: dict, root: dict):
    """A value of a strict response schema."""
    if "$ref" in node:
        return _fill(root["$defs"][node["$ref"].rpartition("/")[2]], root)
    if "anyOf" in node:
        return None if {"type": "null"} in node["anyOf"] else _fill(node["anyOf"][0], root)
    if "enum" in node:
        return node["enum"][0]
    if node["type"] == "object":
        return {name: _fill(child, root) for name, child in node["properties"].items()}
    if node["type"] == "array":
        return [_fill(node["items"], root)]
    return {"string": "합성", "integer": 1, "number": 1, "boolean": True}[node["type"]]


def reply(body: dict) -> dict:
    """What a model that follows the request would answer, so that the usual path runs and not a fallback."""
    if "input" in body:  # The coach planner asks for a function call.
        return {"model": body["model"], "status": "completed",
                "usage": {"input_tokens": 200, "output_tokens": 10, "total_tokens": 210},
                "output": [{"type": "function_call", "name": body["tools"][0]["name"], "arguments": "{}"}]}
    content = {}
    if "response_format" in body:
        schema = body["response_format"]["json_schema"]["schema"]
        content = _fill(schema, schema)
    if "workout_logs" in content:
        content["diet_logs"] = []
        content["workout_logs"][0].update(exercise_name="벤치프레스", sets=3, reps=10, weight_kg=60)
    elif "items" in content:
        content["items"][0].update(food_name="닭가슴살", eaten=True, amount=200, unit="g")
    elif "exercises" in content:
        offered = re.findall(r"^- (.+?) \(ID: (\d+), .*?primary=([a-z-]+),", body["messages"][0]["content"], re.M)
        content.update(total_estimated_time=45, exercises=[{
            **content["exercises"][0], "exercise_name": name, "exercise_id": number, "primary_muscles": [muscle],
            "target_reps": 10, "sets": 3, "rest_time_sec": 90, "target_rir": 2, "substitution_candidates": [],
        } for name, number, muscle in offered[:6]], warnings=[])
    return {"model": body["model"], "usage": {"prompt_tokens": 900, "completion_tokens": 300, "total_tokens": 1200},
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(content, ensure_ascii=False)}}]}


# The server process

def real_settings() -> list[str]:
    return sorted(name for name in os.environ if REAL.fullmatch(name))


def refuse_real_settings() -> None:
    if found := real_settings():
        sys.exit("Refused: a load trial must not see real settings. Unset " + ", ".join(found))
    if not Path("main.py").is_file():
        sys.exit("Refused: run it from the application directory")


def go_offline(ledger: Ledger, delay: float) -> None:
    """The peers are answered from memory. Every other address is refused, except this process on loopback."""
    import httpx

    connect, resolve = socket.socket.connect, socket.getaddrinfo

    def guarded(sock, address):
        if type(address) is not tuple or address[0] != "127.0.0.1":
            raise ConnectionRefusedError("offline")
        return connect(sock, address)

    def dial(address, *_, **__):
        if address != CLAIM:
            raise ConnectionRefusedError("offline")
        return ClaimSocket(ledger)

    def look_up(host, *args, **kwargs):
        if host != "127.0.0.1":
            raise socket.gaierror("offline")
        return resolve(host, *args, **kwargs)

    def model(_, request):
        if request.url.host != "api.openai.com":
            raise httpx.ConnectError("offline", request=request)
        ledger.called()
        time.sleep(delay)
        return httpx.Response(200, request=request, json=reply(json.loads(request.content)))

    socket.socket.connect = socket.socket.connect_ex = guarded
    socket.create_connection, socket.getaddrinfo = dial, look_up
    # Below the client, so that each call still builds its own client and TLS context, as in production.
    httpx.HTTPTransport.handle_request = model


def serve(port: int, catalog: Path, delay: float, preload_products: int | None = None) -> None:
    refuse_real_settings()
    sys.modules.update(dict.fromkeys(ABSENT))
    sys.path.insert(0, os.getcwd())
    import dotenv
    dotenv.load_dotenv = lambda *_, **__: False  # It would search every parent directory for a real .env.
    os.environ.update({
        "APP_ENV": "production", "LLM_PROVIDER": "openai", "WHISPER_PRELOAD": "false", "FITCORE_AI_ISOLATED": "true",
        "FITCORE_AI_PAID_ENABLED": "true", "FITCORE_AI_INTERNAL_TOKEN": TOKEN,
        "OPENAI_API_KEY": "sk-proj-" + "Synthetic_0-" * 4,
        "FITCORE_AI_CLAIM_URL": "http://{}:{}/internal/ai/reservation".format(*CLAIM),
        "FITCORE_AI_EXERCISE_CATALOG_PATH": str(catalog),
        "FITCORE_AI_EXERCISE_CATALOG_SHA256": hashlib.sha256(catalog.read_bytes()).hexdigest()})
    if preload_products is not None:  # Zero is passed on too: the app refuses it.
        os.environ.update({
            "FITCORE_AI_PRELOAD_PRODUCTS": "true", "FITCORE_AI_EXPECTED_PRODUCTS": str(preload_products)})
    ledger = Ledger()
    go_offline(ledger, delay)
    import uvicorn
    import main as application
    from engines import paid_readiness
    from starlette.responses import JSONResponse

    paid_readiness._EXPIRES_AT = math.inf  # A trial does not depend on the date.

    async def counted(scope, receive, send):
        if scope["type"] == "http" and scope["path"] == "/trial/ledger":
            return await JSONResponse(ledger.counts())(scope, receive, send)
        await application.app(scope, receive, send)

    uvicorn.run(counted, host="127.0.0.1", port=port)


# The load

_ROUTINE = {
    "userId": "synthetic", "targetSplitLabel": "push", "targetMuscles": ["chest", "front-deltoids", "triceps"],
    "timeAvailableMin": 60, "readinessLevel": "normal", "goal": "hypertrophy",
    "routineContext": {"version": 1, "actorId": "synthetic", "profile": None, "recentSets": []}}
REQUESTS = (  # Route, body, and the model and limits that the backend reserves.
    ("parse-diet", {"text": "점심에 닭가슴살 200g 먹었어"}, "gpt-5.4", 49152, 2048),
    ("parse-log", {"text": "벤치프레스 60kg 10회 3세트 했어"}, "gpt-5.4-nano", 32768, 1536),
    ("generate-routine", _ROUTINE, "gpt-5.4-mini", 98304, 4096),
    ("supplement-chat", {"question": "크레아틴은 하루에 얼마나 먹어야 해?"}, "gpt-5.4-mini", 98304, 1536),
    ("coach-plan", {"version": 1, "concepts": ["PT"], "candidates": ["PT_BALANCE"]}, "gpt-5.4-nano", 32768, 1536),
)


async def request(client, index: int) -> str:
    """The receipt of one request, or what came instead of it."""
    import httpx

    route, body, model, most_in, most_out = REQUESTS[index % len(REQUESTS)]
    reservation = str(uuid4())
    try:
        response = await client.post(f"/api/ai/{route}", json=body, headers={
            "X-Fitcore-Reservation-Id": reservation, "X-Fitcore-Model": model,
            "X-Fitcore-Max-Input": str(most_in), "X-Fitcore-Max-Output": str(most_out)})
    except httpx.HTTPError as exc:
        return type(exc).__name__
    if response.status_code != 200 or response.headers.get_list("X-Fitcore-Reservation-Id") != [reservation]:
        return f"HTTP {response.status_code}"
    return response.headers.get("X-Fitcore-Usage", "none")


async def run_level(client, concurrent: int, seconds: float) -> dict:
    import httpx

    until = time.monotonic() + seconds
    usage, answers, readiness, failures = Counter(), [], [], 0

    def running() -> bool:  # The load stays on until readiness was asked often enough to judge it.
        return time.monotonic() < until or len(readiness) < LEAST_SAMPLES

    async def work(first: int):
        for index in itertools.count(first):
            if not running():
                return
            began = time.perf_counter()
            usage[await request(client, index)] += 1
            answers.append((time.perf_counter() - began) * 1000)

    async def watch():
        nonlocal failures
        while running():
            began = time.perf_counter()
            try:
                response = await client.get("/internal/ai/paid-readiness", timeout=10)
                ready = response.status_code == 200 and len(response.json()["readyFeatures"]) == 4
            except httpx.HTTPError:
                ready = False
            readiness.append((time.perf_counter() - began) * 1000)
            failures += not ready
            await asyncio.sleep(0.1)

    await asyncio.gather(watch(), *map(work, range(concurrent)))
    return {"concurrent": concurrent, "seconds": seconds, "requests": len(answers), "usage": dict(usage),
            "answerP95Ms": percentile95(answers), "readinessP95Ms": percentile95(readiness),
            "readinessSamples": len(readiness), "readinessFailures": failures}


async def drive(port: int, server, levels, seconds: float, last_seconds: float) -> dict:
    import httpx

    samples, began = [], time.monotonic()

    async def sampling():
        while True:
            samples.append(sample(server.pid))
            await asyncio.sleep(2)

    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=90, trust_env=False,
                                 headers={"X-Fitcore-Internal-Token": TOKEN}) as client:
        for _ in range(180):
            if server.poll() is not None:
                sys.exit("The server did not start. Run again with --verbose")
            try:
                await client.get("/api/ai/health")
                break
            except httpx.TransportError:
                await asyncio.sleep(0.5)
        else:
            sys.exit("The server did not answer in time")
        started = round(time.monotonic() - began, 1)
        watcher = asyncio.create_task(sampling())
        try:
            warm = Counter([await request(client, index) for index in range(len(REQUESTS))])
            results = [await run_level(client, level, last_seconds if level == levels[-1] else seconds)
                       for level in levels]
            ledger = (await client.get("/trial/ledger")).json()
        finally:
            watcher.cancel()
        samples.append(sample(server.pid))
    return {"platform": sys.platform, "startSeconds": started, "warmUp": dict(warm), "levels": results,
            "ledger": ledger, "samples": samples}


def trial(options) -> int:
    refuse_real_settings()
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    output = None if options.verbose else subprocess.DEVNULL
    preload = [] if options.preload_products is None else ["--preload-products", str(options.preload_products)]
    server = subprocess.Popen([sys.executable, __file__, "serve", "--port", str(port), "--catalog",
                               str(options.catalog.resolve()), "--delay", str(options.delay), *preload],
                              stdout=sys.stderr if options.verbose else output, stderr=output)
    try:
        report = asyncio.run(drive(port, server, options.levels, options.seconds,
                                   options.last_seconds or options.seconds))
    finally:
        server.terminate()
        server.wait(30)
    print(json.dumps(report, ensure_ascii=False))
    return 0


# Measuring the server. Linux only: elsewhere every value is None.

def sample(pid: int, proc: Path = Path("/proc")) -> dict:
    def find(name: str, key: str) -> int | None:
        try:
            found = re.search(rf"^{key}:?\s+(\d+)", (proc / name).read_text(), re.M)
        except OSError:
            return None
        return int(found[1]) if found else None

    # Rounded against a pass: what is available down, what is used up.
    available, peak = find("meminfo", "MemAvailable"), find(f"{pid}/status", "VmHWM")
    swapped = find("vmstat", "pswpin"), find("vmstat", "pswpout")
    return {"at": time.time(), "availableMiB": None if available is None else available // 1024,
            "aiPeakMiB": None if peak is None else math.ceil(peak / 1024), "oomKills": find("vmstat", "oom_kill"),
            "swapPages": None if None in swapped else sum(swapped)}


def rollback_reason(samples: list[dict]) -> str | None:
    """The immediate reasons that this server can see. Two unsettled requests in a row are seen by the backend only."""
    first, last = samples[0], samples[-1]
    if None in last.values():
        return "a value cannot be read any more: the AI process may have ended"
    if last["oomKills"] > first["oomKills"]:
        return "out-of-memory kill"
    low = list(itertools.takewhile(lambda item: item["availableMiB"] < ROLLBACK_MIB, reversed(samples)))
    if low and last["at"] - low[-1]["at"] >= ROLLBACK_SECONDS:
        return f"less than {ROLLBACK_MIB} MiB available for {ROLLBACK_SECONDS} seconds"
    return None


def observe(pid: int, seconds: float, interval: float, take=sample, wait=time.sleep) -> int:
    """One JSON line per sample. Ends at once with exit code 1 when the host must be rolled back."""
    samples = [take(pid)]
    if None in samples[0].values():
        print("Cannot measure: this needs Linux and the process id of the AI server", file=sys.stderr)
        return 3
    while True:
        print(json.dumps(samples[-1]), flush=True)
        if reason := rollback_reason(samples):
            print(f"ROLL BACK NOW: {reason}", file=sys.stderr)
            return 1
        if samples[-1]["at"] - samples[0]["at"] >= seconds:
            return 0
        wait(interval)
        samples.append(take(pid))


# Judgement

def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def _column(samples: list[dict], name: str) -> list | None:
    """All values, or None if one is missing: a gap could hide exactly the moment that matters."""
    values = [_number(item.get(name)) for item in samples]
    return values if values and None not in values else None


def _longest_growth(values: list) -> int:
    return max((len(list(run)) for grew, run in itertools.groupby(b > a for a, b in zip(values, values[1:])) if grew),
               default=0)


def judge(load: dict, observed: list[dict], direct: dict) -> dict:
    gates = []

    def gate(name: str, value, passed) -> None:
        gates.append({"gate": name, "value": value,
                      "result": "NOT_MEASURED" if value is None else "PASS" if passed(value) else "FAIL"})

    levels = {level.get("concurrent"): level for level in load.get("levels", [])}
    for concurrent in LEVELS:
        level = levels.get(concurrent, {})
        gate(f"readiness p95 ms at {concurrent}", _number(level.get("readinessP95Ms")), lambda v: v <= READINESS_P95_MS)
        gate(f"readiness failures at {concurrent}", _number(level.get("readinessFailures")), lambda v: v == 0)
    longest = _number(levels.get(LEVELS[-1], {}).get("seconds"))
    gate(f"seconds at {LEVELS[-1]} concurrent", longest if longest and longest >= HOLD_SECONDS else None, bool)

    usage = sum((Counter(level.get("usage", {})) for level in levels.values()), Counter(load.get("warmUp", {})))
    # The ledger counts every request, so it can only be compared when no level is missing.
    complete = bool(load.get("warmUp")) and all(levels.get(concurrent, {}).get("usage") for concurrent in LEVELS)
    unsettled = sum(count for name, count in usage.items() if name not in ("SETTLED", "UNUSED"))
    gate("requests without a settled or unused receipt", unsettled if unsettled or complete else None, lambda v: v == 0)
    ledger = load.get("ledger", {})
    counts = [_number(ledger.get("approved")), _number(ledger.get("calls")), usage["SETTLED"]]
    gate("approved claims, model calls, settled", counts if complete and None not in counts else None,
         lambda v: len(set(v)) == 1 and v[0] > 0)

    for where, samples in (("load", load.get("samples", [])), ("observation", observed)):
        available, peak, kills, swap = (_column(samples, name) for name in (
            "availableMiB", "aiPeakMiB", "oomKills", "swapPages"))
        gate(f"{where}: least MiB available", available and min(available), lambda v: v >= AVAILABLE_MIB)
        gate(f"{where}: AI peak MiB", peak and max(peak), lambda v: v <= AI_PEAK_MIB)
        gate(f"{where}: out-of-memory kills", kills and kills[-1] - kills[0], lambda v: v == 0)
        gate(f"{where}: samples in a row with swapping", swap and _longest_growth(swap), lambda v: v < SWAPPING_SAMPLES)
    times = _column(observed, "at") or [0]
    unbroken = all(0 < b - a <= 60 for a, b in zip(times, times[1:]))
    span = times[-1] - times[0]
    gate("seconds observed without a gap", span if unbroken and span >= OBSERVE_SECONDS else None, bool)

    before, during, size = (_number(direct.get(name)) for name in ("baselineP95Ms", "loadedP95Ms", "samples"))
    enough = before and during and size and before > 0 and size >= LEAST_SAMPLES
    gate("direct recording p95, loaded / baseline", during / before if enough else None,
         lambda v: v <= DIRECT_WORSE)

    results = {item["result"] for item in gates}
    return {"result": next(name for name in ("FAIL", "NOT_MEASURED", "PASS") if name in results), "gates": gates}


# Command line

def main(argv=None) -> int:
    root = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = root.add_subparsers(dest="step", required=True)
    for name in ("trial", "serve"):
        step = steps.add_parser(name)
        step.add_argument("--catalog", type=Path, required=True, help="from scripts/build_exercise_catalog.py")
        step.add_argument("--delay", type=float, default=1.0, help="seconds until the simulated model answers")
        step.add_argument("--preload-products", type=int, metavar="COUNT",
                          help="load the product index before the start, which fails unless it holds exactly COUNT")
    step.add_argument("--port", type=int, required=True)
    step = steps.choices["trial"]
    step.add_argument("--seconds", type=float, default=12, help="for each level")
    step.add_argument("--last-seconds", type=float, help="for the last level")
    step.add_argument("--levels", type=int, nargs="+", default=LEVELS)
    step.add_argument("--verbose", action="store_true", help="show the server's log")
    step = steps.add_parser("observe")
    step.add_argument("--pid", type=int, required=True, help="docker inspect --format {{.State.Pid}} fitcore-ai")
    step.add_argument("--seconds", type=float, default=OBSERVE_SECONDS)
    step.add_argument("--interval", type=float, default=10)
    step = steps.add_parser("judge")
    step.add_argument("--load", type=Path, required=True)
    step.add_argument("--observed", type=Path)
    step.add_argument("--direct", type=Path)
    options = root.parse_args(argv)
    if options.step == "trial":
        return trial(options)
    if options.step == "serve":
        serve(options.port, options.catalog, options.delay, options.preload_products)
        return 0
    if options.step == "observe":
        return observe(options.pid, options.seconds, options.interval)

    def read(path):
        return path.read_text(encoding="utf-8") if path else ""

    verdict = judge(json.loads(read(options.load)), [json.loads(line) for line in read(options.observed).splitlines()],
                    json.loads(read(options.direct) or "{}"))
    print(json.dumps(verdict, ensure_ascii=False, indent=1))
    return {"PASS": 0, "FAIL": 1, "NOT_MEASURED": 3}[verdict["result"]]


if __name__ == "__main__":
    sys.exit(main())
