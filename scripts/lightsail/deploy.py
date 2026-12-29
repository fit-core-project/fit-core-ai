"""Switch the AI host to the 2GB server and back. Standard library only: it runs on the server, outside the image.

    python deploy.py --candidate candidate.json plan
    python deploy.py --candidate candidate.json --execute start

The tool owns the AI container and nothing else. The operator does the steps on the PC and the backend and confirms them
here. Without --execute a command prints what it would run and changes nothing. Files, order and owners: contract.md.

A step that fails stops the container, so paid calls are off, and then only `rollback` is accepted. `rollback` works from
every state, also after a crash and without a readable state file. No command touches a database.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import stat
import subprocess
import sys
import time
from datetime import datetime, timezone
from ipaddress import IPv4Address, IPv4Network
from pathlib import Path
from uuid import UUID

NAME = "fitcore-ai"
CATALOG = "/run/fitcore/exercises.sqlite"
PROBE = Path(__file__).with_name("probe.py")
REVISION = "org.opencontainers.image.revision"

# The same rules as the app, which cannot be imported on the server. tests/test_lightsail_deploy.py compares them.
TAILNET = IPv4Network("100.64.0.0/10")
SECRETS = {"OPENAI_API_KEY": r"sk-(?!ant-|admin-)[A-Za-z0-9_-]{32,512}", "FITCORE_AI_INTERNAL_TOKEN": r"[!-~]{32,256}"}
PAID_UNTIL = datetime(2027, 1, 12, 15, tzinfo=timezone.utc).timestamp()
FEATURES = ["ROUTINE", "DIET", "WORKOUT", "SUPPLEMENT"]

MEMORY_MIB = 700
FREE_BEFORE_START_MIB = 850  # The AI may peak at 600 and 250 must stay free.
STOP_SECONDS = 90  # Longer than any request: a killed one keeps its full reservation.
SETTLE_SECONDS = 90

_PATH = r"/[A-Za-z0-9._/-]+"  # No comma or colon: they would add options to a docker mount.
_FIELDS = {
    "image": r"sha256:[0-9a-f]{64}", "revision": r"[0-9a-f]{40}", "networkContainer": r"[A-Za-z0-9][A-Za-z0-9_.-]{0,62}",
    "aiAddress": r"[0-9.]{7,15}", "backendAddress": r"[0-9.]{7,15}", "secretsFile": _PATH, "catalogFile": _PATH,
    "catalogSha256": r"[0-9a-f]{64}", "stateFile": _PATH,
}


class Refused(Exception):
    """Nothing was changed."""


class Failed(Exception):
    """A step was started and did not finish as required."""


def load_candidate(path) -> dict:
    try:
        candidate = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Refused("candidate file is missing or not JSON") from None
    if type(candidate) is not dict or candidate.keys() != _FIELDS.keys():
        raise Refused("candidate file must have exactly: " + ", ".join(_FIELDS))
    wrong = [name for name, rule in _FIELDS.items()
             if type(candidate[name]) is not str or not re.fullmatch(rule, candidate[name])]
    for name in {"aiAddress", "backendAddress"} - set(wrong):
        try:
            if IPv4Address(candidate[name]) not in TAILNET:
                wrong.append(name)
        except ValueError:
            wrong.append(name)
    if wrong:
        raise Refused("candidate file has an invalid " + ", ".join(sorted(wrong)))
    if candidate["aiAddress"] == candidate["backendAddress"]:
        raise Refused("the AI needs its own private address: the backend refuses a claim service on the same one")
    if candidate["networkContainer"] == NAME:
        raise Refused("networkContainer must be the container that owns the private address")
    return candidate


# Commands, as pure functions of the candidate

def _limits() -> list[str]:
    return ["--memory", f"{MEMORY_MIB}m", "--memory-swap", f"{MEMORY_MIB}m", "--pids-limit", "256",
            "--oom-score-adj", "800",  # The kernel ends the AI before the backend and the database.
            "--cpu-shares", "512",  # Half the weight of the others when both CPUs are busy.
            "--user", "1001:1001", "--read-only", "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--pull", "never"]


def _mount(source: str, target: str) -> list[str]:
    return ["--mount", f"type=bind,source={source},target={target},readonly"]


def run_command(candidate: dict, paid: bool) -> list[str]:
    settings = {
        "APP_ENV": "production", "LLM_PROVIDER": "openai", "WHISPER_PRELOAD": "false", "FITCORE_AI_ISOLATED": "true",
        "FITCORE_AI_PAID_ENABLED": "true" if paid else "false",
        "FITCORE_AI_CLAIM_URL": f"http://{candidate['backendAddress']}:18081/internal/ai/reservation",
        "FITCORE_AI_EXERCISE_CATALOG_PATH": CATALOG, "FITCORE_AI_EXERCISE_CATALOG_SHA256": candidate["catalogSha256"],
    }
    return ["docker", "run", "--detach", "--name", NAME, "--network", f"container:{candidate['networkContainer']}",
            *_limits(), "--restart", "no", "--stop-timeout", str(STOP_SECONDS),
            "--log-opt", "max-size=10m", "--log-opt", "max-file=3", "--env-file", candidate["secretsFile"],
            *(part for name, value in settings.items() for part in ("--env", f"{name}={value}")),
            *_mount(candidate["catalogFile"], CATALOG), candidate["image"]]


def trial_command(candidate: dict, *options: str) -> list[str]:
    """The load trial: the same image and limits, no network at all and no secrets file."""
    return ["docker", "run", "--rm", "--name", f"{NAME}-trial", "--network", "none", *_limits(),
            *_mount(str(PROBE.parent.as_posix()), "/run/fitcore/trial"), *_mount(candidate["catalogFile"], CATALOG),
            candidate["image"], "python", "/run/fitcore/trial/load.py", "trial", "--catalog", CATALOG, *options]


def probe_command(*arguments: str) -> list[str]:
    return ["docker", "exec", "--interactive", NAME, "python", "-", *arguments]


LIST = ["docker", "container", "ls", "--all", "--filter", f"name={NAME}", "--format", "{{.Names}} {{.State}}"]
STOP = ["docker", "stop", "--time", str(STOP_SECONDS), NAME]
REMOVE = ["docker", "rm", NAME]


def execute(argv: list[str], stdin: str | None = None) -> str:
    done = subprocess.run(argv, input=stdin, capture_output=True, text=True, encoding="utf-8", timeout=300)
    if done.returncode:
        raise Failed(f"{' '.join(argv[:3])} exited with {done.returncode}: {done.stderr.strip()[-300:]}")
    return done.stdout


# Preflight

def secret_problems(path: str) -> list[str]:
    """Names and permissions only. A line without "=" would make docker copy that variable from this shell."""
    try:
        info = os.lstat(path)
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        return ["secrets file is missing or unreadable"]
    problems = [] if is_private(info) else ["secrets file must be a regular file without access for group and others"]
    found = {}
    for number, line in enumerate(lines, 1):
        if not line.strip() or line.startswith("#"):
            continue
        name, separator, value = line.partition("=")
        if not separator or not re.fullmatch(r"[A-Za-z_]\w*", name, re.ASCII):
            problems.append(f"secrets file line {number} is not NAME=value")
        elif name not in SECRETS or name in found:
            problems.append(f"secrets file must not set {name}" if name not in SECRETS else f"{name} is set twice")
        else:
            found[name] = value
    return problems + [f"{name} is missing or malformed" for name, rule in SECRETS.items()
                       if name not in found or not re.fullmatch(rule, found[name])]


def is_private(info) -> bool:
    return stat.S_ISREG(info.st_mode) and not info.st_mode & 0o077


def available_mib(path: str = "/proc/meminfo") -> int | None:
    try:
        found = re.search(r"^MemAvailable:\s+(\d+) kB$", Path(path).read_text(), re.M)
    except OSError:
        return None
    return found and int(found[1]) // 1024


class Cutover:
    def __init__(self, candidate: dict, run=execute, now=time.time, available=available_mib):
        self.candidate, self.run, self.now, self.available = candidate, run, now, available
        self.file = Path(candidate["stateFile"])

    # State file

    def load(self) -> dict:
        try:
            journal = json.loads(self.file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"state": "EMPTY", "since": 0, "pending": None, "history": []}
        except (OSError, ValueError):
            raise Refused("state file is unreadable: only rollback is possible") from None
        if type(journal) is not dict or journal.keys() != {"state", "since", "pending", "history"}:
            raise Refused("state file is unreadable: only rollback is possible")
        return journal

    def save(self, journal: dict, **changes) -> dict:
        """Replaced as a whole, so a crash leaves the old or the new one."""
        journal = {**journal, **changes}
        temporary = self.file.with_name(self.file.name + ".new")
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(journal, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, self.file)
        return journal

    def _expect(self, *states: str) -> dict:
        journal = self.load()
        if journal["pending"]:
            raise Refused(f"{journal['pending']} was interrupted or failed: only rollback is possible")
        if journal["state"] not in states:
            raise Refused(f"state is {journal['state']}, this step needs {' or '.join(states)}")
        return journal

    def _enter(self, journal: dict, state: str) -> str:
        now = self.now()
        self.save(journal, state=state, since=now, pending=None, history=[*journal["history"], [state, now]][-50:])
        return state

    def _step(self, name: str, journal: dict, state: str, action) -> str:
        journal = self.save(journal, pending=name)  # Before the action: a crash must not look like the old state.
        try:
            action()
        except BaseException:
            self.close()
            raise
        return self._enter(journal, state)

    def _settled(self, journal: dict, unsettled: int) -> None:
        waited = self.now() - journal["since"]
        if not waited >= SETTLE_SECONDS:  # Also refuses a clock that went back.
            raise Refused(f"wait {SETTLE_SECONDS} seconds for running requests, {max(0, int(waited))} have passed")
        if unsettled != 0:
            raise Refused(f"{unsettled} reservations are unsettled: compare the ledger before going on")

    # Container

    def container(self) -> str | None:
        """Its state or None. A docker that does not answer raises, it never looks like an absent container."""
        for line in self.run(LIST).splitlines():
            name, _, state = line.partition(" ")
            if name == NAME:
                return state
        return None

    def close(self) -> None:
        """Paid calls are off when this returns."""
        if self.container() not in (None, "exited", "created", "dead"):
            self.run(STOP)
            if self.container() not in (None, "exited", "created", "dead"):
                raise Failed("the AI container did not stop: turn paid AI off in the backend now")

    def _launch(self, paid: bool) -> None:
        self.close()
        if self.container() is not None:
            self.run(REMOVE)
        self.run(run_command(self.candidate, paid))
        found = self._probe("check")
        ready = {"paidReady": paid, "readyFeatures": FEATURES if paid else []}
        expected = {
            "health": {"ai": "up", "llm": "up", "appEnv": "production", "llmProviderEffective": "openai",
                       "supplementRag": "ready"},
            "readiness": [200, ready],
            "coachVersions": ["X-Fitcore-Coach-Plan", "X-Fitcore-Coach-Plan-V2", "X-Fitcore-Coach-Plan-V3"] if paid else [],
            "withoutToken": [403, 403], "feedback": 404, "exercises": 174, "isolated": "true", "forbiddenSettings": [],
            "root": False, "claimPort": "open", "sourceAddress": self.candidate["aiAddress"],
        }
        if wrong := [name for name in expected if found.get(name) != expected[name]]:
            raise Failed("the running container fails: " + ", ".join(wrong))

    def _probe(self, *arguments: str) -> dict:
        try:
            found = json.loads(self.run(probe_command(*arguments), PROBE.read_text(encoding="utf-8")))
        except ValueError:
            found = None
        if type(found) is not dict:
            raise Failed("the container gave no readable answer")
        return found

    def _hold(self, reservation: str, usage: str) -> None:
        if self._probe("hold", reservation) != {"status": 200, "usage": [usage], "sameReservation": True}:
            raise Failed(f"the reservation did not end as {usage}: check the three addresses in contract.md")

    # Steps

    def problems(self) -> list[str]:
        found = secret_problems(self.candidate["secretsFile"])
        if self.now() >= PAID_UNTIL:
            found.append("the paid period fixed in the AI and the backend has ended")
        try:
            digest = hashlib.sha256(Path(self.candidate["catalogFile"]).read_bytes()).hexdigest()
        except OSError:
            digest = None
        if digest != self.candidate["catalogSha256"]:
            found.append("exercise file is missing or has another checksum")
        free = self.available()
        if free is None or free < FREE_BEFORE_START_MIB:
            found.append(f"{free if free is not None else 'unknown'} MiB available, {FREE_BEFORE_START_MIB} needed")
        for check in (self._image_problems, self._network_problems):
            try:
                found += check()
            except (Failed, OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, TypeError,
                    AttributeError):
                found.append(f"docker could not confirm the {check.__name__.split('_')[1]}")
        return found

    def _image_problems(self) -> list[str]:
        [image] = json.loads(self.run(["docker", "image", "inspect", self.candidate["image"]]))
        if image["Id"] == self.candidate["image"] and image["Config"]["Labels"][REVISION] == self.candidate["revision"]:
            return []
        return ["image is not the candidate or not built from its commit"]

    def _network_problems(self) -> list[str]:
        [owner] = json.loads(self.run(["docker", "container", "inspect", self.candidate["networkContainer"]]))
        shared = owner["HostConfig"]["NetworkMode"].partition(":")[0] in ("host", "container")
        if owner["State"]["Running"] is True and not shared and not owner["HostConfig"]["PortBindings"]:
            return []
        return ["network container must run, have its own network and publish no port"]

    def start(self) -> str:
        journal = self._expect("EMPTY")
        if self.container() not in (None, "exited", "created", "dead"):
            raise Refused("an AI container is already running outside this procedure: use rollback")
        if problems := self.problems():
            raise Refused("; ".join(problems))
        return self._step("start", journal, "DARK", lambda: self._launch(paid=False))

    def drain(self) -> str:
        return self._enter(self._expect("DARK"), "DRAINING_PC")

    def switch(self, unsettled: int) -> str:
        journal = self._expect("DRAINING_PC")
        self._settled(journal, unsettled)
        return self._enter(journal, "SWITCHED")

    def prove_unused(self, reservation: str) -> str:
        journal = self._expect("SWITCHED")
        return self._step("prove-unused", journal, "PROVEN", lambda: self._hold(reservation, "UNUSED"))

    def paid_on(self) -> str:
        journal = self._expect("PROVEN")
        if self.now() >= PAID_UNTIL:
            raise Refused("the paid period fixed in the AI and the backend has ended")
        return self._step("paid-on", journal, "PAID", lambda: self._launch(paid=True))

    def prove_settled(self, reservation: str) -> str:
        journal = self._expect("PAID")
        return self._step("prove-settled", journal, "OPEN", lambda: self._hold(reservation, "SETTLED"))

    def rollback(self) -> str:
        try:
            journal = self.load()
        except Refused:
            journal = {"state": "UNKNOWN", "since": 0, "pending": None, "history": []}
        self.close()  # First, and whatever the file says.
        if journal["state"] == "EMPTY" and not journal["pending"]:
            return "EMPTY"
        return self._enter(journal, "DRAINING_AI")

    def returned(self, unsettled: int) -> str:
        journal = self._expect("DRAINING_AI")
        self._settled(journal, unsettled)
        return self._enter(journal, "EMPTY")

    def status(self) -> str:
        return json.dumps({**self.load(), "container": self.container()})


# Command line

NEXT = {
    "EMPTY": "Nothing runs here. After a rollback, paid AI on the PC may be enabled now.",
    "DARK": "Turn paid AI off on the PC with a normal restart, then: drain --pc-paid-off",
    "DRAINING_PC": f"Wait {SETTLE_SECONDS} seconds, read the unsettled count, change both backend addresses together and "
                   "restart it, then: switch --unsettled 0 --backend-switched",
    "SWITCHED": "Issue one synthetic hold in the backend, then: prove-unused --reservation-id <id>",
    "PROVEN": "paid-on",
    "PAID": "Issue one approved hold in the backend, then: prove-settled --reservation-id <id>. It calls the model once.",
    "OPEN": "Open it to members. Roll back on one out-of-memory kill, less than 200 MiB for 5 minutes or two unsettled "
            "requests in a row.",
    "DRAINING_AI": f"Wait {SETTLE_SECONDS} seconds, read the unsettled count, restore both backend addresses and restart "
                   "it, then: returned --unsettled 0 --backend-restored. Do not restore the database.",
}


def commands_of(candidate: dict, step: str, reservation: str = "<id>") -> list[list[str]]:
    """What a step may run, for reading before it is run."""
    launch = lambda paid: [LIST, STOP, REMOVE, run_command(candidate, paid), probe_command("check")]  # noqa: E731
    return {
        "start": [["docker", "image", "inspect", candidate["image"]],
                  ["docker", "container", "inspect", candidate["networkContainer"]], *launch(False)],
        "prove-unused": [probe_command("hold", reservation)], "paid-on": launch(True),
        "prove-settled": [probe_command("hold", reservation)], "rollback": [LIST, STOP], "status": [LIST],
    }.get(step, [])


def plan(candidate: dict) -> str:
    folder = f"../{NAME}-{candidate['revision'][:12]}"
    lines = ["# On another computer, never on the 2GB server. A new checkout holds no local file such as .env."]
    lines += [shlex.join(argv) for argv in (
        ["git", "worktree", "add", "--detach", folder, candidate["revision"]],
        ["docker", "build", "--label", f"{REVISION}={candidate['revision']}", "--tag", f"{NAME}:candidate", folder],
        ["docker", "image", "save", "--output", f"{NAME}.tar", f"{NAME}:candidate"])]
    lines += ["", "# On the server, before anything else: the load trial, without network and secrets.",
              shlex.join(trial_command(candidate, "--last-seconds", "1800"))]
    for step, state in (("start", "DARK"), ("drain", "DRAINING_PC"), ("switch", "SWITCHED"), ("prove-unused", "PROVEN"),
                        ("paid-on", "PAID"), ("prove-settled", "OPEN"), ("rollback", "DRAINING_AI"),
                        ("returned", "EMPTY")):
        lines += ["", f"# {step}", *(shlex.join(argv) for argv in commands_of(candidate, step)), f"# -> {state}. {NEXT[state]}"]
    return "\n".join(lines)


def _uuid4(value: str) -> str:
    if str(UUID(value)) != value or UUID(value).version != 4:
        raise ValueError
    return value


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root.add_argument("--candidate", required=True, metavar="FILE")
    root.add_argument("--execute", action="store_true", help="really do it")
    steps = root.add_subparsers(dest="step", required=True)
    for name in ("plan", "status", "start", "paid-on", "rollback"):
        steps.add_parser(name)
    steps.add_parser("drain").add_argument("--pc-paid-off", action="store_true", required=True)
    for name, confirmation in (("switch", "--backend-switched"), ("returned", "--backend-restored")):
        step = steps.add_parser(name)
        step.add_argument("--unsettled", type=int, required=True, metavar="COUNT")
        step.add_argument(confirmation, action="store_true", required=True)
    for name in ("prove-unused", "prove-settled"):
        steps.add_parser(name).add_argument("--reservation-id", type=_uuid4, required=True, metavar="ID")
    return root


def main(argv=None, **injected) -> int:
    options = parser().parse_args(argv)
    try:
        candidate = load_candidate(options.candidate)
        if options.step == "plan":
            print(plan(candidate))
            return 0
        reservation = getattr(options, "reservation_id", None)
        if not options.execute:
            print("Nothing was done. With --execute this step runs:")
            print("\n".join(map(shlex.join, commands_of(candidate, options.step, reservation or "<id>"))) or "(no command)")
            return 0
        arguments = [value for value in (reservation, getattr(options, "unsettled", None)) if value is not None]
        result = getattr(Cutover(candidate, **injected), options.step.replace("-", "_"))(*arguments)
        print(result if options.step == "status" else f"{result}. {NEXT[result]}")
        return 0
    except Refused as exc:
        print(f"Refused, nothing was changed: {exc}", file=sys.stderr)
        return 2
    except (Failed, OSError, subprocess.SubprocessError) as exc:
        print(f"FAILED: {exc}\nRun `rollback` now. If that fails too, turn paid AI off in the backend.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
