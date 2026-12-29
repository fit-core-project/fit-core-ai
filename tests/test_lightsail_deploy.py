"""The switch to the 2GB server and back, on a simulated docker, PC and backend. Nothing is deployed or dialed.

World holds what the tool cannot see: whether the PC has paid AI on and where the backend points. After every command,
also a crashed one, it checks that the PC and this host never have paid AI on at the same time.
"""
import hashlib
import json
import re
from ipaddress import IPv4Network
from types import SimpleNamespace
from unittest import mock

import pytest

with mock.patch("dotenv.load_dotenv"):  # A developer's .env must not be read or decide a result.
    from engines import ai_budget, isolation, paid_readiness
    from engines.exercise_catalog import CATALOG_ROWS, PATH_ENV, SHA256_ENV
from scripts.lightsail import deploy, probe

IMAGE, REVISION = "sha256:" + "a" * 64, "b" * 40
KEY, TOKEN = "sk-proj-" + "Synthetic_0-" * 4, "offline-internal-" * 3
RID = "11111111-1111-4111-8111-111111111111"
START = deploy.PAID_UNTIL - 86400 * 10
LIVE = ("DARK", "DRAINING_PC", "SWITCHED", "PROVEN", "PAID", "OPEN")


class Crash(BaseException):
    """The process dies: no handler of the tool may turn this into a clean result."""


class World:
    def __init__(self, folder, monkeypatch):
        self.folder, self.time, self.free = folder, START, 949
        self.container, self.paid, self.commands = None, False, []
        self.pc_paid, self.backend = True, "PC"
        self.break_at = self.crash_at = None
        self.answers = {}
        self.image = {"Id": IMAGE, "Config": {"Labels": {deploy.REVISION: REVISION}}}
        self.network = {"State": {"Running": True}, "HostConfig": {"NetworkMode": "bridge", "PortBindings": {}}}
        catalog, secrets = folder / "exercises.sqlite", folder / "secrets"
        catalog.write_bytes(b"synthetic")
        secrets.write_text(f"# synthetic\nOPENAI_API_KEY={KEY}\n\nFITCORE_AI_INTERNAL_TOKEN={TOKEN}\n", encoding="utf-8")
        self.candidate = {
            "image": IMAGE, "revision": REVISION, "networkContainer": "fitcore-ai-net", "aiAddress": "100.64.0.8",
            "backendAddress": "100.64.0.7", "secretsFile": str(secrets), "catalogFile": str(catalog),
            "catalogSha256": hashlib.sha256(b"synthetic").hexdigest(), "stateFile": str(folder / "cutover.json")}
        monkeypatch.setattr(deploy, "is_private", lambda info: True)  # Windows has no such bits. Tested on its own.

    def tool(self):
        return deploy.Cutover(self.candidate, run=self.run, now=lambda: self.time, available=lambda: self.free)

    def run(self, argv, stdin=None):
        assert argv[0] == "docker"
        self.commands.append(argv)
        index = len(self.commands) - 1
        if self.break_at == index:
            raise deploy.Failed("injected")
        output = self.act(argv, stdin)
        if self.crash_at == index:  # After the effect, which is the worse half.
            raise Crash
        return output

    def act(self, argv, stdin):
        verb = " ".join(argv[1:3])
        if verb == "container ls":
            return "fitcore-ai-net running\n" + (f"fitcore-ai {self.container}\n" if self.container else "")
        if verb == "image inspect":
            return json.dumps([self.image])
        if verb == "container inspect":
            return json.dumps([self.network])
        if argv[1] == "stop":
            self.container, self.paid = "exited", False
        elif argv[1] == "rm":
            assert self.container == "exited"
            self.container = None
        elif argv[1] == "run":
            assert self.container is None and "--detach" in argv
            self.container, self.paid = "running", "FITCORE_AI_PAID_ENABLED=true" in argv
        elif argv[1] == "exec":
            assert self.container == "running" and stdin == deploy.PROBE.read_text(encoding="utf-8")
            return json.dumps(self.check() if argv[6] == "check" else self.hold(argv[7]))
        else:
            raise AssertionError(argv)
        return ""

    def check(self):
        return {
            "health": {"ai": "up", "llm": "up", "appEnv": "production", "llmProviderEffective": "openai",
                       "supplementRag": "ready"},
            "readiness": [200, {"paidReady": self.paid, "readyFeatures": deploy.FEATURES if self.paid else []}],
            "coachVersions": ["X-Fitcore-Coach-Plan", "X-Fitcore-Coach-Plan-V2", "X-Fitcore-Coach-Plan-V3"] * self.paid,
            "withoutToken": [403, 403], "feedback": 404, "exercises": 174, "isolated": "true", "forbiddenSettings": [],
            "root": False, "claimPort": "open", "sourceAddress": "100.64.0.8", **self.answers}

    def hold(self, rid):
        """The backend confirms only a peer that it was told about."""
        usage = "UNKNOWN" if self.backend != "AI" else "SETTLED" if self.paid else "UNUSED"
        return {"status": 200, "usage": [usage], "sameReservation": rid == RID, **self.answers}

    # What the operator does outside the tool

    def forward(self, tool, until="OPEN"):
        def drained():
            self.pc_paid = False
            return tool.drain()

        def switched():
            self.time += 90
            self.backend = "AI"
            return tool.switch(0)

        for state, step in (("DARK", tool.start), ("DRAINING_PC", drained), ("SWITCHED", switched),
                            ("PROVEN", lambda: tool.prove_unused(RID)), ("PAID", tool.paid_on),
                            ("OPEN", lambda: tool.prove_settled(RID))):
            assert step() == state
            self.never_twice()
            if state == until:
                return

    def back(self, tool):
        assert tool.rollback() == "DRAINING_AI" and not self.paid
        self.time += 90
        self.backend = "PC"
        assert tool.returned(0) == "EMPTY"
        self.pc_paid = True
        self.never_twice()

    def never_twice(self):
        assert not (self.pc_paid and self.paid)

    def journal(self):
        return json.loads((self.folder / "cutover.json").read_text(encoding="utf-8"))


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


# The container command

def pairs(argv, option):
    return [argv[i + 1] for i, part in enumerate(argv) if part == option]


def test_the_container_is_bounded_isolated_and_holds_no_secret_on_its_command_line(world):
    argv = deploy.run_command(world.candidate, paid=False)
    single = {option: pairs(argv, option) for option in (
        "--memory", "--memory-swap", "--restart", "--user", "--cap-drop", "--security-opt", "--network", "--pull",
        "--stop-timeout", "--env-file")}
    assert single == {
        "--memory": ["700m"], "--memory-swap": ["700m"], "--restart": ["no"], "--user": ["1001:1001"],
        "--cap-drop": ["ALL"], "--security-opt": ["no-new-privileges"], "--network": ["container:fitcore-ai-net"],
        "--pull": ["never"], "--stop-timeout": ["90"], "--env-file": [world.candidate["secretsFile"]]}
    assert int(pairs(argv, "--oom-score-adj")[0]) > 0 and "--read-only" in argv
    assert not {"-p", "--publish", "-P", "--publish-all", "--privileged", "--volume", "-v"} & set(argv)
    assert all(mount.endswith(",readonly") for mount in pairs(argv, "--mount"))
    assert argv[-1] == IMAGE  # The image's own command: one process.
    assert KEY not in str(argv) and TOKEN not in str(argv) and "DATABASE_URL" not in str(argv)


def test_the_settings_satisfy_the_app_itself(world, monkeypatch):
    """The app's own start check and readiness are the oracle, with a real catalog file at the mounted place."""
    from scripts.build_exercise_catalog import spreadsheet_rows, write_catalog
    from tests.test_paid_readiness import ALL

    path = world.folder / "real.sqlite"
    world.candidate["catalogSha256"] = write_catalog(spreadsheet_rows(), path)
    for name in ("DATABASE_URL", "SUPPLEMENT_DOCUMENTS_ONLY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(paid_readiness, "time", SimpleNamespace(time=lambda: START))
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    monkeypatch.setenv("FITCORE_AI_INTERNAL_TOKEN", TOKEN)
    for paid in (True, False):
        settings = dict(pair.split("=", 1) for pair in pairs(deploy.run_command(world.candidate, paid), "--env"))
        assert settings[PATH_ENV] == deploy.CATALOG and settings[SHA256_ENV] == world.candidate["catalogSha256"]
        for name, value in {**settings, PATH_ENV: str(path)}.items():
            monkeypatch.setenv(name, value)
        assert isolation.startup_problems() == []
        assert paid_readiness.ready_features() == (ALL if paid else [])


def test_the_rules_copied_from_the_app_are_the_same():
    assert deploy.SECRETS == {"OPENAI_API_KEY": paid_readiness._OPENAI_KEY.pattern,
                              "FITCORE_AI_INTERNAL_TOKEN": ai_budget._SECRET}
    assert deploy.TAILNET == ai_budget._TAILNET == IPv4Network("100.64.0.0/10")
    assert deploy.PAID_UNTIL == paid_readiness._EXPIRES_AT
    assert deploy.FEATURES == [paid_readiness._FEATURES[feature] for feature in paid_readiness._ORDER]
    assert CATALOG_ROWS == World.check(SimpleNamespace(paid=True, answers={}))["exercises"]


def test_the_load_trial_has_the_same_limits_but_no_network_and_no_secrets(world):
    argv = deploy.trial_command(world.candidate, "--seconds", "5")
    assert pairs(argv, "--network") == ["none"] and "--env-file" not in argv and "--env" not in argv
    assert [part for part in deploy._limits() if part not in argv] == []


# Candidate and secrets files

@pytest.mark.parametrize("change", [
    {"image": "fitcore-ai:latest"}, {"image": IMAGE[:-1]}, {"revision": "main"}, {"revision": "B" * 40},
    {"aiAddress": "100.64.0.7"}, {"aiAddress": "127.0.0.1"}, {"aiAddress": "100.128.0.1"}, {"aiAddress": "100.064.0.8"},
    {"backendAddress": "10.0.0.7"}, {"backendAddress": 7}, {"networkContainer": "host --privileged"},
    {"networkContainer": "fitcore-ai"}, {"catalogFile": "relative.sqlite"}, {"catalogFile": "/a,readonly=false"},
    {"secretsFile": "/etc/a b"}, {"stateFile": ""}, {"catalogSha256": "0"}, {"DATABASE_URL": "x"}, {"image": None},
], ids=str)
def test_an_invalid_candidate_is_refused(change, tmp_path):
    valid = {
        "image": IMAGE, "revision": REVISION, "networkContainer": "fitcore-ai-net", "aiAddress": "100.64.0.8",
        "backendAddress": "100.64.0.7", "secretsFile": "/etc/fitcore-ai/secrets", "stateFile": "/var/lib/x/cutover.json",
        "catalogFile": "/etc/fitcore-ai/exercises.sqlite", "catalogSha256": "0" * 64}
    file = tmp_path / "candidate.json"
    file.write_text(json.dumps(valid), encoding="utf-8")
    assert deploy.load_candidate(file) == valid
    file.write_text(json.dumps({**valid, **change}), encoding="utf-8")
    with pytest.raises(deploy.Refused):
        deploy.load_candidate(file)


@pytest.mark.parametrize("content", ["", "[]", "{}", "{"])
def test_a_candidate_file_that_is_not_the_agreed_object_is_refused(content, tmp_path):
    (tmp_path / "c").write_text(content)
    for path in (tmp_path / "c", tmp_path / "missing"):
        with pytest.raises(deploy.Refused):
            deploy.load_candidate(path)


@pytest.mark.parametrize("line,named", [
    ("DATABASE_URL=mysql://hidden-value", "DATABASE_URL"), ("HTTPS_PROXY=http://hidden-value", "HTTPS_PROXY"),
    ("OPENAI_DIET_MODEL=hidden-value", "OPENAI_DIET_MODEL"), ("FITCORE_AI_PAID_ENABLED=true", "PAID_ENABLED"),
    ("DATABASE_URL", "line 3"), (" OPENAI_API_KEY=hidden-value", "line 3"), ("export A=hidden-value", "line 3"),
    (f"OPENAI_API_KEY={KEY}", "twice"),
])
def test_an_unexpected_secret_line_is_named_without_its_value(world, line, named, tmp_path):
    path = tmp_path / "s"
    path.write_text(f"OPENAI_API_KEY={KEY}\nFITCORE_AI_INTERNAL_TOKEN={TOKEN}\n{line}\n", encoding="utf-8")
    [problem] = deploy.secret_problems(str(path))
    assert named in problem and not any(text in problem for text in ("hidden-value", KEY, TOKEN))


@pytest.mark.parametrize("name,value", [("OPENAI_API_KEY", "sk-ant-api03-" + "x" * 80), ("OPENAI_API_KEY", f'"{KEY}"'),
                                        ("FITCORE_AI_INTERNAL_TOKEN", "short"), ("OPENAI_API_KEY", None)])
def test_a_malformed_or_missing_secret_is_named_without_its_value(world, name, value, tmp_path):
    values = {"OPENAI_API_KEY": KEY, "FITCORE_AI_INTERNAL_TOKEN": TOKEN, name: value}
    path = tmp_path / "s"
    path.write_text("\n".join(f"{n}={v}" for n, v in values.items() if v), encoding="utf-8")
    assert deploy.secret_problems(str(path)) == [f"{name} is missing or malformed"]


@pytest.mark.parametrize("mode,private", [
    (0o100600, True), (0o100400, True), (0o100640, False), (0o100604, False), (0o100666, False), (0o120600, False),
    (0o040700, False)], ids=oct)
def test_only_a_regular_file_of_one_account_is_private(mode, private):
    assert deploy.is_private(SimpleNamespace(st_mode=mode)) is private


# Preflight

@pytest.mark.parametrize("break_it,named", [
    (lambda w: setattr(w, "time", deploy.PAID_UNTIL), "paid period"),
    (lambda w: setattr(w, "free", 849), "849 MiB"), (lambda w: setattr(w, "free", None), "unknown MiB"),
    (lambda w: w.candidate.update(catalogSha256="0" * 64), "exercise file"),
    (lambda w: w.image.update(Id="sha256:" + "c" * 64), "not the candidate"),
    (lambda w: w.image["Config"]["Labels"].update({deploy.REVISION: "c" * 40}), "not the candidate"),
    (lambda w: w.image["Config"].update(Labels=None), "docker could not confirm the image"),
    (lambda w: w.network["State"].update(Running=False), "network container"),
    (lambda w: w.network["HostConfig"].update(NetworkMode="host"), "network container"),
    (lambda w: w.network["HostConfig"].update(NetworkMode="container:x"), "network container"),
    (lambda w: w.network["HostConfig"].update(PortBindings={"8000/tcp": [{}]}), "network container"),
    (lambda w: w.network.pop("HostConfig"), "docker could not confirm the network"),
    (lambda w: setattr(w, "break_at", 1), "docker could not confirm the image"),
])
def test_one_failed_preflight_check_starts_nothing(world, break_it, named):
    break_it(world)
    with pytest.raises(deploy.Refused, match=named) as error:
        world.tool().start()
    assert ";" not in str(error.value)
    assert world.container is None and not (world.folder / "cutover.json").exists()
    assert not any(argv[1] in ("run", "stop", "rm") for argv in world.commands)


def test_a_container_started_by_hand_is_refused(world):
    world.container = "running"
    with pytest.raises(deploy.Refused, match="outside this procedure"):
        world.tool().start()


# The switch

def test_the_whole_switch_and_the_way_back(world):
    tool = world.tool()
    world.forward(tool)
    assert world.paid and world.container == "running"
    runs = [argv for argv in world.commands if argv[1] == "run"]
    assert ["FITCORE_AI_PAID_ENABLED=true" in argv for argv in runs] == [False, True]
    world.back(tool)
    assert [state for state, _ in world.journal()["history"]] == [*LIVE, "DRAINING_AI", "EMPTY"]
    world.forward(tool)  # And again: the exited container is replaced.


@pytest.mark.parametrize("name,value", [
    ("feedback", 201), ("feedback", 422), ("exercises", 0), ("isolated", None), ("root", True), ("claimPort", "TimeoutError"),
    ("sourceAddress", "100.64.0.7"), ("forbiddenSettings", ["HTTPS_PROXY"]), ("withoutToken", [200, 403]),
    ("readiness", [200, {"paidReady": True, "readyFeatures": deploy.FEATURES}]), ("health", None),
], ids=str)
def test_a_dark_container_that_is_not_as_required_is_stopped(world, name, value):
    world.answers = {name: value}
    tool = world.tool()
    with pytest.raises(deploy.Failed, match=name):
        tool.start()
    assert world.container == "exited"
    with pytest.raises(deploy.Refused, match="only rollback"):
        tool.drain()


def test_a_wrong_claim_address_is_found_before_paid_is_on(world):
    """review.md, risk 2: it passes readiness and would then charge the maximum for every request."""
    tool = world.tool()
    world.forward(tool, until="SWITCHED")
    world.backend = "PC"  # The operator confirmed a change that was not made.
    with pytest.raises(deploy.Failed, match="UNUSED"):
        tool.prove_unused(RID)
    assert world.container == "exited"
    with pytest.raises(deploy.Refused, match="only rollback"):
        tool.paid_on()
    assert not any("FITCORE_AI_PAID_ENABLED=true" in argv for argv in world.commands)


@pytest.mark.parametrize("answer", [{"usage": ["UNKNOWN"]}, {"usage": None}, {"usage": ["SETTLED"] * 2}, {"status": 403},
                                    {"sameReservation": False}])
def test_an_unsettled_paid_proof_turns_paid_off(world, answer):
    tool = world.tool()
    world.forward(tool, until="PAID")
    world.answers = answer
    with pytest.raises(deploy.Failed):
        tool.prove_settled(RID)
    assert not world.paid and world.container == "exited"


@pytest.mark.parametrize("elapsed,unsettled,named", [(89.9, 0, "wait"), (-5, 0, "wait"), (90, 1, "unsettled"),
                                                     (90, -1, "unsettled")])
def test_neither_direction_goes_on_early_or_with_unsettled_requests(world, elapsed, unsettled, named):
    tool = world.tool()
    world.forward(tool, until="DRAINING_PC")
    began = world.time
    world.time = began + elapsed
    with pytest.raises(deploy.Refused, match=named):
        tool.switch(unsettled)
    assert world.journal()["state"] == "DRAINING_PC" and world.container == "running"  # A refusal changes nothing.
    world.time = began
    tool.rollback()
    world.time = began + elapsed
    with pytest.raises(deploy.Refused, match=named):
        tool.returned(unsettled)
    assert world.journal()["state"] == "DRAINING_AI"


def test_every_step_is_refused_in_every_other_state(world):
    tool = world.tool()
    steps = {"EMPTY": tool.start, "DARK": tool.drain, "DRAINING_PC": lambda: tool.switch(0),
             "SWITCHED": lambda: tool.prove_unused(RID), "PROVEN": tool.paid_on, "PAID": lambda: tool.prove_settled(RID),
             "DRAINING_AI": lambda: tool.returned(0)}
    for state in ("EMPTY", *LIVE, "DRAINING_AI"):
        if state in LIVE:
            world.folder.joinpath("cutover.json").unlink(missing_ok=True)
            world.container = None
            world.forward(tool, until=state)
        elif state == "DRAINING_AI":
            tool.rollback()
        for needed, step in steps.items():
            if needed != state:
                before = len(world.commands)
                with pytest.raises(deploy.Refused, match=f"state is {state}"):
                    step()
                assert len(world.commands) == before


def test_paid_is_not_turned_on_after_the_paid_period(world):
    tool = world.tool()
    world.forward(tool, until="PROVEN")
    world.time = deploy.PAID_UNTIL
    with pytest.raises(deploy.Refused, match="paid period"):
        tool.paid_on()
    assert not world.paid


# Failure and crash at every command

STEPS = {"DARK": lambda t: t.start(), "PROVEN": lambda t: t.prove_unused(RID), "PAID": lambda t: t.paid_on(),
         "OPEN": lambda t: t.prove_settled(RID)}
BEFORE = {"DARK": None, "PROVEN": "SWITCHED", "PAID": "PROVEN", "OPEN": "PAID"}


def reach(world, state):
    tool = world.tool()
    if BEFORE[state]:
        world.forward(tool, until=BEFORE[state])
    return tool, len(world.commands)


@pytest.mark.parametrize("state", STEPS)
@pytest.mark.parametrize("kind", ["break_at", "crash_at"])
def test_an_interrupted_step_ends_with_paid_off_and_can_only_be_rolled_back(state, kind, tmp_path, monkeypatch):
    offset = tried = 0
    while True:
        folder = tmp_path / str(offset)
        folder.mkdir()
        world = World(folder, monkeypatch)
        tool, begun = reach(world, state)
        setattr(world, kind, begun + offset)
        try:
            STEPS[state](tool)
        except deploy.Refused:  # Preflight: nothing was started.
            assert world.container is None and not (folder / "cutover.json").exists()
        except (deploy.Failed, Crash):
            tried += 1
            world.never_twice()
            if "run" in [argv[1] for argv in world.commands] and world.container is not None:
                assert not world.paid
            if (folder / "cutover.json").exists():  # Otherwise nothing was begun.
                for step in STEPS.values():
                    with pytest.raises(deploy.Refused, match="rollback|state is|outside"):
                        step(world.tool())
                world.break_at = world.crash_at = None
                world.back(world.tool())  # A new process, as after a reboot.
        else:
            break  # The interruption lies behind the last command: every one was tried.
        offset += 1
    assert tried >= 1


def test_a_killed_tool_leaves_a_mark_that_survives(world):
    """No handler runs at all: the state file alone must stop the next step, with paid AI already on."""
    tool = world.tool()
    world.forward(tool, until="PROVEN")
    tool.close = lambda: None
    original = world.act

    def killed(argv, stdin):
        if argv[1] == "exec":
            raise Crash
        return original(argv, stdin)

    world.act, world.container = killed, None
    with pytest.raises(Crash):
        tool.paid_on()
    world.act = original
    assert world.paid and world.journal()["pending"] == "paid-on" and world.journal()["state"] == "PROVEN"
    with pytest.raises(deploy.Refused, match="paid-on was interrupted"):
        world.tool().prove_settled(RID)
    world.back(world.tool())


# Rollback

@pytest.mark.parametrize("state", LIVE)
def test_rollback_works_from_every_state_and_only_stops_the_container(world, state):
    tool = world.tool()
    world.forward(tool, until=state)
    before = len(world.commands)
    world.back(tool)
    used = [" ".join(argv[1:3]) for argv in world.commands[before:]]
    assert set(used) == {"container ls", "stop --time"} and used.count("stop --time") == 1
    assert world.commands[before + 1] == ["docker", "stop", "--time", "90", "fitcore-ai"]
    assert tool.start() == "DARK"


@pytest.mark.parametrize("content", ["", "{", "[]", '{"state": "OPEN"}'])
def test_rollback_works_without_a_readable_state_file_and_nothing_else_does(world, content):
    tool = world.tool()
    world.forward(tool)
    (world.folder / "cutover.json").write_text(content)
    for step in (tool.start, tool.drain, tool.paid_on, tool.status, lambda: tool.returned(0)):
        with pytest.raises(deploy.Refused, match="unreadable"):
            step()
    assert world.container == "running"
    world.back(tool)


def test_rollback_with_nothing_running_changes_nothing(world):
    assert world.tool().rollback() == "EMPTY" and not (world.folder / "cutover.json").exists()


def test_a_docker_that_does_not_answer_is_never_taken_for_a_stopped_container(world):
    tool = world.tool()
    world.forward(tool)
    world.break_at = len(world.commands)
    with pytest.raises(deploy.Failed):
        tool.rollback()
    assert world.journal()["state"] == "OPEN"
    world.break_at, original = None, world.act
    world.act = lambda argv, stdin: "" if argv[1] == "stop" else original(argv, stdin)
    with pytest.raises(deploy.Failed, match="did not stop"):
        tool.rollback()
    world.act = original
    world.back(tool)


@pytest.mark.parametrize("state", ["paused", "restarting", "running", "removing"])
def test_only_a_finished_container_counts_as_stopped(world, state):
    world.container = state
    world.tool().close()
    assert world.container == "exited"


def test_no_command_can_touch_a_database_or_a_volume(world):
    """review.md: a restore would drop reservations and bring back withdrawn consent."""
    steps = ("start", "drain", "switch", "prove-unused", "paid-on", "prove-settled", "rollback", "returned", "status")
    issued = [argv for step in steps for argv in deploy.commands_of(world.candidate, step)]
    world.forward(world.tool())
    world.back(world.tool())
    for argv in issued + world.commands:
        assert argv[1] in {"run", "stop", "rm", "exec", "container", "image"}
        assert not re.search(r"mysql|mariadb|dump|restore|volume|snapshot|prune", " ".join(argv), re.I)
    assert {tuple(argv) for argv in world.commands} <= {
        tuple(argv) for step in steps for argv in deploy.commands_of(world.candidate, step, RID)}


# Command line

@pytest.fixture
def cli(world, monkeypatch):
    monkeypatch.setattr(deploy, "load_candidate", lambda path: world.candidate)

    def run(*arguments):
        return deploy.main(["--candidate", "c.json", *arguments], run=world.run, now=lambda: world.time,
                           available=lambda: world.free)
    return run


def test_nothing_happens_without_execute(world, cli, capsys):
    for step in (["start"], ["paid-on"], ["rollback"], ["status"], ["prove-unused", "--reservation-id", RID],
                 ["drain", "--pc-paid-off"], ["switch", "--unsettled", "0", "--backend-switched"]):
        assert cli(*step) == 0
        assert "Nothing was done" in capsys.readouterr().out
    assert cli("plan") == 0
    printed = capsys.readouterr().out
    assert "docker run" in printed and "git worktree add --detach" in printed and KEY not in printed
    assert world.commands == [] and not (world.folder / "cutover.json").exists()


@pytest.mark.parametrize("arguments", [
    ["drain"], ["switch", "--unsettled", "0"], ["switch", "--backend-switched"], ["returned", "--unsettled", "0"],
    ["returned", "--backend-restored"], ["prove-unused"], ["prove-settled", "--reservation-id", "1"],
    ["prove-unused", "--reservation-id", "A" + RID[1:]],["prove-unused", "--reservation-id", RID.replace("-4", "-1", 1)],
    ["restore"], []])
def test_a_step_without_its_confirmation_does_not_parse(world, cli, arguments):
    with pytest.raises(SystemExit) as stopped:
        cli("--execute", *arguments)
    assert stopped.value.code == 2 and world.commands == []


def test_exit_codes_tell_a_refusal_from_a_failure(world, cli, capsys):
    assert cli("--execute", "paid-on") == 2 and "nothing was changed" in capsys.readouterr().err
    world.answers = {"feedback": 201}
    assert cli("--execute", "start") == 1 and "rollback" in capsys.readouterr().err
    world.answers = {}
    assert cli("--execute", "rollback") == 0
    world.time += 90
    assert cli("--execute", "returned", "--unsettled", "0", "--backend-restored") == 0
    assert "PC may be enabled" in capsys.readouterr().out
    assert cli("--execute", "start") == 0 and cli("--execute", "status") == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["container"] == "running"


# The probe, on the real app

@pytest.fixture
def served(monkeypatch, tmp_path):
    """The real app behind the probe's own requests, with the claim service in memory."""
    import socket

    from fastapi.testclient import TestClient

    with mock.patch("dotenv.load_dotenv"):  # A developer's .env must not be read or decide a result.
        import main
    from scripts.build_exercise_catalog import spreadsheet_rows, write_catalog
    from tests.test_private_dispatch import URL, Peer, http_reply, sign

    peer = Peer()
    peer.answer = lambda body: http_reply("X-Fitcore-Mac: " + sign("fitcore-approved-v1:", body, TOKEN))
    monkeypatch.setattr(socket, "create_connection", peer.dial)
    monkeypatch.setattr(main, "supplement_rag", None)
    path = tmp_path / "exercises.sqlite"
    settings = {
        "APP_ENV": "production", "LLM_PROVIDER": "openai", "OPENAI_API_KEY": KEY, "FITCORE_AI_INTERNAL_TOKEN": TOKEN,
        "FITCORE_AI_ISOLATED": "true", "FITCORE_AI_PAID_ENABLED": "false", "FITCORE_AI_CLAIM_URL": URL,
        PATH_ENV: str(path), SHA256_ENV: write_catalog(spreadsheet_rows(), path)}
    for name in [name for name in __import__("os").environ if probe.FORBIDDEN.fullmatch(name)]:
        monkeypatch.delenv(name)
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(paid_readiness, "time", SimpleNamespace(time=lambda: START))
    with TestClient(main.app) as client:
        def ask(method, path, headers=None, body=None):
            response = client.request(method, path, headers=headers, json=body)
            headers = SimpleNamespace(get_all=lambda name: response.headers.get_list(name) or None)
            return response.status_code, headers, response.json()

        monkeypatch.setattr(probe, "ask", ask)
        monkeypatch.setattr(probe, "reach", lambda url: ("100.64.0.8", "open"))
        monkeypatch.setattr(probe.os, "getuid", lambda: 1001, raising=False)
        yield peer


@pytest.mark.parametrize("paid", [False, True])
def test_the_probe_finds_in_the_real_app_exactly_what_the_tool_requires(served, paid, monkeypatch):
    monkeypatch.setenv("FITCORE_AI_PAID_ENABLED", str(paid).lower())
    found = probe.check()
    assert found == World.check(SimpleNamespace(paid=paid, answers={}))
    assert served.dials == [] and TOKEN not in str(found) and KEY not in str(found)


def test_a_hold_with_paid_off_is_unused_only_if_the_claim_service_signs_it(served):
    from tests.test_private_dispatch import http_reply

    assert probe.hold(RID) == {"status": 200, "usage": ["UNUSED"], "sameReservation": True}
    assert [body.split(b"|")[0] for body in served.bodies()] == [b"UNUSED"]
    served.answer = lambda body: http_reply(status=403)
    assert probe.hold(RID)["usage"] == ["UNKNOWN"]
    served.faults["connect"] = TimeoutError()
    assert probe.hold(RID)["usage"] == ["UNKNOWN"]


def test_the_probe_reports_an_open_feedback_route_and_forbidden_settings(served, monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://192.0.2.1:1")
    monkeypatch.setenv("OPENAI_DIET_MODEL", "gpt-5.4-nano")
    monkeypatch.delenv("FITCORE_AI_ISOLATED")
    found = probe.check()
    assert found["feedback"] == 422 and found["isolated"] is None
    assert found["forbiddenSettings"] == ["HTTPS_PROXY", "OPENAI_DIET_MODEL"]
