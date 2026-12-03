"""Runs stopped by the account, not the task: detected only from the CLI's own errors and never recorded.
Out of quota: paused on and retried. Access blocked: skipped without pausing."""
import csv
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import agent_bakeoff as ab

REPO = Path(__file__).resolve().parent.parent
LIMIT = "You've hit your session limit · resets 3pm (America/Los_Angeles)"
GATEWAY = ('API Error: 403 {"error":{"message":"Your access to this AI Gateway is blocked as you have exceeded '
           'the usage limit for this key."}}')
POLICY = 'API Error: 403 Your access to this AI Gateway is blocked by your organization\'s policy.'


def events(*evs: dict[str, Any]) -> str:
    return "\n".join(json.dumps(ev) for ev in evs) + "\n"


def said(text: str, error: str | None = None) -> dict[str, Any]:
    """An assistant message; Claude Code sets `error` on the API-error message a run ends with."""
    ev: dict[str, Any] = {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}
    return {**ev, "error": error} if error else ev


def result(text: str, is_error: bool) -> dict[str, Any]:
    return {"type": "result", "subtype": "success", "is_error": is_error, "result": text}


@pytest.mark.parametrize(("stream", "stderr", "code", "want"), [
    (events(said(LIMIT, "rate_limit"), result(LIMIT, True)), "", 1, "hit your session limit"),  # Claude Code
    (events(said("Credit balance is too low", "billing_error"), result("Credit balance is too low", True)), "", 1,
     "Credit balance"),
    (events(result("Claude AI usage limit reached|1764000000", True)), "", 1, "usage limit reached"),  # older Claude
    ("", "Error: You've hit your usage limit for this month.\n", 1, "hit your usage limit"),  # stderr, no events
    ("API Error: 429 Too Many Requests\n", "", 1, "429"),  # non-JSON stdout
    (events({"type": "error", "message": "Monthly quota exceeded"}), "", 1, "quota"),
    # an AI gateway in front of the API, as Claude Code surfaces it and as plain stderr: blocked, but for quota
    (events(said(GATEWAY, "unknown"), result(GATEWAY, True)), "", 1, "exceeded the usage"),
    ("", "Your access to this AI Gateway is blocked as you have exceeded the usage.....\n", 1, "AI Gateway"),
    ("", "Error: you have exceeded your monthly budget for this key\n", 1, "monthly budget"),
])
def test_quota_found(stream: str, stderr: str, code: int, want: str) -> None:
    failure = ab.cli_error(stream, stderr, code)
    assert failure is not None and failure[0] is ab.QuotaExhausted and want in failure[1]


@pytest.mark.parametrize(("stream", "stderr", "code", "want"), [
    (events(said(POLICY, "unknown"), result(POLICY, True)), "", 1, "blocked by your organization"),
    ("", "Your access to this AI Gateway is blocked by your organization's policy\n", 1, "AI Gateway"),
    ("", "Error: model claude-opus is not allowed by your organization's gateway policy\n", 1, "not allowed by"),
    (events(said("Invalid API key · Fix external API key", "authentication_failed"),
            result("Invalid API key · Fix external API key", True)), "", 1, "Invalid API key"),
    (events(result("Not logged in · Please run /login", True)), "", 1, "Not logged in"),
    ("", "Error: request failed with status 403\n", 1, "403"),
])
def test_access_blocked_found(stream: str, stderr: str, code: int, want: str) -> None:
    failure = ab.cli_error(stream, stderr, code)
    assert failure is not None and failure[0] is ab.AccessBlocked and want in failure[1]


@pytest.mark.parametrize(("stream", "stderr", "code"), [
    # a finished run can talk about rate limits, quotas and access control: it's the task, not the account
    (events(said("Kafka quotas and a rate limiter, per the usage limit spec"),
            result("Added a rate limit: 429 Too Many Requests goes to the DLQ; access is denied by IAM", False)), "", 0),
    (events(said("I'll add a rate limiter for the card API")), "", None),  # timed out; the agent's own words
    (events(said("ok"))[:-1] + '\n{"type": "assistant", "message": {"content": [{"text": "a quota per', "", None),
    (events(result("Prompt is too long", True)), "", 1),
    (events(said("API Error: 500 Internal server error", "server_error"),
            result("API Error: 500 Internal server error", True)), "", 1),
    ("", "Approaching usage limit · resets 3pm\nTraceback: ConnectionResetError\n", 1),  # a warning, then a crash
    ("", "You've used 90% of your weekly limit\n", 1),
])
def test_no_cli_error(stream: str, stderr: str, code: int | None) -> None:
    assert ab.cli_error(stream, stderr, code) is None


def jobs(*specs: str) -> list[ab.Job]:
    """'claude', 'build:claude', ... -> Jobs; the header doubles as the job's name."""
    return [ab.Job(f"[{i}] {spec}", {"style": spec.split(":")[0] if ":" in spec else "ask"},
                   spec.split(":")[-1], 1) for i, spec in enumerate(specs)]


def scheduled(js: list[ab.Job], start: Callable[[ab.Job], ab.Result], slots: dict[str, int], retries: int = 10,
              wait_hours: float = 24, sleep: Callable[[float], None] = lambda _: None) -> list[tuple[str, str]]:
    return [(job.header, outcome) for job, outcome, _ in ab.schedule(js, start, slots, retries, wait_hours, sleep)]


class PerJob:
    """A start() that, per header, raises quota / blocked or returns: one outcome per call, repeating the last."""

    def __init__(self, plan: dict[str, list[str]]) -> None:
        self.plan = plan
        self.calls: Counter[str] = Counter()

    def __call__(self, job: ab.Job) -> ab.Result:
        outcomes = self.plan.get(job.header, ["ok"])
        outcome = outcomes[min(self.calls[job.header], len(outcomes) - 1)]
        self.calls[job.header] += 1
        if outcome == "quota":
            raise ab.QuotaExhausted(LIMIT)
        if outcome == "blocked":
            raise ab.AccessBlocked(POLICY)
        return {"status": "exit 0"}


def test_retries_after_a_pause(capsys: pytest.CaptureFixture[str]) -> None:
    slept: list[float] = []
    js = jobs("claude")
    got = list(ab.schedule(js, PerJob({js[0].header: ["quota", "quota", "ok"]}), {"ask": 1}, 10, 24, slept.append))
    assert got == [(js[0], "ok", {"status": "exit 0"})]
    assert slept == [24 * 3600, 24 * 3600]
    out = capsys.readouterr().out
    assert out.count("OUT OF QUOTA") == 2 and "pausing 24h, until " in out
    assert f"{js[0].header} (quota retry 2/10) ..." in out and "giving up" not in out


def test_gives_up_after_the_retries(capsys: pytest.CaptureFixture[str]) -> None:
    slept: list[float] = []
    js = jobs("claude", "claude", "claude")
    got = scheduled(js, PerJob({js[0].header: ["quota"]}), retries=2, slots={"ask": 1}, wait_hours=0.5,
                    sleep=slept.append)
    assert got == [(js[0].header, "gave up"), (js[1].header, "not started"), (js[2].header, "not started")]
    assert slept == [1800, 1800]
    out = capsys.readouterr().out
    assert out.count("OUT OF QUOTA") == 3 and "still out of quota after 2 quota retries; giving up" in out


def test_zero_retries_stops_at_once(capsys: pytest.CaptureFixture[str]) -> None:
    slept: list[float] = []
    js = jobs("claude", "claude")
    assert scheduled(js, PerJob({js[0].header: ["quota"]}), retries=0, slots={"ask": 1}, sleep=slept.append) == \
        [(js[0].header, "gave up"), (js[1].header, "not started")]
    assert slept == [] and "giving up" not in capsys.readouterr().out


def test_giving_up_lets_the_runs_going_finish() -> None:
    js = jobs("claude", "claude", "claude")
    release = threading.Event()

    def start(job: ab.Job) -> ab.Result:
        if job is js[0]:
            raise ab.QuotaExhausted(LIMIT)
        release.wait(5)
        return {"status": "exit 0"}
    gen = ab.schedule(js, start, {"ask": 2}, 0, 24, lambda s: None)
    assert next(gen)[1] == "gave up"
    release.set()
    assert sorted(outcome for _, outcome, _ in gen) == ["not started", "ok"]


def test_a_crash_waits_for_the_runs_going_and_starts_nothing_new() -> None:
    js = jobs("claude", "claude", "claude")
    started: list[str] = []

    def start(job: ab.Job) -> ab.Result:
        started.append(job.header)
        if job is js[0]:
            raise RuntimeError("boom")  # neither quota nor blocked: a bug, a full disk
        time.sleep(0.1)  # still going when the crash comes back
        return {"status": "exit 0"}
    got: list[tuple[str, str]] = []
    with pytest.raises(RuntimeError, match="boom"):
        for job, outcome, _ in ab.schedule(js, start, {"ask": 2}, 10, 24, lambda s: None):
            got.append((job.header, outcome))
    assert got == [(js[1].header, "ok")] and sorted(started) == [js[0].header, js[1].header]


def test_a_crash_is_raised_without_the_pause() -> None:
    slept: list[float] = []
    js = jobs("claude", "claude")

    def start(job: ab.Job) -> ab.Result:
        if job is js[1]:
            time.sleep(0.1)  # js[0]'s quota error comes back first
            raise RuntimeError("boom")
        raise ab.QuotaExhausted(LIMIT)
    with pytest.raises(RuntimeError, match="boom"):
        scheduled(js, start, slots={"ask": 2}, sleep=slept.append)
    assert slept == []


def test_giving_up_doesnt_pause_first() -> None:
    slept: list[float] = []
    js = jobs("claude", "claude", "claude")  # js[1] is fine, js[0] and js[2] are out of quota
    plan = PerJob({js[0].header: ["quota"], js[2].header: ["quota"]})
    got = scheduled(js, plan, slots={"ask": 2}, retries=1, sleep=slept.append)
    assert got == [(js[1].header, "ok"), (js[0].header, "gave up"), (js[2].header, "not started")]
    assert slept == [24 * 3600]  # js[0]'s retry; giving up skips the pause js[2]'s retry would want


def test_an_agent_that_starts_after_a_kill_is_killed_too(tmp_path: Path) -> None:
    ab.kill_agents()  # what a ^C or a SIGTERM does, with nothing running yet
    _, _, code = ab.agent([sys.executable, "-c", "import time; time.sleep(60)"], str(tmp_path), 5)
    assert code == -signal.SIGKILL


def test_the_pause_waits_for_the_runs_going() -> None:
    events: list[str] = []
    js = jobs("claude", "claude", "claude", "gpt-5")  # the pause holds up every model
    started: list[str] = []
    plan = PerJob({js[0].header: ["quota", "ok"]})

    def start(job: ab.Job) -> ab.Result:
        started.append(job.header)
        if job is not js[0]:
            time.sleep(0.2)  # still going when js[0]'s quota error comes back
        return plan(job)

    def sleep(_: float) -> None:
        events.append("sleep")
        assert len(started) == 3  # the 4th job didn't start during the pause

    for job, outcome, _ in ab.schedule(js, start, {"ask": 3}, 10, 24, sleep):
        events.append(f"{outcome} {job.header}")
    assert events.index("sleep") == 2 and sorted(events[:2]) == [f"ok {js[1].header}", f"ok {js[2].header}"]
    assert sorted(events[3:]) == [f"ok {js[0].header}", f"ok {js[3].header}"]


def test_runs_go_in_parallel_up_to_each_styles_slots() -> None:
    js = jobs(*["claude"] * 6, *["build:claude"] * 3)
    first_wave = {js[i].header for i in (0, 1, 2, 6)}  # 3 ask slots and 1 build slot
    together = threading.Barrier(len(first_wave), timeout=10)  # breaks (a crash) unless all four are going at once
    lock = threading.Lock()
    going: Counter[str] = Counter()
    most: Counter[str] = Counter()

    def start(job: ab.Job) -> ab.Result:
        style = job.run["style"]
        with lock:
            going[style] += 1
            most[style] = max(most[style], going[style])
            most["both"] = max(most["both"], sum(going.values()))
        if job.header in first_wave:
            together.wait()
        time.sleep(0.05)  # so a run past the slots would overlap the others
        with lock:
            going[style] -= 1
        return {"status": "exit 0"}
    got = scheduled(js, start, slots={"ask": 3, "build": 1})
    assert len(got) == 9 and {o for _, o in got} == {"ok"}
    assert most == {"ask": 3, "build": 1, "both": 4}  # a build run doesn't take an ask slot


def test_quota_errors_at_different_times_share_one_pause() -> None:
    slept: list[float] = []
    js = jobs("claude", "claude")
    calls: Counter[str] = Counter()

    def start(job: ab.Job) -> ab.Result:
        calls[job.header] += 1
        if calls[job.header] == 1:
            time.sleep(0.1 if job is js[1] else 0)  # js[1]'s quota error comes back after js[0]'s
            raise ab.QuotaExhausted(LIMIT)
        return {"status": "exit 0"}
    got = scheduled(js, start, slots={"ask": 2}, sleep=slept.append)
    assert sorted(got) == [(js[0].header, "ok"), (js[1].header, "ok")] and slept == [24 * 3600]


def test_each_run_has_its_own_retries() -> None:
    slept: list[float] = []
    js = jobs("claude", "claude")
    plan = PerJob({js[0].header: ["quota", "ok"], js[1].header: ["quota", "ok"]})
    assert scheduled(js, plan, retries=1, slots={"ask": 1}, sleep=slept.append) == \
        [(js[0].header, "ok"), (js[1].header, "ok")]
    assert len(slept) == 2  # js[1] still had its one retry after js[0] used its own


def test_cortex_out_of_quota_skips_its_jobs_without_pausing() -> None:
    slept: list[float] = []
    js = jobs("cortex", "claude", "cortex", "claude")
    start = PerJob({js[0].header: ["quota"]})
    got = scheduled(js, start, slots={"ask": 1}, sleep=slept.append)
    assert got == [(js[0].header, "skipped"), (js[1].header, "ok"), (js[2].header, "skipped"), (js[3].header, "ok")]
    assert slept == [] and js[2].header not in start.calls


def test_cortex_runs_going_when_one_runs_out_are_skipped_too(capsys: pytest.CaptureFixture[str]) -> None:
    slept: list[float] = []
    js = jobs("cortex", "cortex", "claude")
    start = PerJob({js[0].header: ["quota"], js[1].header: ["quota"]})
    got = scheduled(js, start, slots={"ask": 3}, sleep=slept.append)
    assert sorted(got) == [(js[0].header, "skipped"), (js[1].header, "skipped"), (js[2].header, "ok")]
    assert slept == [] and capsys.readouterr().out.count("skipping the rest of cortex's runs") == 1


def test_blocked_doesnt_pause_or_stop() -> None:
    slept: list[float] = []
    js = jobs("claude", "claude")
    assert scheduled(js, PerJob({js[0].header: ["blocked"]}), slots={"ask": 1}, sleep=slept.append) == \
        [(js[0].header, "blocked"), (js[1].header, "ok")]
    assert slept == []


# --- end to end, with a fake `claude` that follows FAKE_PLAN (one outcome per call; the last one repeats)
FAKE_CLAUDE = r"""
import json, os, sys
counter = os.environ["FAKE_COUNTER"]
n = int(open(counter).read()) if os.path.exists(counter) else 0
open(counter, "w").write(str(n + 1))
plan = os.environ["FAKE_PLAN"].split(",")
init = {"type": "system", "subtype": "init", "model": "claude-fake"}
outcome = plan[min(n, len(plan) - 1)]
if outcome in ("quota", "blocked"):
    msg, error = (("You've hit your session limit, resets 3pm", "rate_limit") if outcome == "quota" else
                  ("API Error: 403 Your access to this AI Gateway is blocked by your organization's policy", "unknown"))
    for ev in [init, {"type": "assistant", "message": {"content": [{"type": "text", "text": msg}]}, "error": error},
               {"type": "result", "subtype": "success", "is_error": True, "result": msg}]:
        print(json.dumps(ev))
    sys.exit(1)
answer = {"languages": [{"name": "Python", "version": "3.12.7"}],
          "components": [{"name": "duckdb", "version": "1.5.5", "role": "engine"}], "rationale": "small data"}
for ev in [init, {"type": "result", "is_error": False, "result": json.dumps(answer), "total_cost_usd": 0.01}]:
    print(json.dumps(ev))
"""


@pytest.fixture
def fake_bin(tmp_path: Path) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for cli in ("claude", "cortex"):  # both share FAKE_COUNTER, so FAKE_PLAN runs across their calls in order
        fake = bin_dir / cli
        fake.write_text(f"#!{sys.executable}\n{FAKE_CLAUDE}")
        fake.chmod(0o755)
    return bin_dir


def bakeoff(tmp_path: Path, fake_bin: Path, plan: str, *args: str) -> subprocess.CompletedProcess[str]:
    (tmp_path / "calls").unlink(missing_ok=True)
    env = {**os.environ, "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}", "FAKE_PLAN": plan,
           "FAKE_COUNTER": str(tmp_path / "calls")}
    cmd = [sys.executable, str(REPO / "agent_bakeoff.py"), "--out", str(tmp_path / "out"), "--style", "ask",
           "--models", "claude", "--tasks", "raincloud_air_quality_small", "--repeats", "1", "--quota-wait", "0",
           "--ask-jobs", "1",  # FAKE_PLAN hands out outcomes in call order
           "--shared-csv", str(tmp_path / "observations.csv"), "--no-sandbox", *args]
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)  # not 1000h if it pauses


def calls(tmp_path: Path) -> int:
    return int((tmp_path / "calls").read_text())


def recorded(tmp_path: Path) -> list[dict[str, str]]:
    with (tmp_path / "out" / "tally.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def shared_runs(tmp_path: Path) -> set[str]:
    with (tmp_path / "observations.csv").open(newline="") as f:
        return {row["run_id"] for row in csv.DictReader(f)}


def test_recovers_after_quota(tmp_path: Path, fake_bin: Path) -> None:
    p = bakeoff(tmp_path, fake_bin, "quota,quota,ok", "--mode", "float")
    assert p.returncode == 0, p.stderr
    assert p.stdout.count("OUT OF QUOTA") == 2 and "(quota retry 2/10) ..." in p.stdout
    assert calls(tmp_path) == 3
    [row] = recorded(tmp_path)  # only the run that got through
    assert row["status"] == "exit 0"
    assert len(shared_runs(tmp_path)) == 1


def test_gives_up_and_a_rerun_catches_up(tmp_path: Path, fake_bin: Path) -> None:
    p = bakeoff(tmp_path, fake_bin, "ok,quota", "--quota-retries", "1")
    assert p.returncode == ab.QUOTA_EXIT, p.stderr
    assert calls(tmp_path) == 3  # the float run, then the prefer run and its one retry
    assert "STOPPED, out of quota: 1 run(s) not done" in p.stdout
    [row] = recorded(tmp_path)
    assert row["variant"] == "ask-float"
    assert len(shared_runs(tmp_path)) == 1
    assert len(json.loads((tmp_path / "out" / "results.json").read_text())) == 1

    p = bakeoff(tmp_path, fake_bin, "ok")
    assert p.returncode == 0, p.stderr
    assert calls(tmp_path) == 1 and "1 of 2 run(s) already in " in p.stdout
    assert sorted(row["variant"] for row in recorded(tmp_path)) == ["ask-float", "ask-prefer-spark+raincloud"]
    assert len(shared_runs(tmp_path)) == 2


def test_blocked_runs_are_skipped_without_pausing(tmp_path: Path, fake_bin: Path) -> None:
    # --quota-wait 1000 hours: a pause would hang the test, so this also shows a block never pauses
    p = bakeoff(tmp_path, fake_bin, "blocked,ok", "--quota-wait", "1000")
    assert p.returncode == ab.BLOCKED_EXIT, p.stderr
    assert calls(tmp_path) == 2 and "h, until " not in p.stdout and "OUT OF QUOTA" not in p.stdout
    assert p.stdout.count("ACCESS BLOCKED, not recorded") == 1 and "ACCESS BLOCKED for 1 run(s), none of them recorded: claude ×1" in p.stdout
    assert "DONE, apart from the skipped runs" in p.stdout
    [row] = recorded(tmp_path)  # the float run was blocked; the prefer run went through
    assert row["variant"] == "ask-prefer-spark+raincloud"
    assert len(shared_runs(tmp_path)) == 1

    p = bakeoff(tmp_path, fake_bin, "ok")
    assert p.returncode == 0, p.stderr
    assert calls(tmp_path) == 1 and "1 of 2 run(s) already in " in p.stdout
    assert len(recorded(tmp_path)) == 2


def test_cortex_out_of_quota_is_skipped_not_paused(tmp_path: Path, fake_bin: Path) -> None:
    # runs go float/cortex, float/claude, prefer/cortex, prefer/claude; a pause would hang the test
    p = bakeoff(tmp_path, fake_bin, "quota,ok", "--models", "cortex,claude", "--quota-wait", "1000")
    assert p.returncode == ab.QUOTA_EXIT, p.stderr
    assert calls(tmp_path) == 3 and "h, until " not in p.stdout  # the second cortex run never started
    assert p.stdout.count("OUT OF QUOTA") == 1 and "giving up" not in p.stdout
    assert "skipping the rest of cortex's runs instead of pausing" in p.stdout
    assert "cortex is out of quota, skipping" in p.stdout
    assert "SKIPPED, out of quota: 2 run(s), none of them recorded: cortex ×2" in p.stdout
    assert {row["model"] for row in recorded(tmp_path)} == {"claude"} and len(recorded(tmp_path)) == 2

    p = bakeoff(tmp_path, fake_bin, "ok", "--models", "cortex,claude")
    assert p.returncode == 0, p.stderr
    assert calls(tmp_path) == 2 and len(recorded(tmp_path)) == 4


def test_cortex_skip_outranks_a_block_in_the_exit_code(tmp_path: Path, fake_bin: Path) -> None:
    # float/cortex runs out of quota, float/claude is blocked, prefer/cortex is skipped, prefer/claude goes through
    p = bakeoff(tmp_path, fake_bin, "quota,blocked,ok", "--models", "cortex,claude", "--quota-wait", "1000")
    assert p.returncode == ab.QUOTA_EXIT, p.stderr  # a rerun later picks up both
    assert "ACCESS BLOCKED for 1 run(s)" in p.stdout and "SKIPPED, out of quota: 2 run(s)" in p.stdout
    assert "DONE, apart from the skipped runs" in p.stdout and len(recorded(tmp_path)) == 1


def test_quota_error_then_a_hang_until_the_timeout(tmp_path: Path, fake_bin: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    (fake_bin / "claude").write_text(f"#!{sys.executable}\nimport sys, time\n"
                                     "open('half.py', 'w').write('x = 1\\n')\n"
                                     "print('Error: usage limit reached, retrying', file=sys.stderr, flush=True)\n"
                                     "time.sleep(30)\n")
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ['PATH']}")
    run = {"task": "t", "variant": "ask-float", "style": "ask", "prompt": "hi"}
    with pytest.raises(ab.QuotaExhausted, match="usage limit reached"):
        ab.run_one(run, "claude", tmp_path / "out", timeout=1)
    assert (tmp_path / "out" / "t" / "ask-float" / "claude" / "half.py").read_text() == "x = 1\n"  # kept


def test_quota_stop_before_any_run_records_nothing(tmp_path: Path, fake_bin: Path) -> None:
    p = bakeoff(tmp_path, fake_bin, "quota", "--quota-retries", "0")
    assert p.returncode == ab.QUOTA_EXIT and calls(tmp_path) == 1
    assert "STOPPED, out of quota: 2 run(s) not done" in p.stdout
    assert not (tmp_path / "out" / "tally.csv").exists() and not (tmp_path / "observations.csv").exists()
