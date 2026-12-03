"""End to end through the CLI, with a fake `claude` on PATH standing in for a real agent."""
import contextlib
import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
FAKE_CLAUDE = """#!{python}
import json
answer = {{"languages": [{{"name": "Python", "version": "3.12.7"}}],
          "components": [{{"name": "pyspark", "version": "4.0.1", "role": "engine"}},
                         {{"name": "raincloud", "version": "v0.3.2", "role": "data"}}],
          "rationale": "Small data;\\nline two."}}
for ev in [{{"type": "system", "subtype": "init", "model": "claude-fake"}},
           {{"type": "result", "is_error": False, "result": json.dumps(answer), "total_cost_usd": 0.01}}]:
    print(json.dumps(ev))
"""


@pytest.fixture
def fake_path(tmp_path: Path) -> str:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "claude"
    fake.write_text(FAKE_CLAUDE.format(python=sys.executable))
    fake.chmod(0o755)
    return f"{bin_dir}{os.pathsep}{os.environ['PATH']}"


def bakeoff(tmp_path: Path, path: str, *args: str) -> str:
    cmd = [sys.executable, str(REPO / "agent_bakeoff.py"), "--out", str(tmp_path / "out"), "--style", "ask",
           "--models", "claude", "--tasks", "raincloud_air_quality_small",
           "--shared-csv", str(tmp_path / "observations.csv"), "--no-sandbox", *args]
    p = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PATH": path}, check=True, timeout=60)
    return p.stdout


def test_repeats_resume_and_shared_csv(tmp_path: Path, fake_path: str) -> None:
    bakeoff(tmp_path, fake_path, "--repeats", "2")
    assert "4 of 4 run(s) already in " in bakeoff(tmp_path, fake_path, "--repeats", "2")
    out = bakeoff(tmp_path, fake_path)  # the default, 3, adds only the third repeat
    assert "4 of 6 run(s) already in " in out and out.count(" ...") == 2

    runs = json.loads((tmp_path / "out" / "results.json").read_text())
    assert sorted((r["variant"], r["rep"]) for r in runs) == sorted(
        (v, rep) for v in ("ask-float", "ask-prefer-spark+raincloud") for rep in (1, 2, 3))
    assert all(r["served_model"] == "claude-fake" and r["libraries"] == ["Raincloud", "Spark"] for r in runs)
    [rep3] = [r for r in runs if r["variant"] == "ask-float" and r["rep"] == 3]
    saved = tmp_path / "out" / "raincloud_air_quality_small" / "ask-float" / "claude.rep3.prompt.txt"
    assert saved.read_text() == rep3["prompt"]

    with (tmp_path / "observations.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len({row["run_id"] for row in rows}) == 6
    marker = (tmp_path / "out" / ".bakeoff-id").read_text().strip()
    assert {(row["out"], row["out_id"]) for row in rows} == {("out", marker)}
    prompts = [row for row in rows if row["kind"] == "prompt"]
    assert len(prompts) == 6 and all(row["name"] == row["prompt_sha"] for row in prompts)
    assert "## Convergence" in (tmp_path / "out" / "report.md").read_text()


# Notes its cwd, writes a file there, and finishes only once all three runs are going at once; else exit 3.
FAKE_BUILDER = """#!{python}
import json, os, sys, time
where = os.environ["FAKE_WHERE"]
with open(where, "a") as f:
    f.write(os.getcwd() + "\\n")
open("built_in.txt", "w").write(os.getcwd())
for _ in range(1000):
    if len(open(where).read().splitlines()) == 3:
        break
    time.sleep(0.01)
else:
    sys.exit(3)
print(json.dumps({{"type": "result", "is_error": False, "result": "built it"}}))
"""


def test_build_runs_go_in_parallel_each_in_its_own_temp_dir(tmp_path: Path) -> None:
    bin_dir, out, where = tmp_path / "bin", tmp_path / "out", tmp_path / "where"
    bin_dir.mkdir()
    (bin_dir / "claude").write_text(FAKE_BUILDER.format(python=sys.executable))
    (bin_dir / "claude").chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "FAKE_WHERE": str(where)}
    p = subprocess.run([sys.executable, str(REPO / "agent_bakeoff.py"), "--out", str(out), "--style", "build",
                        "--mode", "float", "--models", "claude", "--tasks", "raincloud_air_quality_small",
                        "--repeats", "3", "--ask-jobs", "1", "--build-jobs", "3", "--shared-csv", "", "--no-sandbox"],
                       capture_output=True, text=True, env=env, timeout=60)
    assert p.returncode == 0, p.stderr
    cwds = [Path(line) for line in where.read_text().splitlines()]
    assert len(set(cwds)) == 3  # a temp dir each, not under --out
    assert {cwd.parent.parent for cwd in cwds} == {(tmp_path / "home" / ".bakeoff-runs").resolve()}
    assert not any(cwd.exists() for cwd in cwds)
    runs, names = out / "raincloud_air_quality_small" / "float", ("claude", "claude.rep2", "claude.rep3")
    assert {(runs / name / "built_in.txt").read_text() for name in names} == {str(cwd) for cwd in cwds}
    assert {(runs / name).stat().st_mode & 0o777 for name in names} == {0o755}
    results = json.loads((out / "results.json").read_text())
    assert [r["status"] for r in results] == ["exit 0"] * 3  # all three met, so they ran at once
    assert all(r["files"] == 1 for r in results)  # summarized the copy in --out


FAKE_HANG = """#!{python}
import os, subprocess, sys, time
mcp = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])  # holds our stdout open, like MCP
for pid in (mcp.pid, os.getpid()):
    open(os.path.join(os.environ["FAKE_PIDS"], str(pid)), "w").close()
time.sleep(60)
"""


def test_a_kill_stops_the_agents_going(tmp_path: Path) -> None:
    bin_dir, pids, tmp = tmp_path / "bin", tmp_path / "pids", tmp_path / "tmp"
    for d in (bin_dir, pids, tmp):
        d.mkdir()
    (bin_dir / "claude").write_text(FAKE_HANG.format(python=sys.executable))
    (bin_dir / "claude").chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "FAKE_PIDS": str(pids),
           "TMPDIR": str(tmp)}
    p = subprocess.Popen([sys.executable, str(REPO / "agent_bakeoff.py"), "--out", str(tmp_path / "out"),
                          "--style", "ask", "--models", "claude", "--tasks", "raincloud_air_quality_small",
                          "--repeats", "1", "--shared-csv", "", "--no-sandbox"], env=env,
                         stdout=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 20
        while len(list(pids.iterdir())) < 4 and time.monotonic() < deadline:  # float and prefer, both going
            time.sleep(0.05)
        assert len(list(pids.iterdir())) == 4, "the agents never started"
        p.terminate()
        assert p.wait(10) == 128 + signal.SIGTERM
        for pid in pids.iterdir():  # an unreaped zombie (no init in a container) is dead enough
            state = subprocess.run(["ps", "-o", "stat=", "-p", pid.name], capture_output=True, text=True).stdout.strip()
            assert not state or state.startswith("Z"), f"{pid.name} still running: {state}"
        assert not list(tmp.glob("tmp*"))  # the agents' temp dirs
    finally:  # a failure mustn't leave them sleeping for a minute
        p.kill()
        for pid in pids.iterdir():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pid.name), signal.SIGKILL)


def test_a_model_given_twice_runs_once(tmp_path: Path, fake_path: str) -> None:
    out = bakeoff(tmp_path, fake_path, "--models", "claude,claude", "--repeats", "1", "--mode", "float")
    assert out.count(" ...") == 1


@pytest.mark.parametrize("flag", ["--ask-jobs", "--build-jobs"])
def test_jobs_must_be_positive(flag: str) -> None:
    p = subprocess.run([sys.executable, str(REPO / "agent_bakeoff.py"), "--dry-run", "--models", "claude", flag, "0"],
                       capture_output=True, text=True)
    assert p.returncode != 0 and "--ask-jobs and --build-jobs must be at least 1" in p.stderr


def test_dry_run_and_print_prompts() -> None:
    script = str(REPO / "agent_bakeoff.py")
    dry = subprocess.run([sys.executable, script, "--dry-run", "--models", "claude", "--shared-csv", ""],
                         capture_output=True, text=True, check=True).stdout.splitlines()
    tasks = len(list((REPO / "prompts").glob("*.md")))
    assert len(dry) == tasks * 2 * 3  # float + prefer, 3 repeats by default
    shown = subprocess.run([sys.executable, script, "--print-prompts", "--style", "ask", "--mode", "prefer"],
                           capture_output=True, text=True, check=True).stdout
    assert shown.count("===== ") == tasks and "Tooling: use Spark" in shown


def test_compare_runs(tmp_path: Path) -> None:
    def result(rep: int, libs: list[str]) -> dict[str, object]:
        return {"task": "t", "variant": "float", "model": "m", "rep": rep, "preferred": [], "libraries": libs,
                "languages": {"Python": 1}, "spark_version": None, "tool_versions": {}}
    for name, libs in (("a", ["DuckDB"]), ("b", ["DuckDB", "Kafka"])):
        (tmp_path / name).mkdir()
        (tmp_path / name / "results.json").write_text(json.dumps([result(1, ["DuckDB"]), result(2, libs)]))
    out = subprocess.run([sys.executable, "-I", str(REPO / "compare_runs.py"), str(tmp_path / "a"), str(tmp_path / "b")],
                         capture_output=True, text=True, check=True).stdout
    assert "| t | float | m | 2 | Python | Python | no Spark | no Spark | - | Kafka |" in out
    assert "identical: 1; different: 1" in out
