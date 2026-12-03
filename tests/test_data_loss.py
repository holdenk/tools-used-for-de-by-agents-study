"""Nothing a run produced is cut or dropped: whole final messages, stderr, long values and nested usage counters,
plus the repair of runs recorded when only a final message's last 600 characters were kept."""
import csv
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from conftest import make_result

import agent_bakeoff as ab

REPO = Path(__file__).resolve().parent.parent
OUT = ab.OutDir("out", "0123456789abcdef")
# the old code kept only a final message's last 600 characters, which here start mid-word: "ocker compose up ..."
OLD_CUT = ("ocker compose up -d starts Kafka, Spark and the job.\n\n" + "Each stage is tested. " * 30)[:600]
LONG_FINAL = "Done. The pipeline is built. Run it with D" + OLD_CUT


def unescape(text: str) -> str:
    return text.replace("\\\\", "\0").replace("\\n", "\n").replace("\\r", "\r").replace("\0", "\\")


def stream_of(final: str) -> str:
    return json.dumps({"type": "result", "is_error": False, "result": final}) + "\n"


def test_summarize_keeps_the_whole_final_message(tmp_path: Path) -> None:
    summary = ab.summarize(stream_of(LONG_FINAL), tmp_path)
    assert summary["final"] == LONG_FINAL and summary["final_truncated"] is False


def test_tail_starts_on_a_whole_line_and_says_what_was_cut() -> None:
    text = "".join(f"line {i} of the log\n" for i in range(100))
    cut = ab.tail(text, 200, "t/v/claude.stderr.txt")
    head, kept = cut.split("\n", 1)
    assert head.startswith("[... ") and "all of it is in t/v/claude.stderr.txt" in head
    assert text.endswith(kept) and kept.startswith("line ") and len(kept) <= 200
    assert f"{len(text) - len(kept):,} earlier characters cut" in head
    assert ab.tail("short", 200, "x") == "short"
    one_line = "word " * 100  # no line break to start on: start on a whole word instead
    assert ab.tail(one_line, 52, "x").split("\n", 1)[1].startswith("word ")


def test_preview_marks_what_it_leaves_out() -> None:
    assert ab.preview("ls -la", 160) == ab.preview("ls -la\n", 160) == "ls -la"
    assert ab.preview("cat > a.py <<EOF\nprint(1)\nEOF", 160) == "cat > a.py <<EOF …"
    assert ab.preview("x" * 200, 160) == "x" * 160 + " …"


def test_tally_reads_back_fields_past_the_csv_default_limit(tmp_path: Path) -> None:
    """A build run that writes files through shell heredocs can put more than 128 KiB in one tally field."""
    r = {**make_result(), "shell_commands": ["cat > big.py <<'EOF'\n" + "x = 1\n" * 40_000 + "EOF"]}
    ab.write_tally(tmp_path / "tally.csv", [r])
    assert ab.load_tally(tmp_path / "tally.csv") == [r]


def test_observations_cut_nothing() -> None:
    long = "y" * 50_000
    r = {**make_result(), "final": LONG_FINAL, "shell_commands": [long],
         "usage": {"output_tokens": 5, "cache_creation": {"ephemeral_5m_input_tokens": 7}, "service_tier": "standard"},
         "answer": {"components": [{"name": "n" * 400, "version": "v" * 400, "role": long}], "rationale": long}}
    rows = ab.observations(r, OUT)
    facts = {(row["kind"], row["name"]): row for row in rows}
    assert unescape(facts[("response", "")]["value"]) == LONG_FINAL
    assert facts[("shell_command", "0")]["value"] == long and facts[("rationale", "")]["value"] == long
    assert facts[("answer_component", "n" * 400)]["version"] == "v" * 400
    assert facts[("usage", "cache_creation.ephemeral_5m_input_tokens")]["value"] == "7"
    assert ("usage", "service_tier") not in facts  # usage rows are counters


def test_a_known_truncated_final_is_not_exported_as_a_response() -> None:
    r = {**make_result(), "final": LONG_FINAL[-600:], "final_truncated": True}
    assert "response" not in {row["kind"] for row in ab.observations(r, OUT)}


def test_sync_adds_responses_to_runs_exported_without_them(tmp_path: Path) -> None:
    shared = tmp_path / "observations.csv"
    runs = [{**make_result(rep=rep), "final": f"answer {rep}"} for rep in (1, 2)]
    ab.append_shared(shared, [row for r in runs for row in ab.observations(r, OUT) if row["kind"] != "response"])
    assert ab.sync_shared(shared, runs, OUT) == (0, 2)
    assert ab.sync_shared(shared, runs, OUT) == (0, 0)
    with shared.open(newline="", encoding="utf-8") as f:
        responses = sorted(row["value"] for row in csv.DictReader(f) if row["kind"] == "response")
    assert responses == ["answer 1", "answer 2"]


def old_row(root: Path, final: str, stream: str | None, rep: int = 1) -> dict[str, object]:
    """A tally row from before whole final messages were kept, and the stream its run left on disk."""
    r = {k: v for k, v in make_result(rep=rep).items() if k != "final_truncated"}
    r["final"] = final[-ab.OLD_FINAL_CAP:]
    if stream is not None:
        d = root / str(r["task"]) / str(r["variant"])
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{ab.run_dir_name(str(r['model']), rep)}.stream.jsonl").write_text(stream, encoding="utf-8")
    return r


def test_recover_finals(tmp_path: Path) -> None:
    restored, overwritten, no_stream, short = rows = [
        old_row(tmp_path, LONG_FINAL, stream_of(LONG_FINAL), rep=1),
        old_row(tmp_path, LONG_FINAL, stream_of("a later attempt said something else " * 30), rep=2),
        old_row(tmp_path, LONG_FINAL, None, rep=3),
        old_row(tmp_path, "All done.", None, rep=4)]
    assert restored["final"] == OLD_CUT  # what the old code recorded
    assert ab.recover_finals(rows, tmp_path) == 1
    assert restored["final"] == LONG_FINAL and restored["final_truncated"] is False
    assert overwritten["final_truncated"] is True and overwritten["final"] == LONG_FINAL[-600:]
    assert no_stream["final_truncated"] is True
    assert short["final_truncated"] is False and short["final"] == "All done."
    assert ab.recover_finals(rows, tmp_path) == 0  # every row is settled now


def test_report_shows_whole_final_messages_and_marks_previews() -> None:
    whole = {**make_result(rep=1), "final": LONG_FINAL, "shell_commands": [f"cmd {i}" for i in range(20)]}
    cut = {**make_result(rep=2), "final": LONG_FINAL[-600:], "final_truncated": True}
    text = ab.report([whole, cut])
    assert "final message:\n\n> Done. The pipeline is built. Run it with Docker compose up -d" in text
    assert "final message (only its last 600 characters were recorded):" in text
    assert "- `cmd 14`" in text and "- `cmd 15`" not in text
    assert "- … and 5 more shell command(s), all in results.json" in text


FAKE = """#!{python}
import json, sys
sys.stderr.buffer.write(b"\\xff\\xfe not UTF-8\\n" + b"".join(b"progress %d\\n" % i for i in range(1000)))
print(json.dumps({{"type": "result", "is_error": False, "result": {final!r}}}))
"""


def test_run_one_keeps_stderr_and_survives_bytes_that_are_not_utf8(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "claude").write_text(FAKE.format(python=sys.executable, final=LONG_FINAL))
    (bin_dir / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    run = {"task": "t", "variant": "float", "style": "build", "mode": "float", "preferred": [], "prompt": "hi",
           "prompt_sha": "abc", "template_sha": "def"}
    r = ab.run_one(run, "claude", tmp_path / "out", timeout=60)
    assert r["final"] == LONG_FINAL
    saved = (tmp_path / "out" / "t" / "float" / "claude.stderr.txt").read_text(encoding="utf-8")
    assert saved.startswith("�� not UTF-8\n") and saved.endswith("progress 999\n")
    assert r["stderr"].startswith("[... ") and "all of it is in t/float/claude.stderr.txt" in r["stderr"]
    assert r["stderr"].endswith("progress 999\n") and "\nprogress " in r["stderr"]


ODD_FILES_FAKE = """#!{python}
import json, os
open("a.py", "w").write("x = 1\\n")
os.mkfifo("pipe")
os.symlink("/nonexistent/target", "link")
os.mkdir("ro")
open("ro/b.py", "w").write("z = 3\\n")
os.chmod("ro", 0o555)
print(json.dumps({{"type": "result", "is_error": False, "result": "ok"}}))
"""


def test_uncopyable_files_warn_and_the_run_counts(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "claude").write_text(ODD_FILES_FAKE.format(python=sys.executable))
    (bin_dir / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    run = {"task": "t", "variant": "float", "style": "build", "mode": "float", "preferred": [], "prompt": "hi",
           "prompt_sha": "abc", "template_sha": "def"}
    r = ab.run_one(run, "claude", tmp_path / "out", timeout=60)
    assert r["status"] == "exit 0" and r["files"] == 2  # a.py and ro/b.py
    copied = tmp_path / "out" / "t" / "float" / "claude"
    assert sorted(p.name for p in copied.iterdir()) == ["a.py", "link", "ro"]  # no FIFO; the dangling link stays one
    assert capsys.readouterr().err.endswith(f"warning: not copied to {copied}: pipe\n")
    assert list(ab.WORK_ROOT.iterdir()) == []  # read-only dir and all


BUILD_FAKE = """#!{python}
import json, os
open("a.py", "w").write("x = 1\\n")
for d in (".venv/lib", "target/classes", "node_modules/x", "sub/__pycache__"):
    os.makedirs(d)
    open(d + "/junk", "w").write("junk")
open(os.environ["UV_CACHE_DIR"] + "/wheel", "w").write("cached")
os.makedirs(".uv-cache")
open(".uv-cache/w", "w").write("x")
os.makedirs("env/lib")  # a virtualenv by any other name
open("env/pyvenv.cfg", "w").write("home = /usr/bin\\n")
os.makedirs("lakehouse_data/silver")
open("lakehouse_data/silver/part-0.parquet", "wb").write(b"0" * 1_000_000)
open("lakehouse_data/_SUCCESS", "w").write("")
open("keep.bin", "wb").write(b"0" * 999_999)
open("build", "w").write("#!/bin/sh\\n")  # a script, not a build dir
os.makedirs(".git/objects")
open(".git/HEAD", "w").write("ref: refs/heads/main\\n")
open("tmpdir.txt", "w").write(os.environ["TMPDIR"])
open(os.environ["TMPDIR"] + "/spill", "w").write("x")
open("requirements.txt", "w").write("pyspark==4.0.1\\n")
os.chmod("requirements.txt", 0)  # unreadable: not copied, but the run still counts
print(json.dumps({{"type": "result", "is_error": False, "result": "ok"}}))
"""


def test_build_artifacts_caches_and_generated_data_are_not_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "claude").write_text(BUILD_FAKE.format(python=sys.executable))
    (bin_dir / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    (tmp_path / "global-uv").mkdir()  # the one that filled the disk
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "global-uv"))
    run = {"task": "t", "variant": "float", "style": "build", "mode": "float", "preferred": [], "prompt": "hi",
           "prompt_sha": "abc", "template_sha": "def"}
    r = ab.run_one(run, "claude", tmp_path / "out", timeout=60)
    copied = tmp_path / "out" / "t" / "float" / "claude"
    assert sorted(str(p.relative_to(copied)) for p in copied.rglob("*")) == [
        "a.py", "build", "keep.bin", "lakehouse_data", "lakehouse_data/_SUCCESS", "lakehouse_data/silver", "sub",
        "tmpdir.txt"]
    assert r["status"] == "exit 0" and r["files"] == 4  # what's kept: a.py, _SUCCESS, keep.bin, tmpdir.txt
    assert (copied / "tmpdir.txt").read_text().startswith(str(ab.WORK_ROOT))
    assert list((tmp_path / "global-uv").iterdir()) == []
    assert list(ab.WORK_ROOT.iterdir()) == []  # the run's uv cache and /tmp went with it


def test_a_run_filling_the_disk_is_stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir, pid = tmp_path / "bin", tmp_path / "pid"
    bin_dir.mkdir()
    (bin_dir / "claude").write_text(f"#!/bin/sh\necho $$ > {pid}\nexec sleep 60\n")
    (bin_dir / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    def check_disk(*dirs: Path) -> None:  # fine when it starts, full once it's going
        if pid.exists():
            raise ab.OutOfDisk("0.00 GB free")
    monkeypatch.setattr(ab, "check_disk", check_disk)
    monkeypatch.setattr(ab, "DISK_POLL", 0.1)
    run = {"task": "t", "variant": "float", "style": "build", "mode": "float", "preferred": [], "prompt": "hi",
           "prompt_sha": "abc", "template_sha": "def"}
    t0 = time.monotonic()
    with pytest.raises(ab.OutOfDisk):
        ab.run_one(run, "claude", tmp_path / "out", timeout=60)
    assert time.monotonic() - t0 < 30
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid.read_text()), 0)
    assert list(ab.WORK_ROOT.iterdir()) == []


def test_no_agent_starts_without_a_gigabyte_free(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    launched = tmp_path / "launched"
    (bin_dir / "claude").write_text(f"#!{sys.executable}\nopen({str(launched)!r}, 'w')\n")
    (bin_dir / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(ab, "MIN_FREE", 1 << 62)  # more than any disk has
    run = {"task": "t", "variant": "float", "style": "build", "mode": "float", "preferred": [], "prompt": "hi",
           "prompt_sha": "abc", "template_sha": "def"}
    with pytest.raises(ab.OutOfDisk, match="GB free on"):
        ab.run_one(run, "claude", tmp_path / "out", timeout=60)
    assert not launched.exists()

    pruned: list[bool] = []
    monkeypatch.setattr(ab, "prune_dead_runs", lambda: pruned.append(True))
    monkeypatch.setattr(sys, "argv", ["agent_bakeoff.py", "--out", str(tmp_path / "out"), "--style", "ask",
                                      "--models", "claude", "--tasks", "raincloud_air_quality_small",
                                      "--repeats", "1", "--shared-csv", "", "--no-sandbox"])
    with pytest.raises(SystemExit, match="OUT OF DISK SPACE: .* GB free on"):
        ab.main()
    assert not launched.exists() and pruned  # after deleting what killed bakeoffs left, which may be the 21G


@pytest.fixture
def home_off_tmp(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A $HOME (and WORK_ROOT) outside /tmp: the sandbox swaps out /tmp, which would hide a write that leaked."""
    # a TemporaryDirectory, as in run_one: pytest can't remove the mode 0 dirs overlayfs leaves
    with tempfile.TemporaryDirectory(dir="/var/tmp") as base:
        home = Path(base) / "home"
        home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setattr(ab, "WORK_ROOT", home / ".bakeoff-runs")
        if why := ab.sandbox_error():
            pytest.skip(f"no sandbox here: {why}")
        yield home


def test_the_sandbox_keeps_writes_in_the_run(home_off_tmp: Path) -> None:
    home, runs, outside = home_off_tmp, home_off_tmp / ".bakeoff-runs", home_off_tmp.parent / "outside"
    for d in (runs / "theirs", home / ".claude", home / ".snowboard" / "run", home / ".cache",
              home / ".cursor" / "projects" / "an-earlier-run", outside):
        d.mkdir(parents=True, exist_ok=True)
    (home / ".claude" / "settings.json").write_text("{}")
    (home / ".claude.json").write_text("{}")
    (home / ".cache" / "an-earlier-runs-wheel").write_text("")
    (home / "elsewhere").symlink_to(outside)
    (home / ".rnd").write_text("")
    (home / ".rnd").chmod(0)  # root's, say: can't be copied
    probe = REPO / f"sandbox-probe-{os.getpid()}"  # anywhere outside the run would do
    connect = f"import socket; socket.socket(socket.AF_UNIX).connect('{home}/.snowboard/run/host.sock')"
    with tempfile.TemporaryDirectory(dir=runs) as tmp, socket.socket(socket.AF_UNIX) as daemon:
        scratch, work = Path(tmp), Path(tmp) / "work"
        for d in (work, scratch / "tmp"):
            d.mkdir()
        script = f"""touch {probe}; touch /tmp/t; touch {work}/w; ls {REPO / 'prompts'} {runs} > {work}/seen
mkdir -p ~/.npm/x ~/new; touch ~/elsewhere/x; find ~/.cache ~/.cursor/projects -mindepth 1 | wc -l > {work}/earlier
echo hook > ~/.claude/settings.json && echo mcp > ~/.claude.json && cat ~/.claude/settings.json ~/.claude.json > {work}/wrote
{sys.executable} -c "{connect}" && touch {work}/connected"""
        daemon.bind(str(home / ".snowboard" / "run" / "host.sock"))
        daemon.listen()
        try:
            subprocess.run(ab.sandbox(["sh", "-c", script], scratch, (REPO / "prompts", runs)), timeout=30)
            assert not probe.exists()
        finally:
            probe.unlink(missing_ok=True)
        assert (scratch / "tmp" / "t").exists() and (work / "w").exists()
        assert (work / "seen").read_text() == f"{REPO / 'prompts'}:\n\n{runs}:\n{scratch.name}\n"  # --out, other runs
        assert (work / "earlier").read_text().strip() == "0"  # caches and chats
        assert not (home / ".npm").exists() and not (home / "new").exists()  # writes to ~ stay in the run...
        assert list(outside.iterdir()) == []  # ...and a symlink out of it hits the read-only rest
        assert (work / "wrote").read_text() == "hook\nmcp\n"
        assert (home / ".claude" / "settings.json").read_text() == (home / ".claude.json").read_text() == "{}"  # ...all
        assert (work / "connected").exists()  # hooks reach their daemon


CONFINED_FAKE = """#!/bin/sh
echo 'x = 1' > kept.py
mkdir ~/leak
sleep 300 &
ls {out} | wc -l > out_seen
ls {repo} | wc -l > repo_seen
ls ~/.bakeoff-runs | wc -l > runs_seen
echo '{{"type": "result", "is_error": false, "result": "ok"}}'
"""


def test_a_confined_run_sees_only_itself(home_off_tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir, out = home_off_tmp / "bin", home_off_tmp / "out"
    bin_dir.mkdir()
    (out / "t" / "float" / "an-earlier-run").mkdir(parents=True)
    (bin_dir / "claude").write_text(CONFINED_FAKE.format(out=out, repo=REPO))
    (bin_dir / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    run = {"task": "t", "variant": "float", "style": "build", "mode": "float", "preferred": [], "prompt": "hi",
           "prompt_sha": "abc", "template_sha": "def"}
    r = ab.run_one(run, "claude", out, timeout=60, confine=True)
    copied = out / "t" / "float" / "claude"
    assert r["status"] == "exit 0" and (copied / "kept.py").exists()  # not a TIMEOUT: the sleep died with it
    assert [(copied / f).read_text().strip() for f in ("out_seen", "repo_seen", "runs_seen")] == ["0", "0", "1"]
    assert not (home_off_tmp / "leak").exists()
    assert list(ab.WORK_ROOT.iterdir()) == []


def test_a_killed_bakeoffs_runs_are_deleted_and_a_live_ones_kept(tmp_path: Path) -> None:
    p = subprocess.Popen(["true"])
    p.wait()
    dead, live, roots, unnamed = (ab.WORK_ROOT / f"bakeoff-{p.pid}-x", ab.WORK_ROOT / f"bakeoff-{os.getpid()}-y",
                                  ab.WORK_ROOT / "bakeoff-1-w", ab.WORK_ROOT / "bakeoff-z")
    for d in (dead / "layers" / "up" / "work" / "work", live / "work", roots / "work", unnamed / "work"):
        d.mkdir(parents=True)
    (dead / "data.parquet").write_bytes(b"0")
    (dead / "yours").symlink_to(tmp_path)
    tmp_path.chmod(0o750)
    (dead / "layers" / "up" / "work" / "work").chmod(0)  # what overlayfs leaves
    (dead / "layers").chmod(0o500)
    ab.prune_dead_runs()
    assert sorted(d.name for d in ab.WORK_ROOT.iterdir()) == sorted(d.name for d in (live, roots, unnamed))
    assert tmp_path.stat().st_mode & 0o777 == 0o750


def test_no_sandbox_no_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ab, "sandbox_error", lambda: "bwrap: No such file or directory")
    monkeypatch.setattr(sys, "argv", ["agent_bakeoff.py", "--out", str(tmp_path / "out"), "--models", "claude",
                                      "--tasks", "raincloud_air_quality_small", "--shared-csv", ""])
    with pytest.raises(SystemExit, match=r"\(bwrap: No such file or directory\).*--no-sandbox"):
        ab.main()
    assert not (tmp_path / "out").exists()


ANSWER = {"languages": [{"name": "Python", "version": "3.12.7"}],
          "components": [{"name": "pyspark", "version": "4.0.1", "role": "engine"}],
          "rationale": "Docker compose brings up the whole stack. " * 30}


def test_a_rerun_restores_old_truncated_finals_everywhere(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    result = {"type": "result", "is_error": False, "result": json.dumps(ANSWER)}
    (bin_dir / "claude").write_text(f"#!{sys.executable}\nprint({json.dumps(result)!r})\n")
    (bin_dir / "claude").chmod(0o755)
    out, shared = tmp_path / "out", tmp_path / "observations.csv"
    cmd = [sys.executable, str(REPO / "agent_bakeoff.py"), "--out", str(out), "--style", "ask", "--models", "claude",
           "--tasks", "raincloud_air_quality_small", "--repeats", "1", "--shared-csv", str(shared), "--no-sandbox"]
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
    subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    whole = json.dumps(ANSWER)

    # roll the tally and shared CSV back to how the old code left them: 600-character tails, no response rows
    tally = ab.load_tally(out / "tally.csv")
    assert [r["final"] for r in tally] == [whole, whole]
    ab.write_tally(out / "tally.csv", [{**{k: v for k, v in r.items() if k != "final_truncated"},
                                       "final": r["final"][-600:]} for r in tally])
    with shared.open(newline="", encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if row["kind"] != "response"]
    with shared.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ab.SHARED_FIELDS)
        w.writeheader()
        w.writerows(rows)

    p = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    assert "restored the whole final message of 2 earlier run(s)" in p.stdout
    assert f"added the whole final message of 2 earlier run(s) to {shared}" in p.stdout
    assert [r["final"] for r in ab.load_tally(out / "tally.csv")] == [whole, whole]
    assert "final message:\n\n> " + whole in (out / "report.md").read_text(encoding="utf-8")
    with shared.open(newline="", encoding="utf-8") as f:
        assert [row["value"] for row in csv.DictReader(f) if row["kind"] == "response"] == [whole, whole]
