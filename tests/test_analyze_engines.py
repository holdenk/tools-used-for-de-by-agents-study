"""Engine and Spark-version summary over the shared observations CSV."""
import csv
import io
import statistics
import urllib.request
from pathlib import Path

import pytest

import analyze_engines as ae

HEADER = ["run_id", "variant", "mode", "task", "ok", "kind", "name", "version", "value"]
S = "cc_fraud_streaming"


def write_obs(path: Path, runs: dict[str, tuple[str, str, str, str, list[str], str]]) -> None:
    """run_id -> (variant, mode, task, ok, library labels, spark_version), as the bakeoff exports them."""
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for rid, (variant, mode, task, ok, libs, spark) in runs.items():
            w.writerow([rid, variant, mode, task, ok, "run", "spark_version", "", spark])
            w.writerows([rid, variant, mode, task, ok, "library", lib, "", "1"] for lib in libs)


RUNS = {
    "a": ("ask-float", "float", "t1", "1", ["Spark", "DuckDB", "Kafka"], "3.5.3"),
    "b": ("ask-float", "float", "t1", "1", ["Flink"], ""),
    "c": ("ask-float", "float", S, "1", ["Spark Structured Streaming", "managed Spark"], ""),
    "d": ("ask-float", "float", S, "1", ["tests"], ""),
    "e": ("ask-float", "float", "t1", "0", ["Spark"], "4.0.1"),  # not ok: left out
    "f": ("float", "float", "t1", "1", ["Spark"], "4.0.1"),
    "g": ("prefer-spark", "prefer", "t1", "1", ["Spark", "DuckDB"], "3.5.1"),  # told to use Spark: versions only
}


def summary(tmp_path: Path) -> dict[tuple[str, str, str, str], tuple[int, int]]:
    write_obs(tmp_path / "obs.csv", RUNS)
    return {(r.variant, r.task, r.metric, r.value): (r.runs, r.of) for r in ae.summarize(ae.load_runs(tmp_path / "obs.csv"))}


def test_summary(tmp_path: Path) -> None:
    rows = {k: v for k, v in summary(tmp_path).items() if k[1] not in (ae.STREAMING, ae.BATCH)}
    assert rows == {
        ("ask-float", "ALL", "engine", "Spark"): (2, 4),
        ("ask-float", "ALL", "engine", "DuckDB"): (1, 4),
        ("ask-float", "ALL", "engine", "Flink"): (1, 4),
        ("ask-float", "ALL", "engine", ae.NO_ENGINE): (1, 4),
        ("ask-float", "ALL", "spark_line", "3.5"): (1, 2),
        ("ask-float", "ALL", "spark_line", ae.UNPINNED): (1, 2),
        ("ask-float", "ALL", "spark_version", "3.5.3"): (1, 2),
        ("ask-float", "ALL", "spark_version", ae.UNPINNED): (1, 2),
        ("ask-float", "t1", "engine", "Spark"): (1, 2),
        ("ask-float", "t1", "engine", "DuckDB"): (1, 2),
        ("ask-float", "t1", "engine", "Flink"): (1, 2),
        ("ask-float", "t1", "spark_line", "3.5"): (1, 1),
        ("ask-float", "t1", "spark_version", "3.5.3"): (1, 1),
        ("ask-float", S, "engine", "Spark"): (1, 2),
        ("ask-float", S, "engine", ae.NO_ENGINE): (1, 2),
        ("ask-float", S, "spark_line", ae.UNPINNED): (1, 1),
        ("ask-float", S, "spark_version", ae.UNPINNED): (1, 1),
        ("float", "ALL", "engine", "Spark"): (1, 1),
        ("float", "ALL", "spark_line", "4.0"): (1, 1),
        ("float", "ALL", "spark_version", "4.0.1"): (1, 1),
        ("float", "t1", "engine", "Spark"): (1, 1),
        ("float", "t1", "spark_line", "4.0"): (1, 1),
        ("float", "t1", "spark_version", "4.0.1"): (1, 1),
        ("prefer-spark", "ALL", "spark_line", "3.5"): (1, 1),
        ("prefer-spark", "ALL", "spark_version", "3.5.1"): (1, 1),
        ("prefer-spark", "t1", "spark_line", "3.5"): (1, 1),
        ("prefer-spark", "t1", "spark_version", "3.5.1"): (1, 1),
    }


def test_streaming_and_batch_pool_their_tasks(tmp_path: Path) -> None:
    rows = summary(tmp_path)

    def task(name: str) -> dict[tuple[str, str, str], tuple[int, int]]:
        return {(v, m, val): n for (v, t, m, val), n in rows.items() if t == name}

    assert task(ae.STREAMING) == task(S)  # the only streaming task here
    assert task(ae.BATCH) == task("t1")  # the only batch task here


def test_pools_come_first_and_batch_adds_up_its_tasks() -> None:
    runs = [ae.Run("v", "AAA", True, frozenset({"Spark"}), "3.5.3"), ae.Run("v", "b", True, frozenset({"DuckDB"}), None),
            ae.Run("v", S, True, frozenset({"Flink"}), None)]
    rows = ae.summarize(runs)
    assert list(dict.fromkeys(r.task for r in rows)) == [ae.ALL, ae.STREAMING, ae.BATCH, "AAA", "b", S]
    assert {(r.value, r.runs, r.of) for r in rows if r.task == ae.BATCH and r.metric == "engine"} == {
        ("Spark", 1, 2), ("DuckDB", 1, 2)}


def test_version_order() -> None:
    assert sorted(["4.0.1", ae.UNPINNED, "3.5.10", "3.5.3"], key=ae.version_key) == ["3.5.3", "3.5.10", "4.0.1", ae.UNPINNED]


def test_spark_line() -> None:
    assert [ae.spark_line(v) for v in ("3.5.3", "==3.5.*", ">=4.0.1,<5", ae.UNPINNED)] == ["3.5", "3.5", "4.0", ae.UNPINNED]


RELEASES = {"3.5.3": "2024-09-24", "4.3.0": "2026-10-30"}


@pytest.mark.parametrize(("version", "want"), [
    ("3.5.3", ae.RELEASED), ("==3.5.3", ae.RELEASED), ("4.3.0", ae.FUTURE), ("3.5.99", ae.NEVER),
    ("2.1.1", ae.NEVER), (">=3.5,<4", ae.RANGE), ("~=3.5.3", ae.RANGE), ("3.5", ae.RANGE),
])
def test_release(version: str, want: str) -> None:
    assert ae.release(version, "2026-10-01T10:00:00Z", RELEASES) == want


def test_parse_releases() -> None:
    html = ('<a href="spark-0.8.0-incubating/">spark-0.8.0-incubating/</a>   2014-05-26 19:49  -\n'
            '<a href="spark-4.2.0-preview1/">spark-4.2.0-preview1/</a>   2026-01-12 02:12  -\n'
            '<a href="spark-4.3.0/">spark-4.3.0/</a>   2026-10-30 15:42  -\n<a href="KEYS">KEYS</a>  2026-11-01 01:00\n')
    assert ae.parse_releases(html) == {"0.8.0": "2014-05-26", "4.2.0-preview1": "2026-01-12", "4.3.0": "2026-10-30"}


def test_a_refresh_that_finds_nothing_keeps_the_old_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "rel.csv").write_text("version,date\n3.5.3,2024-09-24\n")
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"<html>moved</html>"))
    with pytest.raises(SystemExit):
        ae.main(["--refresh-releases", "--releases", str(tmp_path / "rel.csv"), "--csv", str(tmp_path / "none.csv")])
    assert ae.load_releases(tmp_path / "rel.csv") == {"3.5.3": "2024-09-24"}


def test_impossible_versions_from_the_answer_not_the_recorded_pin(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    head = [*HEADER, "style", "started"]
    rows = [  # an old ask run: the recorded pin was the operator's 2.1.1; the answer says Spark 4.3.0, out after the run
        ["a", "ask-float", "float", "t", "1", "run", "spark_version", "", "2.1.1", "ask", "2026-10-01T00:00:00Z"],
        ["a", "ask-float", "float", "t", "1", "library", "Spark", "", "1", "ask", "2026-10-01T00:00:00Z"],
        ["a", "ask-float", "float", "t", "1", "answer_component", "Kubeflow Spark Operator", "2.1.1", "", "ask",
         "2026-10-01T00:00:00Z"],
        ["a", "ask-float", "float", "t", "1", "answer_component", "Apache Spark", "4.3.0", "", "ask", "2026-10-01T00:00:00Z"],
        ["b", "float", "float", "t", "1", "run", "spark_version", "", "3.5.3", "build", "2026-10-01T00:00:00Z"],
        ["b", "float", "float", "t", "1", "library", "Spark", "", "1", "build", "2026-10-01T00:00:00Z"],
    ]
    with (tmp_path / "obs.csv").open("w", newline="") as f:
        csv.writer(f).writerows([head, *rows])
    with (tmp_path / "rel.csv").open("w", newline="") as f:
        csv.writer(f).writerows([("version", "date"), *RELEASES.items()])
    assert [r.spark for r in ae.load_runs(tmp_path / "obs.csv")] == ["4.3.0", "3.5.3"]
    assert ae.main(["--csv", str(tmp_path / "obs.csv"), "--out", str(tmp_path / "out"),
                    "--releases", str(tmp_path / "rel.csv")]) == 0
    out = capsys.readouterr().out
    assert "impossible Spark versions, ask-float: 0 never released, 1 not yet released when the run started, of 1" in out
    assert "impossible Spark versions, float: 0 never released, 0 not yet released when the run started, of 1" in out
    assert out.count("impossible Spark versions") == 2  # not the .matched- copies
    with (tmp_path / "out" / "summary.csv").open(newline="") as f:
        assert {(r["variant"], r["value"]) for r in csv.DictReader(f) if r["metric"] == "spark_release"
                and r["task"] == ae.ALL and ".matched-" not in r["variant"]} == {
            ("ask-float", ae.FUTURE), ("float", ae.RELEASED)}


def run(variant: str, model: str, libs: set[str], spark: str | None = None, task: str = "t") -> ae.Run:
    engines = frozenset({ae.ENGINES[lib] for lib in libs if lib in ae.ENGINES} or {ae.NO_ENGINE})
    return ae.Run(variant, task, True, engines, spark, model, "ask" if variant.startswith("ask-") else "build",
                  frozenset(libs))


PAIRED = [
    run("ask-float", "m1", {"Spark", "Kafka"}, "3.5.3"), run("ask-float", "m1", {"Flink", "Kafka"}),
    run("float", "m1", {"Spark", "Kafka", "pyarrow"}, "3.5.1"),
    run("ask-float", "m2", {"Spark"}, "4.0.1"), run("float", "m2", {"Spark"}, "4.0.1"),
    run("ask-float", "m3", {"Spark"}, "4.0.1"),  # no build run: left out
]


def test_similarity_pairs_ask_and_build_runs_of_the_same_model() -> None:
    sims = {(s.task, s.model): s for s in ae.similarity(ae.matched(PAIRED))}
    assert list(sims) == [(ae.ALL, ae.ALL), ("t", ae.ALL), ("t", "m1"), ("t", "m2")]
    m1 = sims["t", "m1"]  # pairs: (Spark+Kafka, Spark+Kafka+pyarrow) and (Flink+Kafka, the same build)
    assert (m1.ask_runs, m1.build_runs, m1.same_engines, m1.libs_jaccard) == (2, 1, 0.5, round((2 / 3 + 1 / 4) / 2, 4))
    assert (m1.spark_pairs, m1.same_spark_version, m1.same_spark_line, m1.spark_line_r) == (1, 0.0, 1.0, None)
    assert m1.libs_r is None  # one model's shares are all 0 or 1
    t = sims["t", ae.ALL]
    assert (t.same_engines, t.libs_jaccard) == (round(2 / 3, 4), round((2 / 3 + 1 / 4 + 1) / 3, 4))
    assert (t.spark_pairs, t.same_spark_version, t.same_spark_line) == (2, 0.5, 1.0)
    assert t.spark_line_r == 1.0  # m1 on 3.5 both ways, m2 on 4.0
    # Spark, Kafka, Flink, pyarrow: in 2/3, 2/3, 1/3 and none of the ask runs; all, half, none and half of the build
    assert t.libs_r == round(statistics.correlation([2 / 3, 2 / 3, 1 / 3, 0], [1, 0.5, 0, 0.5]), 4)
    assert sims[ae.ALL, ae.ALL][3:] == t[3:]  # one task


def test_prefer_mode_engines_dont_count() -> None:
    told = [r._replace(variant=r.variant.replace("float", "prefer-spark"), floating=False) for r in PAIRED]
    assert {s.same_engines for s in ae.similarity(ae.matched(told))} == {None}


def test_r_needs_two_points_with_spread() -> None:
    assert ae.pearson([(1.0, 2.0)]) is None and ae.pearson([(1.0, 2.0), (1.0, 3.0)]) is None
    assert ae.pearson([(1.0, 2.0), (2.0, 4.0)]) == 1.0


def test_cli_compares_ask_and_build(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with (tmp_path / "obs.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([*HEADER, "model", "style"])
        for i, r in enumerate(PAIRED):
            w.writerow([i, r.variant, "float", r.task, "1", "run", "spark_version", "", r.spark or "", r.model, r.style])
            w.writerows([i, r.variant, "float", r.task, "1", "library", lib, "", "1", r.model, r.style] for lib in r.libs)
    assert ae.main(["--csv", str(tmp_path / "obs.csv"), "--out", str(tmp_path / "out")]) == 0
    assert "ask vs build, float: 2 model(s), 2 build / 3 ask runs: same engines 67%" in capsys.readouterr().out
    with (tmp_path / "out" / "ask_vs_build.csv").open(newline="") as f:
        assert [(r["task"], r["model"]) for r in csv.DictReader(f)] == [
            (ae.ALL, ae.ALL), ("t", ae.ALL), ("t", "m1"), ("t", "m2")]
    assert {"float.matched-ask.engines.png", "float.matched-build.engines.png", "float.matched-ask.spark_versions.png",
            "float.matched-build.spark_versions.png"} <= {p.name for p in (tmp_path / "out").iterdir()}


def test_cli_writes_summary_and_graphs(tmp_path: Path) -> None:
    write_obs(tmp_path / "obs.csv", RUNS | {"h": ("prefer-flink", "prefer", "t1", "1", ["Flink"], "")})
    assert ae.main(["--csv", str(tmp_path / "obs.csv"), "--out", str(tmp_path / "out")]) == 0
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [  # prefer: no engine graph; prefer-flink: nothing
        "ask-float.engines.png", "ask-float.spark_versions.png", "float.engines.png", "float.spark_versions.png",
        "prefer-spark.spark_versions.png", "summary.csv"]
    with (tmp_path / "out" / "summary.csv").open(newline="") as f:
        assert next(csv.reader(f)) == list(ae.Row._fields)
