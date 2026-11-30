"""Engine and Spark-version summary over the shared observations CSV."""
import csv
from pathlib import Path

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


def test_cli_writes_summary_and_graphs(tmp_path: Path) -> None:
    write_obs(tmp_path / "obs.csv", RUNS | {"h": ("prefer-flink", "prefer", "t1", "1", ["Flink"], "")})
    assert ae.main(["--csv", str(tmp_path / "obs.csv"), "--out", str(tmp_path / "out")]) == 0
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [  # prefer: no engine graph; prefer-flink: nothing
        "ask-float.engines.png", "ask-float.spark_versions.png", "float.engines.png", "float.spark_versions.png",
        "prefer-spark.spark_versions.png", "summary.csv"]
    with (tmp_path / "out" / "summary.csv").open(newline="") as f:
        assert next(csv.reader(f)) == list(ae.Row._fields)
