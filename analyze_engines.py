#!/usr/bin/env python3
"""Which compute engine each task picked, and which Spark version: python3 analyze_engines.py [--csv F] [--out D]

Reads the shared observations CSV and writes <out>/summary.csv, plus per variant <out>/<variant>.engines.png
and <out>/<variant>.spark_versions.png. Only ok runs count. Engine shares are float mode only: in prefer mode
we told the agent which engine to use. A run can use several engines (Spark + DuckDB), so a task's engine
shares can add up to more than 100%.
"""
import argparse
import csv
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import NamedTuple

from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from agent_bakeoff import SHARED_CSV

csv.field_size_limit(2**31 - 1)  # the shared CSV keeps whole responses

# compute-engine labels from LIBS in agent_bakeoff.py, folded into the engine they mean
ENGINES = {"Spark Structured Streaming": "Spark", "managed Spark": "Spark"} | {e: e for e in (
    "Spark", "Flink", "Beam", "Ray", "Dask", "DuckDB", "polars", "pandas", "Trino/Presto", "Snowflake", "BigQuery",
    "Kafka Streams", "ksqlDB", "RisingWave", "Bytewax", "Faust", "Quix Streams")}
NO_ENGINE = "no engine"
UNPINNED = "unpinned"
# tasks whose prompt asks for a streaming job (pet_video_dual_classification: streaming plus batch);
# cdc_scd2_dimension may read Kafka but asks for atomic batches
STREAMING_TASKS = {"cc_fraud_streaming", "agent_classification_streaming", "pet_video_dual_classification"}
ALL, STREAMING, BATCH = POOLS = ("ALL", "STREAMING", "BATCH")  # pooled tasks, listed before the real ones


class Run(NamedTuple):
    variant: str
    task: str
    floating: bool  # float mode: the agent picked its own engine
    engines: frozenset[str]
    spark: str | None  # version, UNPINNED, or None when the run didn't use Spark


class Row(NamedTuple):
    variant: str
    task: str
    metric: str  # engine (float mode only) | spark_line (major.minor) | spark_version
    value: str
    runs: int
    of: int  # engine: float runs in the group; spark_*: runs in the group that used Spark
    share: float


def load_runs(path: Path) -> list[Run]:
    meta: dict[str, tuple[str, str, bool]] = {}
    engines: defaultdict[str, set[str]] = defaultdict(set)
    spark: dict[str, str] = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["ok"] != "1":
                continue
            meta[r["run_id"]] = (r["variant"], r["task"], r["mode"] == "float")
            if r["kind"] == "library" and r["name"] in ENGINES:
                engines[r["run_id"]].add(ENGINES[r["name"]])
            elif r["kind"] == "run" and r["name"] == "spark_version":
                spark[r["run_id"]] = r["value"]
    return [Run(variant, task, floating, frozenset(engines[rid] or {NO_ENGINE}),
                (spark.get(rid) or UNPINNED) if "Spark" in engines[rid] else None)
            for rid, (variant, task, floating) in meta.items()]


def spark_line(version: str) -> str:
    """'3.5.3' -> '3.5'; a pinned spec ('==3.5.*', '>=3.5.1,<4') goes to the first line it names."""
    m = re.search(r"\d+\.\d+", version)
    return m.group() if m else version


def version_key(version: str) -> tuple[bool, tuple[int, ...], str]:
    return version == UNPINNED, tuple(int(n) for n in re.findall(r"\d+", version)), version


def summarize(runs: Iterable[Run]) -> list[Row]:
    groups: defaultdict[tuple[str, str], list[Run]] = defaultdict(list)
    for run in runs:
        for task in (run.task, ALL, STREAMING if run.task in STREAMING_TASKS else BATCH):
            groups[run.variant, task].append(run)
    rows = []
    order = {pool: i for i, pool in enumerate(POOLS)}
    for (variant, task), group in sorted(groups.items(), key=lambda kv: (kv[0][0], order.get(kv[0][1], len(POOLS)), kv[0][1])):
        spark = [r.spark for r in group if r.spark]
        floating = [r for r in group if r.floating]
        for metric, values, total in (("engine", [e for r in floating for e in r.engines], len(floating)),
                                      ("spark_line", [spark_line(v) for v in spark], len(spark)),
                                      ("spark_version", spark, len(spark))):
            for value, n in sorted(Counter(values).items(), key=lambda kv: (-kv[1], kv[0])):
                rows.append(Row(variant, task, metric, value, n, total, round(n / total, 4)))
    return rows


def task_labels(rows: Sequence[Row]) -> tuple[list[str], list[str]]:
    """Tasks in order (pools first) and their axis labels with run counts."""
    of = {r.task: r.of for r in rows}
    return list(of), [f"{t} (n={n})" for t, n in of.items()]


def plot_engines(rows: Sequence[Row], variant: str, path: Path) -> None:
    mine = [r for r in rows if r.variant == variant and r.metric == "engine"]
    if not mine:
        return
    tasks, labels = task_labels(mine)
    engines = [r.value for r in mine if r.task == ALL]  # most-used first
    share = {(r.task, r.value): r.share for r in mine}
    grid = [[share.get((t, e), 0.0) for e in engines] for t in tasks]
    fig = Figure(figsize=(3 + 0.8 * len(engines), 1.5 + 0.4 * len(tasks)), layout="constrained")
    ax = fig.subplots()
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(engines)), engines, rotation=45, ha="right")
    ax.set_yticks(range(len(tasks)), labels)
    for i, cells in enumerate(grid):
        for j, s in enumerate(cells):
            if s:
                ax.text(j, i, f"{s:.0%}" if s >= 0.005 else "<1%", ha="center", va="center", fontsize=8, color="white" if s > 0.6 else "black")
    ax.axhline(sum(t in POOLS for t in tasks) - 0.5, color="black", linewidth=1)
    ax.set_title(f"{variant}: share of runs using each engine")
    fig.savefig(path, dpi=150)


def plot_spark(rows: Sequence[Row], variant: str, path: Path) -> None:
    lines = [r for r in rows if r.variant == variant and r.metric == "spark_line"]
    if not lines:
        return
    tasks, labels = task_labels(lines)
    share = {(r.task, r.value): r.share for r in lines}
    fig = Figure(figsize=(16, 1.5 + 0.45 * len(tasks)), layout="constrained")
    by_task, overall = fig.subplots(1, 2, width_ratios=[3, 2])
    left = [0.0] * len(tasks)
    for k, line in enumerate(sorted({r.value for r in lines}, key=version_key)):
        widths = [share.get((t, line), 0.0) for t in tasks]
        by_task.barh(labels, widths, left=left, label=line,
                     # tab20 comes in light/dark pairs: walk the darks first so neighbouring lines differ in hue
                     color="lightgrey" if line == UNPINNED else colormaps["tab20"]((2 * k + k // 10) % 20))
        left = [a + b for a, b in zip(left, widths, strict=True)]
    by_task.invert_yaxis()
    by_task.axhline(sum(t in POOLS for t in tasks) - 0.5, color="black", linewidth=1)
    by_task.xaxis.set_major_formatter(PercentFormatter(1.0))
    by_task.legend(title="Spark", loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    by_task.set_title(f"{variant}: Spark line, among runs using Spark")
    versions = sorted((r for r in rows if r.variant == variant and r.metric == "spark_version" and r.task == ALL),
                      key=lambda r: version_key(r.value))
    overall.barh([r.value for r in versions], [r.runs for r in versions])
    overall.invert_yaxis()
    overall.tick_params(axis="y", labelsize=7)
    overall.set_xlabel("runs")
    overall.set_title(f"exact Spark version, all tasks (n={sum(r.runs for r in versions)})")
    fig.savefig(path, dpi=150)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--csv", type=Path, default=Path(SHARED_CSV), help="shared observations CSV (default %(default)s)")
    p.add_argument("--out", type=Path, default=Path("analysis"), help="output dir (default %(default)s)")
    args = p.parse_args(argv)
    rows = summarize(load_runs(args.csv))
    if not rows:
        p.error(f"no ok float runs or Spark runs in {args.csv}")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "summary.csv").open("w", newline="") as f:
        csv.writer(f).writerows([Row._fields, *rows])
    for variant in sorted({r.variant for r in rows}):  # variant names are already filename-safe
        plot_engines(rows, variant, args.out / f"{variant}.engines.png")
        plot_spark(rows, variant, args.out / f"{variant}.spark_versions.png")
    print(f"wrote {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
