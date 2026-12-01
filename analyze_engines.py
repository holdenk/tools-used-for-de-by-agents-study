#!/usr/bin/env python3
"""Which compute engine each task picked, and which Spark version: python3 analyze_engines.py [--csv F] [--out D]

Reads the shared observations CSV and writes <out>/summary.csv, plus per variant <out>/<variant>.engines.png
and <out>/<variant>.spark_versions.png, and <out>/ask_vs_build.csv for the models with runs in both styles
(graphed per style as <variant>.matched-ask / .matched-build). summary.csv's spark_release rows check each exact
Spark pin against data/spark_releases.csv: released, not yet released when the run started, or never. Only ok runs count. Engine shares are float mode only: in prefer mode
we told the agent which engine to use. A run can use several engines (Spark + DuckDB), so a task's engine
shares can add up to more than 100%.
"""
import argparse
import csv
import re
import statistics
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import NamedTuple

from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from agent_bakeoff import SHARED_CSV, inspect_answer, jaccard

csv.field_size_limit(2**31 - 1)  # the shared CSV keeps whole responses

RELEASES = Path(__file__).parent / "data" / "spark_releases.csv"
ARCHIVE = "https://archive.apache.org/dist/spark/"  # dates are when a release landed there, close enough since 1.0
RELEASED, FUTURE, NEVER, RANGE = "released", "not yet released", "never released", "range"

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
    model: str = ""
    style: str = ""  # ask | build
    libs: frozenset[str] = frozenset()  # every library label, engines or not
    started: str = ""  # ISO timestamp


class Similarity(NamedTuple):
    """How alike ask and build runs are, for the same task, variant (less its ask- prefix) and model."""
    task: str  # or ALL
    variant: str
    model: str  # or ALL
    ask_runs: int
    build_runs: int
    same_engines: float | None  # share of (ask run, build run) pairs that picked the same engines; float mode only
    libs_jaccard: float | None  # mean Jaccard similarity of those pairs' library sets
    libs_r: float | None  # pooled rows: Pearson r, over libraries, of the share of ask runs using each vs of build
    spark_pairs: int  # pairs where both pinned a Spark version
    same_spark_version: float | None
    same_spark_line: float | None
    spark_line_r: float | None  # Pearson r of the mean Spark line rank, ask vs build, over (task, model)


class Row(NamedTuple):
    variant: str
    task: str
    metric: str  # engine (float mode only) | spark_line (major.minor) | spark_version | spark_release
    value: str
    runs: int
    of: int  # engine: float runs in the group; spark_line/_version: runs that used Spark; spark_release: that pinned it
    share: float


def load_runs(path: Path) -> list[Run]:
    meta: dict[str, tuple[str, str, bool, str, str, str]] = {}
    libs: defaultdict[str, set[str]] = defaultdict(set)
    spark: dict[str, str] = {}
    comps: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["ok"] != "1":
                continue
            meta[r["run_id"]] = (r["variant"], r["task"], r["mode"] == "float", r.get("model", ""), r.get("style", ""),
                                 r.get("started", ""))
            if r["kind"] == "library":
                libs[r["run_id"]].add(r["name"])
            elif r["kind"] == "run" and r["name"] == "spark_version":
                spark[r["run_id"]] = r["value"]
            elif r["kind"] == "answer_component":
                comps[r["run_id"]].append({"name": r["name"], "version": r["version"]})
    # ask runs recorded before the Spark-version fix have an add-on's version (Kubeflow Spark Operator 2.1.1)
    spark |= {rid: inspect_answer({"components": cs})[2].get("Spark") or "" for rid, cs in comps.items()}
    runs = []
    for rid, (variant, task, floating, model, style, started) in meta.items():
        engines = {ENGINES[lib] for lib in libs[rid] if lib in ENGINES}
        runs.append(Run(variant, task, floating, frozenset(engines or {NO_ENGINE}),
                        (spark.get(rid) or UNPINNED) if "Spark" in engines else None, model, style,
                        frozenset(libs[rid]), started))
    return runs


def parse_releases(html: str) -> dict[str, str]:
    """The archive's directory listing -> {version: YYYY-MM-DD}."""
    return {m[1]: m[2] for m in re.finditer(r'href="spark-(\d[^"/]*?)(?:-incubating)?/".*?(\d{4}-\d\d-\d\d)', html)}


def load_releases(path: Path) -> dict[str, str]:
    with path.open(newline="") as f:
        return {r["version"]: r["date"] for r in csv.DictReader(f)}


def release(version: str, started: str, releases: dict[str, str]) -> str:
    """Whether a pinned version was a real Spark release when the run started. Only exact versions count."""
    m = re.fullmatch(r"=*v?(\d+\.\d+\.\d+(?:-preview\d*)?)", version)
    if not m:
        return RANGE
    date = releases.get(m[1])
    if date is None:
        return NEVER
    return FUTURE if started and date > started[:10] else RELEASED


def spark_line(version: str) -> str:
    """'3.5.3' -> '3.5'; a pinned spec ('==3.5.*', '>=3.5.1,<4') goes to the first line it names."""
    m = re.search(r"\d+\.\d+", version)
    return m.group() if m else version


def version_key(version: str) -> tuple[bool, tuple[int, ...], str]:
    return version == UNPINNED, tuple(int(n) for n in re.findall(r"\d+", version)), version


def summarize(runs: Iterable[Run], releases: dict[str, str] | None = None) -> list[Row]:
    groups: defaultdict[tuple[str, str], list[Run]] = defaultdict(list)
    for run in runs:
        for task in (run.task, ALL, STREAMING if run.task in STREAMING_TASKS else BATCH):
            groups[run.variant, task].append(run)
    rows = []
    order = {pool: i for i, pool in enumerate(POOLS)}
    for (variant, task), group in sorted(groups.items(), key=lambda kv: (kv[0][0], order.get(kv[0][1], len(POOLS)), kv[0][1])):
        spark = [r.spark for r in group if r.spark]
        floating = [r for r in group if r.floating]
        pinned = [] if releases is None else [release(v, r.started, releases) for r in group if (v := pin(r))]
        for metric, values, total in (("engine", [e for r in floating for e in r.engines], len(floating)),
                                      ("spark_line", [spark_line(v) for v in spark], len(spark)),
                                      ("spark_version", spark, len(spark)),
                                      ("spark_release", pinned, len(pinned))):
            for value, n in sorted(Counter(values).items(), key=lambda kv: (-kv[1], kv[0])):
                rows.append(Row(variant, task, metric, value, n, total, round(n / total, 4)))
    return rows


Styles = dict[str, list[Run]]  # ask | build -> runs


def matched(runs: Iterable[Run]) -> dict[tuple[str, str, str], Styles]:
    """(task, variant less ask-, model) -> its ask and build runs, where it has both."""
    groups: defaultdict[tuple[str, str, str], Styles] = defaultdict(lambda: {"ask": [], "build": []})
    for r in runs:
        if r.style in ("ask", "build"):
            groups[r.task, r.variant.removeprefix("ask-"), r.model][r.style].append(r)
    return {k: g for k, g in groups.items() if g["ask"] and g["build"]}


def mean(xs: Sequence[float]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def pearson(points: Sequence[tuple[float, ...]]) -> float | None:
    """None under 2 points or with no spread, where r means nothing."""
    try:
        return round(statistics.correlation(*zip(*points, strict=True)), 4) if len(points) > 1 else None
    except statistics.StatisticsError:
        return None


def pin(run: Run) -> str | None:
    return run.spark if run.spark != UNPINNED else None


def similar(task: str, variant: str, model: str, groups: Sequence[Styles]) -> Similarity:
    pairs = [(a, b) for g in groups for a in g["ask"] for b in g["build"]]
    pinned = [(va, vb) for a, b in pairs if (va := pin(a)) and (vb := pin(b))]
    styles = {s: [r for g in groups for r in g[s]] for s in ("ask", "build")}
    # one model's handful of runs makes every share 0 or 1, and r on those is noise
    libs = [] if model != ALL else [tuple(sum(lib in r.libs for r in rs) / len(rs) for rs in styles.values())
                                    for lib in frozenset().union(*(r.libs for rs in styles.values() for r in rs))]
    # lines by rank, so 3.5 -> 4.0 is one step, like 4.0 -> 4.1
    seen = sorted({spark_line(v) for rs in styles.values() for r in rs if (v := pin(r))}, key=version_key)
    rank = {line: i for i, line in enumerate(seen)}
    lines = []
    for g in groups:
        ask, build = ([rank[spark_line(v)] for r in g[s] if (v := pin(r))] for s in ("ask", "build"))
        if ask and build:
            lines.append((sum(ask) / len(ask), sum(build) / len(build)))
    return Similarity(
        task, variant, model, len(styles["ask"]), len(styles["build"]),
        mean([a.engines == b.engines for a, b in pairs if a.floating]),
        mean([jaccard(a.libs, b.libs) for a, b in pairs]), pearson(libs),
        len(pinned), mean([a == b for a, b in pinned]), mean([spark_line(a) == spark_line(b) for a, b in pinned]),
        pearson(lines))


def similarity(pairs: dict[tuple[str, str, str], Styles]) -> list[Similarity]:
    """Per model, per task (model ALL), and over every task (task and model ALL), for each variant."""
    pools: defaultdict[tuple[str, str, str], list[Styles]] = defaultdict(list)
    for (task, variant, model), g in pairs.items():
        for key in ((task, variant, model), (task, variant, ALL), (ALL, variant, ALL)):
            pools[key].append(g)
    return [similar(*key, groups) for key, groups in
            sorted(pools.items(), key=lambda kv: (kv[0][1], kv[0][0] != ALL, kv[0][0], kv[0][2] != ALL, kv[0][2]))]


def task_labels(rows: Sequence[Row]) -> tuple[list[str], list[str]]:
    """Tasks in order (pools first) and their axis labels with run counts."""
    of = {r.task: r.of for r in rows}
    return list(of), [f"{t} (n={n})" for t, n in of.items()]


def columns(rows: Sequence[Row], variants: Iterable[str], metric: str) -> list[str]:
    """The values of `metric` over these variants, most-used first, so their graphs line up."""
    total: Counter[str] = Counter()
    for r in rows:
        if r.variant in variants and r.metric == metric and r.task == ALL:
            total[r.value] += r.runs
    return [v for v, _ in total.most_common()]


def plot_engines(rows: Sequence[Row], variant: str, path: Path, engines: Sequence[str]) -> None:
    mine = [r for r in rows if r.variant == variant and r.metric == "engine"]
    if not mine:
        return
    tasks, labels = task_labels(mine)
    share = {(r.task, r.value): r.share for r in mine}
    grid = [[share.get((t, e), 0.0) for e in engines] for t in tasks]
    fig = Figure(figsize=(max(8, 3 + 0.8 * len(engines)), 1.5 + 0.4 * len(tasks)), layout="constrained")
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


def plot_spark(rows: Sequence[Row], variant: str, path: Path, palette: Sequence[str]) -> None:
    lines = [r for r in rows if r.variant == variant and r.metric == "spark_line"]
    if not lines:
        return
    tasks, labels = task_labels(lines)
    share = {(r.task, r.value): r.share for r in lines}
    fig = Figure(figsize=(16, 1.5 + 0.45 * len(tasks)), layout="constrained")
    by_task, overall = fig.subplots(1, 2, width_ratios=[3, 2])
    left = [0.0] * len(tasks)
    mine = {r.value for r in lines}
    for k, line in enumerate(sorted(palette, key=version_key)):  # shared with the other style's graph
        if line not in mine:
            continue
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


def fmt(x: float | None, spec: str) -> str:
    return "-" if x is None else format(x, spec)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--csv", type=Path, default=Path(SHARED_CSV), help="shared observations CSV (default %(default)s)")
    p.add_argument("--out", type=Path, default=Path("analysis"), help="output dir (default %(default)s)")
    p.add_argument("--releases", type=Path, default=RELEASES, help="Spark releases CSV (default %(default)s)")
    p.add_argument("--refresh-releases", action="store_true", help=f"rewrite --releases from {ARCHIVE} first")
    args = p.parse_args(argv)
    if args.refresh_releases:
        with urllib.request.urlopen(ARCHIVE, timeout=60) as resp:
            fresh = parse_releases(resp.read().decode())
        if not fresh:  # an empty list would make every pin "never released"
            p.error(f"no Spark releases found at {ARCHIVE}; left {args.releases} as it was")
        with args.releases.open("w", newline="") as f:
            csv.writer(f).writerows([("version", "date"), *fresh.items()])
    releases = load_releases(args.releases)
    runs = load_runs(args.csv)
    pairs = matched(runs)
    # the runs with a counterpart in the other style, as their own variants, so their graphs compare like with like
    rows = summarize([*runs, *(r._replace(variant=f"{variant}.matched-{style}")
                               for (_, variant, _), g in pairs.items() for style, rs in g.items() for r in rs)],
                     releases)
    if not rows:
        p.error(f"no ok float runs or Spark runs in {args.csv}")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "summary.csv").open("w", newline="") as f:
        csv.writer(f).writerows([Row._fields, *rows])
    if sims := similarity(pairs):
        with (args.out / "ask_vs_build.csv").open("w", newline="") as f:
            csv.writer(f).writerows([Similarity._fields, *sims])
        for s in (s for s in sims if s.task == ALL):
            print(f"ask vs build, {s.variant}: {len({k[2] for k in pairs if k[1] == s.variant})} model(s), "
                  f"{s.build_runs} build / {s.ask_runs} ask runs: same engines {fmt(s.same_engines, '.0%')}, "
                  f"library Jaccard {fmt(s.libs_jaccard, '.2f')} (r {fmt(s.libs_r, '.2f')}), same Spark version "
                  f"{fmt(s.same_spark_version, '.0%')} of {s.spark_pairs} pairs "
                  f"(line {fmt(s.same_spark_line, '.0%')}, r {fmt(s.spark_line_r, '.2f')})")
    impossible: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for r in rows:
        if r.metric == "spark_release" and r.task == ALL and ".matched-" not in r.variant:
            impossible[r.variant][r.value] = r.runs
    for variant, n in impossible.items():
        print(f"impossible Spark versions, {variant}: {n[NEVER]} never released, {n[FUTURE]} not yet released "
              f"when the run started, of {n.total()} pinned")
    for variant in sorted({r.variant for r in rows}):  # variant names are already filename-safe
        base, _, style = variant.partition(".matched-")
        both = [f"{base}.matched-{s}" for s in ("ask", "build")] if style else [variant]
        plot_engines(rows, variant, args.out / f"{variant}.engines.png", columns(rows, both, "engine"))
        plot_spark(rows, variant, args.out / f"{variant}.spark_versions.png", columns(rows, both, "spark_line"))
    print(f"wrote {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
