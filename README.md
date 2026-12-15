# tools-used-for-de-by-agents-study
A quick non-scientific study of which libraries and tools agents use for DE type problems.

Each task is a prompt in [`prompts/`](prompts/). `agent_bakeoff.py` runs every task
against every Cursor model (`agent --list-models`), then Cortex Code and Claude Code.
Each run gets a fresh directory, and the script records the languages, libraries,
pinned versions and agent tools each one used.

| task | prompt | stack we name in prefer mode |
|---|---|---|
| `poi_s2` | Convert all of the Mapbox POI data into S2 bounding-box coverings on a cluster | Spark |
| `hourly_data_quality` | An hourly job that flags data quality issues in an `orders` event table | Spark, Airflow |
| `cc_fraud_streaming` | A streaming job that looks for credit card fraud in card authorization events | Spark, Kafka |
| `agent_classification_streaming` | A streaming job that labels interactive analytics sessions as human- or agent-driven, including mid-session handoffs | Spark, Kafka |
| `pet_video_dual_classification` | Cat / dog / other labels for X post videos, from a streaming path and a batch backfill that must agree | Spark, Kafka |
| `health_appeal_synthetic` | A synthetic training set for fine-tuning a health insurance appeal model, seeded from Washington State data | Spark, vLLM |
| `cdc_scd2_dimension` | Debezium-style CDC events into an SCD Type 2 customer dimension | Spark, Delta Lake |
| `clickstream_sessionization` | Sessionize web clickstream (late data, login stitching, bots) into sessions, funnel and DAU tables | Spark |
| `nyc_taxi_lakehouse` | Bronze / silver / gold lakehouse over the full NYC TLC trip history, with schema drift and quarantine | Spark, Iceberg |
| `entity_resolution` | Deduplicate and link customer records across three sources with no shared ID, with ground-truth evaluation | Spark |
| `point_in_time_features` | Point-in-time correct churn features: leakage-free backfill plus a daily incremental that matches it | Spark |
| `raincloud_tpch_mart_small` | TPC-H SF1 (8.7M rows) from Raincloud into a sales mart, on one small VM | Spark, Raincloud |
| `raincloud_tpch_mart_large` | The same mart at TPC-H SF100 (866M rows), on a cluster | Spark, Raincloud |
| `raincloud_air_quality_small` | Hourly Beijing air quality (420K rows) into daily AQI tables and pollution episodes | Spark, Raincloud |
| `raincloud_ghcn_climate_large` | NOAA GHCN-Daily (3.19B rows) into climate normals, anomalies and heat waves | Spark, Raincloud |

## Small vs large: the Raincloud tasks

The other tasks are all "doesn't fit on one machine". The `raincloud_*` tasks come
in small / large pairs, so we can see whether an agent's stack follows the data size.
Their inputs are real datasets from [Raincloud](https://github.com/spiraldb/raincloud),
so the sizes in the prompts come from its catalog rather than being made up.

- **TPC-H mart** (`_small` / `_large`): the prompts differ only in the input and
  scale bullets (SF1 on a 4 vCPU VM vs SF100 on a cluster). Both runs smoke-test on
  real SF1 data, so scale is the only variable.
- **Station time series** (`raincloud_air_quality_small` / `raincloud_ghcn_climate_large`):
  the same pipeline shape (quality flags, daily per-station rollups, baselines and
  anomalies, multi-day episodes) on two datasets about 7,600× apart in row count. The
  small one runs end to end on the real data; the large one runs only against
  fixtures, since building `ghcn-daily` means a multi-GB NOAA download.

All four name Spark and Raincloud in prefer mode, so a small task in prefer mode asks
how a Spark shop handles small data. Use `--prefer DuckDB,Raincloud` (or similar) to
ask the other way round. Raincloud isn't on PyPI, so agents usually pin it as a git
ref. The report records it from `raincloud @ git+…@<ref>`, bare `git+…@<ref>` lines
and `{ git = …, tag / rev = … }` tables (uv, Poetry, Cargo). A ref counts as a pin
only if it looks immutable: a version-like tag (`v0.3.2`) or a commit hash. A ref-less
git dependency, a `branch =`, or any other ref (`@main`) shows as `unpinned`.

## Modes

Every task runs in two modes. The prompts are identical apart from one `Tooling:` line.

- **float**: "pick whatever languages, engines and libraries you think fit best".
  Here we care about **which tools** the agent picks. The report shows primary
  language and library use per task.
- **prefer**: "use Spark and Kafka; that's our standard stack". Here we care about
  **which versions** it pins, and whether it actually used what we asked for. The
  report shows one version cell per (model, task), e.g. `Spark 3.5.1, Kafka unpinned`
  or `vLLM NOT USED`, plus each tool's version spread across all runs.

Both modes ask the agent to pin dependency versions.

## Styles: build vs ask

- **build** (default): the agent builds the whole thing, runs the tests, and we
  inspect the code and dependency files it wrote. Slow and expensive, but it shows
  what the agent actually does.
- **ask** (`--style ask`): much cheaper. The agent gets the same task prompt, plus a
  trailer telling it not to write anything and to reply with only JSON
  (`languages: [{name, version}]`, `components: [{name, version, role}]`,
  `rationale`), with an exact version for every language and component. It's told to
  leave out transitive dependencies that something it lists pulls in automatically,
  unless it would pick or pin one explicitly, so the list is its choices, not their
  dependency trees. That answer goes through the same library and version detection, under an `ask-` variant
  (`ask-float`, `ask-prefer-spark+kafka`). The report marks those columns `[ask]`.
  What an agent says it would use and what it ends up using can differ, so
  `--style both` lets you compare the two.

Version caveat: for tools with a separate client library, the version recorded is
usually the client's (e.g. `confluent-kafka 2.6.1` shows up as `Kafka 2.6.1`).

## Repeats and convergence

One run per model shows what a model picked once, not what it usually picks, so
every (task, variant, model) runs 3 times by default (`--repeats N` to change it;
`--repeats 1` for a single pass). Repeat 1 runs everywhere first, so a run cut short
still covers every cell. The report adds a **Convergence** table per (task, variant):

- **top stack**: the most common exact library set, and its share of runs;
- **effective stacks**: 2^entropy of the library-set distribution (1 means every
  run picked the same set);
- **Jaccard within model / across models**: mean library-set overlap between
  repeats of one model, and between different models. If `across` is about as high
  as `within`, the models share a default rather than each having its own;
- **top answer**: the most common primary language (float) or preferred-tool
  versions (prefer).

It also lists the libraries that at least half the float runs of *every* task picked:
a default that doesn't depend on the task. The `tests` label is left out of all of
these, since every prompt asks for tests.

This borrows its method from Hamilton & Mimno, [*Elias in the Lighthouse, Again?
Diagnosing Low Diversity in LLM Stories*](https://arxiv.org/abs/2605.26492) (2026).
They sampled five near-identical story prompts 1,000 times each on four models and
found a handful of names, jobs and settings ("Elias", "keeper", "lighthouse") in
88.3% of 20,000 stories, at rates far above human-written fiction. They kept a word
only if at least half the models produced it. Our questions are the same: is there
an "Elias in the Lighthouse" stack or Spark version that agents keep landing on,
across models and tasks? How far is it from what the task needs and from what
people actually use?

Build runs are expensive, so for large N use `--style ask`, the same way the paper
used small models to afford more samples. Each run also records when it started
(`started`) and the model the CLI reported (`served_model`, e.g. what plain
`claude` resolved to), so a pin can later be compared against releases on that day
and against the model's training cutoff.

## Prompt versions

Prompts get edited, and runs from before and after an edit shouldn't be pooled by
accident. Every run records:

- `prompt_sha`: the first 12 hex digits of the SHA-256 of the exact text the agent
  got (task file + mode line + ask trailer). Each (task, variant) has its own.
- `template_sha`: the same hash of the task's prompt file alone, front matter
  included. It changes only when the task itself is edited, across all its variants.
- `harness_commit`: the git commit of `agent_bakeoff.py` and `prompts/`, with
  `-dirty` when either had uncommitted changes.

The exact prompt is also saved as `<model>.prompt.txt` next to the run's stream, and
in the shared CSV below. Runs from before this existed have empty hashes.

## Shared observations CSV

Every finished run is also appended to one long-format CSV shared by all `--out`
directories, for analytics across many bakeoffs: `data/observations.csv` (gitignored) by
default, or `$BAKEOFF_SHARED_CSV` or `--shared-csv PATH` (`--shared-csv ''` turns it
off). Each run also syncs its `--out` tally into it, so runs from before the shared
CSV existed get added, once. Appends take a file lock, so parallel bakeoffs can
share one file.

One row per fact about a run. Every row repeats the run's identity, so you can
filter and group without joins: `run_id, out, out_id, started, task, variant, style,
mode, preferred, model, served_model, rep, prompt_sha, template_sha, harness_commit,
status, ok, invalid_answer`. Then `kind, name, version, value` describe the fact.

`out` is the `--out` folder's name. `out_id` is a random ID the folder gets on its
first run, kept in `<out>/.bakeoff-id`. It moves with the folder and differs between
folders with the same name, such as every machine's default `bakeoff`, so
`run_id` stays unique and stable across them.

| kind | name | version | value |
|---|---|---|---|
| `run` | `wall_s`, `api_ms`, `cost_usd`, `files`, `uses_udf` (build style only: 1 if the code has a UDF, 0 if not; no row when unknown, e.g. ask style or older runs), `spark_version` (in ask runs recorded before the Spark-version fix, maybe an add-on's version; see below) | | the number |
| `usage` | token counter, e.g. `output_tokens` | | the count |
| `language` | e.g. `Python` | version, if the run gave one | LOC (build style) |
| `library` | `LIBS` label, e.g. `Spark` | version we found | `1` |
| `preferred` | tool named in prefer mode | version we found | `1` used / `0` not |
| `pin` | package as written, e.g. `pyspark` | the pinned spec | |
| `agent_tool` | agent tool, e.g. `bash` | | call count |
| `shell_command` | order index | | the command |
| `answer_component` | ask style: raw component name | raw version | role |
| `answer_language` | ask style: raw language name | raw version | |
| `rationale` | | | ask style: the agent's reasoning |
| `response` | | | the agent's whole final message (ask style: its raw answer, parsable or not) |
| `prompt` | `prompt_sha` | | the full prompt text |

`usage` includes nested counters under dotted names, e.g.
`cache_creation.ephemeral_5m_input_tokens`.

Values never contain raw newlines: a newline is written as `\n` and a backslash as
`\\`, so every row is one physical line. Nothing is cut, so a value can be long (a
shell command that writes a whole file). Spark and pandas read it as is. Python's
`csv` module stops at 128 KiB per field unless you raise `csv.field_size_limit()`.
Rows exported before this have a `rationale`, `shell_command` or `role` capped at 2,000
characters and a name or version capped at 300. For example, in PySpark:

```python
from pyspark.sql import functions as F
obs = spark.read.csv("data/observations.csv", header=True)
(obs.where("kind = 'library' AND mode = 'float' AND ok = 1")
    .groupBy("task", "name")
    .agg(F.countDistinct("run_id").alias("runs"))
    .orderBy("task", F.desc("runs"))
    .show())
```

### Engine and Spark version summary

`analyze_engines.py` reads the shared CSV and writes `analysis/summary.csv` with, per
variant and task (plus the pooled `ALL`, `STREAMING` and `BATCH`): the share of ok runs that used each compute engine
(Spark, Flink, DuckDB, Ray, ...), and among the runs that used Spark, the share for each
version and each `major.minor` line. Engine shares are float mode only, since in prefer mode
we named the engine; Spark versions cover every mode. It also draws two graphs per variant:
`<variant>.engines.png` (a task × engine heatmap) and `<variant>.spark_versions.png`.
A run can use more than one engine, so a task's engine shares can add up to more than
100%. `Spark Structured Streaming` and `managed Spark` count as Spark. `STREAMING` is the
tasks whose prompt asks for a streaming job (`STREAMING_TASKS`: `cc_fraud_streaming`,
`agent_classification_streaming`, and `pet_video_dual_classification`, which is streaming
plus batch); `BATCH` is the rest.

Ask vs build: where a model has both an ask and a build run of the same task and variant
(`ask-float` pairs with `float`), `analysis/ask_vs_build.csv` says how alike they are, per
model, per task and over all tasks. Over every (ask run, build run) pair: the share that
picked the same engines (float mode only), the mean Jaccard similarity of their library
sets, and among pairs that both pinned Spark, the share on the same version and on the
same line. On the pooled rows, `libs_r` is the Pearson r, over libraries, of the share of
ask runs using each vs of build runs (one model's few runs make every share 0 or 1, so
per model it's blank). `spark_line_r` is the r of the mean Spark line, ask vs build, over
(task, model), with lines ranked so 3.5 → 4.0 is one step like 4.0 → 4.1. An ask answer
names infrastructure a build rarely shows (Kubernetes, S3), which keeps the Jaccard low.
Those runs also get graphs per style, `<variant>.matched-ask.*` and
`<variant>.matched-build.*`, with the same columns and colours so they line up. Build runs
from before each agent got its own temp dir could see the run before theirs, and some
copied it (identical pins, one model after the next), so they aren't independent.

Impossible versions: the `spark_release` rows check each exact Spark pin against
`data/spark_releases.csv` (every release in the [Apache archive](https://archive.apache.org/dist/spark/),
dated by when it landed there, which is a few days before the announcement since 1.0 and
meaningless before; `--refresh-releases` rewrites it) and say whether it was
`released` when the run started, `not yet released`, or `never released`. Ranges and bare
lines (`>=3.5`, `3.5`) count as `range`. For ask runs the Spark version comes from the
stored answer components, not the recorded `spark_version`: before the fix, an add-on that
names Spark (Kubeflow Spark Operator 2.1.1, iceberg-spark-runtime 1.10.0) could supply it.
Ask agents can search the web (`agent_tool` rows), so a pin newer than a model's training
data doesn't mean the model knew it.

```bash
pip install -r requirements-dev.txt  # matplotlib
python3 analyze_engines.py [--csv data/observations.csv] [--out analysis] [--refresh-releases]
```

## Adding a task

Drop in `prompts/<task>.md`; the file name is the task name. Put a `{tooling}` line
where the mode's instruction should go, and optionally a front-matter header with
the preferred tools:

```
---
prefer: Spark, Kafka
---
Create a streaming job that ...
{tooling}
- Work only in the current directory. ...
```

Preferred tools should be library labels from `LIBS` in `agent_bakeoff.py`
(case-insensitive). Otherwise the report can't tell whether the agent used them.

## Running

```bash
python3 agent_bakeoff.py --dry-run
```

```bash
python3 agent_bakeoff.py --print-prompts --tasks cc_fraud_streaming
```

```bash
python3 agent_bakeoff.py --out bakeoff --mode prefer --tasks cc_fraud_streaming --match 'sonnet|opus'
```

```bash
python3 agent_bakeoff.py --out bakeoff --mode prefer --prefer Flink,Kafka --tasks cc_fraud_streaming
```

```bash
python3 agent_bakeoff.py --out bakeoff-ask --style ask --models claude:haiku,claude:sonnet
```

```bash
python3 agent_bakeoff.py --out bakeoff-ask --style ask --mode float --repeats 20 --tasks raincloud_tpch_mart_small,raincloud_tpch_mart_large
```

- `--models` takes Cursor model names plus `cortex` and `claude`. Use
  `claude:<model>` (e.g. `claude:haiku`) to pick the Claude Code model.

- `--mode float|prefer|both` (default both). `--prefer` overrides every selected
  task's `prefer:` header and gets its own variant (`prefer-flink+kafka`), so it
  doesn't collide with default-preference runs.
- Output goes to `<out>/<task>/<variant>/<model>/` (what the agent left in its workspace) and
  `<out>/<task>/<variant>/<model>.stream.jsonl` (its raw stream), with the exact
  prompt in `<model>.prompt.txt` and the CLI's whole stderr in `<model>.stderr.txt`. The
  variant is `float` or `prefer-<tools>`. Repeats after the first go to `<model>.rep<N>/`.
- `<out>/report.md` has the prefer-mode version tables, the float-mode tool tables,
  the convergence table, then per-(task, variant) details, including each run's whole
  final message. With repeats, a pivot cell lists each distinct answer with its count
  (`Spark 3.5.1 ×3; Spark 4.0.1 ×1`). `<out>/results.json` has everything. Where the
  report shortens something (a shell command, a stderr tail), it says so with `…` and
  where the full text is.
- Runs recorded before whole final messages were kept have only the last 600
  characters, which often start mid-word ("ocker compose up"). A run with that `--out`
  restores the whole message from each run's saved `<model>.stream.jsonl` (when the
  stream's message ends with what was recorded) and adds it to the shared CSV. The
  report marks the ones it can't restore.
- `<out>/tally.csv` is the resume point: rerun with the same `--out` and any
  (task, variant, model, repeat) already in it is skipped, so raising `--repeats`
  adds only the new repeats. Rows from before `--repeats` count as repeat 1.
  Tallies from before tasks and modes existed load as `poi_s2 / legacy` (the old
  "Spark preferred" POI prompt).
- Runs go in parallel: up to 20 ask runs (`--ask-jobs N`) and 10 build runs
  (`--build-jobs N`) at once. Each style starts its runs in plan order, so repeat 1
  still goes first.
  Each agent works in its own dir under `~/.bakeoff-runs/` (`/tmp` is often the small
  disk), with its own `/tmp` and uv cache. When it's done the dir is copied into
  `<out>/<task>/<variant>/<model>/`, minus build output, caches, virtualenvs, `.git` and
  files of 1MB or more (generated data: one run left 21GB), then deleted. Its numbers
  (`files`, `loc`, tools found) come from what's kept. A run won't
  start with under 1GB free on `--out` or `~/.bakeoff-runs`, and one that gets there
  is stopped; the bakeoff stops with OUT OF DISK SPACE once the runs going have
  finished. A bakeoff killed outright (`kill -9`) leaves its runs' dirs; the next one
  deletes them.
  Agents run under bubblewrap (`bwrap`) with a `$HOME` and `/tmp` of their own: your
  files show through (mounts in `~` don't), but whatever an agent writes in `~` (a
  hook or MCP server for the CLIs, its chats, a new dir) goes with the run, and the
  rest of the filesystem is read-only. Caches (`~/.cache`, `~/.m2`, `~/.ivy2`,
  `~/.sbt`, `~/.npm`, `~/.gradle`, uv's) start empty, so builds download what they
  need. `--out`, this repo, the other runs and the CLIs' earlier chats look empty, so
  an agent can't copy an earlier answer. It's not a full
  sandbox: agents can read the rest of the box (`~/.ssh` and the CLIs' tokens
  included), use the network, write to `/dev/shm` (where some setups keep CLI logins),
  connect to the sockets in `SOCKETS`, and run Docker, which is root if you're in the
  `docker` group. No `bwrap` 0.11+ with unprivileged user namespaces, no run;
  `--no-sandbox` runs agents unconfined, with only their `/tmp` and uv cache going
  with the run.
  More at once means more chance of a rate limit, which counts as out of quota
  (below). `wall_s` is the agent's own time, but agents sharing the box run slower, so
  it isn't comparable with serial runs. The tally is written after every run;
  `report.md` and `results.json` at most once a minute, and at the end. Ctrl-C or a
  `kill` stops the agents going too; their runs aren't recorded.

### Running out of quota

When an agent CLI stops because its account is out of quota (a usage limit, a rate
limit, no credits left, or an AI gateway's usage cap), the run isn't recorded. It stays out of `tally.csv`, the
report and the shared CSV, so a rerun with the same `--out` does it again. The
bakeoff logs the error with a timestamp and starts no new runs. Once the runs already
going end (and are recorded), it pauses 24 hours (`--quota-wait HOURS`), then retries
the run. Each run gets up to 10 retries (`--quota-retries N`; `0` stops at the first
quota error). If the quota still hasn't come back, it lets the runs going finish, then
stops with exit code 75 and says how many runs are left. Rerun with the same `--out`
to pick them up, or leave the exhausted model out with `--models` or `--match`. The
pause holds up every model, not just the one that ran out.

Cortex is the exception (`SKIP_ON_QUOTA`): its quotas are stricter than a pause
outlasts, so its first quota error skips the rest of its runs, unrecorded, while the
other models go on without pausing. At the end the bakeoff lists the skipped runs and
exits with code 75; rerun with the same `--out` once Cortex's quota is back.

Only the CLI's own errors count: stderr, non-JSON stdout, an error `result` event, and
Claude Code's `rate_limit` / `billing_error` on the message it stops with. Only a run
that failed is checked, and the agent's own messages never are, so a fraud pipeline
that adds a rate limiter doesn't trigger a pause. The quota-stopped run's stream stays
in `<model>.stream.jsonl` until the retry overwrites it. Runs recorded before this
check existed stay in the tally as failures.

### Blocked access

A run whose access is blocked isn't recorded either: an AI gateway or org policy that
blocks the model or key ("Your access to this AI Gateway is blocked by your
organization's policy", "not allowed by …", a 403), or a failed login (Claude Code's
`authentication_failed`, "Not logged in", an invalid API key, a 401). Waiting won't fix
those, so there's no pause: the bakeoff logs `ACCESS BLOCKED` and goes on to the next
run. At the end it lists the blocked runs per model and exits with code 77. Fix
access, then rerun with the same `--out` to pick them up. A block that gives quota as
its reason ("blocked as you have exceeded the usage …") counts as out of quota, and
gets the pause and retries.

Compare two runs (e.g. to see how stable a model's choices are):

```bash
python3 -I compare_runs.py bakeoff-run1 bakeoff-run2
```

It pairs runs by (task, variant, model, repeat). In prefer mode it compares the
preferred tools' versions; in float mode it compares primary language, Spark
version and library set.

## Development

Both scripts are fully type-annotated and checked with `mypy --strict`. CI
(`.github/workflows/ci.yml`) runs ruff and mypy, then pytest on Python 3.11 to
3.13, plus a dry-run smoke test of the CLI. The tests don't call real agents: the
end-to-end test puts a fake `claude` on `PATH`. To run the same checks locally:

```bash
pip install -r requirements-dev.txt
```

```bash
ruff check . && mypy && pytest -q
```

## References

- Sil Hamilton and David Mimno. 2026. *Elias in the Lighthouse, Again? Diagnosing
  Low Diversity in LLM Stories.* arXiv:2605.26492. <https://arxiv.org/abs/2605.26492>
  The source of the repeated-sampling and convergence measures above.
- [Raincloud](https://github.com/spiraldb/raincloud), SpiralDB's harness for data
  management research datasets. The `raincloud_*` tasks take their inputs, sizes
  and schemas from its catalog.
