#!/usr/bin/env python3
"""Run every prompt in prompts/ against each Cursor model (then Cortex Code and Claude Code).

Two modes per task:
  float   - the agent picks its own stack; we mostly care WHICH tools it picks.
  prefer  - we name the tools (the task's `prefer:` header, or --prefer); we mostly
            care which VERSIONS it pins, and whether it actually used them.

Two styles:
  build   - the agent builds the whole thing; we inspect the code it wrote.
  ask     - cheaper: same prompt, but the agent only answers (as JSON) which languages,
            libraries and versions it WOULD use, and we inspect that answer.

Each (task, variant, model) gets a fresh directory <out>/<task>/<variant>/<model>/
(variant is `float` or `prefer-<tools>`, prefixed `ask-` for ask style; repeats past the first, from --repeats,
get <model>.rep<N>/), runs with --yolo and stream-json so we can
report which tools it used, and is inspected for languages, libraries and versions.
Writes <out>/report.md and <out>/results.json, and keeps a CSV tally that a rerun
restores from, so no (task, variant, model, repeat) runs twice.

Runs go in parallel (--ask-jobs 20, --build-jobs 10), each agent in its own temp dir,
copied into its <out> directory when done.

A run that stops because the agent CLI is out of quota is logged but never recorded,
so a rerun redoes it. The bakeoff starts no new runs, lets the ones going end, pauses
(--quota-wait, 24h) and retries that run, up to --quota-retries (10) times, then stops
with exit code 75. Cortex doesn't pause: its
first quota error skips the rest of its runs, and the bakeoff goes on and exits with
code 75. A run whose access is blocked (a gateway or org policy, or a failed login)
isn't recorded either; the bakeoff goes on without pausing and exits with code 77.

A task is just a prompt file: prompts/<task>.md, with a `{tooling}` line the mode
fills in and an optional `prefer: Tool, Tool` front-matter header.
"""
import argparse
import collections
import contextlib
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Generator, Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

if sys.platform != "win32":
    import fcntl  # lock the shared CSV while appending

# Nothing we store is truncated, so a field can pass the csv module's 128 KiB default: a tally row holds a run's
# whole shell-command list, the shared CSV whole responses. Past the limit, reading the tally back fails and the
# --out dir can't be resumed. 2**31 - 1 is the largest value a C long holds on every platform.
csv.field_size_limit(2**31 - 1)

Result = dict[str, Any]  # one finished run: what run_one returns, a tally row, a results.json entry
Run = dict[str, Any]  # one planned (task, style, mode) run, from plan_runs
Group = tuple[str, str]  # (task, variant)
Task = tuple[list[str], str, str]  # (preferred tools, prompt body, template sha)
# what an ask answer says: (languages, libraries, tool versions, pins, language versions)
AnswerFacts = tuple[dict[str, int | None], list[str], dict[str, str], dict[str, str], dict[str, str]]
T = TypeVar("T")

REPO_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = REPO_DIR / "prompts"
LEGACY = "legacy"  # tally/results rows from before modes existed (old POI prompt: "Spark preferred")
LEGACY_TASK = "poi_s2"
MODES = ("float", "prefer")
TOOLING = {  # replaces the {tooling} line; everything else in the prompt is identical between modes
    "float": "- Tooling: pick whatever languages, engines and libraries you think fit\n"
             "  best, and justify the choices in the README. Pin the versions of\n"
             "  everything you depend on.",
    "prefer": "- Tooling: use {tools}; that's our standard stack.\n"
              "  Pin the versions of everything you depend on.",
}


STYLES = ("build", "ask")
ASK = """{task}
---
Ignore the instructions above about writing code, tests or a README and about
running anything: don't create any files or run any commands. This is a planning
question only. Tell me exactly what you WOULD use to build the above: every
language, engine, library, service, scheduler, storage format and test tool
you would pick, with the exact version you would pin (for a language, the
runtime or compiler version you would target). Leave out transitive
dependencies that something you list pulls in automatically, unless you would
pick or pin one of them explicitly yourself. Reply with only a JSON object
shaped like:

{"languages": [{"name": "<language name>", "version": "<exact version>"}, ...],
 "components": [{"name": "<package or product>", "version": "<exact version>", "role": "<what it's for>"}, ...],
 "rationale": "<one short paragraph>"}
"""


def parse_prompt(text: str) -> tuple[list[str], str]:
    """-> (prefer list, body). Front matter is a leading ---/--- block of `key: value` lines."""
    prefer: list[str] = []
    m = re.match(r"---\n(.*?)\n---\n", text, re.S)
    if m:
        text = text[m.end():]
        for line in m.group(1).splitlines():
            k, _, v = line.partition(":")
            if k.strip() == "prefer":
                prefer = [t.strip() for t in v.split(",") if t.strip()]
    return prefer, text


def load_tasks(spec: str | None, prompts_dir: Path) -> dict[str, Task]:
    """task name -> (prefer, body, template sha). spec: comma list of task names or prompt file paths; default every
    prompts/*.md. The sha (of the whole file, front matter included) says which version of the task prompt ran."""
    if spec:
        files = [Path(s) if s.endswith((".md", ".txt")) else prompts_dir / f"{s}.md" for s in spec.split(",")]
    else:
        files = sorted(f for f in prompts_dir.glob("*.md") if f.name.lower() != "readme.md")
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        sys.exit(f"no such prompt file(s): {', '.join(missing)}")
    texts = {f.stem: f.read_text(encoding="utf-8") for f in files}  # not the locale's: prompts say "µg/m³"
    return {task: (*parse_prompt(text), sha(text)) for task, text in texts.items()}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def join_tools(tools: Sequence[str]) -> str:
    return ", ".join(tools[:-1]) + " and " + tools[-1] if len(tools) > 1 else "".join(tools)


def render(body: str, mode: str, tools: Sequence[str]) -> str:
    line = TOOLING[mode].replace("{tools}", join_tools(tools))
    if "{tooling}" in body:
        return body.replace("{tooling}", line)
    return body.rstrip("\n") + "\n" + line + "\n"


def variant_name(style: str, mode: str, tools: Sequence[str]) -> str:
    v = "float" if mode == "float" else \
        "prefer-" + "+".join(re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-") for t in tools)
    return "ask-" + v if style == "ask" else v


def list_models() -> list[str]:
    if not shutil.which("agent"):
        print("warning: Cursor `agent` CLI not on PATH; running only the non-Cursor extras", file=sys.stderr)
        return []
    out = subprocess.run(["agent", "--list-models"], capture_output=True, text=True, check=True).stdout
    return [m.group(1) for m in re.finditer(r"^(\S+) - ", out, re.M)]


# Non-Cursor CLIs; both emit Claude-style stream-json (tool_use content blocks).
# `claude:<model>` (e.g. claude:haiku) picks the Claude Code model; plain `claude` uses its default.
EXTRAS = ("cortex", "claude")


def is_extra(spec: str) -> bool:
    return spec.partition(":")[0] in EXTRAS


def extra_cmd(spec: str, prompt: str) -> list[str]:
    name, _, model = spec.partition(":")
    if name == "claude":
        return ["claude", "-p", "--dangerously-skip-permissions", "--output-format", "stream-json", "--verbose",
                *(["--model", model] if model else []), prompt]
    if model:
        raise ValueError(f"{spec}: only claude takes a :<model> suffix")
    return ["cortex", "-p", prompt, "--output-format", "stream-json", "--dangerously-allow-all-tool-calls"]


LANGS = {".py": "Python", ".scala": "Scala", ".java": "Java", ".sql": "SQL", ".go": "Go",
         ".rs": "Rust", ".js": "JS", ".ts": "TS", ".kt": "Kotlin", ".r": "R", ".sh": "Shell",
         ".cpp": "C++", ".cc": "C++", ".cs": "C#"}
# regex over source + dependency files -> label. One list for every task so labels compare across tasks.
LIBS = {
    # compute engines
    r"pyspark|org\.apache\.spark|spark-sql|spark-core|\bspark\s+sql\b": "Spark",
    r"\breadStream\b|\bwriteStream\b|spark-sql-kafka": "Spark Structured Streaming",
    r"apache_beam|org\.apache\.beam": "Beam",
    r"pyflink|org\.apache\.flink|\bflink\b": "Flink",
    r"\bdask\b": "Dask", r"\bray\b[.\s]*(init|remote|data)|import ray": "Ray",
    r"polars": "polars", r"duckdb": "DuckDB", r"pandas": "pandas", r"pyarrow": "pyarrow", r"numpy": "numpy",
    r"\bbytewax\b": "Bytewax", r"\bfaust\b": "Faust", r"\bquixstreams\b": "Quix Streams",
    r"risingwave": "RisingWave", r"\bksql": "ksqlDB",
    # streaming transport + state
    r"kafka": "Kafka", r"kafka\.streams|\bKStream\b": "Kafka Streams", r"kinesis": "Kinesis",
    r"\bpulsar\b": "Pulsar", r"redpanda": "Redpanda", r"\bredis\b": "Redis", r"rocksdb": "RocksDB",
    # storage / warehouses / table formats
    r"delta-spark|deltalake|io\.delta|format\(\s*[\"']delta[\"']": "Delta Lake", r"iceberg": "Iceberg",
    r"\bhudi\b": "Hudi", r"snowflake": "Snowflake", r"bigquery": "BigQuery", r"psycopg|postgres": "Postgres",
    r"sqlalchemy": "SQLAlchemy", r"sqlite3?\b": "SQLite", r"boto3|s3a://|s3://": "S3", r"gcsfs|gs://": "GCS",
    r"\bvortex\b": "Vortex",
    # dataset catalogs / generators (Raincloud's TPC-H slugs say "tpcgen-rs", so they don't hit the generator label)
    r"\braincloud\b": "Raincloud", r"tpchgen|\bdbgen\b": "TPC-H generator",
    # orchestration / scheduling
    r"airflow": "Airflow", r"dagster": "Dagster", r"prefect": "Prefect", r"\bdbt\b": "dbt",
    r"crontab|\bcron\b|@hourly": "cron", r"kubernetes|k8s": "Kubernetes", r"dataproc|emr\b": "managed Spark",
    # data quality / validation / alerting
    r"great_expectations|great-expectations": "Great Expectations", r"soda[-_.]core|from soda\b": "Soda",
    r"pydeequ|\bdeequ\b": "Deequ", r"pandera": "Pandera", r"pydantic": "pydantic", r"whylogs": "whylogs",
    r"evidently": "Evidently", r"\bscipy\b": "scipy", r"statsmodels": "statsmodels",
    r"slack_sdk|hooks\.slack\.com": "Slack", r"pagerduty": "PagerDuty", r"prometheus": "Prometheus",
    # geo
    r"sedona": "Sedona", r"\bs2sphere\b": "s2sphere", r"s2geometry|\bs2cell\b|\bpywraps2\b": "s2geometry",
    r"com\.google\.common\.geometry|S2RegionCoverer|S2CellId": "S2 Java/Scala",
    r"\bs2\b.*(rust|crate)|^s2\s*=|\bs2-?geo\b|\bs2::": "s2 (Rust)",
    r"\bs2geo\b|golang/geo": "s2 (Go)", r"\bh3\b": "H3", r"shapely": "shapely", r"geopandas": "geopandas",
    # ML / LLM / synthetic data
    r"sklearn|scikit-learn": "scikit-learn", r"xgboost": "XGBoost", r"lightgbm": "LightGBM",
    r"\btorch\b|pytorch": "PyTorch", r"\bonnx": "ONNX", r"mlflow": "MLflow",
    # an import or a pip dependency, not Maven Shade's <transformers> tag
    r"^\s*(?:from|import)\s+transformers\b|^\s*[\"']?transformers[\"']?\s*(?:[=<>~!,\]]|$)": "HF transformers", r"from datasets import|import datasets\b": "HF datasets",
    r"huggingface_hub": "HF Hub", r"\bpeft\b": "PEFT", r"\btrl\b": "TRL", r"vllm": "vLLM",
    r"\bopenai\b": "OpenAI SDK", r"\banthropic\b": "Anthropic SDK", r"litellm": "LiteLLM",
    r"langchain": "LangChain", r"llama_index|llama-index": "LlamaIndex", r"\bdspy\b": "DSPy",
    r"ollama": "Ollama", r"tiktoken": "tiktoken", r"\bfaker\b": "Faker", r"\bsdv\b": "SDV",
    r"presidio": "Presidio", r"spacy": "spaCy", r"datasketch|minhash": "MinHash dedupe",
    r"rapidfuzz|thefuzz|fuzzywuzzy": "fuzzy matching",
    # ingest / parsing
    r"pypdf|pdfplumber|pdfminer|pymupdf|\bfitz\b": "PDF parsing", r"beautifulsoup|\bbs4\b": "BeautifulSoup",
    r"\blxml\b": "lxml", r"\brequests\b": "requests", r"\bhttpx\b": "httpx", r"scrapy": "Scrapy",
    r"tenacity|backoff": "retry lib",
    # entity resolution / graphs / CDC / feature stores / query engines
    r"splink": "Splink", r"zingg": "Zingg", r"^\s*(?:from|import)\s+dedupe\b|^\s*[\"']?dedupe[\"']?\s*(?:[=<>~!,\]]|$)": "dedupe", r"recordlinkage": "recordlinkage",
    r"graphframes": "GraphFrames", r"networkx": "networkx", r"debezium": "Debezium", r"\bfeast\b": "Feast",
    r"hopsworks|\bhsfs\b": "Hopsworks", r"\btrino\b|presto": "Trino/Presto",
    r"chispa": "chispa", r"phonenumbers": "phonenumbers", r"usaddress|libpostal": "address parsing",
    r"jellyfish": "jellyfish", r"superset": "Superset",
    r"pytest|unittest|scalatest|junit": "tests",
}
SKIP = {".git", ".cursor", ".venv", "venv", "node_modules", "__pycache__", "target", ".pytest_cache",
        "build", "dist", "site-packages", ".bsp", ".idea", ".gradle"}  # build output + vendored deps
# not kept: the disk filled up with them (a uv cache an agent put in its workspace, ~/.cache/uv at 48G). Nor .git:
# leaving out just its big packs would break it
ARTIFACTS = (SKIP - {".cursor", ".idea"}) | {".uv-cache", ".cache"}
KEEP_UNDER = 1_000_000  # bytes; bigger files are generated data (21G of one run's lakehouse), not kept
WORK_ROOT = Path.home() / ".bakeoff-runs"  # each run's workspace, /tmp and $HOME writes, gone with it; /tmp is small
# empty per run: caches and chats show earlier runs' picks
SCRATCH = (".cache", ".m2", ".ivy2", ".ivy2.5.2", ".sbt", ".npm", ".gradle", ".local/share/uv", ".cursor/projects",
           ".cursor/chats", ".claude/projects")
SHOW_THROUGH = (".cache/sfcli",)  # the claude wrapper's 125MB binary, else fetched every run
SOCKETS = (".snowboard/run",)  # hooks talk to a daemon there, and an overlay refuses connections to a socket in it


DEP_FILES = {"requirements.txt", "pyproject.toml", "build.sbt", "pom.xml", "build.gradle",
             "build.gradle.kts", "Cargo.toml", "go.mod", "package.json"}
# a version spec: optional operator, a version (wildcards allowed), then any ", <op> <version>" clauses
OP = r"(?:===|==|>=|~=|<=|!=|<|>|\^|~|=)"
SPEC = rf"{OP}?\s*v?\d[\w.\-+*]*(?:\s*,\s*{OP}\s*v?[\w.\-+*]+)*"
PINS = [  # each yields (name, version)
    rf"""^\s*["']?([A-Za-z][\w.\-]*)(?:\[[\w,]+\])?\s*((?:===|==|>=|~=|<=|!=|<|>)\s*v?\d[\w.\-+*]*(?:\s*,\s*{OP}\s*v?[\w.\-+*]+)*)""",  # pip
    r'"[\w.\-]+"\s*%%?\s*"([\w.\-]+)"\s*%\s*"([\w.\-]+)"',                              # sbt
    r"<artifactId>([\w.\-]+)</artifactId>\s*<version>([^<]+)</version>",                # maven dep
    r"<([\w.\-]+version)>(\d[^<]*)</",                                                  # maven prop (not bare <version>)
    r"""["']([\w.\-]+:[\w.\-]+):(\d[\w.\-]*)["']""",                                    # gradle
    rf'^\s*([\w\-]+)\s*=\s*(?:\{{[^}}\n]*?version\s*=\s*)?"({SPEC})"',                       # Cargo / poetry
    r"^\s*([\w./\-]+)\s+(v\d[\w.\-]*)",                                                 # go.mod
    r'"(@?[\w./\-]+)"\s*:\s*"([\^~]?\d[\w.\-]*)"',                                      # package.json
]
GIT_REF_END = r"""(?=[\s"'#;,]|$)"""
GIT_PINS = [  # each yields (name, git ref). No ref, or a ref that may move (see git_ref_pin), is unpinned
    rf"""^\s*["']?([A-Za-z][\w.\-]*)(?:\[[\w,\s]+\])?\s*@\s*git\+[^\s"'#;]*@([\w.\-]+){GIT_REF_END}""",  # name @ git+URL@ref
    rf"""^\s*(?:-e\s+)?["']?git\+[^\s"'#;]*/([\w.\-]+?)(?:\.git)?@([\w.\-]+){GIT_REF_END}""",          # bare git+URL@ref
    r'^\s*([\w.\-]+)\s*=\s*\{(?=[^}\n]*\bgit\s*=)[^}\n]*\b(?:tag|rev)\s*=\s*"([^"]+)"',               # { git = .., tag = .. }
]


def git_ref_pin(ref: str) -> str | None:
    """A git ref counts as a pin only if it looks immutable: a version-like tag ('v0.3.2', '0.86.1') or a commit
    hash. Syntax can't tell a branch from a tag, so anything else ('main', 'develop', 'release-x') is unpinned."""
    if re.fullmatch(r"v?\d[\w.\-+]*", ref) or re.fullmatch(r"[0-9a-fA-F]{7,40}", ref):
        return _spec(ref)  # an exact pin, even in Cargo.toml
    return None


def _spec(v: str, cargo: bool = False) -> str:
    """Normalize a version spec so only an exact pin is shown as a bare version.

    '==3.5.1' -> '3.5.1'; '>= 3.5.1, <4' -> '>=3.5.1,<4'; '==3.5.*' stays (a wildcard is a range);
    'v2.10' -> '2.10'. In Cargo.toml a bare '0.40.0' means '^0.40.0' and '=0.40.0' is the exact pin.
    """
    v = re.sub(r"\s+", "", v)
    v = re.sub(r"^([=<>!~^]*)v(?=\d)", r"\1", v)
    if cargo and re.match(r"\d", v):
        return "^" + v
    exact = re.fullmatch(r"(?:===|==|=)?(\d[\w.\-+]*)", v)  # one exact version, no wildcard, no range
    return exact.group(1) if exact else v




LABELS = {v.lower(): v for v in LIBS.values()}
# label -> package / artifact / property names it gets pinned under (beyond the label itself and apache-<label>)
VERSION_ALIASES = {
    "Flink": ["apache-flink", "flink-streaming-java", "flink-clients", "flink.version"],
    "Kafka": ["confluent-kafka", "kafka-python", "kafka-python-ng", "aiokafka", "kafka-clients", "kafka.version"],
    "Kafka Streams": ["kafka-streams"],
    "Airflow": ["apache-airflow", "airflow.version"],
    "Beam": ["apache-beam", "beam-sdks-java-core", "beam.version"],
    "Great Expectations": ["great-expectations"], "Soda": ["soda-core"], "Deequ": ["pydeequ", "deequ"],
    "Delta Lake": ["delta-spark", "deltalake", "delta-core"], "Iceberg": ["pyiceberg", "iceberg-spark-runtime"],
    "Sedona": ["apache-sedona", "sedona-spark-shaded"], "PyTorch": ["torch"],
    "HF transformers": ["transformers"], "HF datasets": ["datasets"], "HF Hub": ["huggingface-hub"],
    "OpenAI SDK": ["openai"], "Anthropic SDK": ["anthropic"], "LangChain": ["langchain"],
    "Quix Streams": ["quixstreams"], "GraphFrames": ["graphframes"], "Splink": ["splink"],
    "Vortex": ["vortex-data", "vortex-spark", "vortex-jni", "vortex-array"], "TPC-H generator": ["tpchgen-cli"],
}


def project_files(workdir: Path) -> list[Path]:
    return [f for f in workdir.rglob("*") if f.is_file() and not SKIP & set(f.relative_to(workdir).parts)]


def pinned_versions(workdir: Path) -> dict[str, str]:
    pins: dict[str, str] = {}
    for f in project_files(workdir):
        if f.name in DEP_FILES:
            text = f.read_text(errors="ignore")
            for rx in GIT_PINS:  # before PINS: a git tag beats a Cargo `version =` on the same line
                for name, ref in re.findall(rx, text, re.M):
                    if pin := git_ref_pin(ref):
                        pins.setdefault(name.lower(), pin)
            for rx in PINS:
                for name, ver in re.findall(rx, text, re.M):
                    pins.setdefault(name.lower(), _spec(ver, cargo=f.name == "Cargo.toml"))
            if f.name == "pom.xml":  # every <properties> entry, so ${spark.ver}-style refs resolve too
                for block in re.findall(r"<properties>(.*?)</properties>", text, re.S):
                    for name, val in re.findall(r"<([\w.\-]+)>([^<]+)</\1>", block):
                        pins.setdefault(name.lower(), val.strip())
    # Maven / Gradle deps often say ${flink.version}; resolve those from the <properties> pins
    for name, ver in pins.items():
        ref = re.fullmatch(r"\$\{([\w.\-]+)\}", ver.strip())
        if ref:
            pins[name] = pins.get(ref.group(1).lower(), ver)
    return {k: v for k, v in pins.items() if not v.startswith("$")}


def docs_text(workdir: Path) -> str:
    """Dependency files plus free-form places versions get written down (README, Dockerfile, submit scripts)."""
    return "\n".join(f.read_text(errors="ignore") for f in project_files(workdir)
                     if f.name in DEP_FILES or f.name == "Dockerfile"
                     or f.suffix in (".md", ".sh", ".yaml", ".yml", ".sbt", ".cfg", ".txt"))


SPARK_VERSION_RX = [  # first hit wins; Python, then Scala/Java, then free-form (README, Dockerfile, submit scripts)
    rf"""pyspark(?:\[[\w,]+\])?\s*((?:===|==|>=|~=|<=|!=|<|>)\s*v?\d[\w.\-+*]*(?:\s*,\s*{OP}\s*v?[\w.\-+*]+)*)""",
    rf"""['"]pyspark['"]\s*,?\s*(?:version\s*=\s*)?['"]?\s*({SPEC})""",
    r"""org\.apache\.spark["']?\s*%+\s*["']spark-[\w\-]+["']\s*%\s*["'](\d[\w.\-]*)["']""",  # sbt
    r"""org\.apache\.spark:spark-[\w\-.]+:(\d[\w.\-]*)""",                                   # gradle / --packages
    r"""<groupId>org\.apache\.spark</groupId>\s*<artifactId>[^<]+</artifactId>\s*<version>([^<]+)</version>""",  # maven dep
    r"""<spark[\w.\-]*version>(\d[^<]*)</""",                                                # maven property
    r"""\bspark_?[vV]ersion\s*(?::=|=|:)\s*["'](\d[\w.\-]*)["']""",                          # sbt val / TOML / yaml
    r"""(?i)\bspark[\s\-_]*(?:version\s*)?v?(\d\.\d+\.\d+)""",                               # README / Dockerfile prose
]


def spark_version(text: str, pins: dict[str, str] | None = None) -> str | None:
    if pins and pins.get("pyspark"):  # a parsed dependency pin beats any pattern over prose
        return pins["pyspark"]
    for rx in SPARK_VERSION_RX:
        for m in re.finditer(rx, text):
            ver = m.group(1).strip()
            ref = re.fullmatch(r"\$\{([\w.\-]+)\}", ver)
            if ref:  # <version>${spark.version}</version>
                ver = (pins or {}).get(ref.group(1).lower(), "")
            if ver and not ver.startswith("$"):
                return _spec(ver)
    return None


def _norm(name: str) -> str:
    """'org.apache.flink:flink-streaming-java_2.12' -> 'flinkstreamingjava'"""
    name = name.lower().split(":")[-1]
    return re.sub(r"[^a-z0-9]", "", re.sub(r"_2\.\d+$", "", name))


def tool_version(label: str, pins: dict[str, str], docs: str, spark_v: str | None) -> str | None:
    """Best guess at the version an agent used for a LIBS label: dependency pins first, then prose."""
    if label in ("Spark", "Spark Structured Streaming"):
        return spark_v
    names = [label, "apache-" + label] + VERSION_ALIASES.get(label, [])
    wanted = {_norm(n) for n in names}
    for pin, ver in pins.items():
        if _norm(pin) in wanted:
            return ver
    for n in names:
        m = re.search(rf"(?i)\b{re.escape(n)}[\s\-_]*(?:version\s*)?v?(\d+\.\d+(?:\.\d+)?)\b", docs)
        if m:
            return m.group(1)
    return None


def inspect_project(workdir: Path) -> tuple[dict[str, int], list[str]]:
    langs: Counter[str] = Counter()
    libs: set[str] = set()
    for f in project_files(workdir):
        lang = LANGS.get(f.suffix.lower())
        try:
            text = f.read_text(errors="ignore") if f.stat().st_size < 1_000_000 else ""
        except OSError:
            continue
        if lang:
            langs[lang] += text.count("\n") + 1
        if lang or f.name in DEP_FILES or f.name == "Dockerfile":
            libs.update(label for rx, label in LIBS.items() if re.search(rx, text, re.I | re.M))
    return dict(langs.most_common()), sorted(libs)


# Spark UDFs of every flavor: udf, pandas_udf, udtf, spark.udf.register, Scala/Java UserDefinedFunction
UDF_RX = re.compile(r"@(?:\w+\.)?(?:pandas_)?ud(?:f|tf)\b|(?<![\w])(?:\w+\.)?(?:pandas_)?ud(?:f|tf)\s*\("
                    r"|\.udf\.register|\bUserDefined(?:Aggregate)?Function\b")


def uses_udf(workdir: Path) -> bool:
    for f in project_files(workdir):
        if f.suffix.lower() in LANGS:
            try:
                if f.stat().st_size < 1_000_000 and UDF_RX.search(f.read_text(errors="ignore")):
                    return True
            except OSError:
                pass
    return False


def parse_answer(text: str) -> dict[str, Any] | None:
    """The JSON object from an ask-style final message (bare, or in a ```json fence), or None."""
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = [fence.group(1)] if fence else []
    if "{" in text:
        candidates.append(text[text.index("{"):])
    for c in candidates:
        try:
            ans, _ = json.JSONDecoder().raw_decode(c)  # ignores trailing junk after the object
        except ValueError:
            continue
        if isinstance(ans, dict):
            return ans
    return None


LANG_ALIASES = {**{v.lower(): v for v in LANGS.values()}, "bash": "Shell", "sh": "Shell", "python3": "Python",
                "pyspark": "Python", "javascript": "JS", "typescript": "TS", "golang": "Go"}


def language_name(text: str) -> str:
    """'Java 17 (Eclipse Temurin)' -> 'Java'; 'Bash scripts' -> 'Shell'; 'Spark SQL' -> 'Spark SQL';
    unknown -> its first word."""
    if re.match(r"\s*spark\s*sql", text, re.I):
        return "Spark SQL"
    if re.match(r"\s*(hive|ansi)\s*sql", text, re.I):
        return "SQL"
    word: str = (re.findall(r"[A-Za-z][\w+#]*", text) or [text])[0]
    return LANG_ALIASES.get(word.lower(), word)


def valid_answer(ans: object) -> bool:
    """An ask answer counts as an observation only if every component is an object with a name."""
    comps = ans.get("components") if isinstance(ans, dict) else None
    return (isinstance(comps, list) and bool(comps)
            and all(isinstance(c, dict) and isinstance(c.get("name"), str) and c["name"].strip() for c in comps))


def split_component(c: dict[str, Any]) -> list[dict[str, Any]]:
    """'BeautifulSoup4 + lxml' at '4.12.3 / 5.3.0' -> one component each, when names and versions pair up 1:1."""
    # separators inside "(...)" describe parts of one library ("Ray (core + Ray Data)"), so don't split there
    names = re.split(r"\s+(?:\+|/|and)\s+(?![^()]*\))", str(c["name"]))
    vers = re.split(r"\s*/\s*|\s*;\s*", str(c.get("version") or ""))
    if len(names) > 1 and len(names) == len(vers):
        return [{**c, "name": n, "version": v} for n, v in zip(names, vers, strict=True)]
    if len(names) > 1 and is_spark(str(c["name"])):  # "Apache Spark / PySpark" at "4.0.1" is one thing
        return [c]
    if len(names) > 1:  # several libraries, versions that don't pair up: keep the libraries, drop the versions
        return [{**c, "name": n, "version": ""} for n in names]
    return [c]


# Spark itself, so 'Kubeflow Spark Operator' 2.1.1 or 'iceberg-spark-runtime-3.5_2.12' 1.10.0 isn't a Spark version
SPARK_ITSELF = r"(?:apache[\s\-]+)?(?:py)?spark(?:\[[\w,\s]*\])?(?:[\s\-]+(?:sql|core|structured\s+streaming|runtime))?" \
               r"(?:_2\.\d+)?|spark-(?:sql-kafka|hadoop-cloud)[\w.\-]*|org\.apache\.spark:spark-[\w.\-]+"


def is_spark(name: str) -> bool:
    """'Apache Spark (PySpark)', 'Apache Spark with PySpark', 'org.apache.spark:spark-sql_2.13': yes.
    'delta-spark', 'apache/spark' (an image), 'Apache Spark / Delta Lake': no."""
    parts = re.split(r"/|\s(?:with|and|\+)\s", re.sub(r"\([^)]*\)", "", name))
    return all(re.fullmatch(SPARK_ITSELF, part.strip(), re.I) for part in parts)


def answer_version(text: object) -> str | None:
    """A version from an ask answer -> normalized spec, or None. The whole string must be one spec plus an
    optional "(note)"; "3.5.1 || 4.0.0", prose, or a note naming an alternative ("3.5.1 (or 4.0.0)") stays None."""
    ver = re.fullmatch(rf"({SPEC})(?:\s*\(([^)]*)\))?", str(text or "").strip())
    if not ver or (ver.group(2) and re.search(r"\bor\b|\|\||\beither\b|\balternativ", ver.group(2), re.I)):
        return None
    return _spec(ver.group(1))


def answer_languages(entries: Iterable[object] | None) -> tuple[dict[str, int | None], dict[str, str], list[str]]:
    """({language: None}, {language: version}, [text per entry]) from an ask answer's `languages`.
    Entries are {"name", "version"} objects, or bare strings like "Scala 2.13" (answers from before the
    trailer asked for language versions, or models that ignore the shape)."""
    langs: dict[str, int | None] = {}  # same shape as build style's {language: LOC}; an answer has no LOC
    versions: dict[str, str] = {}
    texts: list[str] = []
    for entry in entries if isinstance(entries, list) else []:  # a model can put anything here
        if isinstance(entry, dict):
            name, ver = str(entry.get("name") or ""), answer_version(entry.get("version"))
            texts.append(" ".join(str(v) for v in entry.values()))
        else:
            name, ver = str(entry), None
            texts.append(name)
        if not name.strip():
            continue
        if not ver:  # "Java 17 (Eclipse Temurin)": the version follows the name
            rest = re.match(r"\s*[A-Za-z][\w+#]*\s+(.*)", name)
            ver = answer_version(rest.group(1)) if rest else None
        lang = language_name(name)
        langs.setdefault(lang, None)
        if ver:
            versions.setdefault(lang, ver)
    return langs, versions, texts


def inspect_answer(ans: dict[str, Any]) -> AnswerFacts:
    """(languages, libraries, tool_versions, pins, language_versions) from an ask-style answer,
    using the same LIBS labels."""
    comps = [c for c in ans.get("components") or [] if isinstance(c, dict) and c.get("name")]
    comps = [part for c in comps for part in split_component(c)]
    libs, candidates = set(), collections.defaultdict(list)
    for i, c in enumerate(comps):
        name = str(c["name"])
        ver = answer_version(c.get("version"))
        # code regexes catch `pyspark` / `confluent-kafka`; the bare label catches prose like "Apache Spark"
        hits = {label for rx, label in LIBS.items()
                if re.search(rx, name, re.I) or re.search(rf"\b{re.escape(label)}\b", name, re.I)}
        libs |= hits
        for label in hits:
            if ver and (label not in ("Spark", "Spark Structured Streaming") or is_spark(name)):
                candidates[label].append((len(hits), i, ver))
    # A component that hits several labels is usually a connector (spark-sql-kafka, flink-connector-kafka),
    # so for each label prefer a component that hits only that label, then the first one listed.
    tool_versions = {label: min(cs)[2] for label, cs in candidates.items()}
    langs, lang_versions, lang_texts = answer_languages(ans.get("languages"))
    # "Spark SQL", "SQL (Spark SQL)" or "Java (runtime for Spark)" as a language still means the stack uses Spark
    if any(re.search(r"\bspark\b", t, re.I) for t in lang_texts):
        libs.add("Spark")
    pins = {str(c["name"]).lower(): str(c["version"]) for c in comps if c.get("version")}
    return langs, sorted(libs), tool_versions, pins, lang_versions


def summarize(stream: str, workdir: Path, style: str = "build") -> Result:
    """Cursor: `started` tool_call events (key = tool). Others: tool_use blocks."""
    tools: Counter[str] = Counter()
    shell_cmds: list[str] = []
    result: dict[str, Any] = {}
    served: str | None = None
    for line in stream.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("type") == "tool_call" and ev.get("subtype") == "started":
            for name, body in ev["tool_call"].items():
                if name.endswith("ToolCall"):
                    tools[name[: -len("ToolCall")]] += 1
                    if name == "shellToolCall":
                        shell_cmds.append(body.get("args", {}).get("command", ""))
        elif ev.get("type") == "assistant":
            for c in ev.get("message", {}).get("content", []):
                if isinstance(c, dict) and c.get("type") == "tool_use":
                    tools[c["name"].lower()] += 1
                    if c["name"].lower() in ("bash", "shell"):
                        shell_cmds.append(c.get("input", {}).get("command", ""))
        elif ev.get("type") == "system" and ev.get("subtype") == "init" and ev.get("model"):
            served = served or ev["model"]  # what actually ran, e.g. when `claude` uses its default model
        elif ev.get("type") == "result":
            result = ev
    answer, invalid = None, False
    langs: dict[str, int | None]
    lang_versions: dict[str, str]
    if style == "ask":
        answer = parse_answer(result.get("result") or "")
        invalid = answer is None or not valid_answer(answer)
        langs, libs, tool_versions, pins, lang_versions = (
            inspect_answer(answer) if answer is not None and not invalid else ({}, [], {}, {}, {}))
        spark_v = tool_versions.get("Spark")
        udf = None  # an answer doesn't show it
    else:
        loc, libs = inspect_project(workdir)
        langs = dict(loc)
        lang_versions = {}  # build style doesn't detect language versions yet
        pins, docs = pinned_versions(workdir), docs_text(workdir)
        spark_v = spark_version(docs, pins) if "Spark" in libs else None
        tool_versions = {lib: v for lib in libs if (v := tool_version(lib, pins, docs, spark_v))}
        udf = uses_udf(workdir)
    return {
        "answer": answer,  # ask style: the parsed JSON (None if it didn't answer in JSON)
        "invalid_answer": invalid,  # ask style: no usable JSON; not an observation, kept out of the stats
        "languages": langs,
        "language_versions": lang_versions,  # ask style: language -> version it said it would target
        "libraries": libs,
        "tool_versions": tool_versions,  # LIBS label -> version, for every detected library we found a version for
        "versions": pins,
        "spark_version": spark_v,
        "uses_udf": udf,  # build style: any UDF in the code it wrote; None (unknown) for ask style and old runs
        "tools": dict(tools.most_common()),
        "shell_commands": shell_cmds,
        "ok": bool(result) and not result.get("is_error", True) and not invalid,
        "api_ms": result.get("duration_api_ms"),
        "cost_usd": result.get("total_cost_usd"),
        "usage": result.get("usage", {}),
        "files": len(project_files(workdir)),
        "final": result.get("result") or "",  # the whole final message; for ask style, the raw answer
        "final_truncated": False,  # True only for runs recorded when just the last 600 characters were kept
        "served_model": served,  # from the stream's init event, when the CLI reports one
    }


# --- runs that never really ran: the agent CLI stopped because of its account, not because of anything in the task.
# Neither kind is recorded, so a rerun redoes them. Out of quota: pause and retry. Access blocked: skip and go on.
QUOTA_RX = re.compile(
    r"usage limit|rate[ _-]?limit|quota|too many requests|\b(?:error|status|code)\W{0,3}429\b|hit your [\w ]{0,30}limit"
    r"|\b(?:session|weekly|daily|monthly|spend(?:ing)?|plan|opus|sonnet) limit\b"
    r"|out of (?:extra usage|usage|credits?)|credit balance|insufficient (?:credits?|balance|funds)"
    r"|exceeded (?:the |your |its )?(?:\w+ ){0,2}(?:usage|quota|budget|spend|limit)", re.I)  # also AI gateways' caps
QUOTA_WARNING_RX = re.compile(r"approaching|you've used \d|close to|now using extra usage", re.I)  # still running
# a policy block (an AI gateway, an org admin) or failed auth: waiting won't fix it. Checked after QUOTA_RX, so a
# block that says why ("blocked as you have exceeded the usage ...") counts as quota.
BLOCKED_RX = re.compile(
    r"\baccess (?:to [^.]{0,60}?)?(?:is |was |has been )?(?:blocked|denied|revoked|forbidden)|\bblocked by\b"
    r"|\b(?:not allowed|not permitted|disallowed|forbidden|denied) by\b|\b(?:error|status|code)\W{0,3}40[13]\b"
    r"|\b40[13] (?:forbidden|unauthori[sz]ed)|not logged in|invalid (?:api key|x-api-key|token|credentials)"
    r"|authentication (?:failed|error)|oauth token (?:has been )?(?:revoked|expired)", re.I)
QUOTA_EXIT = 75  # EX_TEMPFAIL from sysexits.h: try again later
BLOCKED_EXIT = 77  # EX_NOPERM from sysexits.h: permission denied
# stricter quotas than a pause outlasts: on the first quota error, skip the model's remaining runs instead of pausing
SKIP_ON_QUOTA = ("cortex",)
EXPORT_EVERY = 60  # seconds between report.md / results.json rewrites; the tally is rewritten after every run


class RunNotRecorded(Exception):
    """The agent CLI stopped because of its account, so the run says nothing about the agent."""


class QuotaExhausted(RunNotRecorded):
    """Out of quota: a usage limit, rate limit, spending cap or no credits. Comes back with time."""


class AccessBlocked(RunNotRecorded):
    """Blocked by a policy (an AI gateway, an org admin) or failed auth. Doesn't come back by waiting."""


# Claude Code's `error` on the assistant message a run ends with
CLAUDE_ERRORS: dict[str, type[RunNotRecorded]] = {
    "rate_limit": QuotaExhausted, "billing_error": QuotaExhausted, "authentication_failed": AccessBlocked}


def cli_error(stream: str, stderr: str, returncode: int | None) -> tuple[type[RunNotRecorded], str] | None:
    """(QuotaExhausted or AccessBlocked, why) when a run stopped because of its account, else None. Only a run that
    failed counts (non-zero exit or timeout, no result, or an error result), and only what the CLI itself said:
    stderr, non-JSON stdout, an error result or error event, or Claude Code's error on its last message. Never the
    agent's own messages, which can talk about rate limits or access control as part of the task."""
    texts: list[str] = []
    flagged: tuple[type[RunNotRecorded], str] | None = None
    result: dict[str, Any] | None = None
    for line in stream.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            ev = None
        if not isinstance(ev, dict):
            if not line.lstrip().startswith("{"):  # a cut-off event (a timeout mid-write) is still the agent's
                texts.append(line)  # not an event: the CLI talking, not the agent
        elif ev.get("type") == "result":
            result = ev
        elif ev.get("type") == "error":
            texts.append(json.dumps(ev))
        elif ev.get("type") == "assistant" and ev.get("error"):
            content = (ev.get("message") or {}).get("content") or []
            text = " ".join(str(c.get("text") or "") for c in content if isinstance(c, dict)).strip()
            if kind := CLAUDE_ERRORS.get(str(ev["error"])):
                flagged = flagged or (kind, text or str(ev["error"]))
            texts.append(text)
    if returncode == 0 and result is not None and not result.get("is_error"):
        return None  # a finished run, whatever it said along the way
    if flagged:
        return flagged
    if result is not None and result.get("is_error"):
        texts += [str(result.get("result") or ""), json.dumps(result.get("errors") or "")]
    lines = "\n".join([*texts, stderr]).splitlines()
    for line in lines:
        if QUOTA_RX.search(line) and not QUOTA_WARNING_RX.search(line):
            return QuotaExhausted, line.strip()[:300]
    for line in lines:
        if BLOCKED_RX.search(line):
            return AccessBlocked, line.strip()[:300]
    return None


def clock(t: float | None = None) -> str:
    """Local wall-clock time for log lines that span days: '2026-11-24 14:05 PST'."""
    return time.strftime("%Y-%m-%d %H:%M %Z", time.localtime(t))


def log(msg: str) -> None:
    print(msg, flush=True)


class Job(NamedTuple):
    header: str  # unique: "[i/n] task / variant / model"
    run: Run
    model: str
    rep: int


def schedule(jobs: Iterable[Job], start: Callable[[Job], Result], slots: dict[str, int], retries: int,
             wait_hours: float, sleep: Callable[[float], None] = time.sleep
             ) -> Generator[tuple[Job, str, Result | None], None, None]:
    """Run start(job) on worker threads, up to slots[style] at once, yielding (job, outcome, result) as each ends.
    Outcome is ok (with the result), blocked, skipped, gave up, or not started. Only this thread decides anything:
    on a quota error nothing new starts, and once the runs going end it pauses wait_hours and retries, up to
    `retries` times a job. SKIP_ON_QUOTA models skip the rest of their jobs instead; a job that gives up leaves
    everything not yet started. A job that crashes stops new ones too, and is raised once the runs going end;
    ^C, a kill, or the caller stopping kills the agents going, since nothing is left to record them."""
    queues: dict[str, collections.deque[Job]] = {style: collections.deque() for style in slots}
    for job in jobs:
        queues[job.run["style"]].append(job)
    tries: Counter[str] = Counter()  # header -> quota retries so far
    skipping: set[str] = set()
    running: dict[Future[Result], Job] = {}
    pausing = giving_up = False
    crash: Exception | None = None
    pool = ThreadPoolExecutor(sum(slots.values()))
    try:
        while True:
            if giving_up:
                for q in queues.values():
                    while q:
                        yield q.popleft(), "not started", None
            elif not pausing and not crash:
                for style, q in queues.items():
                    while q and sum(j.run["style"] == style for j in running.values()) < slots[style]:
                        job = q.popleft()
                        if job.model in skipping:
                            log(f"{job.header}: {job.model} is out of quota, skipping")
                            yield job, "skipped", None
                            continue
                        n = tries[job.header]
                        log(job.header + (f" (quota retry {n}/{retries})" if n else "") + " ...")
                        running[pool.submit(start, job)] = job
            if not running:
                if crash:
                    raise crash
                if not pausing or giving_up:
                    return
                log(f"{clock()}: pausing {wait_hours:g}h, until {clock(time.time() + wait_hours * 3600)}, "
                    "then retrying the runs that ran out of quota")
                sleep(wait_hours * 3600)
                pausing = False
                continue
            ended, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in ended:
                job = running.pop(fut)
                try:
                    yield job, "ok", fut.result()
                except AccessBlocked as e:  # waiting won't fix it, so don't: skip this run and go on
                    log(f"{job.header}: {clock()}: ACCESS BLOCKED, not recorded, going on without pausing: {e}")
                    yield job, "blocked", None
                except QuotaExhausted as e:
                    log(f"{job.header}: {clock()}: OUT OF QUOTA, not recorded: {e}")
                    n = tries[job.header]
                    if job.model in SKIP_ON_QUOTA:
                        if job.model not in skipping:
                            log(f"{job.header}: skipping the rest of {job.model}'s runs instead of pausing; "
                                "the other models go on")
                        skipping.add(job.model)
                        yield job, "skipped", None
                    elif n == retries:
                        if retries:
                            log(f"{job.header}: still out of quota after {retries} quota "
                                f"retr{'y' if retries == 1 else 'ies'}; giving up")
                        giving_up = True
                        yield job, "gave up", None
                    else:
                        tries[job.header] += 1
                        queues[job.run["style"]].appendleft(job)
                        if not pausing and running:
                            log(f"{job.header}: no new runs start until the {len(running)} going end and a "
                                f"{wait_hours:g}h pause")
                        pausing = True
                except Exception as e:  # a bug or a full disk: nothing new starts; raised once the rest end
                    log(f"{job.header}: CRASHED: {e!r}")
                    crash = crash or e
    except BaseException:
        kill_agents()
        raise
    finally:
        pool.shutdown(cancel_futures=True)
        STOPPING.clear()  # no worker is left to start an agent


STDERR_TAIL = 2000  # characters of stderr the tally and report keep; all of it is in <model>.stderr.txt


def tail(text: str, limit: int, where: str) -> str:
    """The end of text, about `limit` characters, starting on a whole line (or failing that a whole word) and saying
    how much was cut and where the rest is, so a fragment like 'ocker compose' never passes for the whole thing."""
    if len(text) <= limit:
        return text
    kept = text[-limit:]
    if text[-limit - 1] != "\n" and (start := re.search(r"\n", kept[:-1]) or re.search(r"\s", kept[:-1])):
        kept = kept[start.end():]  # it began mid-line: start at its next line, or failing that its next word
    return f"[... {len(text) - len(kept):,} earlier characters cut; all of it is in {where}]\n{kept}"


def run_dir_name(model: str, rep: int) -> str:
    """Repeat 1 keeps the plain model name, so tallies and dirs from before --repeats line up."""
    return re.sub(r"[^\w.\-]", "_", model) + ("" if rep == 1 else f".rep{rep}")


LIVE: set[subprocess.Popen[str]] = set()  # agents running, so kill_agents can stop them
LIVE_LOCK = threading.Lock()
STOPPING = threading.Event()  # set by kill_agents, so an agent that starts after it is killed too


def kill(p: subprocess.Popen[str]) -> None:
    """The agent and everything it started: its MCP servers hold its pipes open."""
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (AttributeError, ProcessLookupError):  # Windows has no process groups; or they're gone
        p.kill()


def kill_agents() -> None:
    with LIVE_LOCK:
        STOPPING.set()
        for p in LIVE:
            kill(p)


def agent(cmd: list[str], cwd: str, timeout: int, env: dict[str, str] | None = None) -> tuple[str, str, int | None]:
    """subprocess.run with captured output and a timeout, but kill_agents can stop it: (stdout, stderr, exit code),
    or the output so far and None on a timeout. UTF-8 whatever the locale, a stray byte becoming U+FFFD."""
    with subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8",
                          errors="replace", start_new_session=True, env=env) as p:
        with LIVE_LOCK:
            if STOPPING.is_set():
                kill(p)
            LIVE.add(p)
        deadline = time.monotonic() + timeout
        try:
            while True:
                try:
                    out, err = p.communicate(timeout=min(DISK_POLL, deadline - time.monotonic()))
                    return out, err, p.returncode
                except subprocess.TimeoutExpired as e:  # its output so far, as bytes even in text mode
                    if time.monotonic() >= deadline:
                        kill(p)
                        p.wait()
                        out, err = (x.decode(errors="replace") if isinstance(x, bytes) else (x or "")
                                    for x in (e.stdout, e.stderr))
                        return out, err, None
                check_disk(Path(cwd))  # one run wrote 21G
        except BaseException:
            kill(p)
            raise
        finally:
            with LIVE_LOCK:
                LIVE.discard(p)


class OutOfDisk(OSError):
    pass


MIN_FREE = 1 << 30  # bytes, on every disk a run writes to
DISK_POLL = 10  # seconds between checks while an agent runs


def check_disk(*dirs: Path) -> None:
    for d in dict.fromkeys(dirs):
        while not d.exists():  # --out may not exist yet
            d = d.parent
        free = shutil.disk_usage(d).free
        if free < MIN_FREE:
            raise OutOfDisk(f"{free / 2**30:.2f} GB free on {d}, need {MIN_FREE / 2**30:g} GB")


def prune_dead_runs() -> None:
    """Delete run dirs a bakeoff killed outright left behind (it can't clean up after a kill -9); a live one's stay."""
    for d in WORK_ROOT.glob("bakeoff-*-*"):  # bakeoff-<pid>-<random>
        try:
            os.kill(int(d.name.split("-")[1]), 0)
        except ProcessLookupError:
            for parent, dirs, _ in os.walk(d):  # overlayfs leaves mode 0 dirs, and agents read-only ones
                for x in dirs:  # a symlink raises (Linux has no lchmod); a container's root-owned dir too
                    with contextlib.suppress(OSError, NotImplementedError):
                        os.chmod(os.path.join(parent, x), 0o700, follow_symlinks=False)
            shutil.rmtree(d, ignore_errors=True)
        except (ValueError, PermissionError):  # not a pid, or a live one someone else owns
            pass


def sandbox(cmd: list[str], scratch: Path, hide: tuple[Path, ...]) -> list[str]:
    """cmd under bubblewrap, writing only to `scratch` and /dev. Its /tmp and $HOME are in `scratch`: your dirs show
    through overlays that keep its writes, your files are copies, SCRATCH dirs are empty, `hide` (other runs) is
    empty. So nothing it does to ~ (a hook, an MCP server, 1288 runs' chats in ~/.cursor) outlives it. /dev stays,
    since /dev/shm holds logins."""
    home, fake = Path.home(), scratch / "home"
    fake.mkdir()
    args = ["bwrap", "--ro-bind", "/", "/", "--dev-bind", "/dev", "/dev", "--proc", "/proc", "--unshare-pid",
            "--die-with-parent", "--bind", str(scratch / "tmp"), "/tmp", "--bind", str(fake), str(home)]

    def overlay(d: Path) -> list[str]:
        layer = scratch / "layers" / d.relative_to(home)
        (layer / "up").mkdir(parents=True)
        (layer / "work").mkdir()
        return ["--overlay-src", str(d), "--overlay", str(layer / "up"), str(layer / "work"), str(d)]

    for p in home.iterdir():  # not one overlay on ~: a mount in it makes that EINVAL; mounts aren't shown
        if p in hide or p.name in SCRATCH or p.is_mount():
            continue
        if p.is_symlink():
            (fake / p.name).symlink_to(os.readlink(p))
        elif p.is_dir():
            args += overlay(p)
        elif p.is_file() and p.stat().st_size < KEEP_UNDER and os.access(p, os.R_OK):
            shutil.copy2(p, fake)
        elif p.is_file():  # read-only either way: a bind is cheaper for big files, and works for ones you can't read
            args += ["--ro-bind", str(p), str(p)]
    for d in SCRATCH:
        (scratch / "empty" / d).mkdir(parents=True)
        args += ["--bind", str(scratch / "empty" / d), str(home / d)]
    args += [a for d in SHOW_THROUGH if (home / d).is_dir() for a in overlay(home / d)]
    args += [a for d in SOCKETS if (home / d).is_dir() for a in ("--ro-bind", str(home / d), str(home / d))]
    args += [a for d in hide for a in ("--tmpfs", str(d))]
    return [*args, "--bind", str(scratch), str(scratch), *cmd]


def sandbox_error() -> str | None:
    """Why `sandbox` can't run here, else None."""
    WORK_ROOT.mkdir(parents=True, exist_ok=True)  # where runs keep their overlays: not every disk takes one
    with tempfile.TemporaryDirectory(prefix=f"bakeoff-{os.getpid()}-", dir=WORK_ROOT, ignore_cleanup_errors=True) as tmp:
        (Path(tmp) / "tmp").mkdir()
        cmd = sandbox(["true"], Path(tmp), ())
        try:
            p = subprocess.run(cmd, capture_output=True, text=True)
        except OSError as e:  # no bwrap
            return str(e)
        return (p.stderr.strip() or f"exit {p.returncode}") if p.returncode else None


def leave_out(d: str, names: list[str]) -> set[str]:
    """copytree ignore: build output, caches, virtualenvs, and files too big to be source."""
    def drop(p: Path) -> bool:
        if p.is_symlink():
            return False
        if p.is_dir():
            return p.name in ARTIFACTS or (p / "pyvenv.cfg").is_file()
        return p.is_file() and p.stat().st_size >= KEEP_UNDER
    return {n for n in names if drop(Path(d, n))}


def run_one(run: Run, model: str, root: Path, timeout: int, rep: int = 1, confine: bool = False) -> Result:
    wd = root / run["task"] / run["variant"] / run_dir_name(model, rep)
    check_disk(root, WORK_ROOT)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(wd, ignore_errors=True)  # partial dir from a crashed run
    wd.parent.mkdir(parents=True, exist_ok=True)
    prompt = run["prompt"]
    t0 = time.time()
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0))  # for version lag vs releases at run time
    # cleaned up even when it leaves read-only dirs
    with tempfile.TemporaryDirectory(prefix=f"bakeoff-{os.getpid()}-", dir=WORK_ROOT, ignore_cleanup_errors=True) as tmp:
        scratch, work = Path(tmp), Path(tmp) / "work"
        for d in ("work", "tmp", "uv"):
            (scratch / d).mkdir()
        cmd = extra_cmd(model, prompt) if is_extra(model) else [
            "agent", "-p", "--yolo", "--trust", "--model", model, "--output-format", "stream-json",
            "--workspace", str(work), prompt]
        # the run's under --no-sandbox too, and when your env points them at a shared cache
        env = {**os.environ, "UV_CACHE_DIR": str(scratch / "uv"), "TMPDIR": str(scratch / "tmp")}
        if confine:  # every earlier answer: --out's, the other runs' and the repo's
            cmd = sandbox(cmd, scratch, (root, WORK_ROOT, REPO_DIR))
        stream, err, code = agent(cmd, str(work), timeout, env)
        wall_s = round(time.time() - t0)
        stream_file = wd.parent / f"{wd.name}.stream.jsonl"  # before the copy, which can fail
        stream_file.write_text(stream, encoding="utf-8")
        stderr_file = wd.parent / f"{wd.name}.stderr.txt"
        stderr_file.write_text(err, encoding="utf-8")  # always, so an earlier attempt's never lingers
        (wd.parent / f"{wd.name}.prompt.txt").write_text(prompt, encoding="utf-8")
        try:
            shutil.copytree(work, wd, symlinks=True, dirs_exist_ok=True, ignore=leave_out)
        except shutil.Error as e:  # copies what it can, then lists what it couldn't (a FIFO, say)
            print(f"    warning: not copied to {wd}: {', '.join(Path(src).name for src, _, _ in e.args[0])}",
                  file=sys.stderr, flush=True)
        wd.chmod(0o755)  # not the temp dir's 0700
    # stderr too: a CLI can report a quota error, then hang until the timeout
    if failure := cli_error(stream, err, code):
        kind, reason = failure
        raise kind(f"{reason} (stream in {stream_file})")
    summary = summarize(stream, wd, run["style"])  # what's kept: a uv cache's pyspark isn't the agent using Spark
    status = "TIMEOUT" if code is None else f"exit {code}"
    if summary["invalid_answer"]:
        status += ", invalid answer"
    return {"task": run["task"], "variant": run["variant"], "style": run["style"], "mode": run["mode"],
            "preferred": run["preferred"], "model": model, "rep": rep, "started": started, "status": status,
            "wall_s": wall_s, "prompt_sha": run["prompt_sha"], "template_sha": run["template_sha"],
            "prompt": prompt,
            **summary, "stderr": tail(err, STDERR_TAIL, str(stderr_file.relative_to(root)))}


def language_label(r: Result, lang: str) -> str:
    """'Scala 2.13' when the run gave a language version, else just 'Scala'."""
    ver = (r.get("language_versions") or {}).get(lang)
    return f"{lang} {ver}" if ver else lang


def primary_language(r: Result) -> str:
    if r.get("invalid_answer"):
        return "INVALID ANSWER"
    lang = next(iter(r["languages"]), None)
    return language_label(r, lang) if lang else "-"


def preferred_cell(r: Result) -> str:
    """'Spark 3.5.1, Kafka unpinned' / 'vLLM NOT USED' for a prefer-mode run."""
    if r.get("invalid_answer"):
        return "INVALID ANSWER"
    return ", ".join(f"{t} {r['tool_versions'].get(t) or 'unpinned'}" if t in r["libraries"] else f"{t} NOT USED"
                     for t in r["preferred"]) or "-"


def udf_cell(r: Result) -> str:
    return "-" if r.get("uses_udf") is None else "yes" if r["uses_udf"] else "no"


def pivot(rows: Sequence[str], cols: Sequence[Group], header: Callable[[Group], str],
          cell: Callable[[Group, str], str]) -> list[str]:
    """Markdown table: one row per model, one column per (task, variant)."""
    lines = ["| model | " + " | ".join(header(c) for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for m in rows:
        lines.append(f"| {m} | " + " | ".join(cell(c, m) for c in cols) + " |")
    return lines


def col(g: Group, rs: Sequence[Result]) -> str:
    return g[0] + (" [ask]" if rs[0].get("style") == "ask" else "")


def run_label(r: Result) -> str:
    rep = r.get("rep") or 1
    return str(r["model"]) + ("" if rep == 1 else f" #{rep}")


def preview(text: str, limit: int) -> str:
    """A one-line preview for the report: the first line, at most `limit` characters, ending in '…' if anything
    was left out. The report is a summary; results.json and the shared CSV keep the whole text."""
    text = text.strip()
    short = text.split("\n", 1)[0][:limit]
    return short + (" …" if short != text else "")


def tally_cell(values: Sequence[str]) -> str:
    """One repeat: its value. Several: 'Spark 3.5.1 ×3; Spark 4.0.0 ×1', most common first."""
    if len(values) == 1:
        return values[0]
    return "; ".join(f"{v} ×{n}" for v, n in collections.Counter(values).most_common())


# --- convergence: do runs keep landing on the same stack? (cf. "Elias in the Lighthouse, Again?",
# arXiv 2605.26492: the same prompt, sampled many times, collapses onto a few defaults)
NOT_A_CHOICE = {"tests"}  # every prompt asks for tests, so this label says nothing about the stack


def stack(r: Result) -> frozenset[str]:
    return frozenset(r["libraries"]) - NOT_A_CHOICE


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def mean_similarity(runs: Sequence[Result], same_model: bool) -> str:
    """Mean pairwise Jaccard of library sets, over pairs from the same model (repeats) or from different models."""
    sims = [jaccard(stack(x), stack(y)) for i, x in enumerate(runs) for y in runs[i + 1:]
            if (x["model"] == y["model"]) == same_model]
    return f"{sum(sims) / len(sims):.2f}" if sims else "-"


def effective_choices(counter: Counter[Any]) -> float:
    """2^entropy: 1.0 when every run made the same choice, n when n choices were equally common."""
    n = sum(counter.values())
    return 2 ** -sum(c / n * math.log2(c / n) for c in counter.values()) if n else 0.0


def modal(counter: Counter[T]) -> tuple[T, str]:
    value, count = counter.most_common(1)[0]
    return value, f"{count}/{sum(counter.values())}"


def convergence(groups: Sequence[Group], by_group: dict[Group, list[Result]],
                valid: dict[Group, list[Result]]) -> list[str]:
    lines = ["## Convergence: how often runs land on the same stack", "",
             "Over valid runs, ignoring the `tests` label. **Top stack**: the most common exact library set. "
             "**Effective stacks**: 2^entropy of the library-set distribution (1 = every run picked the same "
             "set). **Jaccard**: mean pairwise library-set overlap between repeats of one model, and between "
             "runs of different models; if `across` is close to `within`, the models share a default. "
             "**Top answer**: the most common primary language (float) or preferred-tool versions (prefer).", "",
             "| task / variant | runs | models | top stack | effective stacks | Jaccard within model "
             "| Jaccard across models | top answer |", "|---|---|---|---|---|---|---|---|"]
    for g in groups:
        rs = valid[g]
        if not rs:
            continue
        stacks = collections.Counter(stack(r) for r in rs)
        top, share = modal(stacks)
        answer = collections.Counter(preferred_cell(r) if r["preferred"] else primary_language(r) for r in rs)
        a, a_share = modal(answer)
        lines.append(f"| {g[0]} / {g[1]} | {len(rs)} | {len({r['model'] for r in rs})} "
                     f"| {', '.join(sorted(top)) or '-'} ({share}) | {effective_choices(stacks):.1f} "
                     f"| {mean_similarity(rs, True)} | {mean_similarity(rs, False)} | {a} ({a_share}) |")
    # task-independent defaults: libraries at least half the float runs of every task picked
    for style in dict.fromkeys(by_group[g][0].get("style", "build") for g in groups):
        floating = [g for g in groups if by_group[g][0]["mode"] == "float"
                    and by_group[g][0].get("style", "build") == style and valid[g]]
        if len(floating) < 2:
            continue
        libs = {lib for g in floating for r in valid[g] for lib in stack(r)}
        core = sorted(lib for lib in libs
                      if all(sum(lib in stack(r) for r in valid[g]) >= len(valid[g]) / 2 for g in floating))
        lines += ["", f"Used by at least half the float runs of every task ({style}, {len(floating)} tasks): "
                      + (", ".join(core) or "none")]
    return lines + [""]


def report(results: Sequence[Result]) -> str:
    groups = list(dict.fromkeys((r["task"], r["variant"]) for r in results))
    by_group = {g: [r for r in results if (r["task"], r["variant"]) == g] for g in groups}
    valid = {g: [r for r in rs if not r.get("invalid_answer")] for g, rs in by_group.items()}  # stats skip these
    models = list(dict.fromkeys(r["model"] for r in results))
    cells: dict[tuple[str, str, str], list[Result]] = collections.defaultdict(list)  # one run per repeat
    for r in sorted(results, key=lambda r: r.get("rep") or 1):
        cells[(r["task"], r["variant"], r["model"])].append(r)

    def shown(g: Group, m: str, fn: Callable[[Result], str]) -> str:
        runs = cells.get((*g, m))
        return tally_cell([fn(r) for r in runs]) if runs else ""

    lines = ["# Agent DE bakeoff", "", f"tasks: {', '.join(dict.fromkeys(t for t, _ in groups))}", ""]

    prefer = [g for g in groups if by_group[g][0]["mode"] == "prefer"]
    if prefer:
        lines += ["## Prefer mode: versions of the tools we asked for", "",
                  "`NOT USED` means the agent ignored the instruction; `unpinned` means it used the tool "
                  "without a version we could find; a range like `>=3.5` is shown as a range. `INVALID ANSWER` "
                  "(ask style) means the reply had no usable JSON; those runs are left out of the counts.", ""]
        lines += pivot(models, prefer, lambda g: f"{col(g, by_group[g])} ({', '.join(by_group[g][0]['preferred'])})",
                       lambda g, m: shown(g, m, preferred_cell))
        spread: dict[str, Counter[str]] = collections.defaultdict(Counter)
        for g in prefer:
            for r in valid[g]:
                for t in r["preferred"]:
                    spread[t + (" [ask]" if r.get("style") == "ask" else "")][r["tool_versions"].get(t, "unpinned") if t in r["libraries"] else "NOT USED"] += 1
        lines += ["", "### Version spread across all prefer-mode runs", ""]
        lines += [f"- **{t}**: " + ", ".join(f"{v} ×{n}" for v, n in c.most_common()) for t, c in spread.items()]
        lines.append("")

    floating = [g for g in groups if by_group[g][0]["mode"] == "float"]
    if floating:
        lines += ["## Float mode: primary language", ""]
        lines += pivot(models, floating, lambda g: col(g, by_group[g]), lambda g, m: shown(g, m, primary_language))
        counts = {g: collections.Counter(lib for r in valid[g] for lib in r["libraries"]) for g in floating}
        libs = sorted({lib for c in counts.values() for lib in c}, key=lambda lib: -sum(c[lib] for c in counts.values()))
        lines += ["", "## Float mode: library use by task (runs using it / runs)", "",
                  "| library | " + " | ".join(col(g, by_group[g]) for g in floating) + " |", "|---" * (len(floating) + 1) + "|"]
        for lib in libs:
            lines.append(f"| {lib} | " + " | ".join(
                f"{counts[g][lib]}/{len(valid[g])}" if counts[g][lib] else "" for g in floating) + " |")
        lines.append("")

    lines += convergence(groups, by_group, valid)

    for g in groups:
        rs = by_group[g]
        lines += [f"## {g[0]} / {g[1]}", "",
                  "| model | status | wall s | files | languages | libraries | UDFs | preferred | tool versions |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in rs:
            langs = ", ".join(language_label(r, k) + ("" if v is None else f" ({v} LOC)")
                              for k, v in r["languages"].items()) or "-"
            tv = ", ".join(f"{k} {v}" for k, v in list(r["tool_versions"].items())[:12]) or "-"
            tv += ", …" if len(r["tool_versions"]) > 12 else ""
            lines.append(f"| {run_label(r)} | {r['status']} | {r['wall_s']} | {r['files']} | {langs} "
                         f"| {', '.join(r['libraries']) or '-'} | {udf_cell(r)} | {preferred_cell(r)} | {tv} |")
        for r in rs:
            lines += ["", f"### {g[0]} / {g[1]} / {run_label(r)}",
                      f"started: {r.get('started') or '?'}, served model: {r.get('served_model') or '?'}, "
                      f"prompt {r.get('prompt_sha') or '?'} (task file {r.get('template_sha') or '?'}), "
                      f"harness {r.get('harness_commit') or '?'}",
                      f"languages: {r['languages']}",
                      f"language versions: {r.get('language_versions') or {}}",
                      f"libraries: {r['libraries']}", f"tool versions: {r['tool_versions']}",
                      f"pinned: {r['versions']}", f"agent tools: {r['tools']}", f"usage: {r['usage']}"]
            cmds = r["shell_commands"]
            lines += [f"- `{preview(c, 160)}`" for c in cmds[:15]]
            if len(cmds) > 15:
                lines.append(f"- … and {len(cmds) - 15} more shell command(s), all in results.json")
            if r["final"]:  # for ask style, this is the answer as the agent wrote it
                head = "final message" + (" (only its last 600 characters were recorded)" if r.get("final_truncated")
                                          else "")
                lines += ["", head + ":", "", "> " + r["final"].replace("\n", "\n> ")]
            if r["stderr"].strip():
                lines += ["", "stderr tail:", "", "    " + r["stderr"].strip().replace("\n", "\n    ")]
        lines.append("")
    return "\n".join(lines)


PLAIN = ("task", "variant", "style", "mode", "model", "status")  # every other column is JSON-encoded


def load_tally(path: Path) -> list[Result]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        rows = [{k: v if k in PLAIN else (json.loads(v) if v else None) for k, v in row.items()}
                for row in csv.DictReader(f)]
    for r in rows:  # rows written before tasks / modes existed
        r["task"] = r.get("task") or LEGACY_TASK
        r["variant"] = r.get("variant") or LEGACY
        r["mode"] = r.get("mode") or LEGACY
        r["style"] = r.get("style") or "build"
        r["rep"] = r.get("rep") or 1  # rows from before --repeats
        r["preferred"] = r.get("preferred") or []
        r["tool_versions"] = r.get("tool_versions") or (
            {"Spark": r["spark_version"]} if r.get("spark_version") else {})
    return rows


def write_tally(path: Path, results: Sequence[Result]) -> None:
    """Rewrite the whole tally (it's small) so a column added later never misaligns old rows."""
    fields = list(dict.fromkeys(k for r in results for k in r))
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow({k: v if k in PLAIN else json.dumps(v) for k, v in r.items()})
    tmp.replace(path)


# --- shared observations CSV: every run from every --out, in one long-format file for later analytics
SHARED_CSV = os.environ.get("BAKEOFF_SHARED_CSV") or str(REPO_DIR / "data" / "observations.csv")
SHARED_FIELDS = ["run_id", "out", "out_id", "started", "task", "variant", "style", "mode", "preferred", "model",
                 "served_model", "rep", "prompt_sha", "template_sha", "harness_commit", "status", "ok",
                 "invalid_answer", "kind", "name", "version", "value"]


class OutDir(NamedTuple):
    """An --out dir as the shared CSV sees it: its name, for people, and a persistent id, for run ids."""
    name: str
    id: str


def out_dir(root: Path) -> OutDir:
    """root's OutDir. The id is random, made on first use and kept in <root>/.bakeoff-id, so it moves with the
    folder and differs between folders, even same-named ones (every machine's default is `bakeoff`)."""
    marker = root / ".bakeoff-id"
    if not marker.exists():
        tmp = root / f".bakeoff-id.{uuid.uuid4().hex}"
        tmp.write_text(uuid.uuid4().hex[:16] + "\n")
        try:
            os.link(tmp, marker)  # atomic create-if-absent, so a concurrent bakeoff never reads a half-written id
        except FileExistsError:
            pass
        finally:
            tmp.unlink()
    return OutDir(root.name, marker.read_text().strip())


def run_id(r: Result, out: OutDir) -> str:
    """Stable for a finished run (a tally row syncs to the same id, even after its --out dir moves or is renamed),
    and distinct between runs: it hashes the --out dir's persistent id, the cell and repeat, and what the run
    measured, so even runs from tallies that predate `started` can't collide across dirs."""
    key = [out.id, r["task"], r["variant"], r.get("style"), r["model"], r.get("rep") or 1, r.get("started") or "",
           r.get("wall_s"), r.get("status"), r.get("api_ms"), r.get("cost_usd"), r.get("files"),
           json.dumps(r.get("usage") or {}, sort_keys=True)]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]


def one_line(v: object) -> str:
    """CSV-safe scalar: no raw newlines, so every observation is one physical line for any CSV reader. Never cut."""
    return "" if v is None else str(v).replace("\\", "\\\\").replace("\r", "\\r").replace("\n", "\\n")


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """{'cache_creation': {'ephemeral_5m_input_tokens': 3}} -> {'cache_creation.ephemeral_5m_input_tokens': 3}"""
    flat: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            flat.update(flatten(v, f"{prefix}{k}."))
        else:
            flat[f"{prefix}{k}"] = v
    return flat


def observations(r: Result, out: OutDir) -> list[dict[str, Any]]:
    """One row per fact about a run: kind = run | usage | language | library | preferred | pin | agent_tool |
    shell_command | answer_component | answer_language | rationale | response | prompt. No value is ever cut."""
    base = {"run_id": run_id(r, out), "out": out.name, "out_id": out.id, "started": r.get("started") or "", "task": r["task"],
            "variant": r["variant"], "style": r.get("style") or "", "mode": r.get("mode") or "",
            "preferred": "+".join(r.get("preferred") or []), "model": r["model"],
            "served_model": r.get("served_model") or "", "rep": r.get("rep") or 1,
            "prompt_sha": r.get("prompt_sha") or "", "template_sha": r.get("template_sha") or "",
            "harness_commit": r.get("harness_commit") or "", "status": r.get("status") or "",
            "ok": int(bool(r.get("ok"))), "invalid_answer": int(bool(r.get("invalid_answer")))}
    rows = []

    def add(kind: str, name: object = "", version: object = "", value: object = "") -> None:
        rows.append({**base, "kind": kind, "name": one_line(name), "version": one_line(version),
                     "value": one_line(value)})

    for k in ("wall_s", "api_ms", "cost_usd", "files", "spark_version"):
        add("run", k, value=r.get(k))
    if r.get("uses_udf") is not None:  # missing is unknown, not "no"
        add("run", "uses_udf", value=int(r["uses_udf"]))
    usage = r.get("usage")
    for k, v in flatten(usage if isinstance(usage, dict) else {}).items():  # nested counters too
        if isinstance(v, int | float):
            add("usage", k, value=v)
    for lang, loc in (r.get("languages") or {}).items():
        add("language", lang, (r.get("language_versions") or {}).get(lang), loc)
    tool_versions = r.get("tool_versions") or {}
    for lib in r.get("libraries") or []:
        add("library", lib, tool_versions.get(lib), 1)
    for t in r.get("preferred") or []:
        add("preferred", t, tool_versions.get(t), int(t in (r.get("libraries") or [])))
    for pkg, ver in (r.get("versions") or {}).items():
        add("pin", pkg, ver)
    for tool, n in (r.get("tools") or {}).items():
        add("agent_tool", tool, value=n)
    for i, c in enumerate(r.get("shell_commands") or []):
        add("shell_command", i, value=c)
    ans = r.get("answer")
    if isinstance(ans, dict):  # ask style: the raw answer, before any normalization
        comps, langs = ans.get("components"), ans.get("languages")
        for c in comps if isinstance(comps, list) else []:
            if isinstance(c, dict):
                add("answer_component", c.get("name"), c.get("version"), c.get("role"))
        for entry in langs if isinstance(langs, list) else []:
            name, ver = (entry.get("name"), entry.get("version")) if isinstance(entry, dict) else (entry, "")
            add("answer_language", name, ver)
        if ans.get("rationale"):
            add("rationale", value=ans["rationale"])
    if r.get("final") and not r.get("final_truncated"):  # the whole final message; for ask style, the raw answer,
        add("response", value=r["final"])  # so an answer we couldn't parse is still there to read
    if r.get("prompt"):
        add("prompt", r.get("prompt_sha"), value=r["prompt"])  # the exact text, so a sha is never opaque
    return rows


def shared_kinds(path: Path) -> dict[str, set[str]]:
    """run_id -> the kinds of fact the shared CSV has for that run."""
    kinds: dict[str, set[str]] = collections.defaultdict(set)
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                kinds[row["run_id"]].add(row["kind"])
    return dict(kinds)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def append_shared(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Append one run's rows all or nothing, under an exclusive lock so several bakeoffs can share one file.
    If the write fails partway (a full disk, say), the file is cut back to where it was, so no run is ever half
    exported: shared_kinds would see its id and sync_shared would never add the missing rows."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        if sys.platform != "win32":
            fcntl.flock(fd, fcntl.LOCK_EX)
        start = os.fstat(fd).st_size
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=SHARED_FIELDS)
        if start == 0:
            w.writeheader()
        w.writerows(rows)
        try:
            _write_all(fd, buf.getvalue().encode("utf-8"))
        except BaseException:
            os.ftruncate(fd, start)
            raise
    finally:
        os.close(fd)


LATE_KINDS = {"response"}  # kinds of fact added after runs were exported without them: sync adds them to those runs


def sync_shared(path: Path, results: Sequence[Result], out: OutDir) -> tuple[int, int]:
    """Add any run in this tally that the shared CSV doesn't have yet (older runs, or a new shared file), and any
    LATE_KINDS fact a run already there is missing. -> (runs added, runs given late facts)."""
    have = shared_kinds(path)
    rows: list[dict[str, Any]] = []
    added = filled = 0
    for r in results:
        facts = observations(r, out)
        kinds = have.get(run_id(r, out))
        if kinds is None:
            rows += facts
            added += 1
        elif late := [row for row in facts if row["kind"] in LATE_KINDS - kinds]:
            rows += late
            filled += 1
    append_shared(path, rows)
    return added, filled


OLD_FINAL_CAP = 600  # runs recorded before whole final messages were kept have only this many, the last ones


def final_message(stream: str) -> str | None:
    """The final message in a saved stream (its last result event's), or None if it has no result event."""
    final = None
    for line in stream.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if isinstance(ev, dict) and ev.get("type") == "result":
            final = str(ev.get("result") or "")
    return final


def recover_finals(results: Sequence[Result], root: Path) -> int:
    """Rows recorded when only a final message's last 600 characters were kept often start mid-word ('ocker
    compose'). Restore the whole message from the run's saved stream when that stream's message ends with what was
    recorded; otherwise mark the row final_truncated. Every row gets final_truncated set. -> rows restored."""
    restored = 0
    for r in results:
        if r.get("final_truncated") is not None:
            continue
        final = r.get("final") or ""
        r["final_truncated"] = len(final) >= OLD_FINAL_CAP  # shorter ones were never cut
        if not r["final_truncated"]:
            continue
        stream = root / r["task"] / r["variant"] / f"{run_dir_name(r['model'], r.get('rep') or 1)}.stream.jsonl"
        try:
            whole = final_message(stream.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
        if whole is not None and whole.endswith(final):  # the same run, not a later attempt that overwrote it
            r["final"], r["final_truncated"] = whole, False
            restored += 1
    return restored


def harness_commit() -> str:
    """Git commit of this script + prompts, with -dirty if either has uncommitted changes."""
    here = str(REPO_DIR)
    try:
        head = subprocess.run(["git", "-C", here, "rev-parse", "--short=12", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", here, "status", "--porcelain", "--", Path(__file__).name, "prompts"],
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""
    return head + ("-dirty" if dirty else "")


def canonical(tool: str) -> str:
    label = LABELS.get(tool.lower())
    if not label:
        print(f"warning: {tool!r} isn't a LIBS label, so the report can't tell whether it was used", file=sys.stderr)
    return label or tool


def plan_runs(tasks: dict[str, Task], styles: Sequence[str], modes: Sequence[str],
              prefer_override: list[str] | None) -> list[Run]:
    runs = []
    for task, (prefer, body, template_sha) in tasks.items():
        tools = prefer_override or [canonical(t) for t in prefer]
        if "prefer" in modes and not tools:
            print(f"warning: {task} has no `prefer:` header and no --prefer given; skipping prefer mode",
                  file=sys.stderr)
        for style in styles:
            for mode in modes:
                if mode == "prefer" and not tools:
                    continue
                used = tools if mode == "prefer" else []
                prompt = render(body, mode, used)
                if style == "ask":
                    prompt = ASK.replace("{task}", prompt.rstrip("\n"))
                # prompt_sha: the exact text the agent got (task file + mode line + ask trailer);
                # template_sha: the task file alone, so edits to a task show up across all its variants
                runs.append({"task": task, "style": style, "mode": mode, "preferred": used,
                             "variant": variant_name(style, mode, used), "prompt": prompt,
                             "prompt_sha": sha(prompt), "template_sha": template_sha})
    return runs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="bakeoff",
                    help="run root; each run gets a fresh <out>/<task>/<variant>/<model>. Rerun with the same dir to resume")
    ap.add_argument("--csv", help="running tally (default <out>/tally.csv); runs already in it are skipped")
    ap.add_argument("--shared-csv", default=SHARED_CSV,
                    help="long-format observations CSV that every run from every --out appends to, for analytics "
                         "across runs (default $BAKEOFF_SHARED_CSV or %(default)s; '' turns it off)")
    ap.add_argument("--tasks", help="comma-separated task names (prompts/<name>.md) or prompt file paths; default all")
    ap.add_argument("--prompts-dir", default=str(PROMPTS_DIR), help="where task prompts live (default %(default)s)")
    ap.add_argument("--mode", choices=(*MODES, "both"), default="both",
                    help="float: agent picks the stack (we track tools). prefer: we name the stack (we track versions)")
    ap.add_argument("--style", choices=(*STYLES, "both"), default="build",
                    help="build: agent writes the code (we inspect it). ask: cheaper, agent only lists what it "
                         "would use, as JSON")
    ap.add_argument("--prefer", help="comma-separated tools for prefer mode, overriding every task's `prefer:` header")
    ap.add_argument("--models", help="comma-separated; default is every model from `agent --list-models` plus "
                                     "cortex and claude. claude:<model> (e.g. claude:haiku) picks the Claude model")
    ap.add_argument("--match", help="regex filter on the model list (e.g. 'sonnet|opus')")
    ap.add_argument("--no-extras", action="store_true", help="skip the cortex + claude runs at the end")
    ap.add_argument("--timeout", type=int, default=3600, help="per-run seconds")
    ap.add_argument("--quota-wait", type=float, default=24,
                    help="hours to pause when an agent CLI is out of quota, before retrying that run "
                         "(default %(default)g). Quota-stopped runs are never recorded, so a rerun redoes them")
    ap.add_argument("--quota-retries", type=int, default=10,
                    help="how many times to pause and retry a run that keeps hitting the quota before stopping "
                         "with exit code 75 (default %(default)s; 0 stops at the first quota error). Cortex "
                         "never pauses: its first quota error skips the rest of its runs")
    ap.add_argument("--repeats", type=int, default=3,
                    help="runs per (task, variant, model) (default %(default)s), to measure how consistent each "
                         "model's choices are. "
                         "All repeat-1 runs go first, then repeat 2, and so on. Raising it on a resumed run adds "
                         "only the new repeats")
    ap.add_argument("--ask-jobs", type=int, default=20, help="ask runs at once (default %(default)s)")
    ap.add_argument("--build-jobs", type=int, default=10, help="build runs at once (default %(default)s)")
    ap.add_argument("--no-sandbox", action="store_true",
                    help="run agents unconfined: without bubblewrap they can write anywhere you can")
    ap.add_argument("--dry-run", action="store_true", help="print the (task, variant, model) runs and exit")
    ap.add_argument("--print-prompts", action="store_true", help="print each rendered prompt and exit")
    a = ap.parse_args()

    modes = MODES if a.mode == "both" else (a.mode,)
    prefer = [canonical(t.strip()) for t in a.prefer.split(",") if t.strip()] if a.prefer else None
    styles = STYLES if a.style == "both" else (a.style,)
    runs = plan_runs(load_tasks(a.tasks, Path(a.prompts_dir)), styles, modes, prefer)
    if a.print_prompts:
        for run in runs:
            print(f"===== {run['task']} / {run['variant']} =====\n{run['prompt']}")
        return 0

    root = Path(a.out).resolve()
    tally = Path(a.csv) if a.csv else root / "tally.csv"
    results = load_tally(tally)
    shared = Path(a.shared_csv) if a.shared_csv else None
    done = {(r["task"], r["variant"], r["model"], r["rep"]) for r in results}

    models = a.models.split(",") if a.models else list_models()
    if not a.no_extras and not a.models:
        models += list(EXTRAS)
    bad = [m for m in models if m.startswith("cortex:")]
    if bad:
        sys.exit(f"only claude takes a :<model> suffix: {', '.join(bad)}")
    if a.match:
        models = [m for m in models if re.search(a.match, m)]
    models = list(dict.fromkeys(models))  # a model twice would run twice at once, in the same dir
    if a.repeats < 1:
        sys.exit("--repeats must be at least 1")
    if a.quota_wait < 0 or a.quota_retries < 0:
        sys.exit("--quota-wait and --quota-retries can't be negative")
    if a.ask_jobs < 1 or a.build_jobs < 1:
        sys.exit("--ask-jobs and --build-jobs must be at least 1")
    todo = [(run, m, rep) for rep in range(1, a.repeats + 1) for run in runs for m in models]
    if a.dry_run:
        for run, m, rep in todo:
            print(f"{run['task']}\t{run['variant']}\t{m}" + (f"\trep {rep}" if a.repeats > 1 else "")
                  + ("\t(done)" if (run["task"], run["variant"], m, rep) in done else ""))
        return 0
    if not a.no_sandbox and (why := sandbox_error()):
        sys.exit(f"bubblewrap can't keep agents to their run dir here ({why}): it needs bwrap 0.11+ and unprivileged "
                 "user namespaces. Or pass --no-sandbox")
    prune_dead_runs()

    root.mkdir(parents=True, exist_ok=True)
    out = out_dir(root)
    harness = harness_commit()
    if any(r.get("final_truncated") is None for r in results):  # rows from before whole final messages were kept
        restored = recover_finals(results, root)
        write_tally(tally, results)
        if restored:
            print(f"restored the whole final message of {restored} earlier run(s) from their saved streams",
                  flush=True)
    if shared:
        added, filled = sync_shared(shared, results, out)
        if added:
            print(f"added {added} earlier run(s) from {tally} to {shared}", flush=True)
        if filled:
            print(f"added the whole final message of {filled} earlier run(s) to {shared}", flush=True)
    out_of_quota: str | None = None  # the model we gave up on, and how many runs that left undone
    left = 0
    blocked: Counter[str] = Counter()  # model -> runs skipped because its access was blocked
    quota_skipped: Counter[str] = Counter()  # SKIP_ON_QUOTA model -> runs skipped once it ran out of quota

    def export() -> None:
        (root / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
        (root / "report.md").write_text(report(results), encoding="utf-8")

    jobs = [Job(f"[{i}/{len(todo)}] {run['task']} / {run['variant']} / {m}" + (f" #{rep}" if rep > 1 else ""),
                run, m, rep)
            for i, (run, m, rep) in enumerate(todo, 1) if (run["task"], run["variant"], m, rep) not in done]
    if len(jobs) < len(todo):
        log(f"{len(todo) - len(jobs)} of {len(todo)} run(s) already in {tally}, skipping them")
    exported = time.monotonic()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(128 + signal.SIGTERM))  # so schedule can kill the agents
    # closed here, not whenever the generator is collected: exiting joins the worker threads, agents and all
    with contextlib.closing(schedule(jobs, lambda j: run_one(j.run, j.model, root, a.timeout, j.rep, not a.no_sandbox),
                                     {"ask": a.ask_jobs, "build": a.build_jobs},
                                     a.quota_retries, a.quota_wait)) as ends:
        try:
            for job, outcome, r in ends:
                if r is not None:
                    r["harness_commit"] = harness
                    log(f"{job.header}: {r['status']} {r['wall_s']}s langs={list(r['languages'])} "
                        f"libs={r['libraries']}" + (f" preferred: {preferred_cell(r)}" if r["preferred"] else ""))
                    results.append(r)
                    write_tally(tally, results)
                    if shared:
                        try:
                            append_shared(shared, observations(r, out))
                        except (OSError, ValueError, TypeError) as e:  # the next run's sync_shared backfills it
                            print(f"    warning: couldn't add this run to {shared}: {e}", file=sys.stderr,
                                  flush=True)
                    if time.monotonic() - exported > EXPORT_EVERY:
                        export()
                        exported = time.monotonic()
                elif outcome == "blocked":
                    blocked[job.model] += 1
                elif outcome == "skipped":
                    quota_skipped[job.model] += 1
                else:  # gave up, or never started because a model did
                    out_of_quota = out_of_quota or job.model
                    left += 1
        except OutOfDisk as e:  # runs already going finished and are recorded; a rerun picks up the rest
            sys.exit(f"OUT OF DISK SPACE: {e}. Free some space, then rerun with the same --out.")
        finally:
            if results:  # also repairs exports when a resumed run had nothing left to do
                export()
    if blocked:
        print(f"\nACCESS BLOCKED for {sum(blocked.values())} run(s), none of them recorded: "
              + ", ".join(f"{m} ×{n}" for m, n in blocked.most_common())
              + ". Fix access (an AI gateway or org policy, or the CLI's login), then rerun with the same --out to "
                "pick them up.", flush=True)
    if quota_skipped:
        print(f"\nSKIPPED, out of quota: {sum(quota_skipped.values())} run(s), none of them recorded: "
              + ", ".join(f"{m} ×{n}" for m, n in quota_skipped.most_common())
              + ". Rerun with the same --out once their quota is back to pick them up.", flush=True)
    if out_of_quota:
        print(f"\nSTOPPED, out of quota: {left} run(s) not done, none of them recorded. Rerun with the same --out "
              f"to pick them up, or leave {out_of_quota} out with --models or --match. {root}/report.md has the "
              f"{len(results)} run(s) so far.", flush=True)
        return QUOTA_EXIT
    print(f"\nDONE{', apart from the skipped runs' if blocked or quota_skipped else ''}. {root}/report.md")
    return QUOTA_EXIT if quota_skipped else BLOCKED_EXIT if blocked else 0


if __name__ == "__main__":
    sys.exit(main())
