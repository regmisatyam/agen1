"""Benchmarks the builder defines for its hypotheses, runnable at any time by anyone.

The builder writes project/benchmarks.json. The engine re-runs it on a snapshot of the
project while the builder keeps writing, and `agen1 bench` runs it on demand. Every run
is appended to benchmarks/history.jsonl; BENCHMARKS.md is the human-readable scoreboard. """
import ast
import asyncio
import contextlib
import datetime as dt
import json
import math
from pathlib import Path
import re
import shlex
import shutil
import tempfile

from .processes import NAME, command_env, run_command
from .registry import Registry
from .storage import atomic_json


MANIFEST = "benchmarks.json"
GOALS = ("max", "min")
MAX_BENCHMARKS = 200
# The run measured something usable, whether or not it reached a target.
WORKING = ("pass", "measured", "below_target")
# Snapshots link these instead of copying them: environments and data are large and read-only for benchmarks.
LINKED_DIRS = frozenset((".venv", "venv", "env", "node_modules", "data", "datasets", ".cache"))
SKIPPED_DIRS = frozenset((".git", ".agen1", "__pycache__", ".pytest_cache", ".mypy_cache"))
COPY_LIMIT = 5_000_000
EXAMPLE = {"benchmarks": [{"name": "accuracy", "command": "python bench/accuracy.py", "metric": "accuracy",
                           "goal": "max", "target": 0.9, "hypothesis": "H1", "timeout": 300}]}


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


NUMERAL = re.compile(r"(?<![\w.])-?(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?(?![a-wyz_\d]|\.\d)", re.I)


def as_number(value):
    """The number a model meant: 0.1, "0.1", ">= 20 (and a crossover by 10)", "crossover at <=64 parts". None when the
    text names several numbers or a percentage, which could mean more than one thing."""
    if number(value) or not isinstance(value, str):
        return value if number(value) else None
    found = NUMERAL.findall(re.sub(r"(?<=\d),(?=\d{3}\b)", "", re.sub(r"\([^)]*\)", " ", value)))
    if len(found) != 1 or "%" in value.split("(")[0]:
        return None
    result = float(found[0])
    return result if math.isfinite(result) else None


def load_manifest(project):
    """Validated benchmark definitions; [] before the builder has written any."""
    path = Path(project) / MANIFEST
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"{MANIFEST} is not valid JSON ({e}). Expected: {json.dumps(EXAMPLE)}") from None
    items = data.get("benchmarks") if isinstance(data, dict) else data
    if not isinstance(items, list) or not items:
        raise ValueError(f"{MANIFEST} needs a non-empty \"benchmarks\" list, e.g. {json.dumps(EXAMPLE)}")
    if len(items) > MAX_BENCHMARKS:
        raise ValueError(f"{MANIFEST} has {len(items)} benchmarks; at most {MAX_BENCHMARKS} are run. Let one benchmark report several metrics instead")
    benchmarks, names = [], set()
    for i, item in enumerate(items):
        where = f"{MANIFEST} benchmark {i + 1}"
        if not isinstance(item, dict):
            raise ValueError(f"{where} must be an object")
        name, command = item.get("name"), item.get("command")
        if not isinstance(name, str) or not NAME.match(name):
            raise ValueError(f"{where}: name must be 1-64 letters, digits, '.', '_' or '-'")
        if name in names:
            raise ValueError(f"{where}: duplicate name {name}")
        if not isinstance(command, str) or not command.strip():
            raise ValueError(f"{where} ({name}): command must be a non-empty shell command")
        metric, goal, target = item.get("metric"), item.get("goal", "max"), item.get("target")
        if metric is not None and (not isinstance(metric, str) or not metric.strip()):
            raise ValueError(f"{where} ({name}): metric must be a string naming a value the command prints")
        if goal not in GOALS:
            raise ValueError(f"{where} ({name}): goal must be \"max\" or \"min\"")
        if target is not None and not number(target):
            raise ValueError(f"{where} ({name}): target must be a number or null")
        timeout = item.get("timeout", 300)
        if not number(timeout) or not 1 <= timeout <= 7200:
            raise ValueError(f"{where} ({name}): timeout must be between 1 and 7200 seconds")
        names.add(name)
        benchmarks.append({"name": name, "command": command, "metric": metric, "goal": goal, "target": target,
                           "timeout": float(timeout), "hypothesis": str(item.get("hypothesis") or ""),
                           "description": str(item.get("description") or "")[:300]})
    return benchmarks


def parse_metrics(output):
    """Numbers a benchmark reports: its last JSON-object line, else `name=value` lines."""
    for line in reversed(output.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                value = json.loads(line)
            except ValueError:
                # print(dict) instead of print(json.dumps(dict)) is a common slip; parse it safely.
                try:
                    value = ast.literal_eval(line) if len(line) < 100_000 else None
                except (ValueError, SyntaxError, MemoryError, RecursionError):
                    continue
            if isinstance(value, dict):
                found = {str(k): float(v) for k, v in value.items() if number(v)}
                if found:
                    return found
    pairs = re.findall(r"^\s*(?:METRIC\s+)?([A-Za-z_][\w.-]{0,63})\s*[=:]\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*$", output, re.M)
    return {name: float(value) for name, value in pairs if math.isfinite(float(value))}


def judge(benchmark, outcome, metrics):
    """Status and headline value of one run."""
    if outcome["timed_out"]:
        return "timeout", None
    if outcome["exit_code"] != 0:
        return "fail", None
    if not benchmark["metric"]:
        return "pass", None
    value = metrics.get(benchmark["metric"])
    if value is None:
        return "no_metric", None
    target = benchmark["target"]
    if target is None:
        # Nothing to pass: calling this a pass made boards without any target look successful.
        return "measured", value
    if value < target if benchmark["goal"] == "max" else value > target:
        return "below_target", value
    return "pass", value


# What a benchmark's output says about why it failed, and what to do about it. First match wins.
CAUSES = (
    ("missing_module", re.compile(r"ModuleNotFoundError: No module named '([\w.]+)'|ImportError: (.+)"),
     "It needs the Python module {0}. Install it in the project's environment (python3 -m venv .venv, then pip install) and list it in requirements.txt."),
    ("missing_command", re.compile(r"(?:bash: |sh: )?(?:line \d+: )?([\w./-]+): (?:command not found|No such file or directory)\s*$", re.M),
     "The command {0} does not exist here. Install it, or call the program by the name it has on this computer."),
    ("missing_script", re.compile(r"can't open file '([^']+)'"), "The script {0} does not exist. Write it, or correct the command in benchmarks.json."),
    ("missing_file", re.compile(r"(?:FileNotFoundError: .*?|No such file or directory: )'([^']+)'"),
     "It reads {0}, which does not exist. A benchmark has to produce what it needs: compute it, or download the data in the script."),
    ("out_of_memory", re.compile(r"(out of memory|MemoryError|Cannot allocate memory)", re.I), "It ran out of memory. Use a smaller batch, model, or dataset."),
    ("network", re.compile(r"(ConnectionError|Max retries exceeded|Temporary failure in name resolution|URLError|HTTPError.*)"),
     "It could not reach the network ({0}). Cache what it downloads under data/."),
    ("bad_arguments", re.compile(r"error: (unrecognized arguments.*|the following arguments are required.*|argument .*)"), "Its command line is wrong: {0}."),
    ("crash", re.compile(r"^(\w*(?:Error|Exception|Interrupt)\b.{0,200})", re.M), "It raised {0}"),
)


def diagnose(status, outcome, benchmark, busy=(), limit=None):
    """(cause, what to do) for a run that gave no value; ("", "") when it worked."""
    if status in WORKING or status == "no_metric":
        return "", ""
    if status == "timeout" and limit is not None and limit < benchmark["timeout"]:
        return "timeout", f"It was stopped after {outcome['seconds']:.0f}s, all that this run allowed it; its own limit is {benchmark['timeout']:.0f}s."
    if status == "timeout":
        return "timeout", (f"It was stopped after {outcome['seconds']:.0f}s." + (f" {', '.join(busy)} ran at the same time, which slows it down." if busy else "")
                           + " Make the benchmark smaller, so that it measures the same thing with fewer trials or less data, or raise its timeout (at most 7200 s).")
    if outcome["exit_code"] in (137, -9):
        return "killed", "It was killed, most likely for using too much memory. Use a smaller batch, model, or dataset."
    for cause, pattern, advice in CAUSES:
        # The last match is the error that ended the program.
        found = list(pattern.finditer(outcome["output"]))
        if found:
            return cause, advice.format(next((g for g in found[-1].groups() if g), found[-1][0]).strip())
    return "crash", f"It ended with exit code {outcome['exit_code']}."


# A script that says its numbers are made up: "simulate latency: 1 ms per token", "placeholder".
# In one past run `accuracy = 0.95` passed its target this way.
STAND_IN = re.compile(r"\bplaceholders?\b|\b(?:simulat\w+|fak\w+|dummy|mock\w*|made[- ]up|pretend\w*|hard-?cod\w+|synthetic)\b[^\n]{0,30}"
                      r"\b(?:accurac\w+|latenc\w+|scores?|results?|performance|speed\w*|flops|throughput|metrics?|quality)\b", re.I)
DENIAL = re.compile(r"\b(?:no|not|never|without|avoid\w*|instead of|rather than)\b", re.I)


def script_of(command, project):
    """The Python script a command runs, when it names one in the project."""
    with contextlib.suppress(ValueError):
        for word in shlex.split(command):
            if word.endswith(".py"):
                return Path(project) / word
    return None


# A metric written out inside a string: print('{"accuracy": 0.95}').
TYPED = re.compile(r'"\s*:\s*-?\d')


def fixed_numbers(source):
    """Whether a Python script can only print numbers typed into it: it has no loop and calls nothing but print
    and JSON functions, so it neither measures nor reads anything."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return False
    own = {node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    called = {getattr(node.func, "id", getattr(node.func, "attr", "?")) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    typed = any(isinstance(node, ast.Constant) and (number(node.value) or isinstance(node.value, str) and bool(TYPED.search(node.value))) for node in ast.walk(tree))
    loops = any(isinstance(node, (ast.For, ast.While, ast.comprehension)) for node in ast.walk(tree))
    return typed and not loops and bool(called & {"print", "dumps", "dump", "write"}) and called <= own | {"print", "dumps", "dump", "write", "exit", "round", "float", "int", "str", "dict", "main"}


def stand_in(command, project):
    """Where a benchmark's script says that its numbers stand in for measured ones, or can only be
    typed in, or ""."""
    script = script_of(command, project)
    try:
        source = script.read_text(encoding="utf-8", errors="replace") if script else ""
    except OSError:
        return ""
    lines = source.splitlines()
    for number, line in enumerate(lines, 1):
        if STAND_IN.search(line) and not DENIAL.search(line):
            return (f"The number may be made up, not measured: {script.relative_to(project) if script.is_relative_to(project) else script.name} line {number} says "
                    f"\"{line.strip()[:100]}\". Measure the real thing, or a result based on it means nothing.")
    if script and script.suffix == ".py" and fixed_numbers(source):
        return (f"The number is typed in, not measured: {script.name} calls nothing but print, so it prints the same value whatever the system does. "
                "Measure the real thing, or a result based on it means nothing.")
    return ""


def snapshot(project, destination):
    """A consistent copy of the project to benchmark while the builder keeps editing the original."""
    project, destination = Path(project), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for entry in project.iterdir():
        target = destination / entry.name
        if entry.is_symlink():
            target.symlink_to(entry.resolve())
        elif entry.is_dir():
            if entry.name in SKIPPED_DIRS:
                continue
            if entry.name in LINKED_DIRS:
                target.symlink_to(entry.resolve(), target_is_directory=True)
            else:
                snapshot(entry, target)
        elif entry.is_file():
            if entry.stat().st_size > COPY_LIMIT:
                target.symlink_to(entry.resolve())
            else:
                shutil.copy2(entry, target)


def better(a, b, goal):
    return a > b if goal == "max" else a < b


def history(run_dir):
    path = Path(run_dir) / "benchmarks" / "history.jsonl"
    records = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                records.append(json.loads(line))
            except ValueError:
                continue
    except OSError:
        pass
    return records


def standings(records):
    """Latest and best result for each benchmark name, in first-seen order."""
    table = {}
    for record in records:
        row = table.setdefault(record["name"], {"name": record["name"], "runs": 0, "best": None, "trend": []})
        row["runs"] += 1
        row["latest"] = record
        value, goal = record.get("value"), record.get("goal", "max")
        if value is not None:
            row["trend"] = (row["trend"] + [value])[-6:]
            if row["best"] is None or better(value, row["best"], goal):
                row["best"] = value
    return list(table.values())


def fmt(value):
    if value is None:
        return "—"
    return f"{value:.4g}"


def render(records, title="Benchmarks"):
    """A Markdown scoreboard that also reads well in a terminal."""
    rows = standings(records)
    if not rows:
        return f"# {title}\n\nNo benchmark runs yet. The builder writes project/{MANIFEST} first; runs appear here as they happen.\n"
    lines = [f"# {title}", "", f"Updated {now()} · {len(records)} runs · `agen1 bench <run-dir>` runs them now.", "",
             "| Benchmark | Status | Latest | Best | Target | Goal | Runs | Trend | Last run |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        latest = row["latest"]
        trend = " → ".join(fmt(v) for v in row["trend"][-4:]) or "—"
        lines.append(f"| {row['name']}{' (' + latest['hypothesis'] + ')' if latest.get('hypothesis') else ''} | {latest['status']} | "
                     f"{fmt(latest.get('value'))} | {fmt(row['best'])} | {fmt(latest.get('target'))} | {latest.get('goal', 'max')} | "
                     f"{row['runs']} | {trend} | {latest['time']} ({latest['trigger']}) |")
    failing = [row["latest"] for row in rows if row["latest"]["status"] not in WORKING]
    for latest in failing:
        lines += ["", f"<details><summary>{latest['name']}: {latest['status']} — output tail</summary>", ""]
        if latest.get("hint"):
            lines += [latest["hint"], ""]
        lines += ["```",
                  latest.get("output_tail", "")[-1500:], "```", "</details>"]
    return "\n".join(lines) + "\n"


class Benchmarks:
    def __init__(self, run_dir, project, clean=str, sandbox=None):
        self.run_dir, self.project, self.clean, self.sandbox = Path(run_dir), Path(project), clean, sandbox
        self.directory = self.run_dir / "benchmarks"
        self.lock = asyncio.Lock()
        self.registry = Registry(self.run_dir)

    def manifest(self):
        return load_manifest(self.project)

    def coverage(self, hypotheses, manifest=None):
        """Hypotheses no benchmark measures: {id: what is missing}."""
        manifest, gaps = self.manifest() if manifest is None else manifest, {}
        for h in hypotheses:
            linked = [b for b in manifest if b["hypothesis"].upper() == h["id"]]
            if not linked:
                gaps[h["id"]] = f"no benchmark has \"hypothesis\": \"{h['id']}\""
            elif h.get("metric") and not any(b["metric"] == h["metric"] for b in linked):
                gaps[h["id"]] = f"its benchmarks report {', '.join(sorted({str(b['metric']) for b in linked}))}, not its metric {h['metric']}"
        return gaps

    async def run(self, trigger, names=None, use_snapshot=False, timeout_cap=None, cwd=None, extra_env=None, keep=True, busy=(), on_result=None):
        """Run the manifest (or the named subset); record and return every result. Benchmarks are
        judged by their pre-registered criteria. cwd runs them in another copy of the project;
        keep=False leaves the history and the registry alone. busy: jobs running beside it; a
        benchmark that only ran out of time next to them is not recorded as failing.
        on_result is called with each result as it comes."""
        benchmarks = self.registry.judged(self.manifest(), record=keep)
        if names:
            unknown = set(names) - {b["name"] for b in benchmarks}
            if unknown:
                raise ValueError(f"Unknown benchmarks: {sorted(unknown)}")
            benchmarks = [b for b in benchmarks if b["name"] in names]
        if not benchmarks:
            return {"time": now(), "trigger": trigger, "results": [],
                    "message": f"No {MANIFEST} yet. Write one first, e.g. {json.dumps(EXAMPLE)}"}
        async with self.lock:
            with tempfile.TemporaryDirectory(prefix="agen1-bench-") as temp:
                if cwd is None:
                    cwd = self.project
                    if use_snapshot:
                        cwd = Path(temp) / "project"
                        await asyncio.to_thread(snapshot, self.project, cwd)
                env = command_env(cwd, extra_env)
                results = []
                for benchmark in benchmarks:
                    timeout = benchmark["timeout"] if timeout_cap is None else max(1, min(benchmark["timeout"], timeout_cap))
                    outcome = await run_command(benchmark["command"], cwd, timeout, env=env, limit=8000, head=1000, sandbox=self.sandbox, writable=[self.project])
                    metrics = parse_metrics(outcome["output"])
                    status, value = judge(benchmark, outcome, metrics)
                    record = {"time": now(), "trigger": trigger, "name": benchmark["name"], "status": status,
                              "value": value, "metric": benchmark["metric"], "goal": benchmark["goal"],
                              "target": benchmark["target"], "hypothesis": benchmark["hypothesis"],
                              "metrics": metrics, "exit_code": outcome["exit_code"], "seconds": outcome["seconds"],
                              "output_tail": self.clean(outcome["output"][-3000:])}
                    cause, advice = diagnose(status, outcome, benchmark, busy, timeout)
                    if cause:
                        record.update(cause=cause, hint=self.clean(advice))
                    if status in WORKING and (doubt := stand_in(benchmark["command"], cwd)):
                        record.update(cause="stand_in", hint=self.clean(doubt))
                    if status == "no_metric":
                        record["cause"] = "no_metric"
                        # Say exactly what is wrong; a bare status does not tell the builder what to fix.
                        record["hint"] = (f"It printed {sorted(metrics) if metrics else 'no metrics'} but not {benchmark['metric']!r}. Make its last output line "
                                          f"a JSON object containing {benchmark['metric']!r}, e.g. print(json.dumps({{{benchmark['metric']!r}: value}})), "
                                          f"or rename \"metric\" in {MANIFEST}.")
                    results.append(record)
                    if on_result:
                        on_result(record)
        if keep:
            self.registry.register_benchmarks(benchmarks, results)
            if kept := [r for r in results if not (busy and r["status"] == "timeout")]:
                self.record(kept)
        return {"time": now(), "trigger": trigger, "snapshot": use_snapshot, "results": results}

    def record(self, results):
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / "history.jsonl").open("a", encoding="utf-8") as f:
            for result in results:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
        atomic_json(self.directory / "latest.json", {"time": now(), "results": results})
        self.write_board()

    def write_board(self):
        board = self.run_dir / "BENCHMARKS.md"
        temp = board.with_suffix(".md.tmp")
        temp.write_text(render(history(self.run_dir)), encoding="utf-8")
        temp.replace(board)

    def summary(self):
        """Compact standings for prompts and status files."""
        return [{"name": row["name"], "status": row["latest"]["status"], "latest": row["latest"].get("value"),
                 "best": row["best"], "target": row["latest"].get("target"), "goal": row["latest"].get("goal"),
                 "hypothesis": row["latest"].get("hypothesis"), "runs": row["runs"]}
                | ({"hint": row["latest"]["hint"]} if row["latest"].get("hint") else {})
                for row in standings(history(self.run_dir))]


def brief(run):
    """What the builder needs to see from a benchmark run."""
    if not run.get("results"):
        return run
    return {"trigger": run["trigger"], "results": [{k: r[k] for k in ("name", "status", "value", "target", "metrics", "exit_code", "seconds")}
                                                   | ({"hint": r["hint"]} if r.get("hint") else {})
                                                   | ({"output_tail": r["output_tail"][-1500:]} if r["status"] not in ("pass", "measured") else {})
                                                   for r in run["results"]]}
