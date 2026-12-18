"""The `agen1 bench` command: run the benchmarks of one run, or of every run in a folder.

--check finds what would stop a benchmark without running anything. --clean runs the committed code
without its saved results, which shows whether a benchmark measures or only reads an old number."""
import ast
import contextlib
import json
from pathlib import Path
import re
import shlex
import shutil
import sys
import tempfile
import time

from . import criteria, integrity
from .build_shared import GIT
from .benchmarks import MANIFEST, WORKING, Benchmarks, fmt, load_manifest, script_of, stand_in
from .processes import command_env, run_command
from .sandbox import open_sandbox
from .storage import Journal, atomic_json


REPORT = "BENCHMARKS-ALL"


def read_hypotheses(run_dir):
    try:
        found = json.loads((run_dir / "hypotheses.json").read_text(encoding="utf-8"))["hypotheses"]
        return [h for h in found if isinstance(h, dict) and h.get("id") and h.get("statement")]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def runs_in(folder):
    """The runs in a folder (or the folder itself when it is a run) that have a project."""
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a directory")
    if (folder / "project").is_dir():
        return [folder]
    return [path for path in sorted(folder.iterdir()) if (path / "project").is_dir() and not path.is_symlink()]


def imported(path, project, seen):
    """Top-level modules a script imports, following the project's own modules."""
    if path in seen or not path.is_file():
        return set()
    seen.add(path)
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (SyntaxError, ValueError):
        return set()
    # An import whose failure the script handles does not stop it.
    optional = {inner for node in ast.walk(tree) if isinstance(node, ast.Try) and node.handlers for part in node.body for inner in ast.walk(part)}
    names = set()
    for node in ast.walk(tree):
        if node in optional:
            continue
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module)
    found = set()
    for name in names:
        parts = name.split(".")
        for base in (project, path.parent, project / "src"):
            local = base.joinpath(*parts)
            if local.with_suffix(".py").is_file() or local.is_dir():
                found |= imported(local.with_suffix(".py"), project, seen)
                break
            if (base / parts[0]).is_dir() or (base / f"{parts[0]}.py").is_file():
                break
        else:
            found.add(parts[0])
    return found


async def check(run_dir, sandbox=None):
    """What would keep this run's benchmarks from measuring: [(benchmark or hypothesis, problem)]."""
    project = run_dir / "project"
    try:
        manifest = load_manifest(project)
    except ValueError as error:
        return 0, [(MANIFEST, str(error))]
    if not manifest:
        return 0, [(MANIFEST, "there is none, so this run has no benchmarks")]
    env, problems = command_env(project), []
    for b in manifest:
        with contextlib.suppress(ValueError):
            words = [w for w in shlex.split(b["command"]) if not re.match(r"\w+=", w)]
            # A command built from shell syntax is only judged by running it.
            program = words[0] if words and re.fullmatch(r"[\w./+-]+", words[0]) else ""
            if program and not shutil.which(program, path=env["PATH"]) and not (project / program).is_file() and program not in ("cd", "export", "source", "set", "echo", "test"):
                problems.append((b["name"], f"the command {program} does not exist on this computer"))
                continue
        script = script_of(b["command"], project)
        if script is None:
            continue
        if not script.is_file():
            problems.append((b["name"], f"{script.relative_to(project) if script.is_relative_to(project) else script} does not exist"))
            continue
        if doubt := stand_in(b["command"], project):
            problems.append((b["name"], doubt))
        needed = sorted(n for n in imported(script, project, set()) if n not in sys.stdlib_module_names)
        if needed:
            python = next((w for w in shlex.split(b["command"]) if Path(w).name.startswith("python")), "python")
            probe = "import importlib.util,sys;print(' '.join(n for n in sys.argv[1:] if importlib.util.find_spec(n) is None))"
            result = await run_command(shlex.join([python, "-c", probe, *needed]), project, 60, env=env, limit=2000, sandbox=sandbox)
            if result["exit_code"] == 0 and result["output"].strip():
                problems.append((b["name"], f"its Python lacks the modules {', '.join(result['output'].split())}"))
    hypotheses = read_hypotheses(run_dir)
    problems += [(hid, gap) for hid, gap in Benchmarks(run_dir, project).coverage(hypotheses, manifest).items()]
    for h in hypotheses:
        bounded = {"goal": "max", **h}
        wrong = criteria.problem(bounded) if "if_true" in h and "if_false" in h else criteria.suspicious(bounded) if h.get("metric") else ""
        if wrong:
            problems.append((h["id"], wrong.removeprefix(f"{h['id']}: ")))
    return len(manifest), problems


def line(r):
    text = f"{r['name']:<28} {r['status']:<13} {fmt(r['value']):>10}  target {fmt(r['target'])} ({r['goal']})  {r['seconds']}s"
    return text + (f"\n    {r['hint']}" if r.get("hint") else "")


async def run_one(run_dir, only=None, mode="snapshot", keep=True, cap=None, show=print, sandbox=None):
    """Run one run's benchmarks: on a snapshot, in place, or in a clean copy of the committed code."""
    project = run_dir / "project"
    journal = Journal(run_dir, quiet=True) if keep else None
    benchmarks = Benchmarks(run_dir, project, journal.clean if journal else str, sandbox)
    options = dict(timeout_cap=cap, keep=keep, on_result=lambda r: show(line(r), flush=True))
    if mode == "clean":
        with tempfile.TemporaryDirectory(prefix="agen1-clean-") as temp:
            copy = Path(temp) / "project"
            method, _ = await integrity.clean_copy(project, copy, GIT if shutil.which("git") and (project / ".git").is_dir() else None,
                                                  command_env(project, {"GIT_CEILING_DIRECTORIES": str(project.parent)}), sandbox)
            show(f"Clean copy: {method}, without its saved results", flush=True)
            # A clean copy answers another question than the board does, so it is never added to the history.
            result = await benchmarks.run("user", only or None, cwd=copy, **{**options, "keep": False})
    else:
        result = await benchmarks.run("user", only or None, use_snapshot=mode == "snapshot", **options)
    if journal and result["results"]:
        journal.event("benchmarks", "user", "User ran benchmarks: " + "; ".join(f"{r['name']} {r['status']} {fmt(r['value'])}" for r in result["results"]))
    return result


def totals(rows):
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    doubtful = sum(r.get("cause") == "stand_in" for r in rows)
    return ", ".join(f"{n} {status}" for status, n in sorted(counts.items())) + (f"; {doubtful} of them may report made-up numbers" if doubtful else "")


def render_all(rows, skipped, seconds):
    cell = lambda text: str(text).replace("|", "\\|").replace("\n", " ")
    lines = ["# Benchmarks of every run", "",
             f"{len(rows)} benchmarks of {len({r['run'] for r in rows})} runs in {seconds:.0f}s: {totals(rows) or 'nothing ran'}.", "",
             "`pass` reached its target, `below_target` ran but missed it, `measured` has no target. The others gave no value.", "",
             "| Run | Benchmark | Hypothesis | Status | Value | Target | Seconds | Why |", "|---|---|---|---|---:|---:|---:|---|"]
    lines += [f"| {cell(r['run'])} | {cell(r['name'])} | {cell(r.get('hypothesis') or '')} | {r['status']} | {fmt(r['value'])} | {fmt(r['target'])} | {r['seconds']} | {cell(r.get('hint', ''))[:300]} |" for r in rows]
    if skipped:
        lines += ["", "Runs without benchmarks to run:", ""] + [f"- {name}: {why}" for name, why in skipped]
    return "\n".join(lines) + "\n"


async def run_all(folder, mode="snapshot", keep=True, cap=None, show=print, confine=lambda run_dir: None):
    """Run the benchmarks of every run in a folder, one after the other, and report them together."""
    started, rows, skipped = time.monotonic(), [], []
    runs = runs_in(folder)
    if not runs:
        raise ValueError(f"No runs with a project/ in {folder}")
    for number, run_dir in enumerate(runs, 1):
        show(f"\n[{number}/{len(runs)}] {run_dir.name}", flush=True)
        try:
            result = await run_one(run_dir, mode=mode, keep=keep, cap=cap, show=show, sandbox=confine(run_dir))
        except (ValueError, OSError) as error:
            # One broken run does not stop the others.
            skipped.append((run_dir.name, str(error)))
            show(f"  not run: {error}", flush=True)
            continue
        if not result["results"]:
            skipped.append((run_dir.name, f"no {MANIFEST}"))
            show(f"  no {MANIFEST}", flush=True)
        rows += [{"run": run_dir.name, **{k: r.get(k) for k in ("name", "hypothesis", "status", "value", "metric", "goal", "target", "seconds", "cause", "hint", "metrics") if r.get(k) is not None or k in ("value", "target")}}
                 for r in result["results"]]
    seconds = time.monotonic() - started
    show(f"\n{len(rows)} benchmarks of {len(runs) - len(skipped)} runs in {seconds:.0f}s: {totals(rows) or 'nothing ran'}")
    if keep:
        folder = Path(folder).expanduser().resolve()
        (folder / f"{REPORT}.md").write_text(render_all(rows, skipped, seconds), encoding="utf-8")
        atomic_json(folder / f"{REPORT}.json", {"mode": mode, "results": rows, "skipped": [{"run": n, "why": w} for n, w in skipped]})
        show(f"Report: {folder / f'{REPORT}.md'}")
    return rows


async def command(args, run_directory):
    """`agen1 bench`: returns the exit code, 4 when a benchmark gave no value or missed its target."""
    mode = "clean" if args.clean else "in_place" if args.in_place else "snapshot"
    confine = lambda run_dir: open_sandbox(args.sandbox, run_dir, args.allow_read)[0]
    if args.all:
        folder = args.run_dir or Path("runs")
        if args.only or args.in_place:
            raise ValueError("--all runs every benchmark on copies; --only and --in-place are for a single run")
        runs = runs_in(folder)
    elif args.run_dir is None:
        raise ValueError("Name a run directory, or use --all for every run in runs/")
    else:
        directory = run_directory(args.run_dir)
        if not (directory / "project").is_dir():
            raise ValueError("This run has no project/ yet; the build phase creates it after research")
        runs = [directory]
    if args.list:
        for run_dir in runs:
            if args.all:
                print(f"{run_dir.name}:")
            for b in load_manifest(run_dir / "project") or []:
                print(f"{b['name']}: {b['command']}  (metric {b['metric'] or '—'}, goal {b['goal']}, target {fmt(b['target'])}, timeout {b['timeout']:.0f}s)")
        return 0
    if args.check:
        bad = 0
        for run_dir in runs:
            count, problems = await check(run_dir, confine(run_dir))
            bad += bool(problems)
            print(f"{run_dir.name}: {count} benchmarks, " + (f"{len(problems)} problems" if problems else "nothing found that would stop them"))
            for name, text in problems:
                print(f"  {name}: {text}")
        return 4 if bad else 0
    keep, cap = not args.no_save, args.max_seconds
    if missing := open_sandbox(args.sandbox, runs[0])[1]:
        print(f"No sandbox ({missing}): this runs code the agents wrote with your full permissions.", flush=True)
    if args.all:
        rows = await run_all(folder, mode, keep, cap, confine=confine)
    else:
        print(f"Running benchmarks {dict(snapshot='on a snapshot of', in_place='in place in', clean='in a clean copy of')[mode]} {runs[0] / 'project'} ...", flush=True)
        result = await run_one(runs[0], args.only, mode, keep, cap, sandbox=confine(runs[0]))
        rows = result["results"]
        if not rows:
            print(result.get("message", "No benchmarks defined yet."))
            return 0
        for r in rows:
            if r["status"] not in WORKING:
                print(f"\n{r['name']} printed:\n    " + r["output_tail"][-800:].replace("\n", "\n    "))
        if keep and mode != "clean":
            print(f"Scoreboard: {runs[0] / 'BENCHMARKS.md'}")
    return 0 if rows and all(r["status"] in ("pass", "measured") and r.get("cause") != "stand_in" for r in rows) else 4
