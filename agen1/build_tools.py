"""The engineers' tools in the build phase: shell, processes, files, benchmarks, recorded results,
figures, and tables. Shell commands run with the OS user's full permissions."""
from .build_shared import *  # noqa: F401,F403
from .build_shared import (asyncio, csv, io, json, os, Path, re, shutil, time, integrity, refine, number, history,
                           Benchmarks, Processes, command_env, machine_summary, run_command, atomic_json)


class BuildTools:
    """The engineer's capabilities. Shell commands run with the OS user's full permissions."""

    def __init__(self, engine):
        self.engine, self.config, self.journal = engine, engine.config, engine.journal
        self.project = (self.config.run_dir / "project").resolve()
        self.project.mkdir(parents=True, exist_ok=True)
        self.benchmarks = Benchmarks(self.config.run_dir, self.project, self.journal.clean)
        try:
            shutil.copyfile(Path(__file__).with_name("paperfigs.py"), self.project / "paperfigs.py")
        except OSError as error:
            self.journal.event("builder", "error", f"Could not copy paperfigs.py into the project: {error}")
        self.processes = Processes(self.project, self.env)
        self.hypotheses = []
        self.results_path = self.config.run_dir / "results.json"
        try:
            self.results = json.loads(self.results_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.results = []
        # Files the engineers typed with the file tools, and their modification times: their numbers
        # are not measurements unless a program rewrote them since.
        self.authored_path = self.project / ".agen1" / "authored.json"
        try:
            self.authored = json.loads(self.authored_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.authored = {}
        # Every command the engineers ran: numbers written out in them are typed, not measured.
        self.commands_path = self.project / ".agen1" / "commands.jsonl"
        # Figures and tables the engineers registered for the paper.
        self.artifacts_path = self.config.run_dir / "figures.json"
        try:
            self.artifacts = json.loads(self.artifacts_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.artifacts = []

    def env(self):
        return command_env(self.project, {"AGEN1_BASE_URL": self.config.base_url, "AGEN1_MODEL": self.config.model})

    def path(self, value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("path must be a non-empty string")
        path = (self.project / os.path.expanduser(value)).resolve()
        if not self.config.full_access and not path.is_relative_to(self.project):
            raise PermissionError("Path is outside the project directory; --full-access allows it")
        return path

    def rel(self, path):
        try:
            return str(path.relative_to(self.project))
        except ValueError:
            return str(path)

    def latest_results(self):
        """The latest result for each hypothesis's current design: a revised hypothesis needs a new one."""
        return refine.current_results(self.hypotheses, self.results)

    def untested(self):
        done = self.latest_results()
        return [h["id"] for h in self.hypotheses if h["id"] not in done]

    def fingerprint(self):
        digest = hashlib.sha256()
        for path in walk(self.project):
            try:
                stat = os.stat(path)
            except OSError:
                continue
            digest.update(f"{path}:{stat.st_mtime_ns}:{stat.st_size}\n".encode())
        return digest.hexdigest()

    def tree(self, limit=80):
        files = walk(self.project, limit + 1)
        listing = [self.rel(Path(p)) for p in files[:limit]]
        return listing, len(files) > limit

    async def execute(self, agent, tool, args):
        if tool not in BUILD_ARGS:
            raise ValueError(f"Unknown tool {tool}. Available: {', '.join(BUILD_ARGS)}")
        required, optional = BUILD_ARGS[tool]
        missing = [name for name in required if name not in args]
        if missing:
            raise ValueError(f"{tool} requires {', '.join(missing)}. Call it as " + json.dumps({"tool": tool, "args": {name: "..." for name in required}}))
        args = {name: value for name, value in args.items() if name in required or name in optional}
        if tool in DELEGATED:
            return await self.engine.tools.execute(agent, tool, args)
        if tool == "finish":
            return {"finished": True, "reason": str(args.get("reason") or "build complete")[:1000]}
        return await getattr(self, tool)(**args)

    async def shell(self, command, timeout=None):
        if not isinstance(command, str) or not command.strip():
            raise ValueError("command must be a non-empty string")
        limit = self.config.command_timeout
        timeout = min(300, limit) if timeout is None else timeout
        if not number(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive number of seconds")
        timeout = max(1, min(float(timeout), limit, self.engine.remaining()))
        self.log_command(command)
        result = await run_command(command, self.project, timeout, env=self.env())
        result["output"] = self.journal.clean(result["output"])
        if result["timed_out"]:
            result["message"] = f"Stopped after {timeout:.0f}s. Use start_process for long jobs and process_status to follow them."
        result["progress"] = result["exit_code"] == 0
        return result

    async def start_process(self, name, command):
        if not isinstance(command, str) or not command.strip():
            raise ValueError("command must be a non-empty string")
        self.log_command(command)
        return await self.processes.start(name, command)

    def log_command(self, command):
        self.commands_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.commands_path, "a", encoding="utf-8") as log:
            log.write(json.dumps({"time": now(), "command": command[:20000]}) + "\n")

    def commands(self):
        try:
            lines = self.commands_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        found = []
        for line in lines:
            try:
                found.append(str(json.loads(line)["command"]))
            except (ValueError, KeyError, TypeError):
                continue
        return found

    async def process_status(self, name, tail=4000):
        result = self.processes.status(name, tail)
        result["log_tail"] = self.journal.clean(result["log_tail"])
        return result

    async def stop_process(self, name):
        result = await self.processes.stop(name)
        result["log_tail"] = self.journal.clean(result["log_tail"])
        return result

    async def write_file(self, path, content):
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        if len(content) > 400_000:
            raise ValueError("A single file write is limited to 400000 characters; split the file")
        target = self.path(path)
        content = self.journal.clean(content)
        try:
            changed = target.read_text(encoding="utf-8") != content
        except (OSError, UnicodeError):
            changed = True
        target.parent.mkdir(parents=True, exist_ok=True)
        # Replace atomically, so a benchmark never runs half a file.
        temp = target.with_name(f".{target.name}.agen1-tmp")
        temp.write_text(content, encoding="utf-8")
        if target.exists():
            os.chmod(temp, target.stat().st_mode)
        temp.replace(target)
        if target.is_relative_to(self.project):
            self.authored[self.rel(target)] = target.stat().st_mtime_ns
            self.authored_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(self.authored_path, self.authored)
        return {"written": self.rel(target), "changed": changed, **file_view(target, content), "progress": changed}

    async def append_file(self, path, content):
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        target = self.path(path)
        try:
            existing = target.read_text(encoding="utf-8")
        except FileNotFoundError:
            existing = ""
        result = await self.write_file(path, existing + content)
        return {**result, "appended": len(content)}

    async def edit_file(self, path, old, new):
        if not isinstance(old, str) or not old or not isinstance(new, str):
            raise ValueError("old must be non-empty text and new must be text")
        target = self.path(path)
        text = target.read_text(encoding="utf-8")
        count = text.count(old)
        if count == 0:
            raise ValueError("old text not found; read_file the current text and copy the snippet exactly, including indentation")
        if count > 1:
            raise ValueError(f"old text appears {count} times; include more surrounding lines so it is unique")
        result = await self.write_file(path, text.replace(old, new, 1))
        first = text[:text.index(old)].count("\n")
        edited = self.path(path).read_text(encoding="utf-8")
        view = file_view(target, edited, around=(first, first + new.count("\n") + 1))
        result.pop("ends_with", None)
        return {**result, **view, "edited": True}

    async def read_file(self, path, offset=0, limit=None):
        page = max(16000, self.engine.page_chars())
        limit = self.engine.page_chars() if limit is None else limit
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= page:
            raise ValueError(f"offset must be nonnegative; limit must be an integer between 1 and {page}")
        target = self.path(path)
        text = target.read_text(encoding="utf-8", errors="replace")
        chunk = text[offset:offset + limit]
        return {"path": self.rel(target), "next_offset": offset + len(chunk), "eof": offset + len(chunk) >= len(text),
                "text": chunk, "progress": False}

    async def list_files(self, path="."):
        root = self.path(path)
        if root.is_file():
            return {"files": [self.rel(root)], "progress": False}
        files = walk(root, 301)
        listing = [f"{self.rel(Path(p))} ({os.path.getsize(p)} B)" for p in files[:300] if os.path.exists(p)]
        return {"files": listing, "truncated": len(files) > 300, "progress": False}

    async def run_benchmarks(self, names=None):
        if names is not None and (not isinstance(names, list) or not all(isinstance(n, str) for n in names)):
            raise ValueError("names must be a list of benchmark names")
        run = await self.benchmarks.run("builder", names or None, timeout_cap=max(1, self.engine.remaining()))
        self.journal.event("benchmarks", "run", summarize(run), results=run.get("results"))
        return {**brief_run(run), "progress": bool(run.get("results"))}

    async def record_result(self, hypothesis, verdict, summary, metrics=None):
        by_id = {h["id"].lower(): h for h in self.hypotheses}
        chosen = by_id.get(str(hypothesis).strip().lower())
        if chosen is None:
            raise ValueError(f"hypothesis must be one of {', '.join(h['id'] for h in self.hypotheses)}")
        verdict = str(verdict).strip().lower()
        if verdict not in VERDICTS:
            raise ValueError("verdict must be supported, refuted, or inconclusive")
        if not isinstance(summary, str) or len(summary.strip()) < 20:
            raise ValueError("summary must say what was run, on which data, against which baseline")
        metrics = {} if metrics is None else metrics
        if not isinstance(metrics, dict) or len(metrics) > 40:
            raise ValueError("metrics must be an object of at most 40 measured values")
        metrics = {str(k)[:64]: (v if number(v) else str(v)[:200]) for k, v in metrics.items()}
        summary = self.journal.clean(summary.strip()[:4000])
        # The numbers must have been measured, and a supported verdict must meet the registered criteria.
        measured, setup = await asyncio.to_thread(integrity.collect, self.project, self.config.run_dir, self.authored, self.setup_text(), self.commands())
        missing, unverified, provenance = integrity.check_numbers(metrics, summary, measured, setup)
        if missing:
            raise ValueError(f"These metrics do not appear in anything the experiments measured: {', '.join(missing[:12])}. Every number must come from "
                             "program output: the benchmarks, files your code wrote under results/ (results/*.json, .csv, .txt), or background-process "
                             "logs. Files typed with write_file, and numbers written out in shell commands or code, do not count. Run the analysis so "
                             "that it saves these numbers (for example python analyze.py > results/analysis.txt), then record them exactly as saved; "
                             "name a percentage metric with _pct, and a difference or ratio of other recorded metrics with gain, delta, ratio, or speedup.")
        check = integrity.assess(chosen, self.benchmarks.registry.load(), history(self.config.run_dir), metrics)
        flat = [item for item in await asyncio.to_thread(integrity.flat_outcomes, self.project, [*metrics, chosen.get("metric")])
                if item["column"].lower() in {str(k).lower() for k in metrics} | {str(chosen.get("metric")).lower()} or not metrics]
        if verdict == "supported" and check["met"] is False:
            raise ValueError(f"{chosen['id']} cannot be recorded as supported: {'; '.join(check['problems'])}. These criteria were registered before "
                             "the results (preregistration.json) and changing them now does not count. Record refuted or inconclusive with what "
                             "the measurements show, or improve the system, re-run the experiment and benchmarks, and record again.")
        record = {"hypothesis": chosen["id"], "revision": chosen.get("revision", 1), "statement": chosen["statement"], "verdict": verdict,
                  "summary": integrity.mark_unverified(summary, unverified), "metrics": metrics, "provenance": provenance, "time": now(), "check": check,
                  # The benchmark standings at this moment, so the claim can be checked against measurements.
                  "benchmarks": self.benchmarks.summary()} | ({"unverified": unverified} if unverified else {}) | ({"flat_outcomes": flat} if flat else {})
        self.journal.event("builder", "result", f"{chosen['id']} {verdict}: {record['summary'][:300]}", result=record)
        self.results.append(record)
        atomic_json(self.results_path, self.results)
        await self.engine.memory.remember(
            f"Experiment result for hypothesis '{chosen['statement'][:300]}' (topic: {self.config.topic[:200]}): {verdict}. "
            f"{record['summary'][:1500]} Metrics: {json.dumps(metrics)[:500]}", "result",
            topic=self.config.topic[:200], run=self.config.run_dir.name, verdict=verdict)
        return ({"recorded": True, "untested": self.untested(), "check": integrity.check_text(check), "progress": True}
                | ({"unverified": f"Nothing measured contains {', '.join(unverified)} from your summary; they are marked (unverified). "
                                  "Record again with the numbers as the outputs give them."} if unverified else {})
                | ({"warning": "An outcome of this result never varies: " + "; ".join(integrity.flat_line(i) for i in flat[:4])
                               + ". A comparison on it tests nothing; the paper will say so."} if flat else {}))

    def setup_text(self):
        """What the experiment was planned with: numbers here describe the setup, not outcomes."""
        return json.dumps(self.hypotheses) + " " + machine_summary()

    def artifact_hypothesis(self, hypothesis):
        if not hypothesis:
            return ""
        chosen = {h["id"].lower(): h["id"] for h in self.hypotheses}.get(str(hypothesis).strip().lower())
        if chosen is None:
            raise ValueError(f"hypothesis must be one of {', '.join(h['id'] for h in self.hypotheses)}, or left out")
        return chosen

    def register(self, kind, source, caption, hypothesis):
        """Add or update a figure or table in figures.json; the paper is written from it."""
        if not isinstance(caption, str) or len(caption.strip()) < 20:
            raise ValueError("caption must say what is shown, on which data, n, and what error bars mean")
        relative = self.rel(source)
        entry = next((a for a in self.artifacts if a["source"] == relative), None)
        if entry is None:
            number = 1 + sum(a["kind"] == kind for a in self.artifacts)
            entry = {"id": f"{kind}-{number}", "kind": kind, "source": relative}
            self.artifacts.append(entry)
        entry.update(caption=self.journal.clean(" ".join(caption.split())[:1000]), hypothesis=self.artifact_hypothesis(hypothesis), time=now())
        return entry

    async def add_figure(self, path, caption, hypothesis=""):
        source = self.path(path)
        if source.suffix.lower() not in FIGURE_TYPES:
            raise ValueError(f"A figure must be an image file ({', '.join(sorted(FIGURE_TYPES))}); save the plot with matplotlib's savefig first")
        if not source.is_file():
            raise ValueError(f"{path} does not exist; create the figure first")
        if source.stat().st_size > 10_000_000:
            raise ValueError("Figures are limited to 10 MB; save at a lower dpi")
        entry = self.register("figure", source, caption, hypothesis)
        folder = self.config.run_dir / "figures"
        folder.mkdir(exist_ok=True)
        entry["file"] = f"figures/{entry['id']}{source.suffix.lower()}"
        shutil.copyfile(source, self.config.run_dir / entry["file"])
        atomic_json(self.artifacts_path, self.artifacts)
        self.journal.event("builder", "figure", f"{entry['id']}: {entry['caption'][:200]}", figure=entry)
        return {"registered": entry["id"], "file": entry["file"], "progress": True}

    async def add_table(self, path, caption, hypothesis=""):
        source = self.path(path)
        if source.suffix.lower() not in TABLE_TYPES:
            raise ValueError(f"A table must be a {', '.join(sorted(TABLE_TYPES))} file")
        if not source.is_file():
            raise ValueError(f"{path} does not exist; write the table first")
        table = read_table(source)
        entry = self.register("table", source, caption, hypothesis)
        entry["markdown"] = self.journal.clean(table)
        atomic_json(self.artifacts_path, self.artifacts)
        self.journal.event("builder", "table", f"{entry['id']}: {entry['caption'][:200]}", table=entry)
        return {"registered": entry["id"], "preview": table[:1500], "progress": True}

    def refresh_artifacts(self):
        """Pick up figures and tables changed since they were registered, so the paper shows the latest."""
        for entry in self.artifacts:
            source = self.project / entry["source"]
            try:
                if entry["kind"] == "figure" and source.is_file():
                    shutil.copyfile(source, self.config.run_dir / entry["file"])
                elif entry["kind"] == "table" and source.is_file():
                    entry["markdown"] = self.journal.clean(read_table(source))
            except (OSError, ValueError):
                continue
        if self.artifacts:
            atomic_json(self.artifacts_path, self.artifacts)


def read_table(path):
    """A Markdown table from a CSV, TSV, or Markdown file, cut to a size that fits a paper."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    if Path(path).suffix.lower() == ".md":
        rows = [line for line in text.splitlines() if line.strip().startswith("|")]
        if len(rows) < 3:
            raise ValueError("The Markdown file has no table: it needs a header row, a --- row, and data rows")
        return "\n".join(rows[:TABLE_ROWS + 2])
    dialect = "excel-tab" if Path(path).suffix.lower() == ".tsv" else "excel"
    rows = [row for row in csv.reader(io.StringIO(text), dialect=dialect) if any(cell.strip() for cell in row)]
    if len(rows) < 2:
        raise ValueError("The table needs a header row and at least one data row")
    def cell(value):
        try:
            number = float(value)
        except ValueError:
            return value.strip()
        return f"{number:.4g}" if not value.strip().lstrip("-").isdigit() else value.strip()
    header = rows[0][:TABLE_COLUMNS]
    body = [[cell(v) for v in row[:TABLE_COLUMNS]] for row in rows[1:TABLE_ROWS + 1]]
    table = markdown_table(body, header)
    if len(rows) - 1 > TABLE_ROWS:
        table += f"\n\n({len(rows) - 1 - TABLE_ROWS} more rows in {Path(path).name})"
    return table


def summarize(run):
    results = run.get("results") or []
    if not results:
        return run.get("message", "No benchmarks ran")
    return "; ".join(f"{r['name']}: {r['status']}" + (f" {r['value']:.4g}" if r.get("value") is not None else "") for r in results)
