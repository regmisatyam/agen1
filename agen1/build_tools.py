"""The engineers' tools in the build phase: shell, processes, files, benchmarks, recorded results,
figures, and tables. Shell commands run with the OS user's full permissions."""
from .build_shared import *  # noqa: F401,F403
from . import criteria
from .counsel import ASK_ARGS
from .ways import GOOD, called, find, is_open, kind_of, read_verdict, word
from .build_shared import (asyncio, csv, io, json, os, Path, re, shutil, time, evidence, integrity, refine, skeptic, number, history,
                           Benchmarks, Processes, command_env, machine_summary, run_command, atomic_json)


# A command that begins by sleeping this long or longer is waiting for something.
SLEEP = re.compile(r"^\s*sleep\s+(\d+(?:\.\d+)?)([smh]?)\b")
LONGEST_SLEEP = 10
# Seconds other models have to answer an engineer's question.
ASK_SECONDS = 180


class BuildTools:
    """The engineer's capabilities. Shell commands run with the OS user's full permissions."""

    def __init__(self, engine):
        self.engine, self.config, self.journal = engine, engine.config, engine.journal
        self.project = (self.config.run_dir / "project").resolve()
        self.project.mkdir(parents=True, exist_ok=True)
        self.sandbox = engine.tools.sandbox
        self.benchmarks = Benchmarks(self.config.run_dir, self.project, self.journal.clean, self.sandbox)
        for toolkit in integrity.TOOLKITS:
            try:
                shutil.copyfile(Path(__file__).with_name(toolkit), self.project / toolkit)
            except OSError as error:
                self.journal.event("builder", "error", f"Could not copy {toolkit} into the project: {error}")
        self.processes = Processes(self.project, self.env, sandbox=self.sandbox)
        self.hypotheses = []
        self.questioned = {}
        # Answers at the end of the range tested that an engineer was already asked about.
        self.edges_asked = set()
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
        self.outdated_cache, self.noticed_cache = (None, []), (None, [])

    def env(self):
        return command_env(self.project, {"AGEN1_BASE_URL": self.config.base_url, "AGEN1_MODEL": self.config.model})

    def path(self, value, write=False):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("path must be a non-empty string")
        path = (self.project / os.path.expanduser(value)).resolve()
        if not self.config.full_access and not path.is_relative_to(self.project):
            raise PermissionError("Path is outside the project directory; --access full allows it")
        if self.sandbox and (reason := self.sandbox.refusal(path, [self.project], write)):
            raise PermissionError(reason)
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

    def question(self, ids):
        """Results a code review found invalid or biased: they count as open until recorded again."""
        for hid in ids:
            self.questioned[hid] = sum(r.get("hypothesis") == hid for r in self.results)

    def doubted(self):
        """Hypotheses whose result was questioned and not recorded again since."""
        return [hid for hid, count in self.questioned.items() if sum(r.get("hypothesis") == hid for r in self.results) <= count]

    def labels(self):
        """What the saved results are labelled with, leaving out what an engineer typed (see skeptic.labels)."""
        def typed(path):
            try:
                return self.authored.get(self.rel(Path(path))) == Path(path).stat().st_mtime_ns
            except OSError:
                return False
        runs = {r["name"]: r for r in history(self.config.run_dir) if r.get("value") is not None and r.get("cause") != "stand_in"}
        return skeptic.labels(self.project, runs.values(), typed, [h.get("metric") for h in self.hypotheses])

    def missing_conditions(self):
        """{hypothesis: its registered conditions that nothing saved so far measures}."""
        if not any(h.get("conditions") for h in self.hypotheses) or not (found := self.labels()):
            return {}
        said = {hid: {c["condition"]: c["label"] for c in r.get("conditions") or [] if c["label"]} for hid, r in self.latest_results().items()}
        return {h["id"]: missing for h in self.hypotheses
                if (missing := [c for c in skeptic.not_run(skeptic.measured_conditions(h, found)) if c not in said.get(h["id"], {})])}

    def files_mark(self):
        """Changes when the code, the saved results, or a registered figure or table changes."""
        files = [*(self.project / "results").rglob("*"), *(self.project / a["source"] for a in self.artifacts if a.get("source"))]
        return integrity.code_fingerprint(self.project), tuple(sorted((str(p), evidence.modified(p)) for p in files if p.suffix.lower() not in (".log", ".txt", ".pyc")))

    def outdated(self):
        """Registered figures and tables whose data has changed since they were made (evidence.outdated), read again only when a file changed."""
        mark = (self.files_mark(), len(self.artifacts)) if self.artifacts else None
        if self.outdated_cache[0] != mark:
            before = json.dumps([a.get("made_from") for a in self.artifacts])
            self.outdated_cache = (mark, evidence.outdated(self.project, self.artifacts, self.commands()) if mark else [])
            if json.dumps([a.get("made_from") for a in self.artifacts]) != before:
                atomic_json(self.artifacts_path, self.artifacts)
        return self.outdated_cache[1]

    def noticed(self):
        """Faults in the data that the results rest on (evidence.faults), read again only when a file changed."""
        mark = (self.files_mark(), [h["id"] for h in self.hypotheses])
        if self.noticed_cache[0] != mark:
            self.noticed_cache = (mark, evidence.faults(self.project, self.hypotheses))
        return self.noticed_cache[1]

    def unsettled(self):
        """Hypotheses that still need a result: untested, or questioned by a review."""
        doubted = self.doubted()
        return [h["id"] for h in self.hypotheses if h["id"] in doubted or h["id"] in self.untested()]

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

    @property
    def known(self):
        """The engineers' tools and their arguments. They can ask other models only where there are some."""
        return BUILD_ARGS | ({"ask": ASK_ARGS} if self.engine.counsel.for_agents else {})

    async def execute(self, agent, tool, args):
        if tool not in (known := self.known):
            raise ValueError(f"Unknown tool {tool}. Available: {', '.join(known)}")
        required, optional = known[tool]
        missing = [name for name in required if name not in args]
        if missing:
            raise ValueError(f"{tool} requires {', '.join(missing)}. Call it as " + json.dumps({"tool": tool, "args": {name: "..." for name in required}}))
        args = {name: value for name, value in args.items() if name in required or name in optional}
        if tool in DELEGATED:
            return await self.engine.tools.execute(agent, tool, args)
        if tool == "ask":
            return await self.engine.counsel.consult(agent, agent, args["question"], max(5, min(ASK_SECONDS, self.engine.remaining() / 4)))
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
        # Sleeping while a job runs costs a step each time, and repeating it ended tasks as loops.
        if (pause := SLEEP.match(command)) and float(pause[1]) * {"m": 60, "h": 3600}.get(pause[2], 1) >= LONGEST_SLEEP and self.processes.growing():
            raise ValueError(f"Do not sleep while a background process runs: use wait, which returns as soon as it ends or its log shows what you "
                             f"need, e.g. {json.dumps({'tool': 'wait', 'args': {'name': next(iter(self.processes.growing())), 'seconds': 1800}})}")
        self.log_command(command)
        result = await run_command(command, self.project, timeout, env=self.env(), sandbox=self.sandbox)
        result["output"] = self.journal.clean(result["output"])
        if result["exit_code"] and self.sandbox and (hint := self.sandbox.hint(result["output"])):
            result["message"] = hint
        if result["timed_out"]:
            result["message"] = f"Stopped after {timeout:.0f}s. Use start_process for long jobs and process_status to follow them."
        result["progress"] = result["exit_code"] == 0
        return result

    async def start_process(self, name, command):
        if not isinstance(command, str) or not command.strip():
            raise ValueError("command must be a non-empty string")
        self.log_command(command)
        return await self.processes.start(name, command)

    async def wait(self, name=None, seconds=600, until=""):
        if not number(seconds) or seconds <= 0:
            raise ValueError("seconds must be a positive number")
        # Keep enough of the build to use what the job produced.
        most = max(1, self.engine.remaining() * .8)
        result = await self.processes.wait(name or None, min(float(seconds), most), str(until or ""), self.engine.stop)
        result["log_tail"] = self.journal.clean(result["log_tail"])
        if result["running"] and seconds > most:
            result["message"] = "Waiting stopped early to leave build time for the results; stop the job or use what it has saved so far."
        return result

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
        target = self.path(path, write=True)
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
        listing = [f"{self.rel(Path(p))} ({os.path.getsize(p)} B)" for p in files[:300] if os.path.exists(p) and not (self.sandbox and self.sandbox.refusal(p))]
        return {"files": listing, "truncated": len(files) > 300, "progress": False}

    async def run_benchmarks(self, names=None):
        if names is not None and (not isinstance(names, list) or not all(isinstance(n, str) for n in names)):
            raise ValueError("names must be a list of benchmark names")
        run = await self.benchmarks.run("builder", names or None, timeout_cap=max(1, self.engine.remaining()), busy=list(self.processes.growing()))
        self.journal.event("benchmarks", "run", summarize(run), results=run.get("results"))
        gaps = self.benchmarks.coverage(self.hypotheses) if run.get("results") else {}
        return {**brief_run(run), **({"hypotheses_without_a_benchmark": gaps} if gaps else {}), "progress": bool(run.get("results"))}

    async def amend_criterion(self, hypothesis, goal, target, if_true, if_false, reason):
        """Correct a criterion that cannot test its statement, in the open: a new revision that needs a fresh result."""
        index = next((i for i, h in enumerate(self.hypotheses) if h is find(self.hypotheses, hypothesis)), None)
        if index is None:
            raise ValueError(f"hypothesis must be one of {', '.join(h['id'] for h in self.hypotheses)}")
        old = self.hypotheses[index]
        new = criteria.amendment(old, str(goal).strip().lower(), target, if_true, if_false, self.journal.clean(str(reason)))
        measured = any(r.get("hypothesis") == old["id"] for r in self.results) or any(
            r.get("hypothesis") == old["id"] and r.get("value") is not None for r in history(self.config.run_dir))
        self.hypotheses[index] = new
        path = self.config.run_dir / "hypotheses.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {"topic": self.config.topic}
        atomic_json(path, {**data, "hypotheses": self.hypotheses})
        registry = self.benchmarks.registry
        registry.register_hypotheses(self.hypotheses)
        registry.record_amendment(old, new, measured)
        self.journal.event("builder", "deviation", f"{new['id']}'s criterion amended to {new['metric']} {'at most' if new['goal'] == 'min' else 'at least'} "
                           f"{new['target']:g}: {new['amended']['reason'][:300]}", hypothesis=new)
        return {"amended": new["id"], "revision": new["revision"], "criterion": {k: new[k] for k in ("metric", "goal", "target")}, "progress": True,
                "message": f"Update the goal and target of its benchmark in benchmarks.json to match, run the experiment again, and record a new result for {new['id']}."}

    async def record_result(self, hypothesis, verdict, summary, metrics=None, conditions=None):
        chosen = find(self.hypotheses, hypothesis)
        if chosen is None:
            raise ValueError(f"hypothesis must be one of {', '.join(h['id'] for h in self.hypotheses)}")
        verdict = read_verdict(chosen, verdict)
        shown, missed = word(chosen, verdict), kind_of(chosen).words.get("refuted", "")
        if not isinstance(summary, str) or len(summary.strip()) < 20:
            raise ValueError("summary must say what was run, on which data, against which baseline")
        metrics = {} if metrics is None else metrics
        if not isinstance(metrics, dict) or len(metrics) > 40:
            raise ValueError("metrics must be an object of at most 40 measured values")
        metrics = {str(k)[:64]: (v if number(v) else str(v)[:200]) for k, v in metrics.items()}
        if verdict == "answered" and not any(map(number, metrics.values())):
            raise ValueError(f"{chosen['id']} is {shown} only with its numbers: give the measured value of every condition in metrics")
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
        if wrong := integrity.impossible(metrics):
            raise ValueError(f"These metrics cannot be right: {'; '.join(wrong[:6])}. A value that could not be computed is left out or recorded as null, never as a number. "
                             "Fix the analysis, run it again, and record what it then saves.")
        edges = await asyncio.to_thread(integrity.edge_answers, self.project, metrics)
        asked = {(chosen["id"], item["metric"], item["value"]) for item in edges}
        if edges and not asked <= self.edges_asked and not integrity.BOUND.search(summary) and self.engine.remaining() > 60:
            self.edges_asked |= asked
            raise ValueError("The answer lies at the end of the range tested, so the true value may lie beyond it: " + "; ".join(integrity.edge_line(i) for i in edges[:4])
                             + ". Test values beyond that end, run the analysis again, and record the new value. If the range cannot be extended, or the point was never "
                             "reached, say so in the summary as a bound ('at or below 64, the smallest size tested'; 'not reached up to 4096') and record again: "
                             "a criterion that the bound does not establish makes the result inconclusive.")
        check = integrity.assess(chosen, self.benchmarks.registry.load(), history(self.config.run_dir), metrics)
        flat = [item for item in await asyncio.to_thread(integrity.flat_outcomes, self.project, [*metrics, chosen.get("metric")])
                if item["column"].lower() in {str(k).lower() for k in metrics} | {str(chosen.get("metric")).lower()} or not metrics]
        if verdict in GOOD and check["met"] is False:
            raise ValueError(f"{chosen['id']} cannot be recorded as {shown}: {'; '.join(check['problems'])}. These criteria were registered before "
                             f"the results (preregistration.json) and changing them now does not count. Record {missed + ' or ' if missed else ''}inconclusive with what "
                             "the measurements show, or improve the system, re-run the experiment and benchmarks, and record again.")
        # A verdict is about the registered comparison, so every condition it names must have been measured.
        ran = skeptic.measured_conditions(chosen, await asyncio.to_thread(self.labels), conditions) if chosen.get("conditions") else []
        missing = skeptic.not_run(ran)
        if missing and verdict != "inconclusive":
            raise ValueError(f"{chosen['id']} cannot be recorded as {shown}: it was registered to compare {', '.join(chosen['conditions'])}, and nothing saved under results/ "
                             f"measures {', '.join(missing)}. What ran instead {'answers another question' if is_open(chosen) else 'tests another statement'}. Run {'it' if len(missing) == 1 else 'them'} on the same data with the same "
                             "analysis, save the raw rows with a column that names the condition, and record again. If it did run and was saved under another label, pass "
                             f"conditions, e.g. {json.dumps({missing[0]: 'the label in the file'})}; never give a substitute's label. If it cannot run here, record inconclusive "
                             "and say why.")
        own = next((c["value"] for c in check["criteria"] if c["criterion"].startswith(f"{chosen['id']}'s own target")), metrics.get(chosen.get("metric")))
        surprise = criteria.surprise(chosen, own)
        idle = [skeptic.inert_line(i) for i in await asyncio.to_thread(skeptic.inert, self.project) if skeptic.concerns(i, chosen)]
        moved = [evidence.drifted_line(i) for i in await asyncio.to_thread(evidence.drifted, self.project, chosen.get("conditions") or [])
                 if any(skeptic.is_called(c, i["condition"]) for c in chosen.get("conditions") or [])]
        record = {"hypothesis": chosen["id"], "revision": chosen.get("revision", 1), "statement": chosen["statement"], "verdict": verdict,
                  "summary": integrity.mark_unverified(summary, unverified), "metrics": metrics, "provenance": provenance, "time": now(), "check": check,
                  # The benchmark standings at this moment, so the claim can be checked against measurements.
                  "benchmarks": self.benchmarks.summary()} | ({"unverified": unverified} if unverified else {}) | ({"flat_outcomes": flat} if flat else {}) \
                 | ({"edges": edges} if edges else {}) | ({"conditions": ran} if ran else {}) | ({"surprise": surprise} if surprise else {})
        if chosen.get("conditions"):
            self.benchmarks.registry.record_conditions(chosen, chosen["conditions"], missing)
        self.journal.event("builder", "result", f"{chosen['id']} {shown}: {record['summary'][:300]}", result=record)
        self.results.append(record)
        atomic_json(self.results_path, self.results)
        await self.engine.memory.remember(
            f"Experiment result for {called([chosen])} '{chosen['statement'][:300]}' (topic: {self.config.topic[:200]}): {shown}. "
            f"{record['summary'][:1500]} Metrics: {json.dumps(metrics)[:500]}", "result",
            topic=self.config.topic[:200], run=self.config.run_dir.name, verdict=verdict)
        try:
            gap = self.benchmarks.coverage([chosen]).get(chosen["id"])
        except ValueError:
            gap = None
        return ({"recorded": True, "untested": self.untested(), "check": integrity.check_text(check), "progress": True}
                | ({"no_benchmark": f"Nothing re-runs this result yet: {gap}. Before you finish, add one to {MANIFEST} with \"hypothesis\": \"{chosen['id']}\" whose command runs the "
                                    f"experiment itself, small enough for a minute, and prints {chosen.get('metric') or 'its metric'}; a count of rows or files measures nothing."} if gap else {})
                | ({"unverified": f"Nothing measured contains {', '.join(unverified)} from your summary; they are marked (unverified). "
                                  "Record again with the numbers as the outputs give them."} if unverified else {})
                | ({"warning": "An outcome of this result never varies: " + "; ".join(integrity.flat_line(i) for i in flat[:4])
                               + ". A comparison on it tests nothing; the paper will say so."} if flat else {})
                | ({"surprise": f"{surprise}. Before you finish, check the computation on one item by hand and look at each condition on its own. Then say in your report what "
                                 "explains it, and which small experiment would show that."} if surprise else {})
                | ({"inert": "; ".join(idle[:3]) + ". Say so in the summary: the result shows that the manipulation did nothing here, not that the idea is wrong."} if idle else {})
                | ({"changed_condition": "; ".join(moved[:2]) + ". " + evidence.ADVICE["drifted"] + " Say in the summary which version this result compares, and why it is the registered one."} if moved else {})
                | ({"bound": "The paper will report this as a bound, not a value: " + "; ".join(integrity.edge_line(i) for i in edges[:4])} if edges else {}))

    def setup_text(self):
        """What the experiment was planned with: numbers here describe the setup, not outcomes."""
        return json.dumps(self.hypotheses) + " " + machine_summary()

    def artifact_hypothesis(self, hypothesis):
        if not hypothesis:
            return ""
        chosen = find(self.hypotheses, hypothesis)
        if chosen is None:
            raise ValueError(f"hypothesis must be one of {', '.join(h['id'] for h in self.hypotheses)}, or left out")
        return chosen["id"]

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
        # Remember the data it was made from.
        self.outdated()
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
        """Pick up figures and tables changed since they were registered, so the paper shows the latest, and mark
        those whose data has changed since they were made: the paper leaves such a table out, and says it of a figure."""
        old = {item["id"]: item["changed"] for item in self.outdated()}
        for entry in self.artifacts:
            entry.pop("outdated", None)
            if entry["id"] in old:
                entry["outdated"] = old[entry["id"]]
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
