"""The build phase's plan: steps that stay until the engine itself has seen them done.

The lead used to plan one to three tasks at a time from a status report, with no plan behind them,
and nobody checked a finished task. In the December 15 run that gave 57 tasks, about 30 of them
"final verification" or "sign-off" of work that was already done. Here a plan covers the rest of
the build, is saved in workplan.json, and survives a restart. Each step says how to tell it is
done, as conditions the engine evaluates on the files, the benchmark history, and the recorded
results: an engineer's word is not enough, and a step whose conditions already hold is not run."""
import asyncio
import json
from pathlib import Path
import re
import time

from . import evidence
from .benchmarks import history, number
from .processes import run_command
from .storage import atomic_json
from .ways import AIM_ID, same_id


FILE = "workplan.json"
MAX_STEPS = 14
# Times one step is run before the lead has to plan something else.
MAX_ATTEMPTS = 3
CHECK_TIMEOUT = 180
KINDS = ("benchmark", "build", "experiment", "analysis", "figures", "fix")
CHECK_KINDS = ("file", "benchmark", "result", "figure", "table", "command")
DATA_FILE = r"[\w./-]+\.(?:csv|tsv|jsonl?|py|png|svg|jpe?g|pdf|txt|log|md|npz|npy|parquet|pt|pkl|ya?ml)"
# Steps that look at finished work instead of changing it.
CEREMONY = re.compile(r"\b(final(?:ly|i[sz]e)?|verif\w+|sign-?off|close-?out|audit\w*|review\w*|confirm\w*|double-?check\w*|wrap-?up|"
                      r"hand-?off|summar\w+|sanity|checklist|status)\b", re.I)

# Steps that make something again, whatever kind the lead gave them: "Regenerate figures and main table from fixed raw results".
AGAIN = re.compile(r"\b(re-?(run\w*|generat\w+|comput\w+|calculat\w+|do|make|draw|plot|creat\w+|build|produc\w+|record|measur\w+|analy[sz]\w+|evaluat\w+|fresh|train\w*)|again|updat\w+|outdated)\b", re.I)
# Where experiments write. A step that fixes code is done when the code works, not when a file has a new date.
OUTPUTS = ("results/", "figures/")
# Some systems stamp files a few milliseconds behind the clock.
CLOCK = 50_000_000


def makes_again(task):
    return task.get("kind") == "fix" or bool(AGAIN.search(task.get("title") or ""))


def parse_check(value):
    """One condition in the forms models write: {"file": "results/x.csv"}, "file: results/x.csv",
    "H1 has a recorded result". None when the engine could not evaluate it."""
    if isinstance(value, dict):
        for kind in CHECK_KINDS:
            target = value.get(kind)
            if isinstance(target, str) and target.strip() or target is True and kind in ("figure", "table"):
                check = {kind: target.strip() if isinstance(target, str) else True}
                if kind == "file" and number(value.get("min_rows")) and value["min_rows"] > 0:
                    check["min_rows"] = int(value["min_rows"])
                return tidy(check)
        # {"type": "file", "path": "..."} and the like.
        kind, target = str(value.get("type") or value.get("kind") or "").lower(), value.get("path") or value.get("name") or value.get("value") or value.get("target")
        return tidy({kind: target.strip()}) if kind in CHECK_KINDS and isinstance(target, str) and target.strip() else None
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    if match := re.match(rf"^({'|'.join(CHECK_KINDS)})\s*[:=]\s*(.+)$", text, re.I):
        return tidy({match[1].lower(): match[2].strip().strip("`'\"")})
    if (match := re.search(rf"\b({AIM_ID})\b", text)) and re.search(r"\b(result|recorded|verdict)\b", text, re.I):
        return {"result": match[1]}
    if (match := re.search(DATA_FILE, text)) and re.search(r"\b(exists?|saved|written|created|contains?|produced)\b", text, re.I):
        return {"file": match[0]}
    if match := re.search(r"\bbenchmark\s+`?([A-Za-z0-9][\w.-]*)`?", text, re.I):
        return {"benchmark": match[1]} if match[1].lower() not in ("is", "has", "reports", "runs", "results", "the", "passes") else None
    return None


def tidy(check):
    if "result" in check:
        match = re.search(AIM_ID, str(check["result"]), re.I)
        return {"result": match[0].upper()} if match else None
    if "file" in check:
        # Paths are inside project/ already; models often name it anyway.
        return {**check, "file": re.sub(r"^(?:\./)?(?:project/)?", "", check["file"]) or check["file"]}
    return check


def describe(check):
    kind = next(k for k in CHECK_KINDS if k in check)
    target = check[kind]
    return {"file": f"file {target} exists" + (f" with at least {check['min_rows']} rows" if check.get("min_rows") else ""),
            "benchmark": f"benchmark {target} reports a measured value",
            "result": f"a result is recorded for {target}",
            "figure": "a figure is registered" + (f" ({target})" if target is not True else ""),
            "table": "a table is registered" + (f" ({target})" if target is not True else ""),
            "command": f"`{str(target)[:120]}` exits with 0"}[kind]


def step_checks(item, hypothesis_ids):
    """The step's conditions, or ones that follow from its kind when it names none. Returns (checks, stated)."""
    raw = item.get("done_when")
    raw = raw if isinstance(raw, list) else [raw] if raw else []
    checks = []
    for value in raw[:6]:
        check = parse_check(value)
        if check and "result" in check:
            check = {"result": same_id(hypothesis_ids, check["result"])}
        if check and check not in checks and check.get("result") != "":
            checks.append(check)
    if checks:
        return checks, True
    kind, hypothesis = item.get("kind"), item.get("hypothesis")
    if kind == "experiment" and hypothesis in hypothesis_ids:
        return [{"result": hypothesis}], False
    if kind == "figures":
        return [{"figure": True}], False
    return [], False


class WorkPlan:
    """The steps of one build, in order. A step is pending, running, done, failed, or dropped."""

    def __init__(self, run_dir, tools):
        self.path, self.tools = Path(run_dir) / FILE, tools
        self.steps = []
        self.revisions = 0

    def load(self):
        """Continue the plan of an interrupted session. Steps it was in the middle of start again."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            steps = [s for s in data["steps"] if isinstance(s, dict) and s.get("id") and s.get("title")]
        except (OSError, ValueError, KeyError, TypeError):
            return False
        self.steps, self.revisions = steps, int(data.get("revisions") or 0)
        for step in self.steps:
            if step.get("status") == "running":
                step["status"] = "pending"
        return bool(self.pending())

    def save(self):
        atomic_json(self.path, {"revisions": self.revisions, "steps": self.steps})

    def pending(self):
        return [s for s in self.steps if s["status"] == "pending"]

    def drop_pending(self, why):
        for step in self.pending():
            step["status"] = "dropped"
            step["notes"].append(why)
        self.save()

    def by_id(self, step_id):
        return next((s for s in self.steps if s["id"] == step_id), None)

    def counts(self):
        tally = {}
        for step in self.steps:
            tally[step["status"]] = tally.get(step["status"], 0) + 1
        return tally

    def revise(self, tasks, front=False):
        """Replace the pending steps by these tasks, or with front put these before them. Finished and
        failed steps stay. depends_on may name steps of this reply by their own ids, or earlier ones."""
        kept = self.pending() if front else []
        for step in [] if front else self.pending():
            step["status"] = "dropped"
        renamed, added = {}, []
        for task in tasks[:MAX_STEPS]:
            step_id = f"S{len(self.steps) + len(added) + 1}"
            if task.get("ref"):
                renamed[str(task["ref"])] = step_id
            added.append({"id": step_id, "title": task["title"], "kind": task.get("kind") or "build", "hypothesis": task.get("hypothesis") or "",
                          "instructions": task["instructions"], "depends_on": task.get("depends_on") or [], "done_when": task.get("done_when") or [],
                          # The idea of the run's list that this step tries out (see ideas.py).
                          **({"idea": task["idea"]} if task.get("idea") else {}),
                          "stated": bool(task.get("stated")), "status": "pending", "attempts": 0, "notes": [],
                          # Evidence older than this does not finish a step that redoes something.
                          "baseline": self.baseline() if makes_again(task) else None})
        known = {s["id"] for s in self.steps} | {s["id"] for s in added}
        for step in added:
            wanted = [renamed.get(str(d), str(d)) for d in step["depends_on"]]
            step["depends_on"] = [d for d in dict.fromkeys(wanted) if d in known and d != step["id"]]
        if front:
            at = self.steps.index(kept[0]) if kept else len(self.steps)
            self.steps[at:at] = added
        else:
            self.steps += added
        self.revisions += 1
        self.save()
        return added

    def next(self):
        """The first pending step whose prerequisites are done. Steps waiting on one that failed are
        dropped: what comes next depends on why it failed, which the lead decides."""
        status = {s["id"]: s["status"] for s in self.steps}
        for step in self.pending():
            states = [status.get(d) for d in step["depends_on"]]
            if any(state == "failed" for state in states):
                step["status"], status[step["id"]] = "dropped", "dropped"
                step["notes"].append("dropped because a step it depends on failed")
                continue
            if all(state in ("done", "dropped") for state in states):
                return step
        # Steps that wait for each other would never start: take them in order.
        return next(iter(self.pending()), None)

    def baseline(self):
        """What evidence exists now, to tell evidence made since."""
        return {"results": len(self.tools.results), "runs": len(history(self.tools.config.run_dir)), "time": time.time_ns() - CLOCK}

    def state_of(self, check, step=None):
        """(met, detail) of one condition, from what is on disk. A command gives (None, ...): it has to be run."""
        tools, since = self.tools, {"results": 0, "runs": 0, "time": 0} | ((step or {}).get("baseline") or {})
        kind = next(k for k in CHECK_KINDS if k in check)
        target = check[kind]
        if kind == "file":
            matches = sorted(tools.project.glob(target)) if "*" in target and not target.startswith(("/", "..")) else [tools.project / target]
            found = [p for p in matches if p.is_file() and p.stat().st_size]
            if not found:
                return False, f"{target} does not exist or is empty"
            if target.removeprefix("./").startswith(OUTPUTS) and max(map(evidence.modified, found)) < since["time"]:
                return False, f"{target} has not been written again since this step was planned"
            if rows := check.get("min_rows"):
                with open(found[0], encoding="utf-8", errors="replace") as file:
                    have = max(0, sum(1 for line in file if line.strip()) - 1)
                return have >= rows, f"{target} has {have} data rows, {rows} wanted"
            return True, f"{target} exists"
        if kind == "benchmark":
            records = [r for r in history(tools.config.run_dir)[since["runs"]:] if r.get("name") == target]
            if not records:
                return False, f"benchmark {target} has not been run" + (" since this step began" if since["runs"] else "")
            last = records[-1]
            return last["status"] not in ("fail", "timeout", "no_metric") and last.get("cause") != "stand_in", f"benchmark {target}: {last['status']}" + (f", {last['hint']}" if last.get("hint") else "")
        if kind == "result":
            fresh = [r for r in tools.results[since["results"]:] if r.get("hypothesis") == target]
            met = bool(fresh) and target not in tools.unsettled()
            return met, f"{target} has {'a' if met else 'no'} recorded result" + (" since this step began" if since["results"] and not met else "")
        registered = [a for a in tools.artifacts if a["kind"] == kind]
        if kind in ("figure", "table"):
            if target is not True:
                registered = [a for a in registered if target in (a["source"], a.get("hypothesis"), Path(a["source"]).name)]
            if not registered:
                return False, f"no {kind} is registered" + (f" for {target}" if target is not True else "")
            old = {item["source"]: item for item in tools.outdated()}
            if current := [a for a in registered if a["source"] not in old and evidence.modified(tools.project / a["source"]) >= since["time"]]:
                return True, f"{len(current)} registered"
            item = old.get(registered[0]["source"])
            return False, evidence.outdated_line(item) if item else f"{registered[0]['source']} has not been made again since this step was planned"
        return None, describe(check)

    def unmet(self, step):
        """Descriptions of the conditions that do not hold yet; commands are not run here."""
        return [detail for met, detail in (self.state_of(c, step) for c in step.get("done_when") or []) if met is False]

    async def evaluate(self, step, env, timeout):
        """Evaluate every condition, running the commands. Returns [{check, met, detail}]."""
        outcome = []
        for check in step.get("done_when") or []:
            met, detail = await asyncio.to_thread(self.state_of, check, step)
            if met is None:
                result = await run_command(check["command"], self.tools.project, max(1, min(CHECK_TIMEOUT, timeout)), env=env, limit=3000, head=500, sandbox=self.tools.sandbox)
                met = result["exit_code"] == 0
                detail = (f"`{check['command'][:120]}` " + ("exited with 0" if met else "timed out" if result["timed_out"] else f"exited with {result['exit_code']}")
                          + ("" if met else f": {self.tools.journal.clean(result['output'])[-400:].strip()}"))
            outcome.append({"check": describe(check), "met": bool(met), "detail": detail})
        return outcome

    def up_to_date(self, check):
        """Whether making this output again would give the same: it is newer than the data and the code it comes from."""
        source = next((check[k] for k in ("file", "figure", "table") if isinstance(check.get(k), str)), "")
        return bool(source) and evidence.up_to_date(self.tools.project, source, self.tools.commands())

    def worth_running(self, task, work_left, after_change=False):
        """Whether a planned task would change anything: "" if so, else why it is not run. after_change: an
        earlier step of the same plan changes the code or the data, so what exists now will be out of date."""
        checks = task.get("done_when") or []
        again = makes_again(task)
        if again and task.get("kind") != "fix" and not after_change and task.get("stated") and checks and all(map(self.up_to_date, checks)):
            return "what it would make again is newer than the data and the code it comes from"
        probe = {"done_when": checks, "baseline": self.baseline() if again else None}
        states = [self.state_of(c, probe)[0] for c in checks]
        if task.get("stated") and states and all(state is True for state in states):
            return "its conditions already hold"
        # A command that passes proves nothing new once the work is complete.
        if not work_left and not any(state is False for state in states) and CEREMONY.search(task["title"]):
            return "it only looks at finished work"
        return ""

    def view(self):
        """The plan for the lead's brief: finished steps in a line, open ones with what is missing."""
        lines = []
        for step in self.steps:
            if step["status"] == "dropped":
                continue
            line = f"{step['id']} [{step['status']}] {step['title']}" + (f" ({step['hypothesis']})" if step["hypothesis"] else "")
            if step["status"] in ("pending", "running", "failed"):
                missing = self.unmet(step)
                line += (f"; after {', '.join(step['depends_on'])}" if step["depends_on"] else "") + (f"; still missing: {'; '.join(missing)}"[:400] if missing else "")
            if step["notes"]:
                line += f"; {step['notes'][-1]}"[:300]
            lines.append(line)
        done = [line for line, step in zip(lines, [s for s in self.steps if s["status"] != "dropped"]) if step["status"] == "done"]
        if len(done) > 15:
            older = set(done[:-15])
            lines = [f"({len(older)} earlier finished steps omitted)"] + [line for line in lines if line not in older]
        return "\n".join(lines)
