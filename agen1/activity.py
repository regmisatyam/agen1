"""What a run did, step by step, read from its event log.

events.jsonl holds everything, but nearly all of a long run's log is text sent to the model: one of 3.3 GB
has 150 MB of anything else. So Activity reads only what was added since its last look, passes over model
traffic by the first bytes of each line, and remembers where in the log a step's details are. Those are read
when somebody opens the step.

It gives jobs, in the order they began: a researcher's assignment, an engineer's task, a review, the paper.
Each job has its steps: one tool call with its outcome, one reply of the model, one result, or one note of
the engine about it. Whatever belongs to no agent's job (settings, timing, memory) is a step of the engine's own."""
import datetime as dt
from functools import lru_cache
import json
from pathlib import Path
import re
import threading


HEAD = re.compile(rb'^\{"time": "([^"]*)", "agent": "([^"]*)", "kind": "([^"]*)"')
NUMBERED = re.compile(r"^(researcher|engineer|scout)-\d+$")
NAMED = re.compile(r"\b(?:researcher|engineer|scout)-\d+\b")
PHASES = ("plan", "research", "build", "paper", "ideas")
# What the mind does at each of its moments (mind.py), and in which phase that is.
MOMENTS = {"before the plan": ("plan", "Think the question through, and choose how to work"), "after the reading": ("research", "Compare what was read with what it thought"),
           "after the results": ("build", "Ask what the results mean"), "before the paper": ("paper", "Give its answer, and look for the strongest objection")}
# What agents without a task of their own do, and when. They work in turns between the others' tasks.
ROLES = {"planner": ("plan", "Plan the study"), "direct": ("research", "Search and read by rule, without agents"), "extractor": ("research", "Read what the researchers left unread"), "gap-reviewer": ("research", "Check what is still missing"),
         "scientist": ("build", "Decide what to find out by experiment"), "skeptic": ("build", "Question the designs and results"), "lead": ("build", "Plan the engineers' tasks"),
         "benchmarks": ("build", "Run the benchmarks"), "code-reviewer": ("build", "Review the code"), "reproduction": ("build", "Repeat the benchmarks in a clean copy"),
         "editor": ("paper", "Outline the paper"), "writer": ("paper", "Write the paper"), "fact-checker": ("paper", "Check the paper's claims"),
         "mind": ("", "Think"), "self-review": ("ideas", "Look back at this session"), "autopilot": ("ideas", "Decide what comes next"),
         "engine": ("", "Settings, timing, and interventions")}
# How a researcher's or engineer's end reads when it failed; newer logs say so themselves.
FAILED = re.compile(r"^(Repeated|Eight actions|No findings saved|No new evidence within|Error recovery limit|\d+ (failed steps|replies) in a row)")
CUT_SHORT = re.compile(r"^(Stop requested|Cancelled|Time, step limit|Research time budget|Build time|LLM token budget|Stopped at the)")
# What belongs to an agent rather than to the engine, when the event names one.
ABOUT_AGENT = ("intervention", "recovery")
# Said while a request to the model is sent once more: the agent is still waiting for its reply.
REPEATS = ("retry", "llm_retry", "recovery")


@lru_cache(maxsize=64)
def seconds(stamp):
    """An event's time, in seconds since 1970."""
    try:
        return int(dt.datetime.fromisoformat(stamp).timestamp())
    except ValueError:
        return 0


def one_line(text, limit=300):
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def broken(results):
    """Whether a benchmark among these did not run through."""
    return any(r.get("status") in ("fail", "timeout") for r in results if isinstance(r, dict))


def outcome(tool, result):
    """What came of a tool call, in a few words. Returns (words, whether it worked)."""
    if not isinstance(result, dict):
        return "", True
    if result.get("timed_out"):
        return one_line(result.get("message") or "timed out"), False
    lines = [line for line in re.split(r"[\r\n]+", str(result.get("output") or result.get("log_tail") or "")) if line.strip()]
    if "exit_code" in result:
        # The last line says the most, unless all it does is close a bracket.
        code, last = result["exit_code"], one_line(next((line for line in reversed(lines) if re.search(r"\w", line)), lines[-1]), 200) if lines else ""
        worked = bool(result.get("running") or code in (0, None) or tool == "stop_process")
        state = "still running" if result.get("running") else "stopped" if tool == "stop_process" else "" if worked else f"exit {code}"
        return ": ".join(filter(None, (state, last))) or "no output", worked
    if isinstance(result.get("results"), list):
        items = [r for r in result["results"] if isinstance(r, dict)]
        if tool == "run_benchmarks":
            return one_line("; ".join(f"{r.get('name')}: {r.get('status')}" + (f" {r['value']:.4g}" if isinstance(r.get("value"), (int, float)) else "") for r in items)) or "no benchmarks", not broken(items)
        return f"{len(items)} found" + (": " + one_line("; ".join(str(r.get("title")) for r in items), 220) if items else ""), True
    if isinstance(result.get("answers"), list):
        return one_line("; ".join(f"{a.get('by')}: {a.get('answer')}" for a in result["answers"] if isinstance(a, dict))), True
    if "saved" in result:
        return ("saved" if result["saved"] else "already known"), True
    if result.get("written"):
        return (f"{result.get('lines', '?')} lines" + (f"; syntax: {one_line(result['syntax'], 120)}" if result.get("syntax") not in (None, "ok") else "")
                + ("" if result.get("changed", True) else "; unchanged")), result.get("syntax") in (None, "ok")
    if result.get("recorded"):
        return "recorded" + (f"; {one_line(result['check'], 200)}" if result.get("check") else ""), True
    if result.get("registered"):
        return str(result["registered"]), True
    if result.get("title"):
        return one_line(result["title"], 200), True
    if result.get("message"):
        return one_line(result["message"], 200), True
    if isinstance(result.get("text"), str):
        return f"{len(result['text']):,} characters read", True
    if isinstance(result.get("files"), list):
        return f"{len(result['files'])} files", True
    return "", True


class Activity:
    """One run's jobs and steps. update() reads what the log gained; it is safe to call from several threads."""

    def __init__(self, run_dir):
        self.path = Path(run_dir) / "events.jsonl"
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.offset = self.version = 0
        self.sessions, self.jobs = [], []
        # The job each agent is on; the engineer at work; the job after which roles begin a new one.
        self.open, self.engineer, self.barrier = {}, None, 0
        self.phase, self.round, self.assigned = "plan", 0, []
        # Where the newest request to the model, and its reply, are, by agent; the step for each other model that is being asked.
        self.asked, self.replied, self.asking = {}, {}, {}
        self.seen = 0

    # --- Reading ---------------------------------------------------------------------------

    def update(self):
        """Read the events added since the last call. Returns the version, which grows with every change."""
        with self.lock:
            try:
                size = self.path.stat().st_size
            except OSError:
                return self.version
            if size < self.offset:
                # A run directory made anew under the same name.
                version = self.version
                self.reset()
                self.version = version + 1
            if size > self.offset:
                with open(self.path, "rb", buffering=1 << 20) as log:
                    log.seek(self.offset)
                    for line in log:
                        if not line.endswith(b"\n"):
                            break  # still being written
                        at, self.offset = self.offset, self.offset + len(line)
                        self.read(line, [at, len(line)])
            return self.version

    def read(self, line, where):
        head = HEAD.match(line)
        if not head:
            return
        stamp, agent, kind = (part.decode("utf-8", "replace") for part in head.groups())
        self.seen = when = seconds(stamp)
        if kind == "llm_request":
            self.request(agent, when, where)
        elif kind == "llm_response":
            self.response(agent, when, where)
        elif kind != "heartbeat":
            try:
                event = json.loads(line)
            except ValueError:
                return
            data = event.get("data")
            self.event(agent, kind, str(event.get("summary") or ""), data if isinstance(data, dict) else {}, when, where)

    def details(self, at, size):
        """One event in full, by where it is in the log."""
        with open(self.path, "rb") as log:
            log.seek(at)
            line = log.read(size)
        if not HEAD.match(line) or not line.endswith(b"\n") or b"\n" in line[:-1]:
            raise ValueError("No event is there")
        return json.loads(line)

    # --- Jobs and steps --------------------------------------------------------------------

    def touch(self, job):
        self.version += 1
        job["changed"] = self.version

    def begin(self, agent, phase, title, when, **about):
        if not self.sessions or self.sessions[-1].get("end"):
            self.session(when)
        job = {"id": len(self.jobs), "session": self.sessions[-1]["n"], "phase": phase or self.phase, "agent": agent, "title": one_line(title), "about": about,
               "status": "running", "start": when, "end": None, "text": "", "steps": [], "failed_steps": 0, "thinking": None}
        self.jobs.append(job)
        self.open[agent] = job
        if phase in PHASES:
            self.phase = phase
        self.touch(job)
        return job

    @staticmethod
    def came_out(job):
        """How the work of an agent that works in turns came out: it failed when an error was the last it had to say."""
        last = job["steps"][-1] if job["steps"] else None
        return "failed" if last and last["state"] == "failed" and last["kind"] != "tool" else "done"

    def finish(self, job, when):
        """End the job of an agent that works in turns."""
        self.close(job, job["steps"][-1]["time"] if job["steps"] else when, self.came_out(job))

    def close(self, job, when, status, text=None):
        job.update(status=status, end=when, thinking=None)
        if text is not None:
            job["text"] = one_line(text, 1200)
        # Of an agent's steps only the last can be running, but the mind asks several models at once.
        for step in job["steps"][-20:]:
            if step["state"] == "running":
                step["state"] = "stopped"
        if self.open.get(job["agent"]) is job:
            del self.open[job["agent"]]
        self.touch(job)

    def step(self, job, kind, text, when, where, state="ok", **more):
        step = {"n": len(job["steps"]) + 1, "kind": kind, "text": one_line(text), "time": when, "state": state, "at": where, **more}
        for name, places in (("asked", self.asked), ("reply", self.replied)):
            if kind in ("tool", "error") and job["agent"] in places:
                step[name] = places[job["agent"]][1]
        job["steps"].append(step)
        job["thinking"] = None
        job["failed_steps"] += state == "failed"
        self.touch(job)
        return step

    def job_of(self, agent, when):
        """The job an agent is on. One that works in turns begins a new job once somebody else's task began since its last."""
        job = self.open.get(agent)
        if NUMBERED.match(agent):
            if job is None:
                role, number = agent.rsplit("-", 1)
                # Logs from before assignments were recorded: the plan's order says who got which.
                task = self.assigned[int(number) - 1] if role == "researcher" and len(self.assigned) >= int(number) else ""
                job = self.begin(agent, "research" if role == "researcher" else "build" if role == "engineer" else "", task or f"Assignment of {agent}", when, **({"task": task} if task else {}))
            return job
        phase, title = ROLES.get(agent, ROLES["engine"])
        if agent not in ROLES:
            agent = "engine"
            job = self.open.get(agent)
        stale = job is not None and (job["phase"] != self.phase if agent == "engine" else job["id"] < self.barrier)
        if stale or (job is not None and job["session"] != self.sessions[-1]["n"]):
            self.finish(job, when)
            job = None
        return job or self.begin(agent, phase, title, when)

    # --- The model -------------------------------------------------------------------------

    def request(self, agent, when, where):
        self.asked[agent] = (when, where)
        if agent in ROLES or agent in self.open:
            job = self.job_of(agent, when)
            job["thinking"] = when
            self.touch(job)

    def response(self, agent, when, where):
        self.replied[agent] = (when, where)
        job = self.open.get(agent)
        if job is None:
            return
        job["thinking"] = None
        if NUMBERED.match(agent):
            self.touch(job)  # what it decided is the next step
        else:
            asked = self.asked.get(agent)
            self.step(job, "reply", "The model answered", when, where, seconds=max(0, when - asked[0]) if asked else None, asked=asked[1] if asked else None)

    # --- Everything else -------------------------------------------------------------------

    def event(self, agent, kind, text, data, when, where):
        if agent == "coordinator" and self.coordinate(kind, text, data, when):
            return
        if agent == "benchmarks" and kind == "user" and self.sessions and self.sessions[-1]["end"]:
            ended, self.sessions[-1]["end"] = self.sessions[-1]["end"], None
            job = self.begin(agent, "", "You ran the benchmarks", when)
            self.step(job, "benchmark", text, when, where)
            self.close(job, when, "done", text)
            self.sessions[-1]["end"] = ended
            return
        if agent == "lead" and kind in ("task", "report"):
            self.engineering(kind, data, when, where)
            return
        if agent.startswith("counsel-"):
            self.other_model(agent, kind, text, data, when, where)
            return
        if agent == "mind" and kind in ("thinking", "moment"):
            self.thought(kind, text, data, when, where)
            return
        if agent in ("builder", "benchmarks") and self.engineer is not None:
            # Results, figures, and benchmark runs are the work of the engineer who has the task. A run they asked for is their own step already.
            if agent == "benchmarks" and self.engineer.get("running", {}).get("tool") == "run_benchmarks":
                return
            failed = agent == "benchmarks" and isinstance(data.get("results"), list) and broken(data["results"])
            self.step(self.engineer, "result" if agent == "builder" else "benchmark", text, when, where, "failed" if failed else "ok")
            return
        if NUMBERED.match(agent) and kind == "assignment":
            previous = self.open.get(agent)
            if previous:
                self.close(previous, when, "stopped")
            about = {k: v for k, v in data.items() if k in ("task", "round", "purpose")}
            self.barrier = self.begin(agent, "research" if agent.startswith("researcher") else data.get("phase") or "", data.get("title") or data.get("task") or text, when, at=where, **about)["id"]
            return
        named = NAMED.search(text) if agent.startswith("supervisor") and kind in ABOUT_AGENT else None
        job = self.open.get(named[0]) if named else None
        job = job or self.job_of(agent, when)
        working = job.get("running")
        if working and working["kind"] == "work":
            del job["running"]
            working.update(state="failed" if kind == "error" else "ok", outcome=one_line(text), result=where, seconds=max(0, when - working["time"]))
            job["failed_steps"] += kind == "error"
            job["text"] = one_line(text, 1200)
            self.touch(job)
        elif kind == "start" and agent in ROLES:
            # Work of the engine itself that takes a while. The agent's next event says what came of it.
            job["running"] = self.step(job, "work", text, when, where, "running")
        elif kind == "tool_call":
            tool = str(data.get("tool") or "")
            job["running"] = self.step(job, "tool", text.removeprefix(f"Calling {tool}: "), when, where, "running", tool=tool)
        elif kind == "tool_result":
            self.finish_step(job, data.get("result"), when, where)
        elif kind == "error":
            running = job.pop("running", None)
            if running is not None and running["state"] == "running":
                running.update(state="failed", outcome=one_line(text), result=where, seconds=max(0, when - running["time"]))
                job["failed_steps"] += 1
                self.touch(job)
            else:
                self.step(job, "error", text, when, where, "failed")
        elif kind == "finished" and NUMBERED.match(agent):
            failed = data["failed"] if isinstance(data.get("failed"), bool) else bool(FAILED.match(text))
            self.close(job, when, "failed" if failed else "stopped" if CUT_SHORT.match(text) else "done", text)
        else:
            thinking, last = job["thinking"], job["steps"][-1] if job["steps"] else None
            if agent in ROLES and last and last["kind"] == "reply" and kind not in REPEATS:
                # What an agent concludes from the model's reply is one step with it.
                last.update(kind="note", text=one_line(text), reply=last["at"], at=where, event=kind)
                self.touch(job)
            else:
                self.step(job, "note", text, when, where, event=kind)
            if kind in REPEATS:
                job["thinking"] = thinking  # the same request goes on
            elif agent in ROLES:
                # What it concluded says more than what it does in general.
                job["text"] = one_line(text, 1200)
            if kind == "plan" and isinstance(data.get("assignments"), list):
                self.assigned = [str(a) for a in data["assignments"]]

    def thought(self, kind, text, data, when, where):
        """One of the mind's moments begins or ends: a job of its own, with a time of its own."""
        job = self.open.get("mind")
        if kind == "thinking":
            if job:
                self.close(job, job["steps"][-1]["time"] if job["steps"] else when, "stopped")
            self.begin("mind", *MOMENTS.get(data.get("moment"), ("", text)), when)
        elif job:
            thought = data.get("thought") if isinstance(data.get("thought"), dict) else {}
            answer = thought.get("answer") if isinstance(thought.get("answer"), dict) else {}
            self.step(job, "note", text, when, where, "ok" if thought else "failed", event=kind)
            self.close(job, when, "done" if thought else "failed", f"{answer.get('text')} ({answer.get('sure')})" if answer else text)

    def other_model(self, agent, kind, text, data, when, where):
        """Another model is asked for the mind: a step of its thought. What an engineer asks is a tool call of theirs already."""
        if kind == "asked":
            if data.get("by") == "mind" and (job := self.open.get("mind")):
                self.asking[agent] = job, self.step(job, "work", text, when, where, "running")
        elif agent in self.asking and kind in ("answered", "error"):
            job, step = self.asking.pop(agent)
            step.update(state="ok" if kind == "answered" else "failed", outcome=one_line(text), result=where, seconds=max(0, when - step["time"]))
            step.update({name: places[agent][1] for name, places in (("asked", self.asked), ("reply", self.replied)) if agent in places and (name == "asked" or kind == "answered")})
            job["failed_steps"] += kind == "error"
            self.touch(job)

    def finish_step(self, job, result, when, where):
        step = job.pop("running", None)
        if step is None or step["state"] != "running":
            return
        words, worked = outcome(step["tool"], result)
        took = result.get("seconds") if isinstance(result, dict) and step["tool"] == "shell" else None
        step.update(state="ok" if worked else "failed", outcome=words, result=where, seconds=took if isinstance(took, (int, float)) else max(0, when - step["time"]))
        job["failed_steps"] += not worked
        self.touch(job)

    def session(self, when, **more):
        """A process began to work on the run: the first, one that resumed it, or the next iteration."""
        for job in list(self.open.values()):
            self.close(job, job["steps"][-1]["time"] if job["steps"] else job["start"], "stopped")
        self.sessions.append({"n": len(self.sessions) + 1, "start": when, "end": None, "started": False, **more})
        self.phase, self.round, self.assigned, self.engineer, self.barrier = "plan", 0, [], None, len(self.jobs)
        self.asked, self.replied, self.asking = {}, {}, {}
        self.version += 1

    def coordinate(self, kind, text, data, when):
        """The coordinator's events that change what is going on. True when there is nothing else to note about one."""
        current = self.sessions[-1] if self.sessions else None
        if kind == "start":
            # The run's settings are logged just before it.
            if current is None or current["end"] or current["started"]:
                self.session(when)
            self.sessions[-1].update(started=True, start=when, hours=data.get("hours"), model=data.get("model"))
        elif kind in ("stop", "demo") and current:
            current["stopping" if kind == "stop" else "demo"] = True
        elif kind == "refine" and current and isinstance(data.get("refinement"), dict):
            brief = data["refinement"]
            current.update(iteration=brief.get("iteration"), focus=one_line(brief.get("focus"), 600), **({"idea": brief["idea"]} if isinstance(brief.get("idea"), dict) else {}))
        elif kind == "round":
            self.round += 1
            self.phase, self.barrier = "research", len(self.jobs)
        elif kind == "phase" and text.startswith("Build phase:"):
            self.phase = "build"
        elif kind == "complete" and current:
            for job in list(self.open.values()):
                self.finish(job, when)
            current.update(end=when, seconds=data.get("elapsed_seconds"), tokens=data.get("tokens"))
            self.version += 1
            return True
        return False

    def engineering(self, kind, data, when, where):
        if kind == "task":
            task = data.get("task") if isinstance(data.get("task"), dict) else {}
            about = {k: task[k] for k in ("id", "step", "kind", "hypothesis", "idea", "attempts") if task.get(k)}
            self.barrier = len(self.jobs)
            self.engineer = self.begin(f"engineer-{task.get('id', '?')}", "build", task.get("title") or "Task", when, at=where, **about)
            return
        report, job = data.get("report") if isinstance(data.get("report"), dict) else {}, self.engineer
        self.engineer = None
        if job is not None:
            job["report"] = where
            self.close(job, job["end"] or when, report.get("outcome") or "done", report.get("report"))

    # --- What the page shows ---------------------------------------------------------------

    def overview(self, since=0):
        """The sessions, and the jobs that changed after version `since`, without their steps."""
        with self.lock:
            return {"version": self.version, "phase": self.phase, "seen": self.seen, "sessions": [dict(s) for s in self.sessions], "total": len(self.jobs),
                    "jobs": [self.brief(job) for job in self.jobs if job["changed"] > since]}

    def brief(self, job):
        about = {k: v for k, v in job["about"].items() if k not in ("task", "at")}
        return {**{k: v for k, v in self.shown(job).items() if k not in ("steps", "report")}, "about": about, "text": one_line(job["text"], 260)}

    def shown(self, job):
        """A job as the page gets it. An agent that works in turns (a plan here, a review there) is at work only while the
        model thinks for it or one of its steps runs, and its time is what those took."""
        shown = {**{k: v for k, v in job.items() if k != "running"}, "count": len(job["steps"]), "last": self.latest(job)}
        if not NUMBERED.match(job["agent"]) and job["agent"] != "mind":
            shown["worked"] = sum(step.get("seconds") or 0 for step in job["steps"])
            if job["status"] == "running" and not job["thinking"] and job["steps"] and job["steps"][-1]["state"] != "running":
                shown.update(status=self.came_out(job), end=job["steps"][-1]["time"])
        return shown

    @staticmethod
    def latest(job):
        """What the job's agent is doing or did last."""
        step = job["steps"][-1] if job["steps"] else None
        return {k: step[k] for k in ("kind", "tool", "text", "state", "time") if k in step} if step else None

    def job(self, job_id):
        """One job in full, with its steps."""
        with self.lock:
            if not 0 <= job_id < len(self.jobs):
                raise ValueError("No such job")
            job = self.shown(self.jobs[job_id])
            return {**job, "steps": [dict(step) for step in job["steps"]]}
