"""The lab in your browser: agen1 ui.

One page for a folder of runs. It shows what every agent was given to do and every step it took, live or years
later; the ideas for what comes next; the results; and the paper. From it you start runs, talk to the agents,
choose what comes next, and stop.

The page reads the files a run writes, so runs started in a terminal are on it too. Runs started from the page
are processes of their own: they go on when the page, or this server, is closed.

A run executes shell commands, so nobody else may start one. The server answers to this computer only, and every
request needs a key that is in the address `agen1 ui` prints: neither another user of the computer nor a website you
visit gets in. The page keeps the key in its own storage and not in a cookie, which a browser would send to every
other server on this computer too, such as one that an agent started for an experiment."""
from collections import OrderedDict
import datetime as dt
import errno
import hmac
import http.server
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qsl, quote, unquote, urlsplit
import urllib.request
import webbrowser

from . import __version__, ideas, mind, refine, storage
from .activity import Activity, one_line
from .benchmarks import history, standings
from .dashboard import read_json
from .ways import WAYS, called, is_open, kind_of, word


APP = Path(__file__).with_name("ui_app")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}
IMAGES = {".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp"}
PAGE_POLICY = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; frame-src 'self'; "
               "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
# Papers and figures are written by agents: they may be looked at, and run nothing. Their links open in tabs of their own.
FILE_POLICY = "sandbox allow-popups allow-popups-to-escape-sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:; frame-ancestors 'self'"
# What a run started here says on its way down, when it ends before it has a log.
CONSOLE = "console.log"
# Logs kept in memory: the runs looked at last.
KEPT = 6
# Seconds a look for new ideas gets on a finished run: too few for the lab to go on by itself afterwards.
LOOK = 900
LARGEST_BODY = 1 << 20
WHAT_BUILDS = {"auto": (True, False), "always": (True, True), "never": (False, False)}


class Missing(Exception):
    """What was asked for is not there."""


class Busy(Exception):
    """It cannot be done while the run works."""


def home():
    return Path(os.getenv("AGEN1_HOME") or Path.home() / ".agen1").expanduser()


def page_key():
    """The key every request needs. It is made once and readable by you alone, so that a bookmark keeps working."""
    path = home() / "ui-key"
    try:
        if len(key := path.read_text(encoding="utf-8").strip()) >= 32:
            return key
    except OSError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    key = secrets.token_urlsafe(32)
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8") as file:
        file.write(key + "\n")
    return key


def digest(key, *parts):
    """What only somebody with the key can say about these parts."""
    return hmac.new(key.encode(), "\n".join(map(str, parts)).encode(), "sha256").hexdigest()


def same(given, expected):
    return hmac.compare_digest(str(given or "").encode(), expected.encode())


def is_run(path):
    return path.is_dir() and any((path / name).is_file() for name in ("events.jsonl", "state.json", CONSOLE))


def modified(path):
    try:
        return path.stat().st_mtime
    except OSError:
        return 0


def topic_of(directory):
    for name in ("status.json", "plan.json"):
        if topic := (read_json(directory / name, {}) or {}).get("topic"):
            return topic
    # A long run's state.json is many megabytes. It begins with the topic.
    try:
        with open(directory / "state.json", encoding="utf-8", errors="replace") as file:
            found = re.search(r'"topic": ("(?:[^"\\]|\\.)*")', file.read(20000))
        return json.loads(found[1]) if found else ""
    except (OSError, ValueError):
        return ""


def words(value, limit=20000):
    return str(value or "").strip()[:limit]


class Lab:
    """The runs in one folder: what the page shows of them, and what it can do with them."""

    def __init__(self, folder, key=""):
        self.folder, self.key = Path(folder).expanduser().resolve(), key
        self.lock, self.activities, self.topics, self.cited = threading.Lock(), OrderedDict(), {}, {}
        # Runs started here, and when. One is started at a time.
        self.launching, self.processes = threading.Lock(), {}

    # --- Looking ---------------------------------------------------------------------------

    def directory(self, name):
        """A run's folder, by its name: nothing outside the folder of runs has one."""
        path = self.folder / name
        if name in ("", ".", "..") or re.search(r'[/\\\0]', name) or not is_run(path):
            raise Missing(f"There is no run {name}")
        return path

    def activity(self, name):
        """The run's log as far as it is read, with a mark that tells the page when its own copy is of another reading."""
        directory = self.directory(name)
        with self.lock:
            if name not in self.activities:
                self.activities[name] = (secrets.token_hex(4), Activity(directory))
                while len(self.activities) > KEPT:
                    self.activities.popitem(last=False)
            self.activities.move_to_end(name)
            return self.activities[name]

    def live(self, directory):
        """Whether a process works on the run: here, in a terminal, or one started here that has yet to get to it."""
        process, launched = self.processes.get(directory.name, (None, 0))
        return storage.running(directory) or bool(process and process.poll() is None and modified(directory / storage.LOCK) < launched)

    def topic(self, directory):
        if not self.topics.get(directory.name):
            self.topics[directory.name] = topic_of(directory)
        return self.topics[directory.name]

    def state(self, directory, live):
        """working, finished (with a paper), or stopped before it."""
        if live:
            return "working"
        return "finished" if (read_json(directory / "status.json", {}) or {}).get("phase") == "complete" else "stopped"

    def runs(self):
        found = []
        for directory in self.folder.iterdir() if self.folder.is_dir() else ():
            if is_run(directory):
                live = self.live(directory)
                found.append({"name": directory.name, "topic": self.topic(directory), "state": self.state(directory, live),
                              "updated": max(modified(directory / "events.jsonl"), modified(directory / CONSOLE)) or modified(directory),
                              "ideas": sum(i["status"] in ideas.OPEN for i in ideas.load(directory))})
        found.sort(key=lambda run: (run["state"] == "working", run["updated"]), reverse=True)
        return {"runs": found, "folder": str(self.folder), "version": __version__}

    def run(self, name, since=0, epoch=""):
        """What the page needs of a run now: the jobs that changed since its last look, and everything small in full."""
        directory, (mark, activity) = self.directory(name), self.activity(name)
        live, held = self.live(directory), storage.running(directory)
        activity.update()
        # A process that has logged nothing yet: what the log ends with is the work of the one before it.
        starting = live and not (held and int(modified(directory / storage.LOCK)) <= (activity.seen or 0))
        status = read_json(directory / "status.json", {}) or {}
        state = self.state(directory, live)
        plan = read_json(directory / "workplan.json", {}) or {}
        view = {"name": name, "topic": self.topic(directory), "folder": str(directory), "state": state, "starting": starting, "now": time.time(), "epoch": mark,
                "activity": activity.overview(since if epoch == mark else 0),
                "status": {k: status[k] for k in ("phase", "elapsed_seconds", "session_remaining_seconds", "budget_seconds", "tokens", "sources", "notes", "iteration", "timing", "model_synthesis", "stopped_by_user", "processes")
                           if status.get(k) is not None and not (starting and k != "sources")},
                # Steps the lead has planned and nobody has begun.
                "planned": [{k: s.get(k) for k in ("id", "title", "hypothesis", "idea") if s.get(k)} for s in plan.get("steps") or [] if isinstance(s, dict) and s.get("status") == "pending"] if state != "finished" else [],
                "ideas": [{**idea, "links": self.links(directory, idea.get("sources") or [])} for idea in ideas.load(directory)], "mode": ideas.mode(directory, os.getenv("AGEN1_AUTOPILOT") or "on"), "next": None if live else (read_json(directory / "summary.json", {}) or {}).get("next"),
                "messages": [m for m in refine.load_feedback(directory)["run"] if m.get("source") != "verifier"], "papers": self.papers(directory), "belief": self.belief(directory)}
        last = (view["activity"]["sessions"] or [{}])[-1]
        view["stopping"] = held and ((directory / storage.STOP).exists() or bool(not starting and last.get("stopping") and not last["end"]))
        if not live and (said := self.last_words(directory)):
            view["error"] = said
        return view

    def belief(self, directory):
        """What the lab thinks the answer is, for the top of the page; None while it has none."""
        answer = mind.load(directory)["answer"]
        return {k: answer.get(k) for k in ("text", "sure", "moment")} if answer.get("text") else None

    def thoughts(self, name):
        """What the lab thinks and why, how it works on the question, what it asks itself, and what other models told it."""
        directory = self.directory(name)
        state, strategy = mind.load(directory), (read_json(directory / "plan.json", {}) or {}).get("strategy")
        strategy, chosen = strategy if isinstance(strategy, dict) else {}, state["way"]
        # The plan, or what was read, may have found that the study has to go another way than the one it wanted.
        now = WAYS.get(strategy.get("way") or chosen.get("id"))
        if now:
            own = chosen.get("id") == now.id
            state["way"] = {**(chosen if own else {}), "id": now.id, "title": now.title, "brief": now.brief, "why": chosen.get("why") if own else strategy.get("way_reason") or strategy.get("code_reason") or ""}
        return {**state, "way": state["way"] if now else None, "titles": {way.id: way.title for way in WAYS.values()}}

    def links(self, directory, wanted):
        """Titles and addresses of these sources. The file with all of a run's sources can be large: it is read only for one not asked for before."""
        known = self.cited.setdefault(directory.name, {})
        if any(source not in known for source in wanted):
            saved = read_json(directory / "sources.json", {}) or {}
            known.update({i: {"title": (saved.get(i) or {}).get("title") or i, "url": (saved.get(i) or {}).get("url")} for i in wanted})
        return [known[source] for source in wanted]

    def last_words(self, directory):
        """Why a run that was started here broke off, in its own words, unless it has worked since."""
        try:
            said = (directory / CONSOLE).read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return ""
        # Its error is the last thing a process has to say; whatever comes after it is of another one.
        line = said.rpartition("\n")[2]
        return "" if line.startswith("Stopped before") or modified(directory / CONSOLE) < modified(directory / "events.jsonl") - 5 else one_line(line.removeprefix("Error: "), 600)

    def job(self, name, job_id):
        activity = self.activity(name)[1]
        activity.update()
        try:
            return activity.job(job_id)
        except ValueError as error:
            raise Missing(str(error)) from None

    def event(self, name, at, size):
        try:
            return self.activity(name)[1].details(at, size)
        except (OSError, ValueError) as error:
            raise Missing(str(error)) from None

    def results(self, name):
        """What came out: the question's parts, each hypothesis or other aim with its verdict and what speaks against it, benchmarks, figures, and tables."""
        directory = self.directory(name)
        load = lambda file, default: read_json(directory / file, default) or default
        plan, saved, recorded = load("plan.json", {}), load("hypotheses.json", {}).get("hypotheses") or [], load("results.json", [])
        latest, doubts = refine.current_results(saved, recorded), {}
        for finding in load("results_review.json", {}).get("findings") or []:
            doubts.setdefault(finding.get("hypothesis"), []).append({k: finding.get(k) for k in ("severity", "problem")})
        hypotheses = []
        for h in saved:
            result = latest.get(h["id"], {})
            check, verdict = result.get("check") or {}, result.get("verdict", "untested")
            hypotheses.append({**{k: h[k] for k in ("id", "statement", "experiment", "baseline", "metric", *(() if is_open(h) else ("goal", "target")), "idea", "origin", "follows") if h.get(k) is not None}, "verdict": verdict,
                               "kind": kind_of(h).name, "word": word(h, verdict),
                               "summary": result.get("summary", ""), "time": result.get("time"), "surprise": result.get("surprise"), "met": check.get("met"), "problems": check.get("problems") or [], "doubts": doubts.get(h["id"], [])})
        benchmarks = [{**{k: row["latest"].get(k) for k in ("status", "value", "target", "goal", "metric", "hypothesis")}, "name": row["name"], "best": row["best"], "runs": row["runs"]} for row in standings(history(directory))]
        figures = [{**{k: f.get(k) for k in ("id", "kind", "caption", "hypothesis", "markdown") if f.get(k)}, **({"url": self.signed(name, "figures", Path(f["file"]).name)} if f.get("file") else {})}
                   for f in load("figures.json", []) if isinstance(f, dict)]
        repeated, review, claims = load("reproduction.json", {}), load("code_review.json", {}), load("verification.json", {})
        checks = []
        if repeated.get("total"):
            checks.append(f"{repeated['reproduced']} of {repeated['total']} benchmarks came out the same when the code ran again in a clean copy")
        if review.get("files"):
            serious = sum(i.get("severity") in ("critical", "major") for i in review.get("issues") or [])
            checks.append(f"A code review of {len(review['files'])} files " + (f"found {serious} serious problem{'s' * (serious > 1)}" if serious else "found no serious problem"))
        if claims.get("checked"):
            checks.append(f"{claims['checked']} claims of the paper checked: {claims.get('supported', 0)} supported, {claims.get('corrected', 0)} corrected, {claims.get('removed', 0)} removed")
        return {"goal": plan.get("goal", ""), "questions": [q.get("question") for q in plan.get("questions") or [] if isinstance(q, dict)], "hypotheses": hypotheses, "called": called(saved, 2) if saved else "", "benchmarks": benchmarks,
                "figures": figures, "checks": checks}

    def papers(self, directory):
        """The iterations that have a paper, the newest first."""
        found = {int(p.name): p for p in (directory / "iterations").glob("*") if p.name.isdigit()} | {refine.iterations(directory) + 1: directory}
        return [{"iteration": n, "url": self.signed(directory.name, "paper", n) + f"&written={round(written)}"} for n, p in sorted(found.items(), reverse=True) if (written := modified(p / "paper.html"))]

    def signed(self, name, *parts):
        """The address of a paper or a figure. The browser fetches these itself and shows no key, so the address is good for the one file."""
        path = "/".join(["/run", name, *map(str, parts)])
        return f"{quote(path)}?sign={digest(self.key, 'file', path)}"

    def paper(self, name, iteration):
        directory = self.directory(name)
        return (directory if iteration == refine.iterations(directory) + 1 else directory / "iterations" / str(iteration)) / "paper.html"

    def figure(self, name, file):
        if re.search(r'[/\\\0]', file) or Path(file).suffix.lower() not in IMAGES:
            raise Missing("There is no such figure")
        return self.directory(name) / "figures" / file

    # --- Settings --------------------------------------------------------------------------

    def session(self, **changes):
        """The settings of the interactive session (~/.agen1/settings.json): a run started here gets the same ones."""
        from .interactive import Session
        session = Session([])
        session.options.update({k: v for k, v in changes.items() if v is not None})
        return session

    def settings(self):
        options = self.session().options
        return {"hours": options["hours"] or 1, "autopilot": options["autopilot"] or os.getenv("AGEN1_AUTOPILOT") or "on", "model": options["model"], "base_url": options["base_url"],
                "build": "never" if not options["build"] else "always" if options["must_build"] else "auto", "way": options["way"], "advisors": options["advisors"], "think": options["think"],
                "ways": [{"id": way.id, "title": way.title, "brief": way.brief} for way in WAYS.values()]}

    def models(self, base_url=None):
        """Whether the model server answers, and what it serves."""
        session = self.session(base_url=words(base_url, 2000) or None)
        usable = session.check_server()
        return {"ok": usable, "models": session.models or [], "model": session.options["model"],
                "error": session.server_error or ("" if usable else f"The server does not serve {session.options['model']}")}

    # --- Doing -----------------------------------------------------------------------------

    def start(self, values):
        """A new run. What was chosen for it becomes the setting for the next one, as in the interactive session."""
        question = words(values.get("question"))
        if not question:
            raise ValueError("Write your question first")
        chosen, name = self.chosen(values), dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        per_run = {"topic": question, "hypotheses": [line.strip() for line in words(values.get("hypotheses")).splitlines() if line.strip()],
                   "material": [Path(line.strip()).expanduser() for line in words(values.get("files")).splitlines() if line.strip()]}
        for path in per_run["material"]:
            if not path.is_file():
                raise ValueError(f"There is no file {path}")
        extra = [f"--hypothesis={text}" for text in per_run["hypotheses"]] + [f"--material={path.resolve()}" for path in per_run["material"]]
        self.launch(self.folder / name, chosen, extra, per_run)
        self.topics[name], session = question, self.session()
        for key, value in chosen.items():
            if key != "demo" and session.options.get(key) != value:
                session.set(key, value)
        return {"name": name}

    def chosen(self, values):
        """The run options in a request of the page, checked one by one."""
        chosen = {}
        if values.get("hours") is not None:
            chosen["hours"] = float(values["hours"])
        if values.get("autopilot"):
            chosen["autopilot"] = str(values["autopilot"])
        if values.get("build"):
            if values["build"] not in WHAT_BUILDS:
                raise ValueError("build is auto, always, or never")
            chosen["build"], chosen["must_build"] = WHAT_BUILDS[values["build"]]
        for key in ("model", "base_url", "way", "advisors"):
            if text := words(values.get(key), 2000):
                chosen[key] = text
        way = WAYS.get(chosen.get("way"))
        if way and (chosen.get("build") is False if way.code else chosen.get("must_build")):
            raise ValueError(f"\"{way.title}\" " + ("runs code, and you chose that this study runs none" if way.code else "runs no code, and you chose that this study always does") + ". Change one of the two")
        if way and way.id != "test" and words(values.get("hypotheses")):
            raise ValueError(f"Hypotheses are for \"{WAYS['test'].title}\". Choose that, or let agen1 choose, or leave them out")
        if isinstance(values.get("think"), bool):
            chosen["think"] = values["think"]
        if values.get("demo") is True:
            chosen["demo"] = True
        return chosen

    def go_on(self, name, values):
        """Work again on a run that has ended. what: continue (where it stopped), next (look for what is worth doing and, with autopilot on, go on with
        it), look (only look), idea (take one up), write (only write the paper again)."""
        directory, what, chosen = self.directory(name), values.get("what"), self.chosen(values)
        run, activity = {"hours": chosen["hours"]} if "hours" in chosen else {}, self.activity(name)[1]
        activity.update()
        # A demo goes on as a demo: its made-up sources are nothing for a real model.
        if (activity.sessions or [{}])[-1].get("demo"):
            run["demo"] = True
        if what == "continue":
            self.launch(directory, run)
        elif what == "next":
            self.launch(directory, run, ["--next"], {"look_ahead": True})
        elif what == "look":
            self.launch(directory, {**run, "hours": LOOK / 3600}, ["--next"], {"look_ahead": True})
        elif what == "write":
            self.launch(directory, run, ["--write-only"], {"write_only": True})
        elif what == "idea":
            idea = ideas.choose(directory, words(values.get("idea"), 20))
            if (directory / "paper.md").is_file():
                self.launch(directory, run, [f"--refine={idea['id']}"], {"refine": idea["id"]})
            else:
                # The study is not finished: it goes on, and the idea comes after its paper.
                self.launch(directory, run)
        else:
            raise ValueError("what is continue, next, look, write, or idea")
        return {"name": name}

    def launch(self, directory, chosen, extra=(), per_run=None):
        """Start `agen1 run` as a process of its own. Everything that can be checked before is, so that the page can say what is wrong."""
        from .cli import run_config
        with self.launching:
            if directory.exists() and self.live(directory):
                raise Busy("This run is working already")
            session = self.session(**chosen)
            # A run keeps its own setting unless this request changes it.
            session.options["autopilot"] = chosen.get("autopilot")
            run_config({**session.options, "seconds": None, "refine": None, "proposal": [], "material": [], "hypotheses": [], "topic": "", "run_dir": directory, **(per_run or {})})
            if not session.check_server():
                raise ValueError(f"The model is not available: {session.server_error or 'the server does not serve ' + session.options['model']}")
            question = (per_run or {}).get("topic")
            command = [sys.executable, "-m", "agen1", "run", f"--run-dir={directory}", *arguments(session), *extra, *(["--", question] if question else [])]
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            with open(directory / CONSOLE, "wb") as said:
                launched = time.time()
                self.processes[directory.name] = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=said, start_new_session=True), launched

    def stop(self, name):
        directory = self.directory(name)
        if not storage.running(directory):
            raise Busy("This run is only just starting; try again in a moment" if self.live(directory) else "This run has already ended")
        storage.request_stop(directory)
        return {"stopping": True}

    def message(self, name, values):
        refine.add_feedback(words(values.get("text"), 2000), self.directory(name))
        return {"saved": True}

    def set_mode(self, name, values):
        ideas.set_mode(self.directory(name), values.get("mode"))
        return {"mode": values["mode"]}

    def add_idea(self, name, values):
        return ideas.add_own(self.directory(name), words(values.get("text"), 2000))

    def change_idea(self, name, idea_id, values):
        do = {"choose": ideas.choose, "dismiss": ideas.dismiss}.get(values.get("do"))
        if do is None:
            raise ValueError("do is choose or dismiss")
        return do(self.directory(name), idea_id)

    def lessons(self):
        return {"lessons": ideas.lessons()}

    def forget(self, values):
        return {"forgotten": ideas.forget(words(values.get("text")))}


def arguments(session):
    """The session's options as command-line arguments: those that differ from what `agen1 run` takes by itself."""
    from .cli import run_parser
    from .interactive import PER_RUN
    defaults, given = vars(run_parser().parse_args([])), []
    for action in run_parser()._actions:
        name = action.dest
        if name not in session.actions or name in PER_RUN or session.options[name] == defaults[name] or session.options[name] is None:
            continue
        if action.nargs == 0:
            given += [action.option_strings[0]] if session.options[name] == action.const else []
        elif isinstance(session.options[name], list):
            given += [f"{action.option_strings[0]}={value}" for value in session.options[name] if value not in defaults[name]]
        else:
            given.append(f"{action.option_strings[0]}={session.options[name]}")
    return given


# --- The server -----------------------------------------------------------------------------------

NAME, NUMBER = r"([^/]+)", r"(\d{1,18})"
GET = [(re.compile(path), answer) for path, answer in (
    (r"/api/runs", lambda lab, query: lab.runs()),
    (r"/api/settings", lambda lab, query: lab.settings()),
    (r"/api/models", lambda lab, query: lab.models(query.get("base_url"))),
    (r"/api/lessons", lambda lab, query: lab.lessons()),
    (rf"/api/run/{NAME}", lambda lab, query, name: lab.run(name, whole(query.get("since")), query.get("epoch", ""))),
    (rf"/api/run/{NAME}/job/{NUMBER}", lambda lab, query, name, job: lab.job(name, int(job))),
    (rf"/api/run/{NAME}/event/{NUMBER}/{NUMBER}", lambda lab, query, name, at, size: lab.event(name, int(at), int(size))),
    (rf"/api/run/{NAME}/results", lambda lab, query, name: lab.results(name)),
    (rf"/api/run/{NAME}/mind", lambda lab, query, name: lab.thoughts(name)),
    (rf"/run/{NAME}/paper/{NUMBER}", lambda lab, query, name, iteration: lab.paper(name, int(iteration))),
    (rf"/run/{NAME}/figures/{NAME}", lambda lab, query, name, file: lab.figure(name, file)))]
POST = [(re.compile(path), answer) for path, answer in (
    (r"/api/start", lambda lab, values: lab.start(values)),
    (r"/api/lessons/forget", lambda lab, values: lab.forget(values)),
    (rf"/api/run/{NAME}/go-on", lambda lab, values, name: lab.go_on(name, values)),
    (rf"/api/run/{NAME}/stop", lambda lab, values, name: lab.stop(name)),
    (rf"/api/run/{NAME}/message", lambda lab, values, name: lab.message(name, values)),
    (rf"/api/run/{NAME}/autopilot", lambda lab, values, name: lab.set_mode(name, values)),
    (rf"/api/run/{NAME}/ideas", lambda lab, values, name: lab.add_idea(name, values)),
    (rf"/api/run/{NAME}/ideas/(I\d+)", lambda lab, values, name, idea: lab.change_idea(name, idea, values)))]


def whole(text):
    return int(text) if text and text.isdigit() and len(text) < 19 else 0


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version, server_version, sys_version, timeout = "HTTP/1.1", "agen1", "", 60

    def log_message(self, *args):
        """Nothing is printed: the terminal belongs to whoever started the server."""

    def do_GET(self):
        self.answer("GET")

    def do_POST(self):
        self.answer("POST")

    def answer(self, method):
        try:
            self.route(method)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
        except Missing as error:
            self.reply(404, {"error": str(error)})
        except Busy as error:
            self.reply(409, {"error": str(error)})
        except (ValueError, TypeError) as error:
            self.reply(400, {"error": str(error)})
        except Exception as error:  # noqa: BLE001 - one broken file must not take the page down
            self.reply(500, {"error": f"{type(error).__name__}: {error}"})

    def route(self, method):
        url = urlsplit(self.path)
        query = dict(parse_qsl(url.query))
        # A name of another computer that points here is a website trying to reach this one (DNS rebinding).
        if self.headers.get("Host", "").lower() not in self.server.hosts or self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            return self.reply(403, {"error": "This page answers only to this computer"})
        if method == "GET" and (url.path == "/" or url.path in self.server.assets):
            # The page itself holds no secret.
            return self.send_file(APP / (url.path[1:] or "index.html"), PAGE_POLICY)
        if method == "GET" and url.path == "/api/hello":
            return self.reply(200, {"proof": proof(self.server.key, query.get("nonce", ""), self.server.server_port, self.server.lab.folder)})
        body, key = self.body() if method == "POST" else None, self.server.key
        if not (same(query.get("sign"), digest(key, "file", unquote(url.path))) if url.path.startswith("/run/") else same(self.headers.get("X-Agen1"), key)):
            return self.reply(401, {"error": "Open the address that `agen1 ui` printed: it has the key to this page"})
        for path, answer in GET if method == "GET" else POST:
            if match := path.fullmatch(url.path):
                result = answer(self.server.lab, query if method == "GET" else body, *map(unquote, match.groups()))
                return self.send_file(result, FILE_POLICY) if isinstance(result, Path) else self.reply(200, result)
        raise Missing("There is nothing at this address")

    def body(self):
        size = whole(self.headers.get("Content-Length"))
        if size > LARGEST_BODY:
            self.close_connection = True
            raise ValueError("That is too long")
        data = json.loads(self.rfile.read(size) or b"{}")
        if not isinstance(data, dict):
            raise ValueError("Send a JSON object")
        return data

    def reply(self, code, data):
        self.send(code, json.dumps(data, ensure_ascii=False, default=str).encode("utf-8", "replace"), "application/json; charset=utf-8", {"Cache-Control": "no-store"})

    def send_file(self, path, policy):
        try:
            content = path.read_bytes()
        except OSError:
            raise Missing("There is no such file") from None
        if policy is FILE_POLICY and path.suffix == ".html":
            # The page lets no other site into the paper's place, where a source would open otherwise.
            content = content.replace(b'<a href="http', b'<a target="_blank" rel="noopener" href="http')
        self.send(200, content, (TYPES | IMAGES)[path.suffix.lower()], {"Cache-Control": "no-cache", "Content-Security-Policy": policy})

    def send(self, code, content, kind, headers):
        self.send_response(code)
        for name, value in {"Content-Type": kind, "Content-Length": str(len(content)), "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
                            "Cross-Origin-Resource-Policy": "same-origin", "Cross-Origin-Opener-Policy": "same-origin", **headers}.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(content)


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, folder, port, key):
        super().__init__(("127.0.0.1", port), Handler)
        self.lab, self.key = Lab(folder, key), key
        self.hosts = {f"{name}:{self.server_port}" for name in ("127.0.0.1", "localhost")}
        self.assets = {f"/{path.name}" for path in APP.iterdir() if path.suffix in TYPES | IMAGES and path.name != "index.html"}

    def handle_error(self, request, client_address):
        """A browser that hangs up is no news."""


def proof(key, nonce, port, folder):
    """Shows that a server knows the key, without telling it: another program may have taken the port. The port is in it, so that nobody can pass on the answer of a server elsewhere."""
    return digest(key, "hello", nonce, port, folder, __version__)


def open_server(folder, port, key):
    """The server on this port, or on the next free one. Returns (server, port); the server is None when this folder's page is being served there already."""
    ports = range(port, min(port + 20, 65536)) if port else [0]
    for port in ports:
        try:
            server = Server(folder, port, key)
            return server, server.server_port
        except OSError as error:
            if error.errno not in (errno.EADDRINUSE, errno.EACCES):
                raise
        nonce = secrets.token_urlsafe(16)
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f"http://127.0.0.1:{port}/api/hello?nonce={nonce}", timeout=3) as response:
                there = json.loads(response.read(10000))
            if same(there.get("proof"), proof(key, nonce, port, folder)):
                return None, port
        except (OSError, ValueError, AttributeError):
            pass
    raise ValueError(f"Ports {ports[0]} to {ports[-1]} are all taken; choose another with --port" if ports else "A port is a number up to 65535")


def command(args):
    folder, run = args.folder.expanduser().resolve(), ""
    if is_run(folder):
        folder, run = folder.parent, folder.name
    if folder.exists() and not folder.is_dir():
        raise ValueError(f"{folder} is not a folder")
    key = page_key()
    server, port = open_server(folder, args.port, key)
    # The part after # stays in the browser: no server is told.
    address = f"http://127.0.0.1:{port}/#key={key}" + (f"/run/{quote(run)}" if run else "")
    print(f"The lab is open at {address}", flush=True)
    if args.open:
        webbrowser.open(address)
    if server is None:
        print("It was being served already.")
        return 0
    print("Only this computer can open it. Ctrl+C closes the page; runs go on.", flush=True)
    try:
        server.serve_forever(poll_interval=.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
