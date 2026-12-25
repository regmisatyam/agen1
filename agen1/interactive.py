"""The interactive session: `agen1` with no command, in the style of Claude Code.

Type a research question to start a run; slash commands set up the session first: /time,
/reasoning, /model, /add (or @path in the question), /hypothesis, and so on. Settings persist
in ~/.agen1/settings.json (AGEN1_SETTINGS overrides the path); attached files and hypotheses
belong to the next run only. Options given on the command line apply to this session only."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from . import ideas
from .browser import INSTALL_HINT, MODES as BROWSER_MODES, electron_path
from .sandbox import MODES as SANDBOX_MODES, unavailable as sandbox_unavailable
from .cli import doctor, execute, run_config, run_parser
from .config import parse_advisors, parse_share
from .dashboard import read_json, render
from .refine import add_feedback, clear_feedback, load_feedback, outcomes
from .material_worker import TEXT_FORMATS
from .materials import extract_material
from .network import HTTP
from .ways import WAYS


# Run options that describe one run, so they are never saved.
PER_RUN = frozenset(("topic", "proposal", "material", "hypotheses", "run_dir", "seconds", "refine", "look_ahead"))
# Settings that last for this session only: the next session should not start in demo mode, or put every question to the way that suited one.
UNSAVED = frozenset(("demo", "way"))
MATERIAL_FORMATS = TEXT_FORMATS | {".html", ".htm", ".pdf", ".docx"}
MAX_FILES = 50
MENTION = re.compile(r"""(?<!\S)@(?:"([^"]+)"|'([^']+)'|(\S+))""")
UNITS = {"d": 86400, "h": 3600, "m": 60, "s": 1}
QUIT = object()

HELP = [
    ("Before a run", None),
    ("/time [2h|90m|1.5h|2d]", "session length, including building and writing"),
    ("/research [auto|40%|45m]", "time for literature research; the rest builds and benchmarks code (auto: the study plan decides)"),
    ("/build [auto|on|off]", "write and run code: auto lets agen1 decide from the question (off: literature paper only)"),
    ("/way [auto|measure|test|...]", "how it finds the answer: auto lets agen1 choose what suits the question, and change its mind; /way alone lists the ways"),
    ("/think [on|off]", "stop between the phases to question itself: what is really asked, how sure it is, what would change its mind"),
    ("/advisors [auto|none|models]", "other models it asks for their view, each alone: auto takes some of your server's; or name them, with commas"),
    ("/reasoning [on|off]", "let the model think before it answers (slower, more tokens)"),
    ("/model [id]", "list the server's models, or pick one"),
    ("/url [base-url]", "the OpenAI-compatible model server, e.g. http://host/v1"),
    ("/add <path...>", "attach supporting files or folders (or write @path in your question)"),
    ("/proposal <path...>", "attach research proposals that set the scope"),
    ("/files [clear]", "list or clear attached files"),
    ("/hypothesis [text|clear]", "add your own hypothesis to test, list them, or clear them"),
    ("/autopilot [on|suggest|off]", "on: once the paper is written, go on with the best idea while time is left; suggest: only list ideas; off: neither"),
    ("/workers [n]", "parallel literature researchers"),
    ("/access [full|restricted]", "full: researchers also get a shell and files anywhere (engineers always have a shell)"),
    ("/sandbox [auto|on|off]", "limit agents' commands to the run's folders, away from your keys, personal files, and other programs"),
    ("/browser [auto|show|off]", "agen1's own browser: auto is hidden, show opens its window (agen1 browser install gets it)"),
    ("/memory [auto|local|cloud|off]", "long-term memory across runs (mem0)"),
    ("/set [option value]", "any run option, e.g. /set request_timeout 180; /set alone lists them"),
    ("/config", "show every setting"),
    ("/reset", "forget saved settings"),
    ("Runs", None),
    ("<your question>", "start a run on it; Ctrl+C stops and writes the paper, twice stops at once"),
    ("/ui", "open the lab in your browser: every task, engineer, and step, live"),
    ("/runs", "list runs in ./runs"),
    ("/resume [n|dir]", "continue a run where it stopped (default: the latest)"),
    ("/refine [n] [focus]", "a new iteration of the latest run (or run n) that researches and builds where its paper fell short; /refine I3 takes up idea I3"),
    ("/ideas [text]", "what the latest run could do next, and other ways it found around failures; with text, add an idea of your own"),
    ("/ideas dismiss I3", "drop an idea; nothing like it is suggested again"),
    ("/next [n]", "look for new ideas in the latest run (or run n), and with autopilot on, go on with the best one"),
    ("/feedback [text]", "correct the latest run's agents (a wrong claim, an invented number); they see it at their next step"),
    ("/feedback always <text>", "a correction for every run; /feedback alone lists them, /feedback clear [always] forgets them"),
    ("/status [n|dir]", "a run's dashboard: phase, hypotheses, benchmarks, recent activity"),
    ("/doctor", "check the model server, API keys, and optional features"),
    ("Other", None),
    ("/verbose [on|off]", "show raw model requests and replies while a run works"),
    ("/demo [on|off]", "offline demonstration with synthetic data; no model needed"),
    ("/clear", "clear the screen"),
    ("/help", "this list"),
    ("/quit", "leave (also Ctrl+D)"),
]
ALIASES = {"exit": "quit", "q": "quit", "h": "help", "?": "help", "settings": "config", "file": "files",
           "hypotheses": "hypothesis", "material": "add", "attach": "add", "duration": "time", "hours": "time", "ways": "way", "advisers": "advisors", "advisor": "advisors", "adviser": "advisors"}
FLAG_COMMANDS = ("reasoning", "verbose", "demo", "think")


def settings_path():
    return Path(os.getenv("AGEN1_SETTINGS") or Path.home() / ".agen1" / "settings.json").expanduser()


def tilde(path):
    text, home = str(path), str(Path.home())
    return "~" + text[len(home):] if text == home or text.startswith(home + os.sep) else text


def switch(text):
    """on/off as True/False; None when the text is neither."""
    return {"on": True, "yes": True, "true": True, "1": True, "off": False, "no": False, "false": False, "0": False}.get(text.strip().lower())


def parse_duration(text):
    """Seconds in "2h", "90m", "1h30m", "2d" or "1.5"; a bare number means hours."""
    text = text.strip().lower()
    if not re.fullmatch(r"(\d+(?:\.\d+)?\s*[a-z]*\s*)+", text):
        raise ValueError(f"{text!r} is not a duration; try 2h, 90m, 1h30m, 2d")
    seconds = 0
    for number, unit in re.findall(r"(\d+(?:\.\d+)?)\s*([a-z]*)", text):
        if unit and unit[0] not in UNITS:
            raise ValueError(f"Unknown time unit {unit!r}; use d, h, m, or s")
        seconds += float(number) * UNITS[unit[0] if unit else "h"]
    if seconds <= 0:
        raise ValueError("The session must last longer than zero")
    return seconds


def duration(seconds):
    seconds = round(seconds)
    if seconds < 60:
        return f"{seconds}s"
    days, rest = divmod(seconds, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, rest = divmod(rest, 60)
    # Seconds matter only in short sessions.
    parts = ((days, "d"), (hours, "h"), (minutes, "m")) + (((rest, "s"),) if seconds < 3600 else ())
    return " ".join(f"{value}{unit}" for value, unit in parts if value)


def ago(timestamp):
    seconds = time.time() - timestamp
    return "just now" if seconds < 60 else duration(seconds) + " ago"


class Session:
    def __init__(self, argv=(), stdout=None):
        self.out = stdout or sys.stdout
        self.color = self.out.isatty() and not os.getenv("NO_COLOR")
        parser = run_parser()
        # Suppressed options are older spellings kept for scripts, not settings.
        self.actions = {a.dest: a for a in parser._actions if a.dest != "help" and a.help != argparse.SUPPRESS}
        defaults = vars(parser.parse_args([]))
        given = vars(parser.parse_args(list(argv)))
        self.path = settings_path()
        self.saved = self.load()
        self.options = {**defaults, **self.saved}
        # Command-line options apply to this session only.
        for name, value in given.items():
            if name not in PER_RUN and value != defaults[name]:
                self.options[name] = value
        if given["must_build"]:
            self.options["build"] = True
        elif not given["build"]:
            self.options["must_build"] = False
        if given["seconds"] is not None:
            self.options["hours"] = given["seconds"] / 3600
        self.question = given["topic"] or ""
        self.materials = [Path(p) for p in given["material"]]
        self.proposals = [Path(p) for p in given["proposal"]]
        self.hypotheses = list(given["hypotheses"])
        self.resume_dir = given["run_dir"]
        self.models = None
        self.server_error = ""
        self.last_run = None
        self.page = None

    # Output

    def paint(self, text, code):
        return f"\x1b[{code}m{text}\x1b[0m" if self.color else text

    def say(self, text=""):
        print(text, file=self.out, flush=True)

    def ok(self, text):
        self.say(self.paint("✓ ", "32") + text)

    def warn(self, text):
        self.say(self.paint("! " + text, "33"))

    def error(self, text):
        self.say(self.paint("✗ " + text, "31"))

    # Settings

    def load(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        saved = {}
        for name, value in (data.items() if isinstance(data, dict) else ()):
            action = self.actions.get(name)
            if action is None or name in PER_RUN or name in UNSAVED:
                continue
            # Paths are stored as text.
            saved[name] = action.type(value) if isinstance(value, str) and callable(action.type) and action.type is not str else value
        return saved

    def set(self, name, value):
        """Change a setting and save it for later sessions."""
        self.options[name] = value
        if name in UNSAVED:
            return
        self.saved[name] = value
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix(".tmp")
            temp.write_text(json.dumps(self.saved, indent=2, default=str), encoding="utf-8")
            temp.replace(self.path)
        except OSError as e:
            self.warn(f"Could not save settings to {tilde(self.path)}: {e}; the change applies to this session only")

    def option(self, name):
        name = name.strip().lstrip("-").replace("-", "_")
        if name not in self.actions or name in PER_RUN or name == "topic":
            raise ValueError(f"No run option {name!r}; /set lists them")
        return self.actions[name]

    def convert(self, action, text):
        if action.nargs == 0:
            value = switch(text)
            if value is None:
                raise ValueError(f"{action.dest} takes on or off")
            return value
        value = action.type(text) if callable(action.type) else text
        if action.choices and value not in action.choices:
            raise ValueError(f"{action.dest} must be one of {', '.join(map(str, action.choices))}")
        return value

    # The model server

    def headers(self):
        return {"Authorization": "Bearer " + os.environ["LOCAL_LLM_API_KEY"]} if os.getenv("LOCAL_LLM_API_KEY") else {}

    def check_server(self):
        """Ask the server which models it serves. Returns True when the chosen model is usable."""
        if self.options["demo"]:
            return True
        try:
            data = asyncio.run(HTTP(8).json(self.options["base_url"].rstrip("/") + "/models", headers=self.headers()))
            self.models = [m["id"] for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]
            self.server_error = ""
        except Exception as e:
            self.models, self.server_error = None, f"{type(e).__name__}: {e}"
            return False
        # Servers that list nothing may still serve the model.
        return not self.models or self.options["model"] in self.models

    def server_line(self):
        url, model = self.options["base_url"], self.options["model"]
        if self.options["demo"]:
            return self.paint("offline demo (synthetic data, no model)", "33")
        if self.models is None:
            return f"{model} at {url}  " + self.paint(f"✗ unreachable ({self.server_error[:120]})", "31")
        if self.models and model not in self.models:
            return f"{model} at {url}  " + self.paint(f"✗ not served; it serves {', '.join(self.models[:6])}", "31")
        return f"{model} at {url}  " + self.paint("✓", "32")

    def plan_line(self):
        o = self.options
        total = o["hours"] * 3600 if o["hours"] is not None else 3600
        if o["build"]:
            try:
                research = duration(parse_share(o["research_time"], total))
            except ValueError:
                research = o["research_time"]
            plan = (f"{duration(total)}: research up to {research}, then build and benchmark, then write" if o["must_build"] else
                    f"{duration(total)}: research, then build and benchmark if the question needs it, then write")
        else:
            plan = f"{duration(total)}: literature research and paper only"
        return f"{plan}{'' if o['way'] == 'auto' else ' · way: ' + WAYS[o['way']].title.lower()} · reasoning {'off' if o['no_reasoning'] else 'on'} · {o['access']} access"

    def attached_line(self):
        parts = []
        if self.proposals:
            parts.append(f"{len(self.proposals)} proposal{'s' * (len(self.proposals) > 1)}")
        if self.materials:
            parts.append(f"{len(self.materials)} file{'s' * (len(self.materials) > 1)}")
        if self.hypotheses:
            parts.append(f"{len(self.hypotheses)} hypothes{'es' if len(self.hypotheses) > 1 else 'is'}")
        return ", ".join(parts) or "nothing attached"

    def banner(self):
        self.check_server()
        self.say(self.paint("agen1", "1;36") + self.paint(" · autonomous research lab", "2"))
        self.say(f"  {self.paint('model  ', '2')} {self.server_line()}")
        self.say(f"  {self.paint('session', '2')} {self.plan_line()}")
        self.say(f"  {self.paint('context', '2')} {self.attached_line()}")
        if self.models is None and not self.options["demo"]:
            self.say(self.paint("  Point agen1 at your model server: /url http://host:port/v1, then /model <id>. /demo on runs offline.", "33"))
        self.say(self.paint("Type a research question to start. @path attaches a file. /help lists commands.", "2"))

    # Input

    def read(self, prompt="› "):
        line = input(prompt)
        while line.endswith("\\"):
            line = line[:-1] + "\n" + input("… ")
        return line

    def loop(self):
        setup_readline(self)
        self.banner()
        if self.resume_dir and not self.question:
            self.resume(str(self.resume_dir))
        elif self.question:
            self.say(f"› {self.question}")
            self.handle(self.question)
        while True:
            try:
                line = self.read()
            except EOFError:
                self.say()
                return 0
            except KeyboardInterrupt:
                self.say()
                continue
            try:
                if self.handle(line) is QUIT:
                    return 0
            except KeyboardInterrupt:
                self.say()
                self.warn("Interrupted")

    def handle(self, line):
        line = line.strip()
        if not line:
            return None
        if line.startswith("/"):
            name, _, arg = line[1:].partition(" ")
            name = ALIASES.get(name.lower(), name.lower()).replace("-", "_")
            command = getattr(self, f"cmd_{name}", None)
            if command is None:
                self.error(f"Unknown command /{name}. /help lists commands.")
                return None
            try:
                return command(arg.strip())
            except ValueError as e:
                self.error(str(e))
                return None
        question = self.mentions(line)
        if question:
            self.start(question)
        return None

    # Files

    def mentions(self, text):
        """Attach every @path that exists; the question keeps the rest of the text."""
        found = []

        def replace(match):
            raw = next(g for g in match.groups() if g)
            path = Path(raw.rstrip(".,;:!?)")).expanduser()
            if not path.exists():
                return match.group(0)
            found.append(path)
            return ""
        question = " ".join(MENTION.sub(replace, text).split())
        if found:
            self.attach(found, "reference")
        return question

    def expand(self, path):
        if path.is_dir():
            files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in MATERIAL_FORMATS
                           and not any(part.startswith(".") for part in p.relative_to(path).parts))
            if not files:
                self.warn(f"No supported files in {path} (text, Markdown, PDF, DOCX, CSV, JSON, HTML)")
            return files
        return [path]

    def attach(self, paths, role):
        target = self.proposals if role == "proposal" else self.materials
        known = {p.resolve() for p in self.proposals + self.materials}
        for path in (f for p in paths for f in self.expand(Path(p).expanduser())):
            resolved = path.resolve()
            if resolved in known:
                continue
            if len(self.proposals) + len(self.materials) >= MAX_FILES:
                self.warn(f"At most {MAX_FILES} files per run; {path} was not attached")
                break
            try:
                extracted = asyncio.run(extract_material(resolved))
            except Exception as e:
                self.error(f"Cannot attach {path}: {e}")
                continue
            target.append(resolved)
            known.add(resolved)
            self.ok(f"Attached {'proposal' if role == 'proposal' else 'file'} {tilde(resolved)} "
                    f"({len(extracted['text']):,} characters{', truncated' if extracted.get('truncated') else ''})")

    def cmd_add(self, arg):
        if not arg:
            raise ValueError("Usage: /add <path...>; folders attach their supported files")
        self.attach(split(arg), "reference")

    def cmd_proposal(self, arg):
        if not arg:
            raise ValueError("Usage: /proposal <path...>")
        self.attach(split(arg), "proposal")

    def cmd_files(self, arg):
        if arg.lower() == "clear":
            self.materials, self.proposals = [], []
            self.ok("Cleared attached files")
            return
        if not self.materials and not self.proposals:
            self.say("No files attached. /add <path> or @path in your question attaches one.")
        for path in self.proposals:
            self.say(f"  proposal  {tilde(path)}")
        for path in self.materials:
            self.say(f"  file      {tilde(path)}")

    def cmd_hypothesis(self, arg):
        if arg.lower() == "clear":
            self.hypotheses = []
            self.ok("Cleared your hypotheses; the model will propose its own")
        elif arg:
            self.hypotheses.append(arg)
            self.ok(f"H{len(self.hypotheses)}: {arg}")
        elif not self.hypotheses:
            self.say("No hypotheses of your own: the model proposes up to "
                     f"{self.options['max_hypotheses']} from the research. /hypothesis <statement> adds one.")
        for i, text in enumerate(self.hypotheses, 1):
            self.say(f"  H{i}  {text}")

    # Settings commands

    def show(self, name, text):
        self.say(f"{name}: {text}")

    def cmd_time(self, arg):
        if not arg:
            return self.show("Session", self.plan_line())
        self.set("hours", parse_duration(arg) / 3600)
        self.ok(f"Session: {self.plan_line()}")

    def cmd_research(self, arg):
        if not arg:
            return self.show("Research time", f"{self.options['research_time']} of the session")
        parse_share(arg, 3600)
        self.set("research_time", arg.strip())
        if not self.options["build"]:
            self.warn("The build phase is off, so research takes the whole session; /build auto turns it back on")
        self.ok(f"Session: {self.plan_line()}")

    def flag(self, arg, name, label, invert=False):
        if not arg:
            value = self.options[name]
            return self.show(label, "on" if value != invert else "off")
        value = switch(arg)
        if value is None:
            raise ValueError(f"Use /{label.lower()} on or /{label.lower()} off")
        self.set(name, value != invert)
        self.ok(f"{label} {'on' if value else 'off'}")

    def cmd_build(self, arg):
        o = self.options
        if arg:
            value = None if arg.strip().lower() == "auto" else switch(arg)
            if value is None and arg.strip().lower() != "auto":
                raise ValueError("Use /build auto, /build on, or /build off")
            self.set("build", value is not False)
            self.set("must_build", value is True)
        state = ("off: literature papers only" if not o["build"] else "on: every study writes and runs code" if o["must_build"]
                 else "auto: agen1 decides from the question")
        self.ok(f"Build {state}") if arg else self.show("Build", state)

    def cmd_reasoning(self, arg):
        self.flag(arg, "no_reasoning", "Reasoning", invert=True)

    def cmd_think(self, arg):
        self.flag(arg, "think", "Think")

    def cmd_way(self, arg):
        if not arg:
            self.show("Way", "agen1 chooses what suits the question" if self.options["way"] == "auto" else WAYS[self.options["way"]].title.lower())
            for way in WAYS.values():
                self.say(f"  {way.id:<10} {self.paint(way.brief, '2')}")
            return self.say("/way <name> uses one for the studies of this session; /way auto leaves it to agen1.")
        self.set("way", self.convert(self.option("way"), arg.lower()))
        way = WAYS.get(self.options["way"])
        if way and way.code and not self.options["build"]:
            self.warn("This way runs code, and building is off; /build auto turns it back on")
        self.ok(f"Way: {way.title.lower()}, for the studies of this session" if way else "Way: agen1 chooses what suits the question")

    def cmd_advisors(self, arg):
        if arg:
            named = ",".join(arg.replace(",", " ").split())
            parse_advisors(named)
            self.set("advisors", named)
        value = self.options["advisors"]
        words = {"auto": "up to three other models of your server; with fewer than two, its own model once more too, as a doubter", "none": "nobody else is asked"}.get(value.lower(), value.replace(",", ", "))
        self.ok(f"Advisors: {words}") if arg else self.show("Advisors", words)

    def cmd_verbose(self, arg):
        self.flag(arg, "verbose", "Verbose")

    def cmd_demo(self, arg):
        self.flag(arg, "demo", "Demo")

    def cmd_model(self, arg):
        if not arg:
            self.check_server()
            self.say(f"Model: {self.server_line()}")
            for model in self.models or []:
                self.say(("  ● " if model == self.options["model"] else "    ") + model)
            if self.models:
                self.say("/model <id> picks one.")
            return
        if self.models is None:
            self.check_server()
        if self.models and arg not in self.models:
            raise ValueError(f"{arg} is not served at {self.options['base_url']}; it serves {', '.join(self.models)}")
        self.set("model", arg)
        self.ok(f"Model: {self.server_line()}")

    def cmd_url(self, arg):
        if not arg:
            return self.show("Model server", self.options["base_url"])
        if not re.match(r"^https?://", arg):
            raise ValueError("The URL must start with http:// or https://, e.g. http://127.0.0.1:11434/v1")
        self.set("base_url", arg.rstrip("/"))
        usable = self.check_server()
        self.say(f"Model: {self.server_line()}")
        if self.models and not usable:
            self.say(f"Pick one with /model: {', '.join(self.models[:10])}")

    def cmd_workers(self, arg):
        if not arg:
            return self.show("Researchers", self.options["workers"])
        self.set("workers", self.convert(self.option("workers"), arg))
        self.ok(f"{self.options['workers']} parallel researchers")

    def cmd_access(self, arg):
        if not arg:
            return self.show("Access", self.options["access"])
        self.set("access", self.convert(self.option("access"), arg.lower()))
        self.ok("Full access: researchers may run shell commands and read files outside the run, within what the sandbox allows (/sandbox)" if self.options["access"] == "full"
                else "Restricted access: researchers get no shell and files stay in the run directory; engineers still run shell commands")

    def cmd_sandbox(self, arg):
        if not arg:
            return self.show("Sandbox", self.options["sandbox"] + (f" ({why})" if self.options["sandbox"] != "off" and (why := sandbox_unavailable()) else ""))
        self.set("sandbox", self.convert(self.option("sandbox"), arg.lower()))
        why = sandbox_unavailable()
        self.ok("No sandbox: agents' commands run with your full permissions" if self.options["sandbox"] == "off" else
                f"Sandbox: {self.options['sandbox']}" + (f", but it cannot run here: {why}" if why else "; agents' commands stay in the run's folders"))

    def cmd_browser(self, arg):
        if not arg:
            return self.show("Browser", self.options["browser"])
        self.set("browser", self.convert(self.option("browser"), arg.lower()))
        self.ok(f"Browser: {self.options['browser']}" + ("" if electron_path() or self.options["browser"] == "off" else f"; it is not installed yet ({INSTALL_HINT} in a terminal)"))

    def cmd_memory(self, arg):
        if not arg:
            return self.show("Memory", self.options["memory"])
        self.set("memory", self.convert(self.option("memory"), arg.lower()))
        self.ok(f"Memory: {self.options['memory']}")

    def cmd_autopilot(self, arg):
        if not arg:
            return self.show("Autopilot", self.options["autopilot"] or os.getenv("AGEN1_AUTOPILOT") or "on")
        self.set("autopilot", self.convert(self.option("autopilot"), arg.lower()))
        self.ok("Autopilot " + {"on": "on: once its paper is written, a run goes on with the best idea until its time is up", "suggest": "suggests: a run lists ideas, and which comes next is your choice",
                                "off": "off: a run ends with its paper"}[self.options["autopilot"]])

    def cmd_set(self, arg):
        if not arg:
            for name, action in self.actions.items():
                if name in PER_RUN:
                    continue
                self.say(f"  {name:<20} {str(self.options[name]):<24} {self.paint((action.help or '').split('.')[0][:70], '2')}")
            self.say("/set <option> <value> changes one; on/off for switches.")
            return
        name, _, value = arg.partition(" ")
        action = self.option(name)
        if not value.strip():
            return self.show(action.dest, self.options[action.dest])
        self.set(action.dest, self.convert(action, value.strip()))
        self.ok(f"{action.dest} = {self.options[action.dest]}")

    def cmd_config(self, arg):
        self.say(f"Model     {self.server_line()}")
        self.say(f"Session   {self.plan_line()}")
        self.say(f"Context   {self.attached_line()}")
        self.say(f"Saved in  {tilde(self.path)}" + (f": {', '.join(sorted(self.saved))}" if self.saved else " (nothing saved yet)"))
        self.say(self.paint("Saved settings override environment variables; command-line options override both for one session. /set lists every option.", "2"))

    def cmd_reset(self, arg):
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
        defaults = vars(run_parser().parse_args([]))
        for name in self.saved:
            self.options[name] = defaults[name]
        self.saved = {}
        self.ok(f"Forgot saved settings in {tilde(self.path)}")

    def cmd_doctor(self, arg):
        try:
            asyncio.run(doctor(argparse.Namespace(base_url=self.options["base_url"], model=self.options["model"])))
        except Exception as e:
            self.error(f"{type(e).__name__}: {e}")

    # Runs

    def runs(self):
        root = Path("runs")
        found = [d.resolve() for d in root.iterdir() if (d / "state.json").is_file()] if root.is_dir() else []
        # A run started with /resume <dir> may live outside ./runs.
        if self.last_run and self.last_run.resolve() not in found and (self.last_run / "state.json").is_file():
            found.append(self.last_run.resolve())
        return sorted(found, key=lambda d: (d / "state.json").stat().st_mtime, reverse=True)

    def pick(self, arg):
        runs = self.runs()
        if not arg:
            if not runs:
                raise ValueError("No runs yet in ./runs")
            return runs[0]
        if arg.isdigit():
            if not 1 <= int(arg) <= len(runs):
                raise ValueError(f"No run #{arg}; /runs lists {len(runs)}")
            return runs[int(arg) - 1]
        path = Path(arg).expanduser()
        if not (path / "state.json").is_file():
            raise ValueError(f"No run at {path}")
        return path

    def cmd_runs(self, arg):
        runs = self.runs()
        if not runs:
            return self.say("No runs yet. Type a research question to start one.")
        for i, run in enumerate(runs[:20], 1):
            state = read_json(run / "state.json", {}) or {}
            phase = (read_json(run / "status.json", {}) or {}).get("phase", "stopped")
            self.say(f"{i:>3}  {run.name:<28} {phase:<9} {ago((run / 'state.json').stat().st_mtime):<12} {str(state.get('topic', ''))[:60]}")
        self.say("/resume <n> continues one; /status <n> shows its dashboard.")

    def cmd_status(self, arg):
        run = self.pick(arg)
        self.say(render(run, color=self.color, width=shutil.get_terminal_size((110, 40)).columns))

    def cmd_resume(self, arg):
        self.resume(arg)

    def resume(self, arg):
        run = self.pick(arg)
        topic = (read_json(run / "state.json", {}) or {}).get("topic", "")
        self.say(f"Resuming {tilde(run.resolve())}: {topic}")
        self.start(topic, run)

    def cmd_refine(self, arg):
        words = arg.split(maxsplit=1)
        target, focus = "", arg
        if words and ((words[0].isdigit() and len(words[0]) <= 3) or (Path(words[0]).expanduser() / "state.json").is_file()):
            target, focus = words[0], words[1] if len(words) > 1 else ""
        run = self.pick(target)
        brief = outcomes(run)
        if not brief["has_paper"]:
            raise ValueError(f"{run.name} has no paper yet; /resume continues it")
        topic = (read_json(run / "state.json", {}) or {}).get("topic", "")
        self.say(f"Refining {tilde(run.resolve())}: {topic}")
        if brief["unsuccessful"]:
            self.say("Where the last iteration fell short:")
            for item in brief["unsuccessful"][:8]:
                self.say(f"  - {item[:200]}")
        else:
            self.say("Everything it recorded succeeded; the new iteration strengthens and extends the study.")
        corrections = load_feedback(run)
        if count := len(corrections["run"]) + len(corrections["standing"]):
            self.say(f"Its agents also get {count} correction{'s' * (count > 1)} from /feedback and fact-checking.")
        if focus:
            self.say(f"Focus: {focus}")
        self.start(topic, run, refine=focus)

    def cmd_ideas(self, arg):
        run = self.pick("")
        word, _, rest = arg.partition(" ")
        if word.lower() in ("dismiss", "drop"):
            idea = ideas.dismiss(run, rest)
            return self.ok(f"Dropped {idea['id']}: {idea['title']}")
        if arg:
            idea = ideas.add_own(run, arg)
            return self.ok(f"{idea['id']} is on the list of {run.name}: a run that is working takes it up after its paper, and /refine {idea['id']} takes it up now")
        found = ideas.load(run)
        self.say(f"{run.name}: " + (f"{len(found)} idea{'s' * (len(found) > 1)}" if found else "no ideas yet; /next looks for some"))
        for idea in found:
            self.say(f"  {idea['id']:<4} {idea['status']:<9} {idea['title']}")
            if idea["status"] in ideas.OPEN and (idea.get("why") or idea.get("how")):
                self.say(self.paint(f"{'':17}{(idea.get('why') or idea['how'])[:300]}", "2"))
        if found:
            self.say("/refine <I3> takes one up; /ideas dismiss <I3> drops one.")

    def cmd_next(self, arg):
        run = self.pick(arg)
        if not outcomes(run)["has_paper"]:
            raise ValueError(f"{run.name} has no paper yet; /resume continues it")
        topic = (read_json(run / "state.json", {}) or {}).get("topic", "")
        self.say(f"Looking for what is worth doing next in {tilde(run.resolve())}: {topic}")
        self.start(topic, run, look_ahead=True)

    def cmd_ui(self, arg):
        """The page is served by its own process, so that a run in this terminal is not slowed down; it ends with the session."""
        if self.page and self.page.poll() is None:
            self.page.terminate()
            self.page.wait()
        # Its own process group: Ctrl+C here stops the run, not the page.
        self.page = subprocess.Popen([sys.executable, "-m", "agen1", "ui"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        import atexit
        atexit.register(self.page.terminate)
        # The first line has the address, also when another terminal serves this folder's page already.
        line = self.page.stdout.readline().strip()
        self.ok(line) if "http://" in line else self.error(line or "The page did not start")

    def feedback_run(self):
        return self.pick("")

    def cmd_feedback(self, arg):
        words = arg.split(maxsplit=1)
        head = words[0].lower() if words else ""
        if head in ("always", "global"):
            if len(words) < 2:
                raise ValueError("Usage: /feedback always <a correction for every run>")
            add_feedback(words[1])
            self.ok("Saved for every run: all agents see it from now on")
            return
        if head == "clear":
            if len(words) > 1 and words[1].strip().lower() in ("always", "global"):
                clear_feedback()
                self.ok("Forgot the standing feedback")
            else:
                run = self.feedback_run()
                clear_feedback(run)
                self.ok(f"Forgot the feedback for {run.name}")
            return
        if not arg:
            runs = self.runs()
            items = load_feedback(runs[0] if runs else None)
            for item in items["standing"]:
                self.say(f"  always      {item['text']}")
            for item in items["run"]:
                self.say(f"  {'fact-check' if item.get('source') == 'verifier' else 'you':<11} {item['text']}")
            if not items["standing"] and not items["run"]:
                self.say("No feedback yet. /feedback <text> corrects the latest run; /feedback always <text> corrects every run.")
            return
        run = self.feedback_run()
        add_feedback(arg, run)
        self.ok(f"Saved for {run.name}: its agents see it at their next step, even in a run going on in another terminal. "
                "/refine starts a new iteration that acts on it")

    def start(self, question, run_dir=None, refine=None, look_ahead=False):
        if not self.check_server():
            self.error(f"Cannot start: {self.server_line()}")
            self.say("Fix it with /url and /model (or /demo on for an offline run).")
            return
        values = {**self.options, "topic": question, "run_dir": run_dir, "seconds": None, "refine": refine, "look_ahead": look_ahead,
                  "proposal": list(self.proposals), "material": list(self.materials), "hypotheses": list(self.hypotheses)}
        try:
            config = run_config(values)
        except ValueError as e:
            self.error(str(e))
            return
        self.say(self.paint(f"Starting in {tilde(config.run_dir)}: {self.plan_line()}; {self.attached_line()}.", "2"))
        self.say(self.paint("Ctrl+C stops and writes the paper; press it again to stop at once. "
                            "To follow every step in your browser: agen1 ui in another terminal, or /ui before you start", "2"))
        try:
            code = execute(config, compact=True)
        except KeyboardInterrupt:
            self.warn(f"Interrupted before the run began. Nothing was lost: {tilde(config.run_dir)}")
            return
        except (ValueError, RuntimeError, OSError, KeyError) as e:
            self.error(f"{type(e).__name__}: {e}")
            return
        finally:
            self.last_run = config.run_dir
        # Attached files and hypotheses are now part of that run's evidence.
        self.materials, self.proposals, self.hypotheses = [], [], []
        self.say(self.paint(f"Run ended (exit {code}). /status shows it, /ideas what it could do next, /refine improves it where it fell short, /feedback corrects it, "
                            "/resume continues it, or type a new question.", "2"))

    def cmd_clear(self, arg):
        if self.color:
            self.say("\x1b[2J\x1b[H")

    def cmd_help(self, arg):
        for usage, text in HELP:
            if text is None:
                self.say(self.paint(usage, "1"))
            else:
                self.say(f"  {usage:<32} {self.paint(text, '2')}")

    def cmd_quit(self, arg):
        return QUIT


def split(arg):
    import shlex
    try:
        return shlex.split(arg)
    except ValueError:
        return arg.split()


def setup_readline(session):
    """History and tab completion for commands, options, models, and paths."""
    if not sys.stdin.isatty():
        return
    try:
        import readline
    except ImportError:
        return
    history = Path(os.getenv("AGEN1_HISTORY") or Path.home() / ".agen1" / "history").expanduser()
    try:
        readline.read_history_file(history)
    except (OSError, ValueError):
        pass
    readline.set_history_length(1000)

    def save():
        try:
            history.parent.mkdir(parents=True, exist_ok=True)
            readline.write_history_file(history)
        except OSError:
            pass
    import atexit
    atexit.register(save)
    commands = sorted({usage.split()[0] for usage, text in HELP if usage.startswith("/")})
    path_commands = ("/add", "/proposal", "/resume", "/status", "/refine", "/next")

    def paths(prefix):
        expanded = os.path.expanduser(prefix)
        import glob
        found = []
        for match in sorted(glob.glob(glob.escape(expanded) + "*")):
            shown = prefix[:len(prefix) - len(expanded)] + match if not prefix.startswith("~") else "~" + match[len(str(Path.home())):]
            found.append(shown + ("/" if os.path.isdir(match) else ""))
        return found

    def options(text):
        line = readline.get_line_buffer()
        words = line.split()
        first = words[0] if words else ""
        if text.startswith("@"):
            return ["@" + p for p in paths(text[1:])]
        if line.startswith("/") and (len(words) <= 1 and not line.endswith(" ")):
            return [c + " " for c in commands if c.startswith(text)]
        if first in path_commands:
            return paths(text)
        if first == "/model":
            return [m for m in session.models or [] if m.startswith(text)]
        if first == "/set" and (len(words) == 1 or (len(words) == 2 and not line.endswith(" "))):
            return [n + " " for n in session.actions if n not in PER_RUN and n.startswith(text)]
        if first.lstrip("/") in FLAG_COMMANDS:
            return [w for w in ("on", "off") if w.startswith(text)]
        if first == "/build":
            return [w for w in ("auto", "on", "off") if w.startswith(text)]
        if first == "/way":
            return [w for w in ("auto", *WAYS) if w.startswith(text)]
        if first == "/advisors":
            return [w for w in ("auto", "none", *(session.models or [])) if w.startswith(text)]
        if first == "/autopilot":
            return [w for w in ideas.MODES if w.startswith(text)]
        if first == "/sandbox":
            return [w for w in SANDBOX_MODES if w.startswith(text)]
        if first == "/browser":
            return [w for w in BROWSER_MODES if w.startswith(text)]
        if first == "/memory":
            return [w for w in ("auto", "local", "cloud", "off") if w.startswith(text)]
        if first == "/access":
            return [w for w in ("full", "restricted") if w.startswith(text)]
        return []

    def complete(text, state):
        try:
            matches = options(text)
        except Exception:
            return None
        return matches[state] if state < len(matches) else None
    readline.set_completer(complete)
    readline.set_completer_delims(" \t\n")
    if "libedit" in (readline.__doc__ or "") or getattr(readline, "backend", "") == "editline":
        readline.parse_and_bind("bind ^I rl_complete")
    else:
        readline.parse_and_bind("tab: complete")


def interactive(argv):
    try:
        session = Session(argv)
    except SystemExit as e:
        return e.code
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return session.loop()
