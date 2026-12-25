from dataclasses import dataclass, field
from pathlib import Path
import os
from urllib.parse import urlsplit
import math
import re

from .ideas import MODES
from .ways import WAYS


DURATION = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(%|s|sec|secs|seconds?|m|min|mins|minutes?|h|hr|hrs|hours?)\s*$", re.I)


# Research share of a session until the study plan decides it.
DEFAULT_SHARE = "40%"


def load_env_file(path):
    """Load KEY=value lines from a .env file. Variables already set in the environment win,
    and empty values are skipped, so a copied template does not mark keys as configured."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return []
    loaded = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if line.startswith("#") or not sep or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0].rstrip()
        if value and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


def parse_share(text, total_seconds):
    """Seconds for a share of the session: "40%", "90s", "45m" or "1.5h"."""
    if str(text).strip().lower() == "auto":
        text = DEFAULT_SHARE
    match = DURATION.match(str(text))
    if not match:
        raise ValueError(f"--research-time {text!r}: use auto, a percentage, or a duration with a unit, e.g. 40%, 90s, 45m, 1.5h")
    value, unit = float(match[1]), match[2].lower()
    if unit == "%":
        if value > 100:
            raise ValueError("--research-time percentage must be at most 100%")
        return total_seconds * value / 100
    return value * {"s": 1, "m": 60, "h": 3600}[unit[0]]


# One adviser: a model, the server that serves it unless it is the study's own, and the environment variable with its key.
ADVISOR = re.compile(r"^(?P<model>[^\s,]+?)(?:@(?P<url>https?://[^\s#@]+))?(?:#(?P<key>[A-Za-z_][A-Za-z0-9_]*))?$")
# An address without its http, which would pass for part of a name: some names have an @ of their own.
ADDRESS = re.compile(r"@(?:localhost|[\w.-]+\.(?:\d{1,3}|[a-z]{2,}))(?=[:/]|$)", re.I)
MOST_ADVISORS = 5


def parse_advisors(text):
    """The other models to ask, as [{"model", "url", "key"}]: "auto" and "none" are returned as they are."""
    text = str(text or "none").strip()
    if text.lower() in ("auto", "none"):
        return text.lower()
    found = []
    for item in filter(None, (part.strip() for part in text.split(","))):
        match = ADVISOR.match(item)
        if not match or match["key"] and not match["url"] or ADDRESS.search(match["model"]):
            raise ValueError(f"advisors: {item!r} is not MODEL, MODEL@URL, or MODEL@URL#NAME_OF_THE_VARIABLE_WITH_ITS_KEY, such as qwen3:8b or gpt-5@https://api.openai.com/v1#OPENAI_API_KEY")
        found.append({"model": match["model"], "url": (match["url"] or "").rstrip("/"), "key": match["key"] or ""})
    if not found or len(found) > MOST_ADVISORS:
        raise ValueError(f"advisors: name 1 to {MOST_ADVISORS} models, or say auto or none")
    return found


@dataclass
class Config:
    topic: str
    run_dir: Path
    hours: float = 1
    base_url: str = field(
    default_factory=lambda: os.getenv(
        "AGEN1_BASE_URL", "http://127.0.0.1:11434/v1"
    )
    )

    model: str = field(
    default_factory=lambda: os.getenv(
        "AGEN1_MODEL", "qwen2.5:14b"
    )
    )
    workers: int = 3
    llm_concurrency: int = 2
    request_timeout: float = 60
    max_steps: int = 500
    # Tokens across the whole session; 0 leaves the time budget in charge.
    max_tokens: int = 0
    # The model's window for one request, prompt and output together; 0 = ask the server.
    context_limit: int = 100_000
    # Compact an agent's conversation when a request would pass this share of the window.
    compact_at: float = .8
    # Output tokens per reply; 0 sizes it from the context window (see network.auto_output_tokens).
    max_output_tokens: int = 2048
    # Characters of evidence, code, and history one agent request carries; 0 sizes it from the
    # window (compact_at of it), so a large window is used rather than a fixed slice of it.
    context_chars: int = 0
    supervisor_interval: float = 5
    stall_seconds: float = 180
    max_restarts: int = 5
    no_reasoning: bool = False
    # Sampling temperature. At 0.2 a reasoning model reviewing code repeated the same lines until
    # its 32K-token output limit, every time; at 0.6 it finished in about 2K.
    temperature: float = 0.6
    # List agents' tools in the OpenAI "tools" field and accept tool_calls replies, beside JSON actions in text.
    native_tools: bool = True
    allow_shell: bool = False
    full_access: bool = False
    verbose: bool = False
    demo: bool = False
    proposal: list[Path] = field(default_factory=list)
    material: list[Path] = field(default_factory=list)
    # Build phase: after research, turn hypotheses into code, benchmarks, and measured results.
    # The CLI enables it; library callers opt in.
    build: bool = False
    # agen1 decides from the question whether to write code at all, how to split the time, whether the
    # paper needs figures, and which sections it has (see strategy.py). The CLI enables it.
    decide: bool = False
    # Build whatever agen1 would decide (--build).
    must_build: bool = False
    # How the study goes about its question (ways.py): auto lets agen1 choose, and change its mind; or one of WAYS.
    way: str = "auto"
    # The lab thinks between its phases (mind.py): what is really asked, what it believes and how sure it is, and what it
    # still has to find out. The CLI turns it on.
    think: bool = False
    # Other models it asks (counsel.py): auto finds some on the model server, none asks nobody, or a list (parse_advisors).
    # The CLI makes it auto.
    advisors: str = "none"
    # Share of the session for research; the rest, minus the writing reserve, is for building.
    # "auto" lets the study plan set it, and is 40% until then.
    research_time: str = "40%"
    hypotheses: list[str] = field(default_factory=list)
    max_hypotheses: int = 3
    # Rounds of follow-ups, up to two aims each, that explain the first results while build time is left.
    follow_ups: int = 3
    # Longest single builder shell command; background processes have no limit.
    command_timeout: float = 900
    # How often the engine re-runs benchmarks on a snapshot while the builder works.
    bench_interval: float = 300
    # Long-term memory (mem0): auto, local, cloud, or off.
    memory: str = "off"
    memory_dir: Path | None = None
    memory_user: str = "agen1"
    memory_infer: bool = False
    memory_config: Path | None = None
    # agen1's own browser: auto uses it hidden when it is installed, show opens its window, off.
    browser: str = "off"
    # The sandbox agents' commands run in (sandbox.py): auto uses it where the computer has one, on
    # insists on it, off. The CLI turns it on.
    sandbox: str = "off"
    # Folders and files outside the run that agents may read.
    allow_read: list[Path] = field(default_factory=list)
    # Refine an existing run: research and build again where its last paper fell short. The text
    # (possibly empty) is the user's focus for the new iteration; None means a normal run.
    refine: str | None = None
    # Only write the paper again, from the run's saved evidence and results.
    write_only: bool = False
    # How far the run goes by itself (ideas.py). on: search for another way when something keeps failing, and when the
    # paper is written, go on with the best idea while time is left. suggest: the same, but which idea comes next is
    # yours to choose. off: neither. The CLI turns it on.
    autopilot: str = "off"
    # Begin with what is worth doing next: research and build nothing before that.
    look_ahead: bool = False

    def research_seconds(self):
        return parse_share(self.research_time, self.hours * 3600)

    def validate(self):
        if not self.topic.strip():
            raise ValueError("A research topic is required")
        for name in ("hours", "request_timeout", "supervisor_interval", "stall_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("workers", "llm_concurrency", "max_steps"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.max_output_tokens < 0:
            raise ValueError("max_output_tokens must be positive, or 0 to size it from the context window")
        if self.context_limit < 0:
            raise ValueError("context_limit must be positive, or 0 to detect it from the server")
        if not .3 <= self.compact_at <= .95:
            raise ValueError("compact_at must be between 0.3 and 0.95 of the context window")
        if not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if self.max_tokens < 0:
            raise ValueError("max_tokens must not be negative; 0 means no session cap")
        if self.context_limit and self.max_output_tokens * 2 > self.context_limit:
            raise ValueError("max_output_tokens must be at most half of context_limit")
        if self.max_restarts < 0:
            raise ValueError("max_restarts must not be negative")
        if self.context_chars and self.context_chars < 8000:
            raise ValueError("context_chars must be 0 (sized from the context window) or at least 8000")
        if self.workers > 16:
            raise ValueError("At most 16 workers are supported")
        if urlsplit(self.base_url).scheme not in ("http", "https"):
            raise ValueError("LLM URL must use http or https")
        if self.full_access and not (self.allow_shell or self.build):
            raise ValueError("--full-access requires --allow-shell or the build phase")
        if self.must_build and not self.build:
            raise ValueError("Choose either --build or --research-only")
        if self.way != "auto" and self.way not in WAYS:
            raise ValueError(f"way must be auto, {', '.join(list(WAYS)[:-1])}, or {list(WAYS)[-1]}")
        if self.way != "auto" and WAYS[self.way].code and not self.build:
            raise ValueError(f"--way {self.way} runs code, so it does not go with --research-only")
        if self.way == "read" and self.must_build:
            raise ValueError("--way read runs no code, so it does not go with --build")
        if self.hypotheses and self.way not in ("auto", "test"):
            raise ValueError(f"--hypothesis gives hypotheses to test, so it does not go with --way {self.way}")
        from .sandbox import SECRET
        for adviser in parse_advisors(self.advisors) if self.advisors.strip().lower() not in ("auto", "none", "") else ():
            # Only a variable that looks like a key is kept from the commands that engineers run.
            if adviser["key"] and not SECRET.search(adviser["key"]):
                raise ValueError(f"advisors: name the variable with the key so that it is kept from the engineers' commands, such as {adviser['key'].upper()}_API_KEY")
        self.research_seconds()
        for name in ("command_timeout", "bench_interval"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 1 <= self.max_hypotheses <= 10:
            raise ValueError("max_hypotheses must be between 1 and 10")
        if not 0 <= self.follow_ups <= 20:
            raise ValueError("follow_ups must be between 0 and 20")
        if len(self.hypotheses) > 10 or not all(h.strip() for h in self.hypotheses):
            raise ValueError("Give at most 10 non-empty --hypothesis statements")
        if self.memory not in ("auto", "local", "cloud", "off"):
            raise ValueError("memory must be auto, local, cloud, or off")
        if self.browser not in ("auto", "show", "off"):
            raise ValueError("browser must be auto, show, or off")
        if self.sandbox not in ("auto", "on", "off"):
            raise ValueError("sandbox must be auto, on, or off")
        if self.autopilot not in MODES:
            raise ValueError("autopilot must be on, suggest, or off")
        if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_.@-]{0,99}$", self.memory_user):
            raise ValueError("memory_user must be 1-100 letters, digits, '.', '_', '@' or '-'")
