import datetime as dt
from collections import deque
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import time

from .standing import kind, weak_kinds


def atomic_json(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


LOCK = ".run.lock"
# A file with this name in a run's folder asks the run to stop: it works from the browser and from any terminal.
STOP = "stop"


@contextmanager
def run_lock(directory):
    """Hold a run directory for one process. The system lets go of it when the process ends, however it ends."""
    import fcntl
    with (Path(directory) / LOCK).open("a") as lock:
        for attempt in range(5):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                # running() below holds the lock for an instant while it looks.
                if attempt == 4:
                    raise ValueError("Another research process is using this run directory; stop it first") from None
                time.sleep(.05)
        # When this file was written is when this process began (see ui.py).
        lock.truncate(0)
        lock.write(f"{os.getpid()}\n")
        lock.flush()
        yield


def running(directory):
    """Whether a process is working in this run directory now."""
    import fcntl
    try:
        with (Path(directory) / LOCK).open("r") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        return False
    return False


def request_stop(directory):
    """Ask the run in this directory to stop and write its paper; asked again, to stop at once."""
    (Path(directory) / STOP).write_text("stop\n", encoding="utf-8")


def take_stop(directory):
    """Whether the run was asked to stop since the last look."""
    try:
        (Path(directory) / STOP).unlink()
    except FileNotFoundError:
        return False
    return True


def brief_source(source, excerpt=1200):
    """What a model needs from a source; the store keeps everything else."""
    brief = {k: source[k] for k in ("id", "title", "url", "year", "evidence_type") if source.get(k)}
    brief["kind"] = kind(source)
    if source.get("authors"):
        brief["authors"] = source["authors"][:3]
    if source.get("pdf_url"):
        brief["has_pdf"] = True
    text = source.get("text", "")
    brief["text"] = text[:excerpt]
    if len(text) > excerpt:
        brief["text_chars"] = len(text)
    return brief


def brief_result(result):
    """Search hits repeat each source's full stored record, which prompts do not need."""
    if isinstance(result.get("results"), list):
        return {**result, "results": [brief_source(source) for source in result["results"]]}
    return result


# Characters of a source's text kept: a whole paper, so that agents with a large context window
# can read its methods and results, not only its first pages.
SOURCE_TEXT = 100_000
NOTE_FLOOR = 160
SHORTENED_MARK = " ...[shortened]"


def shorten_notes(notes, excess):
    """Trim the longest notes first, so that every finding still reaches the writer."""
    lengths = [len(note["text"]) for note in notes]
    low, high = NOTE_FLOOR, max(lengths, default=NOTE_FLOOR)
    # The longest per-note length that removes enough characters overall.
    while low < high:
        middle = (low + high + 1) // 2
        if sum(max(0, length - middle) for length in lengths) >= excess:
            low = middle
        else:
            high = middle - 1
    return [{**note, "text": note["text"][:low - len(SHORTENED_MARK)] + SHORTENED_MARK} if len(note["text"]) > low else note
            for note in notes]


# Left out of the compact console view; events.jsonl and activity.md keep everything.
CHATTER = frozenset(("llm_request", "llm_response"))
# ANSI colours for the compact console view.
ALERT = {"error": "31", "import_error": "31", "recovery": "33", "intervention": "33", "retry": "33", "llm_retry": "33",
         "result": "32", "complete": "32", "paper": "32", "plan": "35", "task": "35", "hypotheses": "35", "phase": "1"}


class Journal:
    def __init__(self, directory, verbose=False, quiet=False, compact=False, color=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.verbose, self.quiet = verbose, quiet
        # compact: a shorter console line without raw model traffic, for the interactive session.
        self.compact, self.color = compact, color
        self.recent = deque(maxlen=100)
        # Very short values are placeholders such as "none"; replacing every
        # occurrence of one would corrupt evidence text and the JSON logs.
        self.secrets = [v for k, v in os.environ.items()
                        if any(x in k.upper() for x in ("API_KEY", "TOKEN", "SECRET", "PASSWORD")) and len(v) >= 8]
        self.path = self.directory / "events.jsonl"
        self.activity = self.directory / "activity.md"
        if not self.activity.exists():
            self.activity.write_text("# Research activity\n\nChronological, human-readable record of actions and outcomes.\n", encoding="utf-8")

    def clean(self, value):
        text = str(value)
        for secret in self.secrets:
            text = text.replace(secret, "[REDACTED]")
        text = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/-]+", r"\1[REDACTED]", text)
        return text

    def event(self, agent, kind, summary, **data):
        now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        safe = json.loads(self.clean(json.dumps({"time": now, "agent": agent, "kind": kind,
                                               "summary": summary, "data": data}, ensure_ascii=False)))
        self.recent.append(safe)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(safe, ensure_ascii=False) + "\n")
        with self.activity.open("a", encoding="utf-8") as f:
            f.write(f"\n- **{now} · {agent} · {kind}** — {safe['summary']}\n")
        if self.quiet or (self.compact and kind in CHATTER and not self.verbose):
            return
        # Prevent tool/model output from injecting terminal escape sequences.
        plain = lambda text: re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "?", text)
        if self.compact:
            summary = plain(safe["summary"])
            if self.color:
                code = ALERT.get(kind)
                line = f"\x1b[2m{now[11:19]}\x1b[0m \x1b[36m{agent:13}\x1b[0m \x1b[2m{kind:12}\x1b[0m " + (f"\x1b[{code}m{summary}\x1b[0m" if code else summary)
            else:
                line = f"{now[11:19]} {agent:13} {kind:12} {summary}"
        else:
            line = plain(f"[{now}] {agent:14} {kind:15} {safe['summary']}")
        if self.verbose and data:
            line += "\n" + plain(json.dumps(safe["data"], indent=2, ensure_ascii=False))
        print(line, flush=True)


class Store:
    def __init__(self, directory, topic, journal, new_session=True):
        self.directory = Path(directory)
        self.journal = journal
        self.path = self.directory / "state.json"
        self.state = {"topic": topic, "sources": {}, "notes": [], "sessions": 0}
        if self.path.exists():
            self.state = json.loads(self.path.read_text(encoding="utf-8"))
            if self.state["topic"] != topic:
                raise ValueError("Run directory belongs to a different topic")
        if new_session:
            self.state["sessions"] += 1
        self.save()

    def save(self):
        atomic_json(self.path, self.state)
        atomic_json(self.directory / "sources.json", self.state["sources"])

    def source(self, title, url, text, provider, **metadata):
        identity = metadata.get("paper_id") or url or title
        sid = "S" + hashlib.sha256(identity.encode()).hexdigest()[:10]
        is_new = sid not in self.state["sources"]
        incoming = json.loads(self.journal.clean(json.dumps({
            "id": sid, "title": title, "url": url, "text": text[:SOURCE_TEXT], "provider": provider, **metadata})))
        old = self.state["sources"].get(sid)
        # When the source was first retrieved: web references cite it as their access date.
        incoming["retrieved"] = (old or {}).get("retrieved") or dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        ranks = {"search_snippet": 0, "abstract": 1, "page_text": 2, "pdf_excerpt": 3}
        old_rank = ranks.get(old.get("evidence_type"), 0) if old else -1
        new_rank = ranks.get(incoming.get("evidence_type"), 0)
        if old_rank > new_rank:
            incoming["text"], incoming["evidence_type"] = old["text"], old["evidence_type"]
        # Fetched pages are titled by URL; keep the real title from the search result.
        if old and title == url:
            incoming["title"] = old["title"]
        self.state["sources"][sid] = incoming
        self.save()
        # Stronger evidence for a known source is progress, just like a new source.
        return sid, is_new or new_rank > old_rank

    def quoted_source(self, quote, citations):
        """The cited source whose saved text contains the quote (ignoring case, spacing, and
        punctuation), or None. Quotes under 20 characters prove nothing and are not accepted."""
        plain = lambda text: re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()
        wanted = plain(quote)
        if len(wanted) < 20:
            return None
        for sid in citations if isinstance(citations, list) else []:
            source = self.state["sources"].get(sid)
            if source and wanted in plain(source.get("text", "")):
                return sid
        return None

    def note(self, text, citations, agent, quote=""):
        unknown = set(citations) - self.state["sources"].keys()
        if unknown:
            raise ValueError(f"Unknown citations: {sorted(unknown)}")
        if not text.strip() or not citations:
            raise ValueError("Notes require nonempty text and at least one retrieved source ID")
        normalized = " ".join(text.lower().split())
        if any(" ".join(n["text"].lower().split()) == normalized for n in self.state["notes"]):
            return False
        self.state["notes"].append({"text": self.journal.clean(text[:8000]), "citations": citations, "agent": agent,
                                    **({"quote": self.journal.clean(quote[:600])} if quote else {})})
        self.save()
        return True

    def mark_read(self, source_id):
        """Record that the model read a source, even if it found nothing relevant.

        Verbatim excerpts only stand in for that reading, so they are removed."""
        self.state["notes"] = [n for n in self.state["notes"] if not (n.get("agent") == "direct-excerpt" and source_id in n["citations"])]
        self.state.setdefault("read_sources", []).append(source_id)
        self.save()

    def evidence(self, limit=24000, max_notes=20, excerpt=1200, notes_limit=None):
        """Bounded context with space reserved for supplied proposal/reference excerpts.

        Older sources give way first. With `notes_limit`, notes may outgrow `limit` up to
        that size and are shortened rather than dropped, because the writer needs them all."""
        all_sources = list(self.state["sources"].values())
        materials = sorted((s for s in all_sources if s.get("provider") == "user"),
                           key=lambda s: s.get("material_role") != "proposal")
        compact = []
        budget = min(limit // 2, 8000)
        for source in materials:
            item = {k: source[k] for k in ("id", "title", "material_role", "evidence_type", "content_chars", "truncated")}
            item["text"] = source["text"][:min(2000, max(200, budget // max(1, len(materials)) - 250))]
            if len(json.dumps(compact + [item])) > budget:
                break
            compact.append(item)
        notes = self.state["notes"] if max_notes is None else self.state["notes"][-max_notes:]
        # A finding no primary or reviewed source supports says so, to the analysts and the writer.
        labelled = [{**n, "rests_only_on": weak} if (weak := weak_kinds(n["citations"], self.state["sources"])) else n for n in notes]
        result = {"notes": labelled, "notes_total": len(self.state["notes"]), "materials": compact,
                  "materials_total": len(materials), "materials_omitted": len(materials) - len(compact),
                  "sources": [], "sources_omitted": 0}
        ceiling = limit if notes_limit is None else max(limit, notes_limit)
        if len(json.dumps(result)) > ceiling:
            # The findings matter more than their labels.
            result["notes"] = list(notes)
        size = len(json.dumps(result))
        if size > ceiling and notes_limit is not None:
            result["notes"] = shorten_notes(result["notes"], size - ceiling)
            result["notes_shortened"] = sum(a["text"] != b["text"] for a, b in zip(result["notes"], notes))
        while len(json.dumps(result)) > ceiling and result["notes"]:
            result["notes"].pop(0)
        result["notes_omitted"] = len(notes) - len(result["notes"])
        retrieved = [s for s in all_sources if s.get("provider") != "user"]
        # Leave room for sources_omitted to grow past one digit.
        room = limit - len(json.dumps(result)) - 8
        if notes_limit is not None:
            # Notes alone may fill `limit`, but the writer still needs to know what its
            # citations are, so cited sources come first and always get some room.
            cited = {sid for note in result["notes"] for sid in note["citations"]}
            retrieved.sort(key=lambda s: s["id"] in cited)
            room = max(room, min(limit // 2, ceiling - len(json.dumps(result))))
        kept = []
        for source in reversed(retrieved):
            brief = brief_source(source, excerpt)
            room -= len(json.dumps(brief)) + 2
            if room < 0:
                break
            kept.append(brief)
        result["sources"] = kept[::-1]
        result["sources_omitted"] = len(retrieved) - len(kept)
        return result
