"""Ideas: what a lab could do instead, and what it could do next.

The scout (scout.py) writes them down while a run works: other ways around something that keeps failing
("fallback"), and what is worth doing once the questions have answers ("next"). You see them in the browser
(agen1 ui) or with agen1 ideas, choose or dismiss them, and add your own. With autopilot on, the lab goes on
with the best one by itself.

They are kept in ideas.json in the run's folder. The lab's notes to itself about how to work, lessons, are in
~/.agen1/lessons.json, because they hold for every run. A run and the browser may write at the same moment,
so every change is made under a lock."""
from contextlib import contextmanager
import datetime as dt
import json
import os
from pathlib import Path
import re

from .storage import atomic_json


FILE = "ideas.json"
KINDS = ("fallback", "next")
# new: suggested. chosen: you want it, and it waits for its turn. working: a step or an iteration is on it.
STATUSES = ("new", "chosen", "working", "done", "failed", "dismissed")
OPEN = ("new", "chosen")
# How far a run goes by itself. on: look for ways around failures, suggest what comes next, and go on with the best
# idea while time is left. suggest: the same, but what comes next is your choice. off: neither.
MODES = ("on", "suggest", "off")
MODE_FILE = "autopilot.json"
# Two titles that share this much of their words are the same idea.
SAME = .6
MAX_IDEAS = 200
# Lessons kept, and those a session works with: the newest.
MAX_LESSONS, LESSONS_USED = 30, 8


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def clip(value, limit):
    return " ".join(str(value or "").split())[:limit]


def read(path, valid):
    """The entries of a list file; [] when there is none yet, or it is damaged."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [item for item in data if isinstance(item, dict) and valid(item)] if isinstance(data, list) else []


def load(run_dir):
    return read(Path(run_dir) / FILE, lambda i: i.get("id") and i.get("title") and i.get("status") in STATUSES)


@contextmanager
def locked(path, load):
    """A list to change in place, saved to `path` when the block ends without an error. One writer at a time."""
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / f".{path.stem}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        items = load()
        yield items
        atomic_json(path, items)


def editing(run_dir):
    return locked(Path(run_dir) / FILE, lambda: load(run_dir))


def words(title):
    return {w for w in re.findall(r"[^\W_]+", str(title).lower()) if len(w) > 2}


def alike(a, b):
    a, b = words(a), words(b)
    return bool(a and b) and len(a & b) / len(a | b) >= SAME


def number_of(idea):
    digits = str(idea.get("id", ""))[1:]
    return int(digits) if digits.isdigit() else 0


def normalize(item, kind, known_sources=()):
    """An idea from a model's reply, with safe fields; None without a title and a way to do it."""
    if not isinstance(item, dict):
        return None
    title, how = clip(item.get("title"), 200), clip(item.get("how") or item.get("plan") or item.get("steps"), 2000)
    if not title or not how:
        return None
    sources = item.get("sources") if isinstance(item.get("sources"), list) else []
    return {"kind": kind, "title": title, "why": clip(item.get("why"), 1000), "how": how,
            **({"gain": gain} if (gain := clip(item.get("gain"), 500)) else {}), **({"changes": changes} if (changes := clip(item.get("changes"), 500)) else {}),
            "sources": [s for s in sources if isinstance(s, str) and s in known_sources][:8]}


def add(run_dir, items, **common):
    """Save ideas that are new. Returns them as saved, with their IDs; one like an earlier idea, above all like a dismissed one, is left out."""
    added = []
    with editing(run_dir) as ideas:
        for item in items:
            if len(ideas) >= MAX_IDEAS or any(alike(item["title"], other["title"]) for other in ideas):
                continue
            idea = {"id": f"I{max(map(number_of, ideas), default=0) + 1}", "time": now(), "status": "new", "by": "scout", **item, **common}
            ideas.append(idea)
            added.append(idea)
    return added


def add_own(run_dir, text):
    """An idea of the user's: chosen from the start."""
    text = " ".join(str(text).split())
    if not text:
        raise ValueError("An idea needs a few words that say what to do")
    title = text if len(text) <= 120 else text[:117].rsplit(" ", 1)[0] + "..."
    with editing(run_dir) as ideas:
        idea = {"id": f"I{max(map(number_of, ideas), default=0) + 1}", "time": now(), "status": "chosen", "chosen": now(), "by": "you", "kind": "next",
                "title": title, "why": "", "how": text[:2000], "sources": []}
        ideas.append(idea)
    return idea


def pick_out(ideas, idea_id):
    """The idea with this ID, "I3" or just "3"."""
    wanted = str(idea_id).strip().upper()
    found = next((i for i in ideas if i["id"] in (wanted, f"I{wanted}")), None)
    if found is None:
        raise ValueError(f"No idea {idea_id}; this run has {', '.join(i['id'] for i in ideas) or 'none'}")
    return found


def find(run_dir, idea_id):
    return pick_out(load(run_dir), idea_id)


def named(run_dir, focus):
    """The idea a --refine text names by its ID alone, or None when it is a focus in words."""
    if not re.fullmatch(r"\s*I\d+\s*", str(focus or ""), re.I):
        return None
    return find(run_dir, focus)


def update(run_dir, idea_id, **changes):
    """Change one idea. Returns it as it is now."""
    with editing(run_dir) as ideas:
        idea = pick_out(ideas, idea_id)
        idea.update(changes)
    return idea


def choose(run_dir, idea_id):
    """The user wants this one. A finished or failed idea may be chosen again; one that is being worked on stays as it is."""
    idea = find(run_dir, idea_id)
    return idea if idea["status"] == "working" else update(run_dir, idea["id"], status="chosen", chosen=now())


def dismiss(run_dir, idea_id):
    return update(run_dir, idea_id, status="dismissed")


def waiting(run_dir):
    """What you chose and nobody has taken up yet, in the order you chose it."""
    return sorted((i for i in load(run_dir) if i["status"] == "chosen"), key=lambda i: i.get("chosen") or i["time"])


def pick(run_dir, idea_id):
    """Mark the idea the lab would go on with, in place of an earlier pick."""
    with editing(run_dir) as ideas:
        for idea in ideas:
            idea.pop("pick", None)
            if idea["id"] == idea_id:
                idea["pick"] = True


def interrupted(run_dir, keep=None):
    """Nothing is being worked on, at the start of a session or once its work is over: what was left halfway waits for its
    turn again. keep: the idea the iteration is about, which is concluded from its results."""
    if any(i["status"] == "working" and i["id"] != keep for i in load(run_dir)):
        with editing(run_dir) as ideas:
            for idea in ideas:
                if idea["status"] == "working" and idea["id"] != keep:
                    idea["status"] = "chosen" if idea["kind"] == "next" else "new"


def text(idea):
    """An idea in full, for an agent that carries it out or plans with it."""
    return (f"{idea['id']}: {idea['title']}" + (f"\n  Why: {idea['why']}" if idea.get("why") else "") + f"\n  How: {idea['how']}"
            + (f"\n  What it changes in the meaning of the result: {idea['changes']}" if idea.get("changes") else "")
            + (f"\n  Sources: {', '.join(idea['sources'])}" if idea.get("sources") else ""))


def lines(ideas, limit=6000):
    """The ideas so far, one line each, so that none is proposed twice."""
    rows = [f"- {i['id']} [{i['status']}{' by the user' if i.get('by') == 'you' else ''}] {i['title']}" + (f" -> {clip(i['outcome'], 240)}" if i.get("outcome") else "") for i in ideas]
    while rows and sum(map(len, rows)) + len(rows) > limit:
        rows.pop(0)
    return "\n".join(rows)


# --- What the lab has learned ---------------------------------------------------------------------

def lessons_path():
    return Path(os.getenv("AGEN1_LESSONS") or Path.home() / ".agen1" / "lessons.json").expanduser()


def lessons():
    """The lab's notes to itself about how to work, oldest first."""
    return read(lessons_path(), lambda item: isinstance(item.get("text"), str) and item["text"].strip())


def note_lessons(texts, **common):
    """Add notes that say something new. Returns them."""
    added = []
    with locked(lessons_path(), lessons) as notes:
        for text in (clip(t, 400) for t in texts):
            if text and not any(alike(text, old["text"]) for old in notes):
                added.append({"text": text, "time": now(), **common})
                notes.append(added[-1])
        del notes[:-MAX_LESSONS]
    return added


def forget(text):
    """Drop a lesson, by its words. Returns whether there was one."""
    with locked(lessons_path(), lessons) as notes:
        kept = [item for item in notes if item["text"] != text]
        found = len(kept) < len(notes)
        notes[:] = kept
    return found


def lessons_text(notes, limit):
    """The newest lessons that fit, for every agent's instructions; "" when none does."""
    head, rows = "Notes the lab made for itself in earlier sessions (unverified; follow one only where it fits):", []
    for item in reversed(notes):
        row = f"- {item['text']}"
        if len(head) + sum(len(r) + 1 for r in rows) + len(row) + 1 > limit:
            break
        rows.append(row)
    return "\n".join([head, *reversed(rows)]) if rows else ""


# --- How far the run goes by itself ---------------------------------------------------------------

def set_mode(run_dir, mode):
    if mode not in MODES:
        raise ValueError(f"autopilot must be {', '.join(MODES[:-1])}, or {MODES[-1]}")
    atomic_json(Path(run_dir) / MODE_FILE, {"mode": mode})


def mode(run_dir, default="off"):
    """The run's setting now: it can be changed while the run works."""
    try:
        value = json.loads((Path(run_dir) / MODE_FILE).read_text(encoding="utf-8")).get("mode")
    except (OSError, ValueError, AttributeError):
        return default
    return value if value in MODES else default
