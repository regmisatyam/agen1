"""Refinement and feedback.

Refining (/refine, or agen1 run --refine) continues a run where its last paper fell short. The
earlier iteration's paper and results are archived under iterations/<n>/, and research and
building then concentrate on what did not succeed: hypotheses refuted, inconclusive, or
untested; benchmarks that failed or missed their targets; claims the fact-checker removed; and
the open problems the paper's own conclusion and limitations name.

An iteration can also take up one idea of the run's list (--refine I3; ideas.py). Then every result
so far stands, refuted or not: the idea adds to the study instead of repairing it.

Feedback (/feedback, or agen1 feedback) records corrections, such as a claim that its sources do
not support. Run feedback (feedback.json in the run directory) reaches every agent of that run
from its next step, even while it runs; standing feedback (~/.agen1/feedback.json) reaches every run.
"""
import datetime as dt
import json
import os
from pathlib import Path
import re
import shutil

from . import ideas
from .storage import atomic_json
from .ways import GOOD, kind_of, word


FEEDBACK = "feedback.json"
# What an iteration leaves behind, copied to iterations/<n>/ before the next one starts.
ARCHIVED = ("paper.md", "paper.html", "plan.json", "hypotheses.json", "results.json", "build.json", "summary.json",
            "verification.json", "figures.json", "BENCHMARKS.md", "preregistration.json", "reproduction.json", "code_review.json",
            "results_review.json", "mind.json")
# Sections of a paper that say what is still open.
OPEN_SECTIONS = re.compile(r"conclusion|future|limitation|threat|open problem|discussion", re.I)
SUCCESS = ("pass", "measured")


# What fell short in the writing or the reading, not in the question: the study is gone through again for these, but they are no idea.
NO_DRAFT = "The model's paper draft failed validation, so the paper was assembled from the saved notes"
NO_FINDINGS = "Research saved no findings"


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def standing_path():
    return Path(os.getenv("AGEN1_FEEDBACK") or Path.home() / ".agen1" / "feedback.json").expanduser()


def read_list(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [item for item in data if isinstance(item, dict) and isinstance(item.get("text"), str)] if isinstance(data, list) else []


def read_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def add_feedback(text, run_dir=None, source="user", **extra):
    """Save a correction for one run, or with run_dir None for every run. Returns all of them."""
    text = " ".join(str(text).split())
    if not text:
        raise ValueError("Feedback needs text, e.g. /feedback reference [3] does not report 128K tokens")
    path = Path(run_dir) / FEEDBACK if run_dir else standing_path()
    items = read_list(path)
    if not any(item["text"] == text[:2000] for item in items):
        items.append({"time": now(), "text": text[:2000], "source": source, **extra})
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, items)
    return items


def clear_feedback(run_dir=None):
    try:
        (Path(run_dir) / FEEDBACK if run_dir else standing_path()).unlink()
    except FileNotFoundError:
        pass


def load_feedback(run_dir=None):
    return {"run": read_list(Path(run_dir) / FEEDBACK) if run_dir else [], "standing": read_list(standing_path())}


def mark_remembered(run_dir, texts):
    """Note which run feedback is already in long-term memory, so it is stored once."""
    path = Path(run_dir) / FEEDBACK
    items = read_list(path)
    for item in items:
        if item["text"] in texts:
            item["remembered"] = True
    if items:
        atomic_json(path, items)


FEEDBACK_HEADER = ("Corrections and instructions from the user and from fact-checking. Act on every instruction and respect every "
                   "correction; where one conflicts with the study plan, it wins. Earlier drafts made mistakes, including claims their "
                   "sources did not support (hallucination, confabulation): never repeat them, and check any similar claim against the "
                   "source text before you use it:\n")


def feedback_prompt(feedback, limit=4000):
    """Corrections and instructions every agent sees, within limit characters; "" when there are
    none. The newest are kept when they do not all fit, and the newest is shortened rather than
    dropped when it does not fit on its own."""
    lines = [f"- (always) {item['text']}" for item in feedback.get("standing", [])]
    lines += [f"- ({'fact-check' if item.get('source') == 'verifier' else 'user'}) {item['text']}" for item in feedback.get("run", [])]
    if not lines:
        return ""
    kept, room = [], limit - len(FEEDBACK_HEADER)
    for line in reversed(lines):
        if len(line) + 1 > room:
            if not kept:
                kept.append(line[:max(0, room - 9)] + " ...[cut]")
            break
        room -= len(line) + 1
        kept.append(line)
    return FEEDBACK_HEADER + "\n".join(reversed(kept))


def open_sections(paper, limit=3000):
    """The text of a paper's conclusion, limitations, discussion, and future-work sections."""
    paper = re.sub(r"<!--.*?-->", "", paper, flags=re.S)
    parts, keep = [], False
    for line in paper.splitlines():
        heading = re.match(r"^#{1,3}\s+(.*)", line)
        if heading:
            title = heading.group(1)
            keep = bool(OPEN_SECTIONS.search(title)) and not re.search(r"reference|appendix", title, re.I)
            if keep:
                parts.append(f"[{title.strip()}]")
            continue
        if keep and line.strip() and not line.lstrip().startswith(("|", "![", "*Fig", "**Table")):
            parts.append(line.strip())
    text = "\n".join(parts)
    return text[:limit] + (" ...[cut]" if len(text) > limit else "")


def current_results(hypotheses, results):
    """The latest result for each hypothesis's current design (its revision)."""
    revision = {h.get("id"): h.get("revision", 1) for h in hypotheses}
    latest = {}
    for record in results if isinstance(results, list) else []:
        if isinstance(record, dict) and record.get("hypothesis") in revision and record.get("revision", 1) == revision[record["hypothesis"]]:
            latest[record["hypothesis"]] = record
    return latest


def iterations(run_dir):
    """How many earlier iterations are archived."""
    folder = Path(run_dir) / "iterations"
    return sum(1 for d in folder.iterdir() if d.is_dir() and d.name.isdigit()) if folder.is_dir() else 0


def outcomes(run_dir):
    """What the latest iteration achieved and what it did not, from its saved files."""
    run = Path(run_dir)
    hypotheses = (read_json(run / "hypotheses.json", {}) or {}).get("hypotheses") or []
    hypotheses = [h for h in hypotheses if isinstance(h, dict) and h.get("id") and h.get("statement")]
    results = current_results(hypotheses, read_json(run / "results.json", []))
    build = read_json(run / "build.json", {}) or {}
    summary = read_json(run / "summary.json", {}) or {}
    verification = read_json(run / "verification.json", {}) or {}
    plan = read_json(run / "plan.json", {}) or {}
    try:
        paper = (run / "paper.md").read_text(encoding="utf-8")
    except OSError:
        paper = ""
    unsuccessful, standing, by_id = [], [], {h["id"]: h for h in hypotheses}
    for h in hypotheses:
        record = results.get(h["id"])
        if record is None:
            unsuccessful.append(f"{h['id']} was never {'tested' if kind_of(h).name == 'hypothesis' else 'settled'}: {h['statement'][:300]}")
        elif record.get("verdict") not in GOOD:
            unsuccessful.append(f"{h['id']} was {word(h, record.get('verdict'))}: {h['statement'][:300]} Outcome: {str(record.get('summary'))[:500]}")
        else:
            standing.append(f"{h['id']} {word(h, record['verdict'])}: {h['statement'][:300]} ({str(record.get('summary'))[:300]})")
    # What an exploration found is a guess until it was tested on data that did not suggest it.
    explored = [h["id"] for h in hypotheses if kind_of(h).name == "exploration" and (results.get(h["id"]) or {}).get("verdict") == "answered"]
    if explored and not any(kind_of(h).name == "hypothesis" and h["id"] in results for h in hypotheses):
        unsuccessful.append(f"What stood out in {', '.join(explored)} was never tested on fresh data")
    for b in build.get("benchmarks") or []:
        if b.get("status") not in SUCCESS:
            target = f" against target {b.get('target')}" if b.get("target") is not None else ""
            unsuccessful.append(f"Benchmark {b.get('name')} ended {b.get('status')} (latest {b.get('latest')}, best {b.get('best')}{target})")
    if summary and summary.get("model_synthesis") is False:
        unsuccessful.append(NO_DRAFT)
    if summary.get("notes") == 0:
        unsuccessful.append(NO_FINDINGS)
    # The engine's own checks of the experiments: results the final measurements no longer support,
    # benchmarks that did not reproduce in a clean copy, serious code problems, and loosened criteria.
    for record in build.get("results") or []:
        check = record.get("check") or {}
        if record.get("verdict") == "supported" and check.get("met") is False:
            unsuccessful.append(f"{record.get('hypothesis')} was recorded as {word(by_id.get(record.get('hypothesis')), 'supported')}, but the final measurements miss its registered criteria: "
                                + "; ".join(check.get("problems") or [])[:400])
    reproduction = read_json(run / "reproduction.json", {}) or {}
    for row in reproduction.get("benchmarks") or []:
        if row.get("verdict") in ("failed", "not reproduced", "differs"):
            unsuccessful.append(f"Benchmark {row.get('name')} {row.get('verdict')} when re-run in a clean copy of the code with other seeds "
                                f"(measured {row.get('original')}, re-run {row.get('reproduced')})"
                                + ("; the code was repaired afterwards and not checked again" if reproduction.get("before_repair") else ""))
    for issue in ((read_json(run / "code_review.json", {}) or {}).get("issues") or [])[:6]:
        if issue.get("severity") in ("critical", "major"):
            unsuccessful.append(f"Code review ({issue['severity']}) of {issue.get('file')}: {str(issue.get('problem'))[:300]}")
    for deviation in (read_json(run / "preregistration.json", {}) or {}).get("deviations") or []:
        if deviation.get("not_run"):
            unsuccessful.append(f"{deviation.get('hypothesis')} was registered to compare {deviation.get('registered')}, but {', '.join(deviation['not_run'])} never ran")
        # An amendment corrects a criterion that could not test its statement, and is reported as such.
        elif deviation.get("direction") not in ("stricter", "amended"):
            unsuccessful.append(f"Benchmark {deviation.get('benchmark')}'s {deviation.get('field')} was changed from {deviation.get('registered')} to "
                                f"{deviation.get('now')} after its first result, a deviation from the pre-registration")
    for finding in ((build.get("integrity") or {}).get("results_review") or {}).get("findings") or []:
        if finding.get("severity") in ("critical", "major") and not finding.get("recorded_again"):
            unsuccessful.append(f"The results review does not accept {finding.get('hypothesis')}'s verdict: {str(finding.get('problem'))[:400]}"
                                + (f" What would settle it: {str(finding['experiment'])[:400]}" if finding.get("experiment") else ""))
    unsuccessful += [f"Fault in the data: {fault[:500]}" for fault in (build.get("integrity") or {}).get("data_faults") or []]
    unsuccessful += [f"{a.get('id')} ({a.get('source')}) is older than its data, {', '.join(a['outdated'][:4])}, and was not made again" for a in build.get("artifacts") or [] if a.get("outdated")]
    for issue in (verification.get("issues") or [])[:8]:
        unsuccessful.append(f"Fact-check: the claim \"{str(issue.get('claim'))[:240]}\" was {issue.get('verdict')}: {str(issue.get('problem'))[:240]}")
    failed = [f"{t.get('title', '')[:100]}: {str(t.get('report', ''))[:400]}" for t in build.get("tasks") or [] if t.get("outcome") == "failed"][-6:]
    return {"topic": summary.get("topic") or plan.get("topic") or "", "goal": plan.get("goal") or "",
            "unsuccessful": unsuccessful, "standing": standing, "failed_tasks": failed, "open": open_sections(paper),
            "results": [{"hypothesis": hid, "statement": r.get("statement"), "verdict": word(by_id[hid], r.get("verdict")), "summary": str(r.get("summary"))[:600],
                         "metrics": r.get("metrics")} for hid, r in results.items()],
            "hypotheses": hypotheses, "has_paper": bool(paper)}


def archive(run_dir):
    """Copy the current iteration's paper, plan, and results to iterations/<n>/. Returns n, or 0
    when there is no paper to archive yet."""
    run = Path(run_dir)
    if not (run / "paper.md").is_file():
        return 0
    number = iterations(run) + 1
    target = run / "iterations" / str(number)
    target.mkdir(parents=True, exist_ok=True)
    for name in ARCHIVED:
        if (run / name).is_file():
            shutil.copy2(run / name, target / name)
    if (run / "figures").is_dir():
        shutil.copytree(run / "figures", target / "figures", dirs_exist_ok=True)
    return number


def whose(idea):
    """Who wants an idea taken up, in words that follow its ID."""
    return "your own idea" if idea.get("by") == "you" else "which you chose" if idea.get("status") == "chosen" else "which the lab chose itself"


def idea_prompt(refinement, limit):
    """What every agent of an iteration that takes up an idea needs to know."""
    idea = refinement["idea"]
    who = "The user gave it" if idea.get("by") == "you" else "The user chose it from the lab's list" if idea.get("status") == "chosen" else "The lab chose it itself, from what the results so far suggest"
    lines = [f"This is iteration {refinement['iteration']} of the study. It takes up one idea. {who}.\n{ideas.text(idea)}" + (f"\n  What it should bring: {idea['gain']}" if idea.get("gain") else ""),
             "Do what this idea asks, and build on what the study has. The results so far stand, whether or not they came out as hoped: do not produce them again, "
             "and repair what failed earlier only where the idea depends on it."]
    if refinement.get("results"):
        lines.append("Results so far:\n" + "\n".join(f"- {r.get('hypothesis')} {r.get('verdict')}: {str(r.get('statement'))[:200]} ({str(r.get('summary'))[:240]})" for r in refinement["results"]))
    if refinement.get("failed_tasks"):
        lines.append("Engineering approaches that failed (do not repeat them unchanged):\n" + "\n".join(f"- {item[:300]}" for item in refinement["failed_tasks"]))
    text = "\n".join(lines)
    return text[:limit] + (" ...[cut]" if len(text) > limit else "")


def refinement_prompt(refinement, limit=6000):
    """What every agent of a refinement iteration needs to know about the earlier one."""
    if not refinement:
        return ""
    if refinement.get("idea"):
        return idea_prompt(refinement, limit)
    lines = [f"This is iteration {refinement['iteration']} of the study, refining iteration {refinement['iteration'] - 1}. "
             "Concentrate on what did not succeed there; keep what did."]
    if refinement.get("focus"):
        lines.append(f"The user asks this iteration to focus on: {refinement['focus']}")
    if refinement.get("unsuccessful"):
        lines.append("What did not succeed:\n" + "\n".join(f"- {item}" for item in refinement["unsuccessful"]))
    if refinement.get("open"):
        lines.append(f"What the earlier paper's conclusion, discussion, and limitations left open:\n{refinement['open']}")
    if refinement.get("failed_tasks"):
        lines.append("Engineering approaches that failed (do not repeat them unchanged):\n" + "\n".join(f"- {item}" for item in refinement["failed_tasks"]))
    if refinement.get("standing"):
        lines.append("Results that stand:\n" + "\n".join(f"- {item}" for item in refinement["standing"]))
    text = "\n".join(lines)
    return text[:limit] + (" ...[cut]" if len(text) > limit else "")
