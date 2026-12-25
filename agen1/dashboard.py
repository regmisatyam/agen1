"""A terminal view of a run, built only from the files the run writes, so it works from any
terminal while the run is in progress, and after it ends."""
import json
import os
from pathlib import Path
import re

from . import ideas, mind
from .benchmarks import fmt, history, standings
from .refine import current_results, iterations, load_feedback
from .ways import WAYS, called, word


COLORS = {"pass": "32", "measured": "36", "supported": "32", "answered": "32", "complete": "32", "below_target": "33", "inconclusive": "33", "no_metric": "33",
          "untested": "90", "fail": "31", "timeout": "31", "refuted": "31", "research": "36", "build": "35", "writing": "34", "ideas": "36"}
# Ideas listed; agen1 ideas shows them all.
MOST_IDEAS = 6


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def recent_events(path, count=10, chunk=65536):
    """The last events of events.jsonl, without reading a large log in full."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - chunk))
            lines = f.read().decode("utf-8", "replace").splitlines()[1:]
    except OSError:
        return []
    events = []
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("kind") not in ("llm_request", "llm_response", "heartbeat"):
            events.append(event)
    return events[-count:]


def duration(seconds):
    if seconds is None:
        return "—"
    seconds = int(max(0, seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{secs:02d}s" if minutes else f"{secs}s"


def render(run_dir, color=False, width=110):
    run_dir = Path(run_dir)

    def paint(text, key=None):
        code = COLORS.get(key or text)
        return f"\x1b[{code}m{text}\x1b[0m" if color and code else text

    def clip(text, limit=width - 6):
        text = re.sub(r"\s+", " ", str(text))
        return text if len(text) <= limit else text[:limit - 1] + "…"

    status = read_json(run_dir / "status.json", {})
    state = read_json(run_dir / "state.json", {})
    hypotheses = (read_json(run_dir / "hypotheses.json", {}) or {}).get("hypotheses", [])
    results = read_json(run_dir / "results.json", []) or []
    topic = status.get("topic") or state.get("topic") or "(no run here yet)"
    phase = status.get("phase", "not started")
    lines = [f"agen1 · {clip(topic, width - 8)}", f"run: {run_dir}"]
    plan = read_json(run_dir / "plan.json", {}) or {}
    goal, strategy = plan.get("goal"), plan.get("strategy") if isinstance(plan.get("strategy"), dict) else {}
    if goal:
        lines.append(f"goal: {clip(goal, width - 12)}")
    if way := WAYS.get(strategy.get("way")):
        lines.append(clip(f"way of working: {way.title.lower()}" + (f", because {strategy['way_reason']}" if strategy.get("way_reason") else ""), width - 2))
    refinement = read_json(run_dir / "refinement.json", {}) or {}
    earlier = iterations(run_dir)
    if earlier:
        now = refinement if refinement.get("iteration") == earlier + 1 else {}
        lines.append(f"iteration {earlier + 1}, " + (f"taking up {clip(now['focus'], width - 30)}" if now.get("idea") else
                     f"refining iteration {earlier}" + (f" · focus: {clip(now['focus'], 60)}" if now.get("focus") else "")))
    lines.append("")
    if phase == "complete":
        lines.append(f"Phase: {paint('complete')} · took {duration(status.get('elapsed_seconds'))} · tokens {status.get('tokens', 0):,}")
    else:
        lines.append(f"Phase: {paint(phase)} · elapsed {duration(status.get('elapsed_seconds'))} · phase ends in {duration(status.get('remaining_seconds'))}"
                     f" · session ends in {duration(status.get('session_remaining_seconds'))} · tokens {status.get('tokens', 0):,}")
        if status.get("build_enabled") and phase == "research":
            lines.append(f"Research ends in {duration(status.get('research_ends_in_seconds'))}; then building until {duration(status.get('build_ends_in_seconds'))} from now")
    sources, notes = len(state.get("sources", {})), len(state.get("notes", []))
    lines.append(f"Evidence: {sources} sources · {notes} notes · memory: {status.get('memory', '—')}")
    context = status.get("context")
    if context:
        lines.append(f"Context: window {context['limit_tokens']:,} tokens · largest prompt {context['peak_prompt_tokens']:,} "
                     f"({context['peak_prompt_tokens'] / max(1, context['limit_tokens']):.0%}) · compacts at {context['compact_at']:.0%} · "
                     f"{context['compactions']} compactions")
    workers = status.get("workers") or {}
    if workers and phase in ("research", "starting"):
        lines.append("Researchers: " + "; ".join(f"{name} step {w['steps']}{' (active)' if w['active'] else ': ' + clip(w.get('reason', ''), 60)}" for name, w in workers.items()))

    if hypotheses:
        latest = current_results(hypotheses, results)
        lines += ["", f"{called(hypotheses, 2).capitalize()}:"]
        for h in hypotheses:
            verdict = latest.get(h["id"], {}).get("verdict", "untested")
            revised = f" (revision {h['revision']})" if h.get("revision", 1) > 1 else ""
            lines.append(f"  {h['id']}{revised} [{paint(word(h, verdict), verdict)}] {clip(h['statement'], width - 24 - len(revised))}")
    thoughts = mind.load(run_dir)
    if answer := thoughts["answer"]:
        asked = [q for q in thoughts["questions"] if q["status"] == "open"]
        lines += ["", f"What it thinks ({answer['sure']}, {answer['moment']}): {clip(answer['text'], 2 * width - 30)}"]
        lines += [f"  asks itself {q['id']}: {clip(q['question'], width - 20)}" for q in asked[:MOST_IDEAS]]
    builder = status.get("builder")
    if builder:
        task = f"{builder.get('agent', 'builder')} on task {builder['task']}" if builder.get("task") else "lead planning"
        lines += ["", f"Build team: {clip(task, 70)} · step {builder['steps']} · {'working' if builder['active'] else clip(builder.get('reason') or 'idle', 60)}"
                  + f" · {builder.get('tasks_done', 0)} tasks done" + (f", {builder['restarts']} failed" if builder.get("restarts") else "")]
        for action in builder.get("last_actions", [])[-4:]:
            lines.append(f"  · {clip(action, width - 6)}")
        if status.get("processes"):
            lines.append("  background: " + ", ".join(f"{n} ({s})" for n, s in status["processes"].items()))

    listed = [i for i in ideas.load(run_dir) if i["status"] in ("new", "chosen", "working")]
    following = (read_json(run_dir / "summary.json", {}) or {}).get("next") or {}
    if listed or phase == "complete" and following:
        lines += ["", f"Ideas ({len(listed)} open; all of them: agen1 ideas {run_dir}):"]
        for idea in listed[-MOST_IDEAS:]:
            lines.append(f"  {idea['id']} [{idea['status']}] {clip(idea['title'], width - 22)}")
        if phase == "complete" and following:
            lines.append("  " + clip(f"Next: {following['idea']}, {following['title']}" if following.get("idea") else f"Ended: {following['end']}", width - 2))

    records = history(run_dir)
    if records or hypotheses:
        lines += ["", f"Benchmarks ({len(records)} runs; run them yourself: agen1 bench {run_dir}):"]
        rows = standings(records)
        if not rows:
            lines.append("  none yet — the builder writes project/benchmarks.json first")
        else:
            name_width = max(9, *(len(r["name"]) for r in rows))
            lines.append(f"  {'benchmark':<{name_width}}  {'status':<12} {'latest':>10} {'best':>10} {'target':>10}  trend")
            for row in rows:
                latest = row["latest"]
                trend = " → ".join(fmt(v) for v in row["trend"][-4:])
                label = paint(latest["status"].ljust(12), latest["status"])
                lines.append(f"  {row['name']:<{name_width}}  {label} {fmt(latest.get('value')):>10} "
                             f"{fmt(row['best']):>10} {fmt(latest.get('target')):>10}  {trend}")
            lines.append(f"  last run {records[-1]['time']} ({records[-1]['trigger']})")

    registration = read_json(run_dir / "preregistration.json", {}) or {}
    reproduction = read_json(run_dir / "reproduction.json", {}) or {}
    review = read_json(run_dir / "code_review.json", {}) or {}
    if registration or reproduction or review:
        parts = []
        if registration:
            deviations = registration.get("deviations") or []
            criteria = len(registration.get("benchmarks") or {})
            parts.append(f"{criteria} {'criterion' if criteria == 1 else 'criteria'} pre-registered, {len(deviations)} deviation{'' if len(deviations) == 1 else 's'}")
        if reproduction.get("total"):
            parts.append(f"{reproduction['reproduced']}/{reproduction['total']} benchmarks reproduced in a clean copy" + (" before the last repair" if reproduction.get("before_repair") else ""))
        if review:
            found = review.get("issues") or []
            parts.append(f"code review: {sum(i['severity'] in ('critical', 'major') for i in found)} serious, "
                         f"{sum(i['severity'] == 'minor' for i in found)} minor issues")
        lines += ["", "Integrity: " + " · ".join(parts)]
    check = read_json(run_dir / "verification.json", {}) or {}
    corrections = load_feedback(run_dir)
    if check.get("checked") or corrections["run"] or corrections["standing"]:
        lines.append("")
    if check.get("checked"):
        lines.append(f"Claim check: {check['checked']} claims · {check['supported']} supported · {check['corrected']} corrected · {check['removed']} removed")
    if corrections["run"] or corrections["standing"]:
        lines.append(f"Corrections the agents follow: {len(corrections['run'])} for this run, {len(corrections['standing'])} for every run (agen1 feedback {run_dir})")

    events = recent_events(run_dir / "events.jsonl")
    if events:
        lines += ["", "Recent activity:"]
        for event in events:
            lines.append(f"  {event['time'][11:19]} {event['agent'][:14]:<14} {clip(event['summary'], width - 32)}")
    outputs = [name for name in ("paper.md", "BENCHMARKS.md", "hypotheses.json", "results.json", "project") if (run_dir / name).exists()]
    if outputs:
        lines += ["", "Files: " + ", ".join(outputs)]
    return "\n".join(lines)
