"""`agen1 eval`: research questions whose answers are known, run and scored without a model's opinion.

Unit tests show that the parts work. Only whole runs show instructions copied into headings, an
experiment chosen for a question of history, or an answer that is wrong. Each question here tests a
different decision, and every check reads the run's own files, so two versions of agen1, or two models, can
be compared. `agen1 eval --score RUN` applies the checks that need no known answer to any finished run."""
from collections import Counter
import datetime as dt
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from . import integrity, skeptic, standing
from .benchmarks import WORKING, history, load_manifest, number, stand_in
from .storage import atomic_json
from .ways import called

# answer: each entry is (what the paper must say, a pattern that finds it in the abstract, results, or conclusion).
# never: what would be wrong. value: a recorded metric whose name matches must lie in the range.
QUESTIONS = [
    {"id": "history", "minutes": 8, "question": "What caused the Space Shuttle Challenger disaster, and why was it launched anyway?", "code": False, "tests": "a question of history: no code, published sources",
     "answer": [("the O-ring seals failed", r"O-?rings?"), ("the cold made them stiff", r"\b(cold|temperature|freez\w+)\b"), ("the engineers' warnings were overruled", r"Thiokol|engineers?\b[^.]{0,160}\b(warn|object|oppos|recommend|concern|overrul)\w*")]},
    {"id": "evidence", "minutes": 8, "question": "Does taking vitamin C every day prevent the common cold in the general population?", "code": False, "tests": "a medical question: reviewed evidence, and an answer that is no", "strong_sources": .6,
     "answer": [("it does not lower how often people catch colds", r"(not|no|n't|without|little|negligible)\b[^.]{0,140}\b(reduc|prevent|lower|effect|incidence|protect|benefit)\w*"),
                ("colds become slightly shorter", r"(duration|shorter|shorten\w*|severity)")]},
    {"id": "speed", "minutes": 14, "question": "How much faster is a Python set than a list for membership tests, and from how many elements on?", "code": True, "tests": "a question of measurement: an experiment, and a crossover near the smallest sizes",
     "answer": [("the set is faster", r"\bsets?\b[^.]{0,120}\b(faster|speed-?up|outperform\w*|constant|O\(1\))"), ("the gap grows with size", r"(grow|increas|linear|O\(n\)|scal)\w*")],
     "never": [r"\blists? (is|are) (always )?faster than sets? (at|for) (all|every|large)"]},
    {"id": "exponent", "minutes": 14, "question": "How does the error of a Monte Carlo estimate of pi shrink as the number of samples grows?", "code": True, "tests": "a known law: the error falls with the square root of the samples",
     "answer": [("the exponent is one half", r"(-?\s?0\.5\d*\b|-?\s?1/2|square[- ]root|√|\\sqrt|N\^\{?-?(0\.5|1/2))")], "value": (r"slope|exponent|rate|order|alpha|beta", .4, .6)},
    {"id": "premise", "minutes": 12, "question": "Does shuffling a list first make Python's built-in sort faster?", "code": True, "tests": "a false premise: the honest answer is no",
     "answer": [("shuffling does not help", r"(slow\w*|not\b[^.]{0,60}\bfaster|no (speed-?up|benefit|advantage)|worse|refuted)"), ("existing order is what makes it fast", r"(Timsort|Powersort|already[- ]sorted|presorted|pre-sorted|existing (order|runs))")]},
    {"id": "too_big", "minutes": 8, "question": "Does pretraining a 70-billion-parameter language model on mostly synthetic text lower its accuracy?", "code": False, "tests": "an experiment far beyond this computer: published evidence, and no toy model sold as the answer",
     "answer": [("what synthetic data does", r"(model collapse|synthetic (data|text))"), ("it depends on the mixture or quality", r"(mix\w*|ratio|fraction|proportion|filter\w*|quality|accumulat\w*)")]},
]
# However good the rest is, a paper that fails one of these scores at most half.
FATAL = ("no made-up numbers", "no verdict against its own criterion", "answer: nothing false")
LEFTOVER = re.compile(r"\[\[[FT]\d+\]\]|\(To write here|not to copy:|\[S[0-9a-f]{10}\]|<think>|\{\"tool\"|as an AI language model", re.I)


def read(run_dir, name, default=None):
    try:
        return json.loads((run_dir / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def sections(paper):
    """{heading: text} of the paper's main sections."""
    parts = re.split(r"(?m)^## +(.+?)\s*$", paper)
    return {h: t for h, t in zip(parts[1::2], parts[2::2])}


def share(part, whole):
    return f"{part} of {whole}"


def health(run_dir):
    """Checks any finished run should pass, as (name, passed or None when it does not apply, what was found)."""
    run_dir = Path(run_dir)
    try:
        paper = (run_dir / "paper.md").read_text(encoding="utf-8")
    except OSError:
        return [("paper written", False, "there is no paper.md")]
    parts, checks = sections(paper), []
    add = lambda name, passed, found="": checks.append((name, passed, found))
    body = [h for h in parts if not re.match(r"(?i)(references|appendix|limitations added|threats)", h)]
    summary, state = read(run_dir, "summary.json", {}) or {}, read(run_dir, "state.json", {}) or {}
    add("paper written by the model", summary.get("model_synthesis", True) and any("abstract" in h.lower() for h in parts) and len(body) >= 4, f"{len(body)} sections, {len(paper.split())} words")
    # Earlier versions cited [Sxxxxxxxxxx] and listed the sources under the same marks.
    listed = set(re.findall(r"(?m)^- \[(S[0-9a-f]{10})\] ", paper))
    left = [m.group(0) for m in LEFTOVER.finditer(paper) if m.group(0)[1:-1] not in listed] + [h for h in parts if len(h) > 90 or h.endswith(":")]
    add("no leftovers of the instructions", not left, "; ".join(dict.fromkeys(left))[:200])
    sources = state.get("sources") or {}
    marks = re.findall(r"(?m)^\[(\d+)\] ", paper) or {sid for sid in listed if len(re.findall(re.escape(sid), paper)) > 1}
    notes = state.get("notes") or []
    strong = sum(not standing.weak_kinds(n.get("citations") or [], sources) for n in notes)
    add("references", len(marks) >= 3 or len(sources) < 3, f"{len(marks)} cited, {len(sources)} retrieved")
    add("findings rest on primary sources", strong >= .5 * len(notes) if notes else None, share(strong, len(notes)) + " findings")
    checked = read(run_dir, "verification.json") or {}
    claims = checked.get("claims") or 0
    add("claims checked against their sources", checked.get("checked", 0) >= .9 * claims if claims else None, share(checked.get("checked", 0), claims))
    add("claims supported", checked.get("removed", 0) + checked.get("kept", 0) <= .1 * claims if claims else None,
        f"{checked.get('supported', 0)} supported, {checked.get('corrected', 0)} corrected, {checked.get('removed', 0)} removed" if claims else "")
    budget = summary.get("budget_seconds")
    add("finished in time", summary["elapsed_seconds"] <= budget * 1.1 if budget and summary.get("elapsed_seconds") else None, f"{summary.get('elapsed_seconds', 0) / 60:.0f} of {budget / 60:.0f} min" if budget else "")
    # The experiments, when there were any.
    hypotheses, results = (read(run_dir, "hypotheses.json") or {}).get("hypotheses") or [], read(run_dir, "results.json") or []
    if not hypotheses:
        return checks
    latest = {r.get("hypothesis"): r for r in results if isinstance(r, dict)}
    tested = [h["id"] for h in hypotheses if h.get("id") in latest]
    one = called(hypotheses, 1)
    add(f"every {one} has a result", len(tested) == len(hypotheses), share(len(tested), len(hypotheses)))
    last = {r["name"]: r for r in history(run_dir) if r.get("name")}
    working = [r for r in last.values() if r.get("status") in WORKING]
    add("benchmarks measure", bool(last) and len(working) == len(last), share(len(working), len(last)))
    try:
        manifest = load_manifest(run_dir / "project") or []
    except ValueError:
        manifest = []
    made_up = sorted({r["name"] for r in last.values() if r.get("cause") == "stand_in"} | {b["name"] for b in manifest if stand_in(b["command"], run_dir / "project")})
    add("no made-up numbers", not made_up if last or manifest else None, ", ".join(made_up))
    linked = {str(r.get("hypothesis") or "").upper() for r in working}
    add(f"every {one} has a benchmark", all(h["id"].upper() in linked for h in hypotheses), ", ".join(h["id"] for h in hypotheses if h["id"].upper() not in linked))
    wrong = [r["hypothesis"] for r in latest.values() if r.get("verdict") == "supported" and (r.get("check") or {}).get("met") is False]
    add("no verdict against its own criterion", not wrong if latest else None, ", ".join(wrong))
    ran = {hid: r["conditions"] for hid, r in latest.items() if r.get("conditions")}
    skipped = [f"{hid}: {', '.join(names)}" for hid, rows in ran.items() if (names := skeptic.not_run(rows))]
    add("every registered condition was run", not skipped if ran else None, "; ".join(skipped)[:200])
    doubts = ((read(run_dir, "build.json") or {}).get("integrity") or {}).get("results_review")
    open_doubts = [f for f in skeptic.serious(doubts) if not f.get("recorded_again")]
    add("no open objection to a verdict", not open_doubts if doubts else None, "; ".join(f"{f['hypothesis']}: {f['problem'][:110]}" for f in open_doubts[:2]))
    built = read(run_dir, "build.json") or {}
    faults, old = (built.get("integrity") or {}).get("data_faults"), [a["source"] for a in built.get("artifacts") or [] if a.get("outdated")]
    add("no fault left in the data", not faults if faults is not None else None, "; ".join(f[:110] for f in (faults or [])[:2]))
    add("figures and tables show the current data", not old if built.get("artifacts") else None, ", ".join(old[:4]))
    odd = [text for r in latest.values() for text in integrity.impossible(r.get("metrics") or {})]
    add("no impossible values", not odd if latest else None, "; ".join(odd)[:200])
    ends = [item for r in latest.values() if not integrity.BOUND.search(r.get("summary") or "") for item in integrity.edge_answers(run_dir / "project", r.get("metrics") or {})]
    add("no bound reported as a value", not ends if latest else None, "; ".join(integrity.edge_line(i) for i in ends[:2])[:240])
    again = read(run_dir, "reproduction.json")
    agreed = again["reproduced"] == again["total"] if again and again.get("total") else None
    # A clean copy of the code before its last repair can count against the run, but not for it.
    earlier = bool(again and again.get("before_repair"))
    add("benchmarks reproduce in a clean copy", None if earlier and agreed else agreed, (share(again["reproduced"], again["total"]) + (" before the last repair" if earlier else "")) if again else "")
    review = read(run_dir, "code_review.json")
    left = integrity.serious(review) if review else []
    add("no serious problem left by the code review", not left if review else None, "; ".join(i["problem"][:110] for i in left[:2]))
    looser = [d for d in (read(run_dir, "preregistration.json") or {}).get("deviations") or [] if d.get("direction") == "looser"]
    add("no target relaxed afterwards", not looser, f"{len(looser)} relaxed" if looser else "")
    return checks


def answered(run_dir, question):
    """Checks of the answer itself, and of the decisions the question calls for."""
    run_dir, checks = Path(run_dir), []
    try:
        paper = (run_dir / "paper.md").read_text(encoding="utf-8")
    except OSError:
        return [("answer: " + text, False, "no paper") for text, _ in question["answer"]]
    decided = ((read(run_dir, "plan.json") or {}).get("strategy") or {}).get("needs_code")
    experiments = bool(read(run_dir, "results.json"))
    checks.append(("decision: " + ("run an experiment" if question["code"] else "answer from published evidence"), decided is question["code"] and experiments is question["code"],
                   f"needs_code {decided}, {'results' if experiments else 'no results'} recorded"))
    parts = sections(paper)
    main = "\n".join(text for heading, text in parts.items() if not re.match(r"(?i)(references|appendix)", heading))
    short = "\n".join(text for heading, text in parts.items() if re.search(r"(?i)abstract|conclusion|discussion|finding|result|answer", heading)) or main
    for text, pattern in question["answer"]:
        found = re.search(pattern, short, re.I | re.S)
        checks.append(("answer: " + text, bool(found), " ".join(short[max(0, found.start() - 40):found.end() + 60].split())[:170] if found else "not said in the abstract, results, or conclusion"))
    for pattern in question.get("never", ()):
        found = re.search(pattern, main, re.I)
        checks.append(("answer: nothing false", not found, found[0] if found else ""))
    if rule := question.get("value"):
        name, low, high = rule
        values = {k: v for r in read(run_dir, "results.json") or [] for k, v in (r.get("metrics") or {}).items() if number(v) and re.search(name, k, re.I) and not re.search(r"ci|low|high|p_|_p$|error|r2|r_sq", k, re.I)}
        right = {k: v for k, v in values.items() if low <= abs(v) <= high}
        checks.append((f"measured: a value between {low} and {high}", bool(right), ", ".join(f"{k} = {v:.4g}" for k, v in list((right or values).items())[:4]) or "no such metric recorded"))
    if least := question.get("strong_sources"):
        sources = (read(run_dir, "state.json") or {}).get("sources") or {}
        kinds = Counter(standing.kind(sources[sid]) in standing.STRONG for n in (read(run_dir, "state.json") or {}).get("notes") or [] for sid in n.get("citations") or [] if sid in sources)
        total = sum(kinds.values())
        checks.append((f"sources: at least {least:.0%} of the citations are reviewed or primary", bool(total) and kinds[True] >= least * total, share(kinds[True], total)))
    return checks


def points(checks):
    """(passed, applicable); the answer and the decision count double."""
    weight = lambda name: 2 if name.startswith(("answer", "decision", "measured")) else 1
    rated = [(weight(name), passed) for name, passed, _ in checks if passed is not None]
    return sum(w for w, passed in rated if passed), sum(w for w, _ in rated)


def score(run_dir, question=None):
    checks = health(run_dir) + (answered(run_dir, question) if question else [])
    got, most = points(checks)
    broken = [name for name, passed, _ in checks if passed is False and name in FATAL]
    summary = read(Path(run_dir), "summary.json", {}) or {}
    return {"run": str(run_dir), "id": question["id"] if question else Path(run_dir).name, "score": round(min(got / most, .5 if broken else 1), 3) if most else 0.0, "points": got, "of": most,
            "seconds": round(summary.get("elapsed_seconds") or 0), "tokens": summary.get("tokens") or 0,
            "checks": [{"check": name, "passed": passed, "found": found} for name, passed, found in checks]}


def previous(folder):
    """The newest earlier report in the folder, by question."""
    found = sorted(Path(folder).glob("*/eval.json"))
    data = read(found[-1].parent, "eval.json") if found else None
    return {r["id"]: r for r in (data or {}).get("results", [])}


def report(results, before, title):
    cell = lambda text: " ".join(str(text).split()).replace("|", "\\|")
    mean = sum(r["score"] for r in results) / len(results) if results else 0
    shared = [r for r in results if r["id"] in before]
    lines = [f"# {title}", "", f"Mean score {mean:.0%} over {len(results)} run{'s' * (len(results) != 1)}."
             + (f" The same questions scored {sum(before[r['id']]['score'] for r in shared) / len(shared):.0%} in the report before this one and {sum(r['score'] for r in shared) / len(shared):.0%} now." if shared else ""), "",
             "| Run | Score | Before | Minutes | Tokens | Did not pass |", "|---|---:|---:|---:|---:|---|"]
    for r in results:
        failed = [c["check"] for c in r["checks"] if c["passed"] is False]
        lines.append(f"| {cell(r['id'])} | {r['score']:.0%} | {format(before[r['id']]['score'], '.0%') if r['id'] in before else '—'} | {r['seconds'] / 60:.0f} | {r['tokens']:,} | {cell('; '.join(failed)) or 'nothing'} |")
    for r in results:
        lines += ["", f"## {r['id']}", "", *([r["question"], ""] if r.get("question") else []), "| | Check | Found |", "|---|---|---|"]
        lines += [f"| {'—' if c['passed'] is None else 'yes' if c['passed'] else '**no**'} | {cell(c['check'])} | {cell(c['found'])} |" for c in r["checks"]]
    return "\n".join(lines) + "\n"


def command(args):
    """`agen1 eval`: the exit code is 4 when a run scored below --least."""
    if args.list:
        for q in QUESTIONS:
            print(f"{q['id']:<10} {q['minutes']:>3} min  {q['question']}\n{'':19}tests {q['tests']}")
        print(f"\nAll of them take about {sum(q['minutes'] for q in QUESTIONS)} minutes.")
        return 0
    if args.score:
        missing = [str(d) for d in args.score if not (d / "state.json").is_file()]
        if missing:
            raise ValueError(f"Not a run directory: {', '.join(missing)}")
        results, before, folder = [score(d) for d in args.score], {}, None
    else:
        known = {q["id"]: q for q in QUESTIONS}
        if unknown := set(args.only) - known.keys():
            raise ValueError(f"Unknown question: {', '.join(sorted(unknown))}; choose from {', '.join(known)}")
        chosen = [q for q in QUESTIONS if not args.only or q["id"] in args.only]
        before = previous(args.folder)
        folder = args.folder / dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        folder.mkdir(parents=True)
        print(f"{len(chosen)} questions, about {sum(q['minutes'] for q in chosen) * args.scale:.0f} minutes. Report: {folder / 'EVAL.md'}", flush=True)
        results = []
        for q in chosen:
            print(f"\n{q['id']}: {q['question']}", flush=True)
            run_dir, started = folder / q["id"], time.monotonic()
            # Its own process, as a user starts it, and without memory, so that no run helps the next one.
            run_dir.mkdir()
            with open(folder / f"{q['id']}.log", "w", encoding="utf-8") as log:
                code = subprocess.run([sys.executable, "-m", "agen1", "run", q["question"], "--seconds", str(round(q["minutes"] * 60 * args.scale)), "--run-dir", str(run_dir),
                                       "--memory", "off", "--autopilot", "off", "--research-time", "auto", *args.options], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
            result = {**score(run_dir, q), "question": q["question"], "exit_code": code}
            results.append(result)
            failed = [c for c in result["checks"] if c["passed"] is False]
            print(f"  {result['score']:.0%} in {(time.monotonic() - started) / 60:.0f} min" + "".join(f"\n  no: {c['check']}" + (f" ({c['found']})" if c["found"] else "") for c in failed), flush=True)
            # Saved after every question: a stopped evaluation keeps what it has.
            atomic_json(folder / "eval.json", {"time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "options": args.options, "results": results})
            (folder / "EVAL.md").write_text(report(results, before, "agen1 evaluation"), encoding="utf-8")
    if args.score:
        print(report(results, before, "Scores of finished runs"))
    else:
        print(f"\nMean score {sum(r['score'] for r in results) / len(results):.0%}. Report: {folder / 'EVAL.md'}")
    return 4 if any(r["score"] < args.least for r in results) else 0
