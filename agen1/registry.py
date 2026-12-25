"""Pre-registration: what counts as success is fixed before the results are seen.

preregistration.json holds each hypothesis, and each revision of one, as it stood before its
experiments ran, and each benchmark's metric, goal, and target as they stood at its first measured
value. A later change to a registered benchmark is a deviation: it is recorded with its time and
reported in the paper. The benchmark is still judged by the registered goal and target, or by the
new target when it is stricter, so lowering the bar after seeing a result changes nothing."""
import datetime as dt
import hashlib
import json
from pathlib import Path

from .storage import atomic_json
from .ways import is_open


FILE = "preregistration.json"
HYPOTHESIS_FIELDS = ("statement", "metric", "goal", "target", "baseline", "experiment", "analysis")
# The values the metric was expected to have, which show that the criterion tests the statement, the conditions
# the verdict depends on, and how the metric follows from them.
EXPECTED_FIELDS = ("kind", "expected", "if_true", "if_false", "conditions", "formula", "follows")
CRITERION_FIELDS = ("metric", "goal", "target", "hypothesis")


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def digest(entry):
    return hashlib.sha256(json.dumps(entry, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:16]


def stricter(goal, registered, current):
    """The harder of two targets for a goal; None means no target."""
    if registered is None or current is None:
        return registered if current is None else current
    return max(registered, current) if goal == "max" else min(registered, current)


def direction(goal, registered, current):
    if registered == current:
        return "same"
    if registered is None:
        return "stricter"
    if current is None:
        return "looser"
    return "stricter" if stricter(goal, registered, current) == current else "looser"


class Registry:
    def __init__(self, run_dir):
        self.path = Path(run_dir) / FILE

    def load(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        data = data if isinstance(data, dict) else {}
        for key, default in (("hypotheses", []), ("benchmarks", {}), ("deviations", []), ("superseded", [])):
            if not isinstance(data.get(key), type(default)):
                data[key] = default
        return data

    def save(self, data):
        atomic_json(self.path, data)

    def register_hypotheses(self, hypotheses):
        """Freeze each hypothesis revision not registered yet. A new revision also retires the
        registrations of its benchmarks: the revised experiment is registered afresh."""
        data, added = self.load(), []
        known = {(h.get("id"), h.get("revision", 1)) for h in data["hypotheses"]}
        for h in hypotheses:
            key = (h["id"], h.get("revision", 1))
            if key in known:
                continue
            entry = {"id": h["id"], "revision": key[1], **{field: h.get(field) for field in HYPOTHESIS_FIELDS},
                     **{field: h[field] for field in EXPECTED_FIELDS if h.get(field) is not None}, **({"amended": h["amended"]} if h.get("amended") else {}),
                     "registered": now()}
            entry["sha256"] = digest(entry)
            data["hypotheses"].append(entry)
            known.add(key)
            added.append(entry)
            for name, criterion in list(data["benchmarks"].items()):
                if criterion.get("hypothesis") == h["id"] and criterion.get("revision", 1) < key[1]:
                    data["superseded"].append({**criterion, "name": name, "superseded": now()})
                    del data["benchmarks"][name]
        if added:
            self.save(data)
        return added

    def record_amendment(self, old, new, measured):
        """A corrected criterion is a deviation from the pre-registration, reported like any other."""
        data = self.load()
        text = lambda h: f"{h.get('metric')} {'at most' if h.get('goal') == 'min' else 'at least'} {h.get('target')}"
        data["deviations"].append({"time": now(), "hypothesis": new["id"], "benchmark": f"hypothesis {new['id']}", "field": "criterion", "registered": text(old), "now": text(new),
                                   "direction": "amended", "after_measurement": measured, "reason": new["amended"]["reason"]})
        self.save(data)

    def record_conditions(self, hypothesis, registered, missing):
        """Registered conditions that never ran are a deviation, for as long as the hypothesis's latest result lacks them."""
        data, hid, revision = self.load(), hypothesis["id"], hypothesis.get("revision", 1)
        mine = lambda d: d.get("field") == "conditions" and d.get("hypothesis") == hid and d.get("revision", 1) == revision
        kept = [d for d in data["deviations"] if not mine(d)]
        if missing:
            kept.append({"time": now(), "hypothesis": hid, "revision": revision, "benchmark": f"hypothesis {hid}", "field": "conditions", "registered": ", ".join(registered),
                         "now": ", ".join(c for c in registered if c not in missing) or "none of them", "direction": "dropped", "not_run": missing})
        if kept != data["deviations"]:
            self.save({**data, "deviations": kept})

    @staticmethod
    def criterion_of(data, hypothesis):
        """The latest registered revision of a hypothesis, or {}."""
        return max((h for h in data["hypotheses"] if h.get("id") == hypothesis), key=lambda h: h.get("revision", 1), default={})

    @staticmethod
    def revision(data, hypothesis):
        return max((h.get("revision", 1) for h in data["hypotheses"] if h.get("id") == hypothesis), default=1)

    def judged(self, benchmarks, record=True):
        """The benchmarks as they are judged: each registered one keeps its registered goal and the
        stricter of its registered and current targets. Changes are recorded as deviations."""
        data, changed, judged = self.load(), False, []
        seen = {(d.get("benchmark"), d.get("field"), json.dumps(d.get("now"))) for d in data["deviations"]}
        for benchmark in benchmarks:
            registered = data["benchmarks"].get(benchmark["name"])
            own = self.criterion_of(data, benchmark.get("hypothesis"))
            if own.get("amended") and benchmark.get("metric") == own.get("metric"):
                # An amended hypothesis is judged by its amended criterion, whatever the manifest still says.
                judged.append({**benchmark, "goal": own["goal"], "target": own["target"]})
                continue
            if is_open(own) and benchmark.get("metric") == own.get("metric") and benchmark.get("target") is not None:
                # What is only measured cannot miss a target, whatever an engineer wrote into the manifest.
                benchmark = {**benchmark, "target": None}
            # A benchmark of the hypothesis's own metric is judged by the hypothesis's target when it names
            # none. This comes before the comparison below, which would call the missing target a change.
            if benchmark.get("target") is None and own.get("target") is not None and benchmark.get("metric") == own.get("metric"):
                benchmark = {**benchmark, "goal": own.get("goal") or "max", "target": own["target"]}
            if registered is None:
                judged.append(benchmark)
                continue
            for field in CRITERION_FIELDS:
                if benchmark.get(field) == registered.get(field):
                    continue
                key = (benchmark["name"], field, json.dumps(benchmark.get(field)))
                if key in seen:
                    continue
                seen.add(key)
                changed = True
                data["deviations"].append({
                    "time": now(), "benchmark": benchmark["name"], "field": field, "registered": registered.get(field), "now": benchmark.get(field),
                    "direction": direction(registered.get("goal"), registered.get("target"), benchmark.get("target")) if field == "target" else "changed"})
            if benchmark.get("metric") == registered.get("metric"):
                benchmark = {**benchmark, "goal": registered.get("goal", "max"),
                             "target": (stricter(registered.get("goal"), registered.get("target"), benchmark.get("target"))
                                        if benchmark.get("goal") == registered.get("goal") else registered.get("target"))}
            judged.append(benchmark)
        if changed and record:
            self.save(data)
        return judged

    def register_benchmarks(self, benchmarks, results):
        """Freeze each benchmark's criterion at its first measured value."""
        data = self.load()
        values = {r["name"]: r["value"] for r in results if r.get("value") is not None}
        added = False
        for benchmark in benchmarks:
            if benchmark["name"] in values and benchmark["name"] not in data["benchmarks"]:
                data["benchmarks"][benchmark["name"]] = {**{field: benchmark.get(field) for field in CRITERION_FIELDS},
                                                         "revision": self.revision(data, benchmark.get("hypothesis")),
                                                         "registered": now(), "first_value": values[benchmark["name"]]}
                added = True
        if added:
            self.save(data)

    def summary(self):
        data = self.load()
        return {"hypotheses": [{k: h.get(k) for k in ("id", "revision", "metric", "goal", "target", "registered", "sha256")} | ({"kind": h["kind"]} if h.get("kind") else {}) | ({"amended": h["amended"]} if h.get("amended") else {}) for h in data["hypotheses"]],
                "benchmarks": data["benchmarks"], "deviations": data["deviations"]}
