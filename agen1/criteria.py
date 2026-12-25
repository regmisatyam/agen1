"""Success criteria that test what their hypothesis says.

A criterion (metric, goal, target) is sound when it accepts the value expected if the hypothesis is
true and rejects the value expected if it is false. In the December 15 run, "middle coverage is
lower" was registered as "maximize, at least 0.33": the measurement bore the hypothesis out
(0.213, p = 1e-28), the criterion called it refuted, and no agent could correct it. Here the
scientist states both expected values, the engine checks the criterion against them before anything
is registered, and an engineer who finds a criterion that cannot test its statement may amend it
in the open: the hypothesis gets a new revision, needs a fresh result, and the paper says so."""
import re

from .benchmarks import as_number, number
from .ways import a_kind, is_open


LESS = re.compile(r"\b(lower|less|fewer|smaller|shorter|slower|worse|below|under|at most|reduc\w+|decreas\w+|drop\w*|fall\w*|poor(?:ly)?|weak(?:ly|er)?|"
                  r"underperform\w*|degrad\w+|loses?|shrink\w*)\b", re.I)
MORE = re.compile(r"\b(higher|more|greater|larger|longer|faster|better|above|over|at least|improv\w+|increas\w+|rise\w*|strong(?:ly|er)?|"
                  r"outperform\w*|exceed\w*|gains?|grow\w*|beats?)\b", re.I)


def meets(value, goal, target):
    return value >= target if goal != "min" else value <= target


def sound(goal, target, if_true, if_false):
    """Whether the criterion accepts the value expected under the hypothesis and rejects the other."""
    return meets(if_true, goal, target) and not meets(if_false, goal, target)


def problem(h):
    """What is wrong with a hypothesis's criterion, or "". A measurement has none, so nothing can be wrong with it."""
    if is_open(h):
        return ""
    if_true, if_false, goal, target = h.get("if_true"), h.get("if_false"), h.get("goal", "max"), h.get("target")
    sign = "at least" if goal != "min" else "at most"
    if number(if_true) and number(if_false):
        if if_true == if_false:
            return f"{h['id']}: {h['metric']} is expected to be {if_true:g} whether the statement is true or false, so it cannot test it"
        if not number(target):
            return f"{h['id']}: there is no target, although {h['metric']} is expected to be {if_true:g} if the statement is true and {if_false:g} if it is false"
        if not meets(if_true, goal, target):
            return (f"{h['id']}: the criterion asks for {h['metric']} {sign} {target:g}, but if the statement is true the value is expected to be "
                    f"{if_true:g}, which fails it")
        if meets(if_false, goal, target):
            return (f"{h['id']}: the criterion {h['metric']} {sign} {target:g} is also met by {if_false:g}, the value expected if the statement is "
                    "false, so meeting it shows nothing")
        return ""
    missing = " and ".join(name for name in ("if_true", "if_false") if not number(h.get(name)))
    return f"{h['id']}: {missing} not given, so whether the criterion tests the statement cannot be checked"


def repair(h):
    """The hypothesis with a criterion that fits its expected values: the goal from their order, and
    the target kept when it lies between them, else halfway. Unchanged without two expected values."""
    if_true, if_false, target = h.get("if_true"), h.get("if_false"), h.get("target")
    if not (number(if_true) and number(if_false)) or if_true == if_false:
        return h
    goal = "max" if if_true > if_false else "min"
    if not (number(target) and sound(goal, target, if_true, if_false)):
        # Enough digits to lie strictly between the two values.
        target = float(f"{(if_true + if_false) / 2:.6g}")
    return {**h, "goal": goal, "target": target}


def suspicious(h):
    """A statement that claims less of something while its criterion asks for more, or the reverse.
    Only a reason to ask: "reduces error" may well be measured as a reduction to maximize."""
    less, more = bool(LESS.search(h["statement"])), bool(MORE.search(h["statement"]))
    if less == more or is_open(h):
        return ""
    if less and h.get("goal") == "max" or more and h.get("goal") == "min":
        return (f"{h['id']}: the statement speaks of {'less' if less else 'more'}, but the goal is to {'maximize' if h['goal'] == 'max' else 'minimize'} "
                f"{h['metric']}; check that the metric is defined so that this is right")
    return ""


def surprise(h, value):
    """What is remarkable about a measured value, given what was expected, or "". In the December 18 run a
    gap expected to be 2 if the statement is true and 0.3 if it is false came out at -0.85: not a missed
    target but the opposite effect, and nobody asked why."""
    if is_open(h):
        low, high = h.get("expected") or (None, None)
        outside = all(map(number, (value, low, high))) and not low <= value <= high
        return f"{h.get('metric')} = {value:.4g} lies outside what was expected before it was measured: {low:g} to {high:g}" if outside else ""
    if_true, if_false = h.get("if_true"), h.get("if_false")
    if not all(map(number, (value, if_true, if_false))) or if_true == if_false:
        return ""
    # 1 is the value expected if the statement is true, 0 the value if it is false.
    place = (value - if_false) / (if_true - if_false)
    expected = f"{if_true:g} was expected if the statement is true and {if_false:g} if it is false"
    if place <= -.5:
        return f"{h.get('metric')} = {value:.4g} runs opposite to the prediction: {expected}"
    if place >= 4:
        return f"{h.get('metric')} = {value:.4g} is far beyond the prediction: {expected}"
    return ""


def review(hypotheses):
    """The problems to put to the scientist before the criteria are registered."""
    return [text for h in hypotheses for text in (problem(h) or suspicious(h),) if text]


def amendment(h, goal, target, if_true, if_false, reason):
    """The hypothesis as the next revision with a corrected goal and target. Only two mistakes may be
    corrected: a missing target, and a goal that points away from what the statement predicts.
    Everything else would let a missed target be moved, so it raises ValueError."""
    if is_open(h):
        raise ValueError(f"{h['id']} is {a_kind(h)}: it has no criterion to correct")
    target, if_true, if_false = map(as_number, (target, if_true, if_false))
    if not all(map(number, (target, if_true, if_false))):
        raise ValueError("target, if_true, and if_false must be numbers: the values of the metric you expect if the statement is true and if it is false")
    if goal not in ("max", "min"):
        raise ValueError('goal must be "max" or "min"')
    if not isinstance(reason, str) or len(reason.strip()) < 30:
        raise ValueError("reason must say why the registered criterion cannot test the statement")
    old_goal, old_target = h.get("goal") or "max", h.get("target")
    registered = f"{h.get('metric')} {'at most' if old_goal == 'min' else 'at least'} {old_target}"
    if number(h.get("if_true")) and number(h.get("if_false")) and number(old_target) and sound(old_goal, old_target, h["if_true"], h["if_false"]):
        raise ValueError(f"The registered criterion ({registered}) was checked against the values expected before the experiment, "
                         f"{h['if_true']:g} if the statement is true and {h['if_false']:g} if it is false, so it stands. A result that misses it is refuted or inconclusive")
    if number(old_target) and (if_true > if_false) == (old_goal == "max"):
        raise ValueError(f"The registered criterion ({registered}) points the same way as the statement, so it stands: a target is not moved after "
                         "registration. A result that misses it is refuted or inconclusive")
    fixed = {**h, "goal": goal, "target": target, "if_true": if_true, "if_false": if_false}
    if wrong := problem(fixed):
        raise ValueError(f"The new criterion does not test the statement either. {wrong}")
    return {**fixed, "revision": h.get("revision", 1) + 1,
            "amended": {"reason": " ".join(reason.split())[:600], "from": {"metric": h.get("metric"), "goal": old_goal, "target": old_target}}}
