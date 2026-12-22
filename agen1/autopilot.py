"""Autopilot: what a run does when its paper is written.

A run used to end there, with most of its time unused: one ended after 46 minutes of 24 hours, with its largest
effect unexplained. Now the scout (scout.py) asks what the results make worth doing next, and

- with autopilot on, the lab goes on with the best idea, as another iteration of the study, until the time is up,
  nothing is worth it, or you stop it;
- with autopilot on suggest, the ideas wait for you.

An idea you choose comes first either way, and is taken up even when autopilot is off. A round is an ordinary
refinement (--refine I3): the iteration before it is archived, its results stand, and the paper covers the whole study."""
from dataclasses import replace
import time

from . import ideas
from .engine_base import hours


# Seconds a further round needs, and the share of a token budget.
ROUND, ROUND_TOKENS = 900, .1
# Rounds in a row that decided nothing, after which the lab stops choosing for itself.
IN_VAIN = 2


def in_vain(run_dir):
    """How many of the ideas the lab took up last came to nothing, in a row."""
    count = 0
    for idea in sorted((i for i in ideas.load(run_dir) if i.get("taken")), key=lambda i: i["taken"], reverse=True):
        if idea["status"] != "failed":
            break
        count += 1
    return count


def decide(engine, mode):
    """What comes after this iteration: {"idea": "I3", "title": ..., "chosen_by": ...} to go on with, or {"end": why}.
    Either way with the tokens this round used."""
    config, left, used = engine.config, max(0, engine.deadline - time.monotonic()), {"tokens": engine.llm.tokens}
    chosen = ideas.waiting(config.run_dir)
    picked = next((i for i in ideas.load(config.run_dir) if i.get("pick") and i["status"] == "new"), None)
    idea = chosen[0] if chosen else picked if mode == "on" else None
    spent = config.max_tokens and engine.llm.tokens > (1 - ROUND_TOKENS) * config.max_tokens
    if engine.stop.is_set():
        why = "You stopped the run"
    elif idea is None:
        why = {"on": engine.scout.reason or "Nothing on the list is worth the time", "suggest": "What comes next is your choice", "off": "The study is finished"}[mode]
    elif engine.budget_exhausted or spent:
        why = "The token budget is used up"
    elif left < ROUND:
        # Asked for ideas only, with no time for more, the lab has done its work.
        why = "What comes next is your choice" if config.look_ahead and config.hours * 3600 <= ROUND else f"{hours(left)} left is too little for another round"
    elif not chosen and in_vain(config.run_dir) >= IN_VAIN:
        why = f"The last {IN_VAIN} ideas decided nothing, so the next one is your choice"
    else:
        return {"idea": idea["id"], "title": idea["title"], "chosen_by": "you" if chosen else "autopilot", **used}
    return {"end": why, **({"waiting": idea["id"]} if idea else {}), **used}


def next_round(whole, summary, seconds, tokens):
    """The configuration of the round that follows, or None when the run ends. whole: what the user started, whose time
    and tokens cover every round; seconds and tokens: what the rounds before used of them."""
    idea, left = (summary.get("next") or {}).get("idea"), whole.hours * 3600 - seconds
    if not idea or left < ROUND / 2 or whole.write_only:
        return None
    return replace(whole, refine=idea, hours=left / 3600, max_tokens=max(1, whole.max_tokens - tokens) if whole.max_tokens else 0,
                   hypotheses=[], proposal=[], material=[], write_only=False, look_ahead=False)
