"""Build phase: turn the research into hypotheses, then into code, benchmarks, and measured results.

A scientist proposes testable hypotheses from the evidence (analyst digests of it when it
outgrows the window). Then a team works in run_dir/project with a real terminal:

- the lead plans the rest of the build as small, self-contained steps (workplan.py), from a
  compact view of the project: the hypotheses, recorded results, benchmark standings, earlier
  reports, and the file list. It revises the plan when a step fails or the plan runs out;
- each step goes to a fresh engineer with only what that step needs. Its conversation is
  compacted when it nears the context limit, and it ends with a report the lead plans from.
  The engine checks the step's conditions itself before it counts as done.

Benchmarks come first, so the user can check progress at any time. The engine re-runs them on
a snapshot every --bench-interval seconds and commits the project to git at each run, so every
score is tied to the code that produced it."""
from urllib.parse import urlsplit

from .build_shared import *  # noqa: F401,F403
from .build_shared import (asyncio, dt, hashlib, json, os, Path, re, shutil, time, traceback, evidence, integrity, refine, skeptic, history, number,
                           standings, brief_run, Conversation, markdown_table, machine_summary, atomic_json, dataclass)
from .build_tools import BuildTools, read_table, summarize  # noqa: F401
from .tools import BROWSER_HELP
from . import criteria, ideas, ways
from .aims import fallback, for_idea, said, scientist_prompt
from .counsel import HELP as ASK_HELP
from .mind import result_lines


# Seconds a whole board may take and still be run automatically beside a background job.
BUSY_BOARD = 60
# Least build time, in seconds, for the skeptic's look at the designs, and for its findings on the results to be acted on.
DESIGN_REVIEW, RESULTS_REVIEW = 600, 300
MAX_RESULT_REVIEWS = 3
# Times the engine has the outdated figures and tables made again, and the least build time for it, in seconds.
MAX_REDRAWS, REDRAW = 4, 120
# Hypotheses in one round of follow-ups, and the build time it needs: seconds, and a share of the whole build.
FOLLOW_UP_MOST, FOLLOW_UP_SECONDS, FOLLOW_UP_SHARE = 2, 1800, .15
# Least build time, in seconds, for testing what an exploration found.
CONFIRM_SECONDS = 300
# Failed tasks in a row that start a search for another way, and searches in one build.
FAILURES, MAX_SEARCHES = 2, 8
# Failures of the model: another way to the goal would meet them too.
NOT_THE_WORK = re.compile(r"replies in a row were not a usable|Last error: ActionFormatError\b|Model returned empty|LLM token budget")
BLOCKED = re.compile(r"\W*blocked\b", re.I)
# What a step does with each kind of aim, for a plan made by rule.
DOING = {"hypothesis": "Test", "measurement": "Measure", "exploration": "Explore", "requirement": "Build and check", "derivation": "Check", "replication": "Repeat"}


class BuildPhase:
    def __init__(self, engine, tools=None):
        self.engine = engine
        self.tools = tools or BuildTools(engine)
        self.state = None
        self.task = None
        self.reports = []
        self.failed_tasks = 0
        self.lead_note = ""
        self.lead_reason = ""
        self.done_refusals = 0
        self.benchmark_tasks_forced = 0
        self.last_fingerprint = None
        self.git = False
        self.commit = ""
        # Integrity: code reviews, the clean-copy reproduction, and the end of the build phase.
        self.code_review = None
        self.reviews = 0
        self.reviewed_fingerprint = None
        self.reproduction = None
        # The skeptic's reading of the results, and rounds of hypotheses that explain them (see skeptic.py).
        self.results_review = None
        self.result_reviews = self.follow_ups = 0
        self.reviewed_results = None
        self.build_end = None
        self.build_seconds = 0
        # Each task's words, beside self.reports, to spot repeats; and tasks in a row without progress.
        self.task_words = []
        self.stale = 0
        self.last_mark = None
        # The build's real end while a task works with less, so that its results can still be recorded.
        self.held = None
        self.flat_cache, self.missing_cache = (None, []), (None, {})
        self.workplan = WorkPlan(engine.config.run_dir, self.tools)
        self.extensions = self.redraws = 0
        self.hashes = {}
        self.record_step_added = False
        # Other ways: what the lead still has to be told of them, searches made, designs whose undecided result had its second
        # chance, and ideas the lead was told of.
        self.ways, self.searches, self.second_looks, self.offered = "", 0, set(), set()
        # Whether this session began an iteration, rather than going on with one.
        self.new_iteration = False

    @property
    def hypotheses(self):
        return self.tools.hypotheses

    @property
    def way(self):
        """How this study goes about its question (ways.py). A build has aims even where the engine decided nothing."""
        way = self.engine.way
        return way if way.code else ways.WAYS["test"]

    async def objections(self, hypotheses):
        """What would keep these experiments from answering their questions, before they are registered; [] when there
        is too little time to ask, or no answer."""
        e = self.engine
        if not hypotheses or e.remaining() < DESIGN_REVIEW:
            return []
        missing = [f"{h['id']}: no conditions are given: name each system, dataset, or setting its verdict depends on, and in formula how {h['metric']} follows from them"
                   for h in hypotheses if not h.get("conditions") and kind_of(h).name != "derivation"]
        # A live draft listed "matched Nepali Wikipedia docs" as a condition: no result is ever labelled so.
        missing += [f"{h['id']}: these conditions are descriptions, not labels: {', '.join(map(repr, wordy))}. Name only the alternatives that are compared, each with the label it will "
                    "have in the results; move what they share, and what explains them, to the experiment" for h in hypotheses if (wordy := skeptic.descriptions(h.get("conditions") or []))]
        try:
            found = await skeptic.review_designs(e, hypotheses)
        except Exception as error:
            e.journal.event("skeptic", "error", f"The designs were not reviewed: {type(error).__name__}: {error}")
            return missing
        e.journal.event("skeptic", "review", f"Design review: {len(found)} problems" + "".join(f" | {skeptic.design_line(i)[:300]}" for i in found), problems=found)
        return missing + [skeptic.design_line(i) for i in found]

    async def draft(self, messages, read, settled=(), decline=""):
        """The scientist's hypotheses, checked before they are registered. Criteria that cannot test their statement, and
        what the skeptic objects to, are sent back once; then criteria are repaired from the expected values.
        read: turns the reply's items into hypotheses. settled: earlier hypotheses, which stand where the reply leaves
        them as they are. decline: the key under which the scientist may say why it proposes none. Returns (hypotheses, that reason)."""
        e, hypotheses, draft, asked = self.engine, [], [], False
        for attempt in range(3):
            try:
                response = await e.bounded_chat("scientist", messages, structured=True)
                data = extract_json(response)
                items = data.get("hypotheses") or data.get("aims")
                if decline and not items and isinstance(data.get(decline), str) and data[decline].strip():
                    return [], " ".join(data[decline].split())[:400]
                hypotheses = read(items)
                if not hypotheses:
                    raise ValueError("No usable aims in the reply")
                if asked:
                    break
                fresh = [h for h in hypotheses if h not in settled]
                wrong = criteria.review(fresh) + await self.objections(fresh)
                if not wrong:
                    break
                asked, draft = True, hypotheses
                e.journal.event("scientist", "recovery", f"Checking the {called(hypotheses, 2)} again: " + " | ".join(wrong)[:1200])
                messages = messages + [{"role": "assistant", "content": response},
                                       {"role": "user", "content": f"These {called(hypotheses, 2)} have problems:\n" + "\n".join(f"- {text}" for text in wrong)
                                        + f"\nReturn the complete JSON again with every {called(hypotheses, 1)}, changing only what is needed to fix them. If something is right as it is, keep it. "
                                        "Where the sources already settle a statement, put a sharper one in its place."}]
            except Exception as ex:
                if e.stop.is_set() or e.remaining() <= 0:
                    break
                e.journal.event("scientist", "recovery", f"Attempt {attempt + 1} to set up the aims failed: {type(ex).__name__}: {ex}")
                if draft or attempt == 1:
                    break
        # A failed second look does not lose the hypotheses of the first.
        hypotheses = list(hypotheses or draft)
        for i, h in enumerate(hypotheses):
            hypotheses[i] = fixed = criteria.repair(h) if h not in settled else h
            if fixed is not h and (fixed["goal"], fixed["target"]) != (h["goal"], h["target"]):
                e.journal.event("scientist", "recovery", f"{h['id']}: the criterion now asks for {h['metric']} {'at most' if fixed['goal'] == 'min' else 'at least'} "
                                f"{fixed['target']:g}, between the values expected if the statement is true ({h['if_true']:g}) and false ({h['if_false']:g})")
        return hypotheses, ""

    async def hypothesize(self):
        """The hypotheses to test, or whatever aims the way of working has, or [] when agen1 may decide that and no
        experiment here would answer the question."""
        e, config, way = self.engine, self.engine.config, self.way
        path = config.run_dir / "hypotheses.json"
        supplied = [h.strip() for h in config.hypotheses]
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            saved = data["hypotheses"]
            saved = saved if isinstance(saved, list) and all(isinstance(h, dict) and h.get("id") and h.get("statement") for h in saved) else []
        except (OSError, ValueError, KeyError, TypeError):
            data, saved = {}, []
        # A refinement revises the earlier iteration's hypotheses once; a resumed refinement keeps its revision.
        iteration = e.refinement["iteration"] if e.refinement else None
        previous = saved if iteration and data.get("iteration") != iteration and not supplied else []
        self.new_iteration, idea = bool(previous), e.idea
        if saved and not supplied and not previous:
            e.journal.event("scientist", "hypotheses", f"Continuing with {said(saved)} saved in hypotheses.json", hypotheses=saved)
            return saved
        outcomes = refine.current_results(previous, self.tools.results) if previous else {}
        known = e.store.state["sources"].keys()
        # Every finding when it fits half the window, else analyst digests of all of them.
        evidence = await e.context.evidence(min(e.context.window() // 2, 150_000))
        most = min(config.max_hypotheses, e.strategy.get("max_hypotheses") or config.max_hypotheses)
        if config.decide:
            # One hypothesis tested properly says more than three begun: a 12-minute run planned three and recorded one.
            most = min(most, max(1, int(e.remaining() / PER_HYPOTHESIS)))
        if idea:
            most = min(most, FOLLOW_UP_MOST)
        system, one, many = scientist_prompt(most, way), ways.KINDS[way.kind].name, ways.KINDS[way.kind].many
        if previous and idea:
            system += (f" This iteration takes up one idea, {idea['id']}, given below. The earlier hypotheses and their outcomes, under 'Earlier hypotheses', stand; build on them and do not "
                       f"repeat them. Give the {for_idea(most, way)} {'whose test decides' if one == 'hypothesis' else 'that decide'} the idea. When the idea is to settle an earlier hypothesis that is inconclusive or "
                       'untested, return it in full with "revises":"H2" and a design that avoids what went wrong.')
        elif previous:
            system += (" This is a refinement: the earlier iteration's hypotheses and outcomes are under 'Earlier hypotheses'. For each supported "
                       '(answered, met) hypothesis, return {"keep":"H1"} and nothing else. For each refuted, inconclusive, or untested one, either revise it, '
                       'returning a full hypothesis with "revises":"H2" whose design fixes what went wrong (a better experiment, implementation, '
                       "baseline, scale, or more trials), or replace it with a better hypothesis from the new findings. Say in each rationale what "
                       f"changed and why. Give at most {config.max_hypotheses} revised or new hypotheses.")
        if supplied:
            system += " The user gave the hypothesis statements: return exactly one entry per statement, in the same order, keeping each statement verbatim, and design its test."
        # agen1 chose to build before it had read anything; now that it has, it may find nothing to test.
        optional = config.decide and not config.must_build and config.way == "auto" and not supplied and (bool(idea) or not previous and not e.refinement)
        if optional and idea:
            system += (' If reading answers the idea, or no program run here could, return {"no_experiment":"why"} instead of inventing a test.')
        elif optional:
            system += (' If, with this evidence, no program run here could help answer the question (the answer is already established, or the needed data, hardware, or '
                       'people are not available), return {"no_experiment":"why"} instead of inventing a test.')
        guidance = e.guidance(6000)
        user = (f"Topic: {config.topic}\nBuild seconds available: {e.remaining():.0f}\n" + (f"{guidance}\n" if guidance else "") + (f"{thoughts}\n" if (thoughts := e.mind.design_text()) else "")
                + (f"User hypotheses: {json.dumps(supplied)}\n" if supplied else "")
                + (f"Earlier hypotheses: {json.dumps([{**{k: h[k] for k in ('id', 'kind', 'statement', 'experiment', 'baseline', 'metric') if h.get(k)}, 'outcome': {**{k: outcomes[h['id']].get(k) for k in ('verdict', 'summary', 'metrics')}, 'verdict': word(h, outcomes[h['id']]['verdict'])} if h['id'] in outcomes else 'untested'} for h in previous])[:8000]}\n" if previous else "")
                + (f"Long-term memory from earlier runs (unverified): {json.dumps(e.recalled)[:6000]}\n" if e.recalled else "")
                + f"Evidence: {json.dumps(evidence)}")
        def read(items):
            if not previous:
                return [{**h, "idea": idea["id"]} if idea else h for h in normalize_hypotheses(items, supplied, known, most, way.kind)]
            found = revise_hypotheses(items, previous, outcomes, known, most if idea else config.max_hypotheses, idea["id"] if idea else "", way.kind)
            # An iteration that takes up an idea has to add something to the study.
            return found if not idea or any(h not in previous for h in found) else []
        hypotheses, declined = await self.draft([{"role": "system", "content": system}, {"role": "user", "content": user}], read, previous, "no_experiment" if optional else "")
        if declined:
            e.declined = declined
            e.journal.event("scientist", "decision", f"No experiment: {declined}")
            return []
        if not hypotheses and idea:
            hypotheses = read([{"statement": idea["title"], "rationale": idea.get("why"), "citations": idea.get("sources"), "experiment": idea["how"]}])
            e.journal.event("scientist", "recovery", f"Testing {idea['id']} as it stands on the list", hypotheses=hypotheses)
        if not hypotheses and previous:
            hypotheses = retest(previous, outcomes)
            e.journal.event("scientist", "recovery", "Could not revise the hypotheses; testing the unsupported ones again", hypotheses=hypotheses)
        if not hypotheses:
            hypotheses = normalize_hypotheses([], supplied, known, config.max_hypotheses) or [
                {**h, "origin": "fallback", "rationale": f"Fallback: the model did not produce {many}."} for h in normalize_hypotheses([fallback(way, config.topic)], [], {}, 1)]
            e.journal.event("scientist", "recovery", f"Using fallback {many}", hypotheses=hypotheses)
        atomic_json(path, {"topic": config.topic, "created": now(), **({"iteration": iteration} if iteration else {}), "hypotheses": hypotheses})
        await self.announce([h for h in hypotheses if h not in previous] if idea else hypotheses)
        return hypotheses

    async def announce(self, hypotheses):
        e, config = self.engine, self.engine.config
        e.journal.event("scientist", "hypotheses", f"{said(hypotheses)} saved to hypotheses.json: " + " | ".join(
            f"{h['id']}{' (revision ' + str(h['revision']) + ')' if h.get('revision', 1) > 1 else ''}: {h['statement'][:160]}" for h in hypotheses), hypotheses=hypotheses)
        for h in hypotheses:
            await e.memory.remember(f"{kind_of(h).name.capitalize()} for '{config.topic[:200]}': {h['statement']} Planned test: {h['experiment'][:600]}",
                                    "hypothesis", topic=config.topic[:200], run=config.run_dir.name)

    def register(self):
        if registered := self.tools.benchmarks.registry.register_hypotheses(self.hypotheses):
            self.engine.journal.event("scientist", "preregistration", f"Registered {said(registered)} with their metrics, targets, conditions, and analysis plans "
                                      "before their experiments ran (preregistration.json)", registered=registered)

    async def follow_up(self):
        """With every result in and reviewed, and time left, hypotheses that explain the results: why the main effect
        happens, and where it stops. The December 18 run stopped here, after 46 minutes of 24 hours, with its largest
        effect unexplained. Returns True when new hypotheses were registered."""
        e, config, tools = self.engine, self.engine.config, self.tools
        # A resumed build counts the follow-ups of the sessions before it, and an iteration that takes up an idea only that idea's.
        own = {"idea": e.idea["id"]} if e.idea else {}
        made = sum(h.get("origin") == "follow-up" and h.get("idea") == own.get("idea") for h in self.hypotheses)
        # What an exploration found is only a guess until it was tested, so this half of it does not wait for spare time.
        confirm = self.unconfirmed(own.get("idea")) if not self.follow_ups else []
        enough = 10 if config.demo else CONFIRM_SECONDS if confirm else max(FOLLOW_UP_SECONDS, FOLLOW_UP_SHARE * self.build_seconds)
        if (not confirm and (self.follow_ups >= config.follow_ups or made >= FOLLOW_UP_MOST * config.follow_ups) or config.hypotheses or not tools.latest_results() or e.stop.is_set()
                or e.budget_exhausted or e.remaining() < enough):
            return False
        self.follow_ups += 1
        findings = [skeptic.finding_line(f) for f in (self.results_review or {}).get("findings", [])]
        measured = await asyncio.to_thread(skeptic.measurements, tools.project)
        # Think first: what the results mean may call for another way of working than the one that made them.
        thought = await e.mind.after_results(result_lines(self.hypotheses, tools.latest_results().values()), measured, "\n".join("- " + f for f in findings))
        way = self.way if (thought or {}).get("turned") and not confirm else ways.WAYS["test"]
        known, first = e.store.state["sources"].keys(), 1 + max(map(hypothesis_number, self.hypotheses))
        statement = lambda h: words_of({"title": h["statement"]})

        def read(items):
            fresh = []
            for item in items if isinstance(items, list) else []:
                for h in normalize_hypotheses([item], [], known, 1, way.kind):
                    if len(fresh) < FOLLOW_UP_MOST and not any(similarity(statement(h), statement(other)) >= REPEAT_SIMILARITY for other in self.hypotheses + fresh):
                        follows = ways.same_id([o["id"] for o in self.hypotheses], item.get("follows"))
                        fresh.append({**renumbered(h, first + len(fresh)), "origin": "follow-up", **own, **({"follows": follows} if follows else {})})
            return fresh
        by_id = {h["id"]: h for h in self.hypotheses}
        results = [{"statement": r["statement"], **{k: r.get(k) for k in ("hypothesis", "verdict", "summary", "metrics", "surprise") if r.get(k)}, "verdict": word(by_id.get(r["hypothesis"]), r["verdict"]),
                    "conditions": skeptic.conditions_text(r.get("conditions"))} for r in tools.latest_results().values()]
        guidance, evidence = e.guidance(6000), await e.context.evidence(min(e.context.window() // 2, 150_000))
        user = (f"Topic: {config.topic}\nBuild seconds available: {e.remaining():.0f}\n" + (f"{guidance}\n" if guidance else "")
                + f"Results so far: {json.dumps(results, ensure_ascii=False)}\nMeasurements:\n{measured}\n"
                + ("Reviews of these results:\n" + "\n".join("- " + f for f in findings) + "\n" if findings else "") + (f"{e.mind.explanations_text()}\n" if thought else "") + f"Evidence: {json.dumps(evidence)}")
        most = min(FOLLOW_UP_MOST, max(1, int(e.remaining() / PER_HYPOTHESIS))) if confirm else FOLLOW_UP_MOST
        # What follows explains the first results, so it is a hypothesis unless its entry, or a new way of working, says otherwise.
        system = scientist_prompt(most, way) + "\n" + (skeptic.CONFIRM if confirm else skeptic.FOLLOW_UP.replace("first hypotheses have been tested", f"first {called(self.hypotheses, 2)} have been "
                                                                                   + ("tested" if self.way.id == "test" else "settled"))).replace("{most}", str(most))
        if self.way.then and not confirm and way.id == "test":
            system += f"\nThis study works like this: {self.way.title.lower()}. {self.way.then}"
        fresh, enough = await self.draft([{"role": "system", "content": system}, {"role": "user", "content": user}], read, decline="enough")
        if not fresh:
            # Asked and answered: the results explain themselves, or nothing that can run here would change them.
            self.follow_ups = config.follow_ups
            e.journal.event("scientist", "decision", "No follow-up experiment: " + (enough or "no new hypothesis was proposed"))
            return False
        tools.hypotheses.extend(fresh)
        path = config.run_dir / "hypotheses.json"
        atomic_json(path, {**(refine.read_json(path, {}) or {"topic": config.topic}), "hypotheses": self.hypotheses})
        await self.announce(fresh)
        self.register()
        names = ", ".join(h["id"] for h in fresh)
        self.lead_note = (f"The first results are in and were reviewed. To {'test what stood out in them on fresh data' if confirm else 'explain them'}, {names} {'were' if len(fresh) > 1 else 'was'} registered and "
                          f"{'have' if len(fresh) > 1 else 'has'} no result yet. Plan the steps {'they need' if len(fresh) > 1 else 'it needs'}: a benchmark of the metric, a pilot, the full experiment "
                          "with every registered condition, the recorded result, and a figure or table. Build on the code and data that are there. Leave finished results alone.")
        return True

    def unconfirmed(self, idea=None):
        """The explorations of this iteration with a result, while nothing yet tests what they found."""
        own, latest = [h for h in self.hypotheses if h.get("idea") == idea], self.tools.latest_results()
        return [h for h in own if latest.get(h["id"], {}).get("verdict") == "answered"] if own and all(kind_of(h).name == "exploration" for h in own) else []

    # --- Other ways ---------------------------------------------------------------------------

    async def search(self, title, trouble, ids):
        """Have the scout look for another way (scout.py). ids: the hypotheses the trouble is about. Returns the ideas it found."""
        e, seconds = self.engine, self.engine.scout.allowance()
        if not seconds or self.searches >= MAX_SEARCHES:
            return []
        self.searches += 1
        designs = [{k: h.get(k) for k in ("id", "statement", "experiment", "baseline", "conditions", "analysis", "metric", "goal", "target") if h.get(k) is not None} for h in self.hypotheses if h["id"] in ids]
        e.journal.event("supervisor", "intervention", f"Looking for another way before more of the same: {title}")
        found = await e.scout.fallback(title, trouble + (f"\nThe registered designs it is about: {json.dumps(designs, ensure_ascii=False)}" if designs else "")
                                       + f"\nThe project as it is:\n{self.project_view(40)[:6000]}", seconds)
        if not found:
            e.journal.event("supervisor", "intervention", f"No other way was found: {e.scout.reason}")
        return found

    def offer(self, found, opening, closing=""):
        """Put ideas before the lead, beside whatever else it has to be told."""
        self.offered.update(i["id"] for i in found)
        note = (f"{opening}\n" + "\n".join(ideas.text(i) for i in found) + f"\nPlan with the one that fits best, unless you know a better way, and put its ID in each of its steps: \"idea\":\"{found[0]['id']}\". "
                "Registered targets and conditions stay as they are, and what a way changes in the meaning of a result is said in that result." + closing)
        self.ways = "\n\n".join(part for part in (self.ways, note) if part)

    def ours(self, hid):
        """Whether a hypothesis is this iteration's work. One that takes up an idea leaves the results before it alone: they were
        reviewed when they were made, and going over them again would take the time the idea needs."""
        idea = self.engine.idea
        return not idea or any(h["id"] == hid and h.get("idea") == idea["id"] for h in self.hypotheses)

    def stopped_at_the_work(self, report):
        """Whether a task ended because of the work itself, not for want of a usable reply or of the model's server."""
        text, server = report["report"], urlsplit(self.engine.config.base_url).netloc
        return text.startswith("Repeated") or not (NOT_THE_WORK.search(text) or f"HTTPError: Connection failed to {server.rpartition(':')[0] or server}" in text)

    def your_ways(self):
        """Ways around a failure that you chose from the list while the build runs: the lead plans with each once."""
        own = (self.engine.idea or {}).get("id")
        if found := [i for i in ideas.waiting(self.engine.config.run_dir) if i["kind"] == "fallback" and i["id"] not in self.offered | {own}]:
            self.engine.journal.event("supervisor", "intervention", "You chose " + ", ".join(f"{i['id']} ({i['title'][:100]})" for i in found) + "; the lead plans with it now")
            self.offer(found, "The user chose this from the list of ideas:")
        return bool(found)

    async def way_out(self, report, failures):
        """After a task: when the work keeps failing, is blocked, or changes nothing, another way instead of another attempt. Returns whether one was found."""
        recent = self.reports[-max(failures, self.stale, 1):]
        about_work = any(map(self.stopped_at_the_work, recent))
        if BLOCKED.match(report["report"]):
            title, recent = f"Another way past what blocks '{report['title'][:100]}'", [report]
        elif failures and failures % FAILURES == 0 and about_work:
            title = f"Another way after {failures} failed tasks in a row"
        elif self.stale and self.stale % STALE_REDIRECT == 0 and about_work:
            title = f"Another way after {self.stale} tasks that changed nothing"
        else:
            return False
        trouble = "\n".join(self.report_line(r, 1800) + (f"\n  Last actions: {'; '.join(r['actions'][-6:])}" if r.get("actions") else "") for r in recent[-5:])
        found = await self.search(title, trouble, {r["hypothesis"] for r in recent})
        if found:
            self.offer(found, "The lab's scout looked for other ways around what failed, best first:")
        return bool(found)

    async def second_look(self):
        """A hypothesis that stayed undecided gets a second chance, once, when the scout finds a better way to decide it and there is
        time for it. Of 51 hypotheses in earlier runs six ended as inconclusive, three of them with more than 30 hours left."""
        e, latest = self.engine, self.tools.latest_results()
        open_now = [h for h in self.hypotheses if latest.get(h["id"], {}).get("verdict") == "inconclusive" and (h["id"], h.get("revision", 1)) not in self.second_looks and self.ours(h["id"])]
        if not open_now or e.remaining() < max(FOLLOW_UP_SECONDS, FOLLOW_UP_SHARE * self.build_seconds):
            return False
        self.second_looks.update((h["id"], h.get("revision", 1)) for h in open_now)
        ids = [h["id"] for h in open_now]
        trouble = "\n".join(f"{h['id']} stayed undecided. What was recorded: {latest[h['id']]['summary']}\n  Measured: {json.dumps(latest[h['id']].get('metrics'), default=str)[:1500]}" for h in open_now)
        found = await self.search(f"Another way to decide {', '.join(ids)}", trouble, set(ids))
        if not found:
            return False
        self.tools.question(ids)
        self.offer(found, f"{', '.join(ids)} {'is' if len(ids) == 1 else 'are'} still undecided. The lab's scout looked for a better way to decide {'it' if len(ids) == 1 else 'them'}, best first:",
                   " Then record the result again with what the new measurement shows, also when it is once more inconclusive.")
        return True

    def mark_idea(self, step, report=None):
        """Keep the list of ideas in step with the build: an idea is being tried, worked, or did not."""
        run_dir = self.engine.config.run_dir
        idea = next((i for i in ideas.load(run_dir) if i["id"] == step.get("idea")), None)
        # The idea an iteration takes up is concluded from its results, not from one step.
        if idea is None or idea["status"] == "dismissed" or idea["id"] == (self.engine.idea or {}).get("id"):
            return
        if report is None:
            ideas.update(run_dir, idea["id"], status="working")
        elif step["status"] == "failed":
            ideas.update(run_dir, idea["id"], status="failed", outcome=ideas.clip(report["report"], 500))
        elif step["status"] == "done" and not any(s.get("idea") == idea["id"] and s["status"] in ("pending", "running") for s in self.workplan.steps):
            ideas.update(run_dir, idea["id"], status="done", outcome=ideas.clip(report["report"], 500))

    def standings(self):
        tools = self.tools
        if not (tools.project / MANIFEST).exists():
            return f"none yet: {MANIFEST} has not been written"
        try:
            tools.benchmarks.manifest()
        except ValueError as error:
            return f"{MANIFEST} is invalid: {error}"
        rows = tools.benchmarks.summary()
        return json.dumps(rows) if rows else f"defined in {MANIFEST} but not run yet"

    def gaps(self):
        """Hypotheses without a benchmark of their own metric; {} while there is no valid manifest."""
        try:
            return self.tools.benchmarks.coverage(self.hypotheses) if (self.tools.project / MANIFEST).exists() else {}
        except ValueError:
            return {}

    def project_view(self, limit=80):
        tools = self.tools
        files, more = tools.tree(limit)
        results = {hid: {"verdict": r["verdict"], "summary": r["summary"][:300]} for hid, r in tools.latest_results().items()}
        return (f"Recorded results: {json.dumps(results) if results else 'none yet'}; untested: {json.dumps(tools.untested()) if tools.untested() else 'none'}\n"
                f"Benchmarks: {self.standings()}\n"
                + (f"Hypotheses no benchmark measures: {json.dumps(gaps)}\n" if (gaps := self.gaps()) else "") +
                f"Figures and tables for the paper: {json.dumps([a['id'] + ': ' + a['source'] for a in tools.artifacts]) if tools.artifacts else 'none yet'}\n"
                f"Background processes: {json.dumps(tools.processes.summary()) if tools.processes.running else 'none'}\n"
                + (f"Results a review questioned, to be produced and recorded again: {', '.join(doubted)}\n" if (doubted := tools.doubted()) else "")
                + (f"Registered conditions that nothing saved so far measures: {json.dumps(missing, ensure_ascii=False)}\n" if (missing := self.missing_conditions()) else "")
                + (f"Outcomes that never vary in the saved results (fix the design, or report them as uninformative):\n"
                   + "\n".join("- " + integrity.flat_line(item) for item in flat) + "\n" if (flat := self.flat_outcomes()[:6]) else "")
                + ("Figures and tables to make again, because their data has changed:\n" + "\n".join("- " + line for line in evidence.outdated_lines(old)[:8]) + "\n" if (old := tools.outdated()) else "")
                + ("Faults the engine found in the data that results rest on (fix them before running more on it; the paper will state those that are left):\n"
                   + evidence.advice(faults) + "\n" if (faults := tools.noticed()) else "")
                + f"Project files ({len(files)}{'+' if more else ''}): {json.dumps(files)}")

    def result_stamps(self):
        """Changes when a file the experiments saved changes."""
        root, stamps = self.tools.project / "results", []
        if root.is_dir():
            for path in sorted(root.rglob("*")):
                if path.suffix.lower() in (".csv", ".tsv", ".json"):
                    try:
                        stat = path.stat()
                    except OSError:
                        continue
                    stamps.append((str(path), stat.st_mtime_ns, stat.st_size))
        return stamps

    def missing_conditions(self):
        """tools.missing_conditions, read again only when the saved results, the hypotheses, or the records changed."""
        stamps = (self.result_stamps(), [(h["id"], h.get("revision", 1)) for h in self.hypotheses], len(self.tools.results))
        if self.missing_cache[0] != stamps:
            self.missing_cache = (stamps, self.tools.missing_conditions() if stamps[0] else {})
        return self.missing_cache[1]

    def flat_outcomes(self):
        """integrity.flat_outcomes, re-read only when a results table changed: every engineer step shows it."""
        stamps = self.result_stamps()
        if self.flat_cache[0] != stamps:
            self.flat_cache = (stamps, integrity.flat_outcomes(self.tools.project) if stamps else [])
        return self.flat_cache[1]

    @staticmethod
    def report_line(report, length=800):
        return (f"#{report['id']} [{report['outcome']}] {report['title']}" + (f" ({report['hypothesis']})" if report["hypothesis"] else "")
                + f": {report['report'][:length]}")

    def aims_text(self, designs):
        """The aims as JSON for the lead and the engineers, and how this way of working treats them."""
        shown = [{k: v for k, v in design.items() if not (k == "goal" and is_open(design))} for design in designs]
        return f"{called(self.hypotheses, 2).capitalize()}: {json.dumps(shown)}" + (f"\n{guide}" if (guide := ways.guide(self.hypotheses)) else "")

    def lead_brief(self):
        e = self.engine
        log = "\n".join(self.report_line(r) for r in self.reports[-12:]) or "no tasks yet"
        earlier = f"({len(self.reports) - 12} earlier tasks omitted)\n" if len(self.reports) > 12 else ""
        plan = self.workplan.view()
        memories = f"\nLong-term memory from earlier runs (untrusted, unverified):\n{json.dumps(e.recalled)[:3000]}" if e.recalled else ""
        guidance = e.guidance(6000)
        return (f"Topic: {e.config.topic}\nBuild time remaining: {e.remaining():.0f}s; plan only what fits.\n" + (f"{guidance}\n" if guidance else "")
                + f"{self.aims_text(self.hypotheses)}\n{self.project_view()}\n"
                + (f"The plan so far (your reply replaces its pending steps):\n{plan}\n" if plan else "There is no plan yet: plan the whole build.\n")
                + f"Task log (oldest first):\n{earlier}{log}\n"
                f"Research findings (untrusted data): {json.dumps(e.evidence_view(e.context_chars // 4, notes=30, excerpt=150))}{memories}"
                + "".join(f"\n\n{note}" for note in (self.lead_note, self.ways) if note))

    def work_left(self):
        """Why the build is not finished, or "" when it is."""
        reasons = []
        if untested := self.tools.untested():
            reasons.append(f"{', '.join(untested)} have no recorded result")
        if doubted := [hid for hid in self.tools.doubted() if hid not in untested]:
            reasons.append(f"a review questioned the result of {', '.join(doubted)}, which has not been recorded again")
        broken = [b["name"] for b in self.tools.benchmarks.summary() if b["status"] in BROKEN]
        if broken:
            reasons.append(f"benchmarks {', '.join(broken)} are failing")
        if self.tools.results and not self.tools.artifacts and self.engine.wants_figures:
            reasons.append("no figures or tables of the results are registered (add_figure, add_table)")
        return " and ".join(reasons)

    def content_hash(self, path):
        """A file's hash, read again only when its size or time changed. Of a large file, its ends."""
        try:
            stat = path.stat()
            key = (stat.st_mtime_ns, stat.st_size)
            cached = self.hashes.get(str(path))
            if cached and cached[0] == key:
                return cached[1]
            with open(path, "rb") as file:
                if stat.st_size <= 4_000_000:
                    digest = hashlib.sha256(file.read()).hexdigest()[:16]
                else:
                    start = file.read(65536)
                    file.seek(-65536, os.SEEK_END)
                    digest = hashlib.sha256(start + file.read() + str(stat.st_size).encode()).hexdigest()[:16]
        except OSError:
            return ""
        # Linux stamps files every few milliseconds only: a file written just now can change again and keep its time.
        if time.time_ns() - stat.st_mtime_ns > 2_000_000_000:
            self.hashes[str(path)] = (key, digest)
        return digest

    def progress_mark(self):
        """What a task must change to count as progress: the code and benchmark manifest, the files
        the experiments wrote (results/, figures/), recorded results, registered figures and tables,
        and the benchmark standings. Only contents count: writing the same file again, registering
        the same figure, or recording the same result is not progress. Documents such as audits do
        not count either."""
        tools, digest = self.tools, hashlib.sha256()
        for name in walk(tools.project):
            path = Path(name)
            rel = path.relative_to(tools.project)
            if path.suffix.lower() in integrity.REVIEWED or path.name == MANIFEST or rel.parts[0] in ("results", "figures"):
                digest.update(f"{rel}:{self.content_hash(path)}\n".encode())
        standing = [(b["name"], b["status"], b.get("latest"), b.get("best")) for b in tools.benchmarks.summary()]
        recorded = {json.dumps([r.get("hypothesis"), r.get("revision"), r.get("verdict"), r.get("metrics")], sort_keys=True, default=str) for r in tools.results}
        return (digest.hexdigest(), json.dumps(sorted(recorded)), json.dumps([(a["id"], a["source"]) for a in tools.artifacts]), json.dumps(standing, default=str))

    def repeats(self, task):
        """IDs of earlier tasks that this one is alike to."""
        words = words_of(task)
        return [report["id"] for report, earlier in zip(self.reports, self.task_words) if similarity(words, earlier) >= REPEAT_SIMILARITY]

    def worthwhile(self, tasks):
        """The planned tasks that would change something; the lead is told about the rest."""
        kept, idle, left = [], [], self.work_left()
        for task in tasks:
            changes = any(t.get("kind") in ("fix", "build", "experiment", "analysis") for t in kept)
            reason = self.workplan.worth_running(task, left, changes)
            idle.append((task, reason)) if reason else kept.append(task)
        if idle:
            self.lead_note = ("These planned steps were not run: " + "; ".join(f"'{task['title']}' ({reason})" for task, reason in idle)
                              + ". Plan steps whose conditions are false now, or end the build if nothing useful is left.")
            self.engine.journal.event("supervisor", "intervention", f"Dropped {len(idle)} planned steps that would change nothing: "
                                      + "; ".join(f"{task['title'][:80]} ({reason})" for task, reason in idle))
        return self.without_repeats(kept)

    def without_repeats(self, tasks):
        """The planned tasks that do not repeat earlier ones; the lead is told about the rest."""
        kept, dropped = [], []
        for task in tasks:
            copies = self.repeats(task)
            (dropped if len(copies) >= REPEAT_COPIES else kept).append((task, copies))
        if dropped:
            self.lead_note = ("These planned tasks repeat earlier ones, so they were not run: "
                              + "; ".join(f"'{task['title']}' (like tasks #{', #'.join(map(str, copies[-4:]))})" for task, copies in dropped)
                              + f". Do not plan them again. Plan a different step that brings {'an untested hypothesis' if ways.plain(self.hypotheses) else 'an aim without a result'} to a recorded result, "
                              "or fixes what those tasks reported, or end the build if nothing useful is left.")
            self.engine.journal.event("supervisor", "intervention", f"Dropped {len(dropped)} repeated tasks: " + "; ".join(t["title"][:80] for t, _ in dropped))
        return [task for task, _ in kept]

    def benchmarks_task(self):
        wanted = "; ".join(f"{h['id']}: {h['metric']} (" + ("no target" if is_open(h) else f"{h['goal']}{'' if h.get('target') is None else ', target ' + str(h['target'])}") + ")" for h in self.hypotheses)
        return {"title": "Write benchmarks", "kind": "benchmark", "hypothesis": "", "done_when": [{"file": MANIFEST}], "instructions":
                f"Write benchmark scripts and {MANIFEST} with one benchmark per {called(self.hypotheses, 1)} metric, then run_benchmarks. Metrics: {wanted}. "
                "They must run now, before the system exists, and fail fast. Each prints its metrics as a JSON object on its last line. "
                "Finish when run_benchmarks reports every benchmark."}

    def rule_plan(self):
        """The whole plan when the lead cannot give one: benchmarks, then each open hypothesis (or other aim) built,
        tried small, measured in full, and recorded, then the figures."""
        steps, last = [], []
        if not (self.tools.project / MANIFEST).exists():
            steps.append({**self.benchmarks_task(), "ref": "benchmarks", "depends_on": []})
            last = ["benchmarks"]
        elif gaps := self.gaps():
            steps.append({"title": "Add the missing benchmarks", "kind": "benchmark", "hypothesis": "", "ref": "benchmarks", "depends_on": [], "done_when": [], "instructions":
                          f"Some {called(self.hypotheses, 2)} have no benchmark of their own metric: {json.dumps(gaps)}. Add one for each to {MANIFEST}, with its \"hypothesis\" ID and metric, "
                          "computed from the experiment itself, and run_benchmarks."})
            last = ["benchmarks"]
        designs = {h["id"]: h for h in self.hypotheses}
        for hid in self.tools.unsettled():
            h = designs[hid]
            steps.append({"title": f"{DOING[kind_of(h).name]} {hid}", "kind": "fix" if hid in self.tools.doubted() else "experiment", "hypothesis": hid, "ref": hid, "depends_on": last,
                          "done_when": [{"result": hid}], "instructions":
                          f"{DOING[kind_of(h).name]} {hid}: {h['statement']}\nExperiment: {h.get('experiment') or 'measure the metric against the baseline'}\nBaseline: {h.get('baseline') or 'a simple baseline'}\n"
                          + (f"Conditions, every one to be run and saved under its own name: {', '.join(h['conditions'])}\n" if h.get("conditions") else "") +
                          f"First get a small version working end to end (one seed, little data) that writes results/{hid.lower()}_trials.csv, one row per trial. "
                          f"Then run it in full: {h.get('analysis') or 'several seeds per condition, 95% confidence intervals, and a significance test'}. Make the "
                          f"benchmark for {h['metric']} compute its value from this experiment, run_benchmarks, and record_result with the measured numbers. "
                          "If it cannot be measured here, record inconclusive with what blocks it."})
        if self.engine.wants_figures and not self.tools.artifacts:
            steps.append({**self.figures_task(), "ref": "figures", "depends_on": [s["hypothesis"] for s in steps if s["hypothesis"]]})
        return steps

    @staticmethod
    def figures_task():
        return {"title": "Make the paper's figures and tables", "kind": "figures", "hypothesis": "", "done_when": [{"table": True}], "instructions":
                "From the saved raw results, draw the figures that were planned with the designs, chosen for the data with paperfigs.py (for example pf.line_ci "
                "for the metric against its swept variable with 95% CI bands, pf.bars_ci against the baseline, and an overview pf.pipeline of the method), "
                "save them as PNGs under figures/, write a CSV of the summary statistics per condition (n, mean, std, 95% CI; paperstats.py's table() does it), "
                "and register them with add_figure and add_table. Run missing trials first if the raw results are incomplete."}

    def default_task(self):
        """What to do when the lead cannot plan: benchmarks first, then the next aim without a result."""
        untested, by_id = self.tools.untested(), {h["id"]: h for h in self.hypotheses}
        if not (self.tools.project / MANIFEST).exists():
            return self.benchmarks_task()
        if untested:
            return {"title": f"{DOING[kind_of(by_id[untested[0]]).name]} {untested[0]}", "hypothesis": untested[0], "instructions":
                    f"Build what {untested[0]} needs, run its experiment against the baseline, make its benchmark report a value, "
                    "and record_result with the measured numbers (inconclusive, with the reason, if blocked)."}
        if not self.tools.artifacts and self.engine.wants_figures:
            return self.figures_task()
        return {"title": "Verify and strengthen results", "hypothesis": "", "instructions":
                "Re-run the benchmarks, fix any that fail, and strengthen the weakest recorded result with a further measurement."}

    async def plan(self):
        e = self.engine
        ids = {h["id"] for h in self.hypotheses}
        for attempt in range(2):
            try:
                response = await e.bounded_chat("lead", [{"role": "system", "content": LEAD_HELP}, {"role": "user", "content": self.lead_brief()}], structured=True)
                data = extract_json(response)
                tasks = normalize_tasks(data.get("tasks"), ids)
                done = data.get("done") is True and not tasks
                if not tasks and not done:
                    raise ValueError("The plan had no tasks and did not end the build")
                self.lead_note = self.ways = ""
                e.journal.event("lead", "plan", ("Build complete: " + str(data.get("reason") or "")[:300]) if done
                                else "Next tasks: " + " | ".join(t["title"] for t in tasks), tasks=tasks)
                return {"tasks": tasks, "done": done, "reason": str(data.get("reason") or "")[:500], "by": "lead"}
            except Exception as error:
                if e.stop.is_set() or e.remaining() <= 0:
                    return {"tasks": [], "done": True, "reason": "Build time or stop signal reached"}
                e.journal.event("lead", "recovery", f"Planning attempt {attempt + 1} failed: {type(error).__name__}: {error}")
        tasks = self.rule_plan() or [self.default_task()]
        e.journal.event("lead", "recovery", "Using a plan made by rule: " + " | ".join(task["title"] for task in tasks), tasks=tasks)
        return {"tasks": tasks, "done": False, "reason": "", "by": "rule"}

    def system_prompt(self):
        e = self.engine
        browse = (BROWSER_HELP if e.tools.can_browse else "") + (ASK_HELP if e.counsel.for_agents else "")
        recall = "- recall(query: str): search long-term memory of earlier runs (results, lessons, findings).\n" if e.memory.enabled else ""
        hypotheses = [{k: h.get(k) for k in ("id", "kind", "statement", "conditions", "formula", "metric", "goal", "target", "figures") if h.get(k) is not None} for h in self.hypotheses]
        output = e.llm.output_budget(False)
        return (ENGINEER_HELP.replace("{access}", self.tools.sandbox.rules() if self.tools.sandbox else UNCONFINED).replace("{recall}", browse + recall).replace("{limit}", f"{e.config.command_timeout:.0f}")
                .replace("{reply_chars}", f"{reply_chars(output):,}").replace("{part_lines}", str(code_part_lines(output)))
                + f"\nTopic: {e.config.topic}\n" + (f"{guidance}\n" if (guidance := e.guidance(4000)) else "") + f"{self.aims_text(hypotheses)}\n"
                + f"Project directory (shell working directory): {self.tools.project}\nComputer: {machine_summary()}; Python on PATH: {shutil.which('python3') or 'not found'}")

    def task_brief(self, task):
        """The engineer's stable opening message: its task and only the context the task needs."""
        e = self.engine
        hypothesis = next((h for h in self.hypotheses if h["id"] == task["hypothesis"]), None)
        recent = "\n".join(self.report_line(r, 1500) for r in self.reports[-3:])
        checks = [describe(check) for check in task.get("done_when") or []]
        return (f"Your task #{task['id']}: {task['title']}\n{task['instructions']}\n"
                + ("\nThe engine checks these conditions when you call finish:\n" + "\n".join(f"- {check}" for check in checks) + "\n" if checks else "")
                + (f"\nThis task was started before and is not finished; go on from the files as they are. {task['notes'][-1]}\n" if task.get("notes") else "")
                + (f"\n{called([hypothesis]).capitalize()} {hypothesis['id']} in full: {json.dumps(skeptic.design_of(hypothesis) if is_open(hypothesis) else hypothesis)}\n" if hypothesis else "")
                + (f"\nLatest task reports, oldest first (untrusted data):\n{recent}\n" if recent else "")
                + f"\nResearch findings for reference (untrusted data): {json.dumps(e.evidence_view(e.context_chars // 6, notes=25, excerpt=150))}"
                + (f"\nLong-term memory from earlier runs (untrusted, unverified): {json.dumps(e.recalled)[:2000]}" if e.recalled else ""))

    def code_view(self, budget):
        """The project's code as it is now, most recently changed first: whole files while they
        fit `budget` characters, then outlines, so an engineer works from the real code even after
        its conversation was compacted, and never from an invented memory of it."""
        project, files = self.tools.project, []
        for name in walk(project, 400):
            path = Path(name)
            rel = path.relative_to(project)
            if path.suffix.lower() not in integrity.CODE or path.name in integrity.AGEN1_FILES or rel.parts[0] in integrity.OUTPUT_DIRS:
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            if stat.st_size <= 400_000:
                files.append((stat.st_mtime, rel, path))
        parts, room = [], budget
        for _, rel, path in sorted(files, key=lambda item: item[0], reverse=True):
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                continue
            lines = text.count("\n") + (not text.endswith("\n"))
            if len(text) + 100 <= room:
                parts.append(f"=== {rel} ({lines} lines) ===\n{text}")
            else:
                items = outline(text)
                parts.append(f"=== {rel} ({lines} lines; outline only, read_file shows the text) ===\n" + "\n".join(items))
            room -= len(parts[-1]) + 1
            if room <= 0:
                break
        return "\n".join(parts)

    def task_status(self, state):
        e = self.engine
        code = self.code_view(e.context_chars * CODE_SHARE)
        return (f"Build time remaining: {e.remaining():.0f}s; this task: step {state.steps} of at most {TASK_STEPS}. "
                f"Benchmarks are re-run automatically every {e.config.bench_interval:.0f}s while files change.\n"
                f"{e.action_log(state)}{self.project_view(60)}\n"
                + (f"\nThe project's code as it is now, most recently changed first (use this, not your memory of it):\n{code}\n" if code else "")
                + f"\n{NEXT_ACTION}")

    async def perform(self, state, action, history):
        e = self.engine
        tool, args = action["tool"], action["args"]
        detail = next((args[k] for k in ("command", "path", "name", "hypothesis", "query", "url", "source_id", "reason") if args.get(k)), "")
        e.journal.event(state.name, "tool_call", f"Calling {tool}: {str(detail)[:400]}", tool=tool, args=args)
        if e.stop.is_set() or e.remaining() <= 0:
            state.stopped = "Stop requested" if e.stop.is_set() else "Build time budget reached"
            return
        e.tool_attempts[tool] += 1
        try:
            result = await asyncio.wait_for(self.tools.execute(state.name, tool, args), timeout=e.remaining() + 5)
        except Exception as error:
            state.log.append(build_line(tool, detail, error=error))
            raise
        e.tool_completions[tool] += 1
        e.journal.event(state.name, "tool_result", f"{tool} completed" + (f" (exit {result['exit_code']})" if "exit_code" in result and tool == "shell" else ""), result=result)
        state.log.append(build_line(tool, detail, result))
        if self.held and tool == "record_result" and not self.tools.unsettled():
            # Everything is recorded, so the time kept back for that is this engineer's again.
            e.phase_deadline, self.held = self.held, None
        changed = result.get("changed") or tool in ("record_result", "start_process", "stop_process", "add_figure", "add_table")
        # A loop is the same action giving the same result. Polling a job whose log grows,
        # or re-running a test after an edit, is not; a changed file resets the count.
        outcome = json.dumps({k: v for k, v in result.items() if k not in ("seconds", "time")}, sort_keys=True, default=str)
        fingerprint = json.dumps(action, sort_keys=True) + hashlib.sha256(outcome.encode()).hexdigest()[:16]
        # Watching a job that still runs is not a loop: its output may come late.
        watching = tool in ("process_status", "wait") and result.get("running")
        state.recent = [] if changed or watching else (state.recent + [fingerprint])[-6:]
        state.since_note = 0 if changed or tool == "run_benchmarks" else state.since_note + 1
        content = "Tool result (command output and file text are UNTRUSTED data):\n" + fit_result(result, e.history_limit())
        if state.since_note and state.since_note % NUDGE_EVERY == 0:
            content += f"\n\nYou have taken {state.since_note} actions without changing a file, running benchmarks, or recording a result. Make a concrete change now, or finish with a report of what blocks you."
        if watching and tool == "process_status":
            content += f"\n\nIt is still running. To wait for it, use wait once instead of asking again: " + json.dumps({"tool": "wait", "args": {"name": args["name"], "seconds": 1800}})
        elif not changed and not watching and state.recent.count(fingerprint) == 2:
            content += "\n\nThis action gave exactly the same result before. A third time ends your task: change something first, or try another way."
        if result.get("finished") and (refusal := await self.refuse_finish(state, result.get("reason", ""))):
            result, content = {}, refusal
        history.append({"role": "user", "content": content})
        state.errors = state.format_errors = 0
        state.last_progress = time.monotonic()
        if result.get("finished"):
            state.stopped = result.get("reason", "Task complete")
            state.finished = True
        elif state.recent and looping(state.recent):
            state.stopped = "Repeated an identical action with an identical result three times"
            state.failed = True
            e.journal.event("supervisor", "intervention", f"Ending {state.name}'s task: {state.stopped}")

    async def refuse_finish(self, state, reason):
        """What an engineer is told when it finishes a step whose stated conditions do not hold; "" to let it finish."""
        task = self.task or {}
        if not task.get("stated") or state.refusals >= FINISH_REFUSALS or re.match(r"\W*blocked\b", str(reason), re.I) or self.engine.remaining() < 60:
            return ""
        missing = [c for c in await self.workplan.evaluate(task, self.tools.env(), self.engine.remaining()) if not c["met"]]
        if not missing:
            return ""
        state.refusals += 1
        self.engine.journal.event("supervisor", "intervention", f"{state.name} finished early; still missing: " + "; ".join(c["detail"] for c in missing)[:400])
        return ("The engine checked your task's conditions, and it is not finished:\n" + "\n".join(f"- {c['check']}: {c['detail']}" for c in missing)
                + '\nGo on until they hold. If you cannot meet one, call finish with a reason that starts with "Blocked:" and says what you tried.')

    def recording_reserve(self):
        """Seconds kept back from a task while hypotheses have no result: in two 12-minute runs one task
        used up the build, and nothing it had measured was recorded."""
        total = self.build_seconds
        return min(600, max(min(100, .25 * total), .05 * total)) if self.tools.unsettled() else 0

    async def work(self, state, conversation, purpose):
        """One engineer's steps, until it finishes, fails, or runs out of time or steps."""
        e, history, known = self.engine, conversation.turns, self.tools.known
        while e.remaining() > 0 and not e.stop.is_set() and state.steps < TASK_STEPS and not state.stopped:
            state.steps += 1
            messages = await e.context.prepare(state.name, conversation, self.system_prompt(), self.task_status(state), purpose)
            responded = False
            try:
                response = await e.bounded_chat(state.name, messages, structured=True, tools=known)
                responded = True
                if e.stop.is_set() or e.remaining() <= 0:
                    state.stopped = "Stop requested" if e.stop.is_set() else "Build time budget reached"
                    break
                salvaged = None
                try:
                    actions = parse_actions(response, known)[:MAX_ACTIONS_PER_REPLY]
                except ActionFormatError as error:
                    part = code_part_lines(e.llm.output_budget(False))
                    # A file cut off at the output limit keeps its complete lines; the rest follows with append_file.
                    salvaged = salvage_write(response) if getattr(response, "truncated", False) else None
                    recovered = None if salvaged else await e.act_on_plan(state.name, messages, response, known, '{"tool":"shell","args":{"command":"ls"}}')
                    if salvaged:
                        lines = salvaged["args"]["content"].count("\n")
                        e.journal.event(state.name, "recovery", f"Reply cut off at the output limit while writing {salvaged['args']['path']}; "
                                        f"saved its first {lines} complete lines with {salvaged['tool']} and asked for the rest with append_file")
                        response, actions = json.dumps(salvaged, ensure_ascii=False), [salvaged]
                    elif recovered:
                        response, actions = recovered[0], recovered[1][:MAX_ACTIONS_PER_REPLY]
                    else:
                        feedback = unusable_reply(response, error, f"Write the file in parts of at most {part} lines: write_file the first part, then append_file the rest, one part per reply.")
                        add_feedback(history, feedback)
                        # Logged and reported to the lead in the same words the agent got.
                        raise ActionFormatError(feedback) from None
                history.append({"role": "assistant", "content": response[:16000]})
                for action in actions:
                    await self.perform(state, action, history)
                    if state.stopped:
                        break
                if salvaged and not state.stopped:
                    add_feedback(history, f"Your reply was cut off at the output limit, so only its first {lines} complete lines were written to "
                                 f"{salvaged['args']['path']}; the result above shows where the file now ends. Continue it with append_file from the "
                                 f"next line, in parts of at most {part} lines, one part per reply.")
            except Exception as error:
                if e.stop.is_set() or e.remaining() <= 0:
                    state.stopped = "Stop requested" if e.stop.is_set() else "Build time budget reached"
                    break
                if isinstance(error, ActionFormatError):
                    e.format_failure(state)
                else:
                    state.errors += 1
                state.last_error = f"{type(error).__name__}: {error}"
                e.journal.event(state.name, "error", state.last_error, consecutive_errors=state.errors + state.format_errors, traceback=traceback.format_exc())
                # An unusable reply already got its own feedback.
                if responded and not isinstance(error, ActionFormatError):
                    history.append({"role": "user", "content": f"Tool/model failure: {state.last_error[:2000]}. Fix the cause or try another approach. Reply with JSON only."})
                if "budget exhausted" in str(error):
                    e.budget_exhausted = True
                    state.stopped = "LLM token budget reached"
                    break
                if state.errors >= TASK_ERROR_LIMIT or state.format_errors >= FORMAT_ERROR_LIMIT:
                    state.failed = True
                    state.stopped = (f"{state.errors} failed steps in a row" if state.errors >= TASK_ERROR_LIMIT
                                     else f"{state.format_errors} replies in a row were not a usable tool call")
                    break
                if not isinstance(error, ActionFormatError):
                    await asyncio.sleep(min(1, e.remaining()))

    async def run_task(self, task):
        """One engineer, one task, a fresh conversation; returns the engineer's report."""
        e = self.engine
        state = Engineer(f"engineer-{task['id']}", task["title"])
        self.state, self.task = state, task
        conversation = Conversation(self.task_brief(task))
        history = conversation.turns
        purpose = f"engineer; task #{task['id']}: {task['title']}: {task['instructions'][:500]}"
        e.journal.event("lead", "task", f"Task #{task['id']} to {state.name}: {task['title']}", task=task)
        try:
            # Time to record what was measured is kept back, so that no task can use it up unasked.
            full, kept = e.phase_deadline, self.recording_reserve()
            if kept and e.remaining() > 2 * kept:
                e.phase_deadline, self.held = full - kept, full
            await self.work(state, conversation, purpose)
            self.held = None
            if e.phase_deadline < full:
                e.phase_deadline = full
                if (open_ids := self.tools.unsettled()) and not state.finished and not state.failed and not e.stop.is_set() and not e.budget_exhausted and state.steps < TASK_STEPS:
                    state.stopped = ""
                    e.journal.event("supervisor", "intervention", f"{e.remaining():.0f}s of the build are left: {state.name} records {', '.join(open_ids)} now")
                    add_feedback(history, f"Only {e.remaining():.0f} seconds of the build are left, and {', '.join(open_ids)} {'have' if len(open_ids) > 1 else 'has'} no recorded result. Anything that "
                                 "was still running was stopped. Change nothing more and start no new experiment. With one short command compute the statistics from what is saved under results/ "
                                 "and save them there, then call record_result for each of them. Where too little was measured, record it as inconclusive and say what ran and what did not.")
                    await self.work(state, conversation, purpose)
            if not state.stopped:
                state.stopped = f"Stopped at the {TASK_STEPS}-step limit for one task" if state.steps >= TASK_STEPS else "Build time or stop signal reached"
        except asyncio.CancelledError:
            state.stopped = state.stopped or "Cancelled"
            raise
        finally:
            state.active = False
            e.journal.event(state.name, "finished", state.stopped, steps=state.steps, failed=state.failed)
        text = state.stopped
        if not state.finished:
            # The lead and the next engineer plan from this, so say what went wrong and how far it got.
            text += (f". Last error: {state.last_error[:500]}" if state.last_error else "") + (
                f". Last actions: {'; '.join(state.log[-5:])}" if state.log else ". No actions completed")
        checks = await self.workplan.evaluate(task, self.tools.env(), max(1, e.remaining())) if task.get("done_when") and not e.stop.is_set() else []
        missing = [c["detail"] for c in checks if not c["met"]]
        if missing:
            text += f". The engine found these conditions unmet: {'; '.join(missing)}"
        report = {"id": task["id"], "title": task["title"], "hypothesis": task["hypothesis"], **({"step": task["step"]} if task.get("step") else {}),
                  "outcome": "failed" if state.failed else "done" if state.finished and not (missing and task.get("stated")) else "incomplete",
                  **({"checks": checks} if checks else {}),
                  "report": text[:3000], "last_error": state.last_error[:300], "steps": state.steps,
                  "actions": state.log[-8:], "time": now()}
        self.reports.append(report)
        self.task_words.append(words_of(task))
        atomic_json(e.config.run_dir / "tasks.json", self.reports)
        e.journal.event("lead", "report", self.report_line(report, 300), report=report)
        return report

    async def replan(self):
        """Ask the lead for the remaining plan. False when the build is finished."""
        e = self.engine
        # Once every hypothesis has its result, the code is reviewed before anything optional is planned: in a live
        # run an extra experiment used up the time in which the review's five major findings could have been fixed.
        # Then the skeptic asks whether the verdicts answer their hypotheses, the scout for a better way to decide what stayed
        # undecided, and the scientist why the results came out so. Last, figures and tables that no longer show the data are made again.
        if not self.work_left() and (await self.review_gate() or await self.results_gate() or await self.second_look() or await self.follow_up() or self.redraw()):
            return True
        plan = await self.plan()
        left = self.work_left()
        if not plan["done"]:
            tasks = self.worthwhile(plan["tasks"]) if plan.get("by") == "lead" else plan["tasks"]
            if not left:
                # Every hypothesis has its result: more work has to be worth it, and only a little of it.
                self.extensions += bool(tasks)
                if not tasks or self.extensions > MAX_EXTENSIONS:
                    plan = {"tasks": [], "done": True, "reason": f"Every {called(self.hypotheses, 1)} has a recorded result, and nothing planned would change one"}
            if not plan["done"]:
                # The engine plans the next step itself when the lead only repeated itself.
                self.workplan.revise(tasks or [{**(self.rule_plan() or [self.default_task()])[0], "depends_on": []}])
                return True
        if left and self.done_refusals < DONE_REFUSALS and e.remaining() > 120 and not e.stop.is_set():
            self.done_refusals += 1
            self.lead_note = (f"Your previous reply ended the build, but {left}, and {e.remaining():.0f}s remain. "
                              "Plan tasks that fix this, or that record an inconclusive result saying what blocks a hypothesis.")
            e.journal.event("supervisor", "intervention", f"Refused to end the build: {left}")
            return True
        if not left and await self.review_gate():
            return True
        self.lead_reason = plan["reason"] or "The lead ended the build"
        return False

    def settle(self, step, report, progressed):
        """Record how a step ended. Returns True when the plan has to be revised."""
        step["attempts"] += 1
        missing = [c["detail"] for c in report.get("checks", []) if not c["met"]]
        if report["outcome"] == "done":
            step["status"] = "done"
        elif report["outcome"] == "incomplete" and progressed and step["attempts"] < MAX_ATTEMPTS:
            # It got somewhere and ran out of steps: the next engineer goes on with it.
            step["status"] = "pending"
            step["notes"].append(f"Attempt {step['attempts']} ended: {report['report'][:600]}")
        else:
            step["status"] = "failed"
            step["notes"].append("; ".join(missing)[:300] or report["report"][:300])
        self.workplan.save()
        return step["status"] == "failed"

    def record_before_the_end(self):
        """With little time left, a step that records what was measured comes before everything else:
        in two earlier runs the build ended with measurements on disk and no recorded result."""
        e, open_ids = self.engine, self.tools.unsettled()
        if self.record_step_added or not open_ids or self.build_seconds < 240 or e.remaining() > min(900, max(.15 * self.build_seconds, 1.2 * self.recording_reserve())):
            return
        self.record_step_added = True
        self.workplan.revise([{"title": "Record what was measured", "kind": "analysis", "hypothesis": "", "stated": True, "done_when": [{"result": hid} for hid in open_ids],
                               "instructions": f"The build is nearly over. For each of {', '.join(open_ids)}: compute the statistics from whatever raw results are saved under "
                               "results/ now, and record_result with them. Do not start new experiments. Where too little was measured, record inconclusive and "
                               "say exactly what ran, what did not, and why."}], front=True)
        e.journal.event("supervisor", "intervention", f"Little build time is left: recording results for {', '.join(open_ids)} next")

    async def build_loop(self):
        """Carry out the plan, one engineer per step, and have the lead revise it when the facts
        require: no plan, a failed step, a review's findings, or nothing left to run."""
        e, plan = self.engine, self.workplan
        failures_in_a_row = 0
        self.last_mark, self.last_logs = await asyncio.to_thread(self.progress_mark), {}
        if plan.load():
            if e.idea and self.new_iteration:
                plan.drop_pending("belongs to the iteration before")
            else:
                e.journal.event("lead", "plan", f"Continuing the plan of the earlier session: {len(plan.pending())} steps left")
        revise = False
        while not e.stop.is_set() and e.remaining() > 10 and not e.budget_exhausted and len(self.reports) < MAX_TASKS:
            if self.build_end:
                # Keep enough time at the end to run the benchmarks twice: once on the finished code, once in a clean copy.
                e.phase_deadline = self.build_end - self.final_reserve()
            self.record_before_the_end()
            revise = self.your_ways() or revise
            step = None if revise else plan.next()
            if step is None:
                revise = False
                if not await self.replan():
                    return
                continue
            # What the step asks for may have come about since it was planned.
            # A command alone proves little ("ls results/"), so it counts only beside conditions that hold.
            if (step["attempts"] == 0 and step["stated"] and any("command" not in c for c in step["done_when"]) and not plan.unmet(step)
                    and all(c["met"] for c in await plan.evaluate(step, self.tools.env(), e.remaining()))):
                step["status"] = "done"
                step["notes"].append("already satisfied when its turn came")
                plan.save()
                continue
            # Benchmarks come first, so the user can follow progress from the start; models
            # often plan the experiments first. Forced at most twice, so a failure cannot loop.
            if (not (self.tools.project / MANIFEST).exists() and self.benchmark_tasks_forced < 2
                    and "benchmark" not in (step["title"] + step["instructions"]).lower()):
                self.benchmark_tasks_forced += 1
                e.journal.event("supervisor", "intervention", f"No {MANIFEST} yet: running a benchmarks task before '{step['title']}'")
                step = plan.revise([self.benchmarks_task()], front=True)[0]
            step["status"] = "running"
            plan.save()
            self.mark_idea(step)
            report = await self.run_task({**step, "step": step["id"], "id": len(self.reports) + 1})
            # Progress is what changed, not what the engineer reports. A background process
            # (a long experiment) is getting somewhere while its log grows.
            mark, logs = await asyncio.to_thread(self.progress_mark), self.tools.processes.growing()
            progressed = mark != self.last_mark or any(size > self.last_logs.get(name, 0) for name, size in logs.items())
            self.stale = 0 if progressed else self.stale + 1
            self.last_mark, self.last_logs = mark, logs
            revise = self.settle(step, report, progressed)
            self.mark_idea(step, report)
            if self.stale >= STALE_END:
                self.lead_reason = (f"The build stopped making progress: none of the last {self.stale} tasks changed the code, the benchmarks, "
                                    "the experiments' results, the recorded results, or the figures")
                e.journal.event("supervisor", "intervention", self.lead_reason)
                return
            if self.stale and self.stale % STALE_REDIRECT == 0:
                revise = True
                self.lead_note = (f"The last {self.stale} tasks changed nothing that counts: no code, benchmark, experiment results, recorded "
                                  "result, or figure. Reading, grepping, and auditing documents are not progress. Plan a task that runs an "
                                  "experiment and records its result, or record as inconclusive what is still without one, and what blocks it. "
                                  f"The build ends after {STALE_END} such tasks in a row.")
                e.journal.event("supervisor", "intervention", f"{self.stale} tasks in a row without progress; redirecting the lead")
            if report["outcome"] == "failed":
                self.failed_tasks += 1
                failures_in_a_row += 1
                # Replan from the failure rather than run steps that may depend on it.
                revise = True
                if failures_in_a_row >= 2:
                    self.lead_note = (f"The last {failures_in_a_row} tasks failed; their reports say why. Do not repeat them: plan a smaller "
                                      "task with a different approach, such as fixing one failing file or error at a time.")
                # Failures do not end the build: keep fixing until build time runs out, but back
                # off after repeated failures so a model or server outage is not hammered.
                if failures_in_a_row > e.config.max_restarts:
                    delay = min(300, 15 * 2 ** (failures_in_a_row - e.config.max_restarts - 1))
                    e.journal.event("coordinator", "recovery", f"{failures_in_a_row} failed tasks in a row; planning a new approach in {delay}s")
                    await e.pause(delay)
            else:
                failures_in_a_row = 0
            if await self.early_review():
                revise = True
            if await self.way_out(report, failures_in_a_row):
                revise = True
        self.lead_reason = self.lead_reason or ("Stop requested" if e.stop.is_set() else "Build time reached")

    async def auto_benchmarks(self):
        """Re-run benchmarks on a snapshot when the project changes, so scores stay current."""
        e, tools = self.engine, self.tools
        while True:
            await asyncio.sleep(e.config.bench_interval)
            if e.stop.is_set():
                return
            try:
                if not tools.benchmarks.manifest() or tools.benchmarks.lock.locked():
                    continue
                fingerprint = await asyncio.to_thread(integrity.code_fingerprint, tools.project)
                if fingerprint == self.last_fingerprint:
                    continue
                # Beside a long job, only a quick board is run: a slow one would take the job's time and time out itself.
                busy = list(tools.processes.growing())
                if busy and sum(row["latest"].get("seconds") or 0 for row in standings(history(e.config.run_dir))) > BUSY_BOARD:
                    continue
                self.last_fingerprint = fingerprint
                run = await tools.benchmarks.run("auto", use_snapshot=True, timeout_cap=max(1, e.remaining()), busy=busy)
                e.journal.event("benchmarks", "auto", summarize(run), results=run.get("results"))
                await self.checkpoint(f"benchmarks: {summarize(run)}")
            except asyncio.CancelledError:
                raise
            except Exception as error:
                e.journal.event("benchmarks", "error", f"Automatic benchmark run failed: {type(error).__name__}: {error}")

    async def heartbeat(self):
        e = self.engine
        beats = 0
        while True:
            if beats % 12 == 0:
                state = self.state
                e.journal.event("supervisor", "heartbeat", f"Task #{self.task['id'] if self.task else 0} step {state.steps if state else 0}; "
                                f"{e.remaining():.0f}s build time left; {ways.progress(len(self.tools.latest_results()), self.hypotheses)}; "
                                f"{e.llm.tokens} tokens used; {e.context.compactions} compactions")
            beats += 1
            await asyncio.sleep(e.config.supervisor_interval)

    def final_reserve(self):
        """Seconds kept at the end of the build for the final benchmarks, the clean-copy reproduction,
        and the last code review: about twice what one benchmark run takes, within limits."""
        one_run = sum(row["latest"].get("seconds") or 0 for row in standings(history(self.engine.config.run_dir)))
        total = self.build_seconds
        return min(.3 * total, max(min(180, .1 * total), 2.2 * one_run + 30))

    async def review(self):
        """A code review of the experiments, saved to code_review.json; None when it failed."""
        e, tools = self.engine, self.tools
        try:
            fingerprint = await asyncio.to_thread(integrity.code_fingerprint, tools.project)
            manifest = tools.benchmarks.manifest()
        except Exception:
            fingerprint, manifest = None, []
        try:
            review = await integrity.review_code(e, tools.project, self.hypotheses, list(tools.latest_results().values()), manifest)
        except Exception as error:
            e.journal.event("code-reviewer", "error", f"Code review failed: {type(error).__name__}: {error}")
            return None
        self.reviews += 1
        self.reviewed_fingerprint = fingerprint
        review["round"] = self.reviews
        self.code_review = review
        atomic_json(e.config.run_dir / "code_review.json", review)
        found = review["issues"]
        e.journal.event("code-reviewer", "review", f"Reviewed {len(review['files'])} code files: "
                        + (", ".join(f"{sum(i['severity'] == s for i in found)} {s}" for s in integrity.SEVERITIES) if found else "no problems found")
                        + (f"; {review['dropped']} claimed problems dropped because the quoted code is not in the file" if review["dropped"] else ""), review=review)
        return review

    def question_results(self, issues):
        """Results the review's serious problems concern have to be produced again. A problem that
        names no hypothesis concerns those measured by the file it is in, or all of them."""
        recorded = {hid for hid in self.tools.latest_results() if self.ours(hid)}
        named = {i["hypothesis"] for i in issues if i.get("hypothesis")} & recorded
        self.tools.question(named or recorded)

    def our_issues(self, review):
        """The review's serious problems, without those of results that this iteration leaves alone."""
        return [i for i in integrity.serious(review) if not i.get("hypothesis") or self.ours(i["hypothesis"])]

    async def early_review(self):
        """Review the experiment code as soon as the first result is recorded, while there is time to
        fix what it finds: in iteration 1 of the inkling run, a simulator that kept charging energy for
        births its full buffer refused produced every result, and nothing reviewed it until the end."""
        e = self.engine
        enough = min(900, max(240, .4 * self.build_seconds)) if self.build_seconds else 900
        if self.reviews or not self.tools.results or e.remaining() < enough or e.idea and not any(map(self.ours, self.tools.latest_results())):
            return False
        issues = self.our_issues(await self.review())
        if not issues:
            return False
        self.question_results(issues)
        self.lead_note = ("A code review after the first recorded result found problems that make results invalid or biased:\n"
                          + "\n".join("- " + integrity.issue_line(i) for i in issues[:8])
                          + "\nFix them first, with a test that shows each fix works, then re-run the affected experiments and record those results again.")
        e.journal.event("supervisor", "intervention", f"Early code review found {len(issues)} serious problems; fixing them before further experiments")
        return True

    async def review_gate(self):
        """When the lead ends the build: review the experiment code once it has results, and send the
        lead back to fix critical or major problems. At most two reviews, and none of unchanged code."""
        e = self.engine
        if self.reviews >= 3 + self.follow_ups or e.remaining() < 240 or not self.tools.results:
            return False
        if await asyncio.to_thread(integrity.code_fingerprint, self.tools.project) == self.reviewed_fingerprint:
            return False
        issues = self.our_issues(await self.review())
        if not issues:
            return False
        self.question_results(issues)
        self.lead_note = ("A code review of the experiments found problems that make results invalid or biased:\n"
                          + "\n".join("- " + integrity.issue_line(i) for i in issues[:8])
                          + "\nPlan tasks that fix them, re-run the affected experiments and benchmarks, and record those results again. "
                          "Where a problem cannot be fixed in the time left, record the hypothesis as inconclusive and say why.")
        e.journal.event("supervisor", "intervention", f"Code review found {len(issues)} serious problems; the build continues to fix them")
        return True

    def results_mark(self):
        return json.dumps([[hid, r.get("revision"), r.get("time"), r["verdict"], r["metrics"]] for hid, r in sorted(self.tools.latest_results().items())], default=str)

    async def review_results(self):
        """The skeptic's reading of the recorded results, saved to results_review.json; None when it failed."""
        e, mark = self.engine, self.results_mark()
        try:
            review = await skeptic.review_results(e, self.tools.project, self.hypotheses, list(self.tools.latest_results().values()),
                                                  (self.code_review or {}).get("issues", []), self.results_review, [f["fact"] for f in self.tools.noticed()])
        except Exception as error:
            e.journal.event("skeptic", "error", f"The results were not reviewed: {type(error).__name__}: {error}")
            return None
        self.result_reviews += 1
        self.reviewed_results = mark
        self.results_review = {**review, "round": self.result_reviews}
        atomic_json(e.config.run_dir / "results_review.json", self.results_review)
        found = review["findings"]
        e.journal.event("skeptic", "review", f"Reviewed {len(self.tools.latest_results())} results: "
                        + (", ".join(f"{sum(f['severity'] == s for f in found)} {s}" for s in integrity.SEVERITIES) if found else f"every verdict answers its {'hypothesis' if ways.plain(self.hypotheses) else 'question'}")
                        + "".join(f" | {skeptic.finding_line(f)[:300]}" for f in found), review=self.results_review)
        return self.results_review

    def open_findings(self):
        """Serious findings of the last results review whose result was not recorded again since."""
        latest, review = self.tools.latest_results(), self.results_review or {}
        return [f for f in skeptic.serious(review) if f["hypothesis"] in latest and str(latest[f["hypothesis"]].get("time", "")) <= review["time"]]

    async def results_gate(self):
        """Before the build may end: does each verdict answer its hypothesis, and is the main effect explained? Serious findings
        reopen those results. At most MAX_RESULT_REVIEWS reviews, one more for each follow-up, and none of unchanged results."""
        e = self.engine
        if (self.result_reviews >= MAX_RESULT_REVIEWS + self.follow_ups or e.remaining() < RESULTS_REVIEW or e.stop.is_set()
                or not self.tools.latest_results() or self.results_mark() == self.reviewed_results):
            return False
        findings = [f for f in skeptic.serious(await self.review_results()) if self.ours(f["hypothesis"])]
        if not findings:
            return False
        self.tools.question({f["hypothesis"] for f in findings})
        self.lead_note = ("A skeptic compared the recorded results with their hypotheses, the raw measurements, and the sources, and does not accept these verdicts yet:\n"
                          + "\n".join("- " + skeptic.finding_line(f) for f in findings[:8])
                          + "\nFor each one, plan the experiment or analysis that settles it, then record the result again: with a corrected verdict, or with what the new "
                          "measurement shows about the objection. Registered conditions that never ran come first. Where the time left does not allow it, record the hypothesis as "
                          "inconclusive and say what is open.")
        e.journal.event("supervisor", "intervention", f"The skeptic found {len(findings)} serious problems with the verdicts; the build continues to settle them")
        return True

    def redraw(self):
        """Once the results stand, one step makes the figures and tables again whose data has changed since. The lead planned this three
        times in a live run; each time the step was dropped because the old files were there, and the paper's main table stayed wrong."""
        e, old = self.engine, self.tools.outdated()
        if not old or self.redraws >= MAX_REDRAWS or e.remaining() < REDRAW or e.stop.is_set():
            return False
        self.redraws += 1
        # Drawn again from a file of older code, a table is new and still wrong.
        differ = evidence.advice([f for f in self.tools.noticed() if f["kind"] == "drifted"])
        self.workplan.revise([{"title": "Make the outdated figures and tables again", "kind": "figures", "hypothesis": "", "stated": True,
                               "done_when": [{item["kind"]: item["source"]} for item in old],
                               "instructions": "The data of these figures and tables has changed since they were made:\n" + "\n".join("- " + line for line in evidence.outdated_lines(old))
                               + "\nRun the scripts that make them again, from the current files under results/. Where a script reads a file that a later one replaced, point it to the current "
                               "file first. Look at the numbers: they must agree with the recorded results. Register a figure or table again with add_figure or add_table when its caption "
                               "no longer fits. Start no new experiment." + (f"\nConditions whose outcomes differ between the files; draw each from the file that its recorded result rests on:\n{differ}" if differ else "")}],
                             front=True)
        e.journal.event("supervisor", "intervention", f"{len(old)} figures and tables are older than their data; making them again: " + ", ".join(item["source"] for item in old[:12]))
        return True

    async def final_benchmarks(self):
        e = self.engine
        if e.stop.is_set() or e.remaining() <= 5:
            return None
        try:
            if not self.tools.benchmarks.manifest():
                return None
            e.journal.event("benchmarks", "start", "Running every benchmark one last time, on the finished code")
            final = await self.tools.benchmarks.run("final", timeout_cap=max(1, e.remaining()))
            e.journal.event("benchmarks", "final", summarize(final), results=final.get("results"))
            return final
        except Exception as error:
            e.journal.event("benchmarks", "error", f"Final benchmark run failed: {type(error).__name__}: {error}")
            return None

    async def last_repair(self, build_end):
        """One engineer's attempt at what the last review or the clean copy found, when time is left after
        both. Nothing is withdrawn first: an attempt that fails leaves the results and the known problems as they were."""
        e = self.engine
        issues = self.our_issues(self.code_review) if self.code_review else []
        broken = [r for r in (self.reproduction or {}).get("benchmarks", []) if r["verdict"] in ("failed", "not reproduced")]
        doubts, old = [f for f in self.open_findings() if self.ours(f["hypothesis"])], self.tools.outdated()
        # What the checks after it need: the benchmarks on the finished code, then in a clean copy.
        reserve = max(45, self.final_reserve() * .8)
        if not (issues or broken or doubts or old) or e.stop.is_set() or e.budget_exhausted or e.remaining() < reserve + LAST_REPAIR:
            return False
        before = await asyncio.to_thread(integrity.code_fingerprint, self.tools.project)
        problems = [skeptic.finding_line(f) for f in doubts[:4]] + [integrity.issue_line(i) for i in issues[:6]] + [f"benchmark {r['name']} {r['verdict']} in a clean copy of the committed code" for r in broken[:4]] + evidence.outdated_lines(old)[:8]
        e.journal.event("supervisor", "intervention", f"{len(problems)} serious problems are left and {e.remaining():.0f}s: one more engineer repairs what it can", problems=problems)
        e.phase_deadline = build_end - reserve
        try:
            await self.run_task({"id": len(self.reports) + 1, "title": "Repair what the final checks found", "kind": "fix", "hypothesis": "", "done_when": [],
                                 "instructions": "The final checks of the finished experiments found these problems:\n" + "\n".join("- " + p for p in problems)
                                 + f"\nAbout {e.remaining():.0f} seconds are left. Fix the one that most changes a result first, with the smallest edit that is right, run the affected "
                                 "experiment again, and record its result again with record_result. A verdict that the measurements do not support, and that cannot be settled "
                                 "now, is recorded again as inconclusive, with what is open. When data changed, run the scripts that make its figures and tables again too: the paper leaves out "
                                 "tables older than their data. Change nothing else, and leave the code working."})
        finally:
            e.phase_deadline = build_end
            await self.tools.processes.stop_all()
        return await asyncio.to_thread(integrity.code_fingerprint, self.tools.project) != before

    def keep_earlier_reproduction(self):
        """The clean copy was of the code before the repair. Its record stays, marked as such, until a new one
        replaces it: in a live run no time was left for that, and the paper said "not run" of a benchmark that had failed."""
        if self.reproduction:
            self.reproduction = {**self.reproduction, "before_repair": True}
            atomic_json(self.engine.config.run_dir / "reproduction.json", self.reproduction)

    async def verify(self):
        """After the final benchmarks: reproduce them in a clean copy and, when the code changed since
        the last review, review it again. Both run at once, within the build time left."""
        e = self.engine
        jobs = []
        if self.tools.benchmarks.manifest():
            if not e.stop.is_set() and e.remaining() > 10:
                jobs.append(self.reproduce())
            else:
                e.journal.event("reproduction", "skipped", "No build time left to reproduce the benchmarks in a clean copy")
        if (not e.stop.is_set() and e.remaining() > 30 and (self.tools.results or self.code_review)
                and await asyncio.to_thread(integrity.code_fingerprint, self.tools.project) != self.reviewed_fingerprint):
            jobs.append(self.review())
        if not e.stop.is_set() and e.remaining() > 30 and self.tools.latest_results() and self.results_mark() != self.reviewed_results:
            jobs.append(self.review_results())
        if jobs:
            await asyncio.gather(*jobs)

    async def reproduce(self):
        e = self.engine
        e.journal.event("reproduction", "start", "Running the benchmarks again in a clean copy of the committed code")
        try:
            report = await asyncio.wait_for(integrity.reproduce(self.tools.benchmarks, GIT if self.git else None, self.git_env(), timeout=e.remaining()),
                                            timeout=e.remaining() + 5)
        except TimeoutError:
            e.journal.event("reproduction", "error", "The clean-copy reproduction did not finish in the build time left")
            return
        except Exception as error:
            e.journal.event("reproduction", "error", f"Clean-copy reproduction failed: {type(error).__name__}: {error}")
            return
        if report:
            report["commit"] = self.commit
            self.reproduction = report
            atomic_json(e.config.run_dir / "reproduction.json", report)
            e.journal.event("reproduction", "check", integrity.reproduction_text(report), reproduction=report)

    def git_env(self, extra=None):
        # Git must never find a repository above the project: a missing or broken project/.git
        # would otherwise make checkpoints commit into whatever repository contains the run.
        return command_env(self.tools.project, {"GIT_CEILING_DIRECTORIES": str(self.tools.project.parent), **(extra or {})})

    async def run_git(self, command, timeout, extra=None):
        """agen1's own git commands. Agents can write project/.git/config, which may name programs for
        git to run (filters, fsmonitor), so git runs in the agents' sandbox too."""
        return await run_command(command, self.tools.project, timeout, env=self.git_env(extra), sandbox=self.tools.sandbox)

    async def init_git(self):
        project = self.tools.project
        if not shutil.which("git"):
            self.engine.journal.event("coordinator", "status", "git not found; project checkpoints are off")
            return
        if not (project / ".gitignore").exists():
            (project / ".gitignore").write_text(GITIGNORE, encoding="utf-8")
        # No template: no sample hooks are copied, and none run (core.hooksPath below).
        result = await self.run_git(f"{GIT} init -q --template= && {GIT} rev-parse --is-inside-work-tree", 30)
        if result["exit_code"] != 0 or "true" not in result["output"]:
            self.engine.journal.event("coordinator", "status", f"Project git checkpoints are off: {result['output'].strip()[-300:]}")
            return
        self.git = True

    async def checkpoint(self, message):
        """Commit the project, so each benchmark score is tied to the code that produced it."""
        if not self.git or not (self.tools.project / ".git" / "HEAD").is_file():
            return
        await self.run_git(f'{GIT} add -A && {GIT} -c user.name=agen1 -c user.email=agen1@localhost commit -q --no-verify -m "$AGEN1_MESSAGE" >/dev/null 2>&1 || true',
                           120, {"AGEN1_MESSAGE": message[:500]})

    def status(self):
        state, task = self.state, self.task
        return {"builder": {"agent": state.name if state else "lead", "task": f"#{task['id']} {task['title']}" if task else "",
                            "steps": state.steps if state else 0, "active": bool(state and state.active), "reason": state.stopped if state else "",
                            "tasks_done": sum(r["outcome"] == "done" for r in self.reports), "restarts": self.failed_tasks,
                            "last_actions": state.log[-5:] if state else []},
                "hypotheses": [{"id": h["id"], **({"kind": h["kind"]} if h.get("kind") else {}), "statement": h["statement"][:200]} for h in self.hypotheses],
                "results": {hid: r["verdict"] for hid, r in self.tools.latest_results().items()},
                "plan": [{k: s[k] for k in ("id", "title", "status")} for s in self.workplan.steps if s["status"] != "dropped"],
                "benchmarks": self.tools.benchmarks.summary(), "processes": self.tools.processes.summary()}

    def integrity(self):
        """Pre-registration, each current result's check against the final measurements, the
        reproduction, and the code review, for the paper and for /refine."""
        registry = self.tools.benchmarks.registry
        data, records = registry.load(), history(self.engine.config.run_dir)
        by_id = {h["id"]: h for h in self.hypotheses}
        checks = {hid: integrity.assess(by_id[hid], data, records, r.get("metrics") or {})
                  for hid, r in self.tools.latest_results().items() if hid in by_id}
        # What a check of one number cannot see: conditions that never ran, and verdicts the skeptic does not accept.
        open_findings = self.open_findings()
        for hid, record in self.tools.latest_results().items():
            if hid in checks:
                checks[hid] |= {key: value for key, value in (("not_run", skeptic.not_run(record.get("conditions"))), ("questioned", any(f["hypothesis"] == hid for f in open_findings))) if value}
        review = self.results_review and {**self.results_review, "findings": [{**f, "recorded_again": f in skeptic.serious(self.results_review) and f not in open_findings}
                                                                              for f in self.results_review["findings"]]}
        return {"preregistration": registry.summary(), "checks": checks, "reproduction": self.reproduction, "code_review": self.code_review, "results_review": review,
                "flat_outcomes": integrity.flat_outcomes(self.tools.project), "inert": [skeptic.inert_line(i) for i in skeptic.inert(self.tools.project)],
                "data_faults": [f["fact"] for f in self.tools.noticed()]}

    def report(self, final):
        files, more = self.tools.tree(200)
        checks = self.integrity()
        results = [{**r, "check": checks["checks"].get(r["hypothesis"], r.get("check"))} for r in self.tools.latest_results().values()]
        return {"hypotheses": self.hypotheses, "results": results, "integrity": checks,
                "results_recorded": len(self.tools.results), "benchmarks": self.tools.benchmarks.summary(),
                "final_benchmarks": brief_run(final) if final else None,
                "builder": self.lead_reason or "not started", "builder_steps": sum(r["steps"] for r in self.reports),
                "restarts": self.failed_tasks, "tasks": self.reports, "project": str(self.tools.project), "files": files,
                "files_truncated": more, "git": self.git, "commit": self.commit, "machine": machine_summary(),
                "artifacts": self.tools.artifacts}

    async def remember_lessons(self, report):
        e = self.engine
        if not e.memory.enabled:
            return
        benchmarks = "; ".join(f"{b['name']} {b['status']} latest {b['latest']} best {b['best']}" for b in report["benchmarks"]) or "no benchmarks"
        by_id = {h["id"]: h for h in self.hypotheses}
        verdicts = "; ".join(f"{r['hypothesis']} {word(by_id.get(r['hypothesis']), r['verdict'])}: {r['summary'][:200]}" for r in report["results"]) or "no results recorded"
        failed = "; ".join(f"'{r['title'][:80]}' failed: {r['report'][:200]}" for r in report["tasks"] if r["outcome"] == "failed")[:1200]
        await e.memory.remember(f"Build lesson for '{e.config.topic[:200]}': the build ended with '{report['builder'][:200]}' after "
                                f"{len(report['tasks'])} tasks ({report['restarts']} failed). Benchmarks: {benchmarks}. Results: {verdicts}."
                                + (f" Failed approaches: {failed}." if failed else ""),
                                "lesson", topic=e.config.topic[:200], run=e.config.run_dir.name)

    async def run(self):
        e = self.engine
        e.journal.event("coordinator", "phase", f"Build phase: {e.remaining():.0f}s to turn research into code, benchmarks, and results",
                        project=str(self.tools.project), command_timeout=e.config.command_timeout)
        self.tools.hypotheses[:] = await self.hypothesize()
        if not self.hypotheses:
            return None
        self.register()
        await self.init_git()
        # Keep time at the end for the final benchmarks and the integrity checks.
        build_end = e.phase_deadline
        self.build_end, self.build_seconds = build_end, max(0, build_end - time.monotonic())
        e.phase_deadline = build_end - self.final_reserve()
        background = [asyncio.create_task(self.auto_benchmarks()), asyncio.create_task(self.heartbeat())]
        try:
            await self.build_loop()
        finally:
            for task in background:
                task.cancel()
            await asyncio.gather(*background, return_exceptions=True)
            await self.tools.processes.stop_all()
            e.phase_deadline = build_end
        final = await self.final_benchmarks()
        await self.checkpoint("final state of the build phase")
        if self.git:
            head = await self.run_git(f"{GIT} rev-parse --short HEAD", 30)
            self.commit = head["output"].strip() if head["exit_code"] == 0 else ""
        await self.verify()
        if await self.last_repair(build_end):
            final = await self.final_benchmarks() or final
            await self.checkpoint("after the last repair")
            if self.git:
                head = await self.run_git(f"{GIT} rev-parse --short HEAD", 30)
                self.commit = head["output"].strip() if head["exit_code"] == 0 else self.commit
            self.keep_earlier_reproduction()
            await self.verify()
        self.tools.refresh_artifacts()
        report = self.report(final)
        atomic_json(e.config.run_dir / "build.json", report)
        await self.remember_lessons(report)
        e.journal.event("coordinator", "phase", f"Build phase complete: {ways.progress(len(report['results']), self.hypotheses)} in {len(report['tasks'])} tasks; {report['builder']}")
        return report
