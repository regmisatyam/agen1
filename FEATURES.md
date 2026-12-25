# agen1: what it can do

agen1 is an autonomous research lab that runs on your own model. Give it a question and a time budget. It reads the literature, builds and runs experiments, and writes an IEEE-style paper with real figures, measured results, and checked citations.

## From question to paper
- **Study plan first.** It works out the real goal, the key questions, and the success criteria, then checks progress against that plan.
- **It decides how to answer.** From your question it decides whether code is needed at all, how to go about it, how to split the time, whether figures would help, and which sections the paper has. `--build`, `--research-only`, `--way`, and `--research-time` decide for it.
- **Its own browser.** An Electron browser that only agen1 uses: agents search the web, open pages that need JavaScript, follow links, and use a site's own search, each in its own tab. `--browser show` lets you watch. It only reads: no sign-ins, form posts, or private addresses, and it stops at CAPTCHAs instead of getting around them.
- **Parallel literature research.** Researchers search arXiv, Semantic Scholar, OpenAlex, and the web, read full-text PDFs, and save findings tied to a source, with checked quotes.
- **Experiments, not just reviews.** A scientist turns the findings into testable hypotheses, or into measurements, requirements, or whatever else the question needs. A lead and its engineers write the code, benchmarks, and experiments, run them on your machine, and record the results.
- **A build plan the engine checks.** Every step says how to tell it is done, and the engine looks for itself: an engineer's word is not enough. The plan survives a restart.
- **A real paper.** `paper.md` and `paper.html` follow IEEE structure, with numbered references, figures and tables, an opening notice that it is an automated draft, not peer reviewed, and a verification-record appendix.

## It thinks for itself
- **Seven ways of working.** Measure, test hypotheses, explore, build, derive, repeat a published result, or only read: it chooses what suits the question and changes its way when the findings call for that.
- **It questions itself.** Before the plan, after the reading, after the results, and before the paper it asks what is really asked, what it believes and how surely, what would show it wrong, and what to find out next.
- **It asks other models.** Those on your server, or any you name. Each answers alone, and it weighs their reasons instead of counting votes. Before the paper they look for what is wrong with its answer.
- **It says how sure it is.** An answer is called sure only when every aim is decided and there is a reply to the strongest objection. The paper says how its first guess changed.
- **Opinions stay opinions.** Neither what it believes nor what other models say is ever used as a source or a measurement.

## Research integrity built in
- **Pre-registration.** Each hypothesis's metric and target are fixed before any result exists, and later changes are reported as deviations.
- **Criteria that can fail.** Each target must tell the value expected if the hypothesis is true from the one expected if it is false. This is checked before anything runs.
- **The registered experiment, not a similar one.** Each hypothesis names the conditions it compares. A verdict is refused until every one of them is in the saved results.
- **A skeptic.** It looks for designs that cannot answer their question before they run, and reopens verdicts that the measurements do not support.
- **Why, not only whether.** With time left, agen1 registers and runs follow-up hypotheses that explain its first results.
- **Measured numbers only.** Every number in a recorded result must match a value a program produced (benchmark runs, process logs, `results/` files), and keeps where it was found. Numbers typed into shell commands, code, or files don't count. A "supported" verdict is refused when the registered criterion isn't met.
- **Statistics that are tested.** Every project gets `paperstats.py`: paired and unpaired tests, confidence intervals, effect sizes, corrections for several tests, fits, and crossovers. It raises an error rather than return a number the data cannot support.
- **Bounds are called bounds.** When the best or crossing point lies at the end of the tested range, the engineer is asked to widen it, or the paper must say "at or below 64, the smallest size tested".
- **Primary sources first.** Every source has a kind, from published paper to forum post. Researchers are asked for something stronger when their findings rest only on blogs and forums, and the appendix counts the kinds.
- **Clean-copy re-run.** At the end, the benchmarks are re-run from the committed code with up to three seeds; all must agree. It's a re-run, not an independent replication.
- **Automated code review.** A reviewer checks for leakage, hard-coded results, unfair baselines, statistical errors, and simulation bookkeeping bugs, and must quote the code it blames.
- **Fact-checked draft.** Every cited sentence is compared with its source and corrected or removed if the source doesn't support it; anything left unsupported or unchecked is marked and reported.
- **Figures and tables that match the data.** When a result changes, the figures and tables made from it are made again. A table that is still older than its data is left out of the paper.
- **Faults in the data itself.** The engine finds test questions that are copies of a few, a baseline that changed under the same name, and long inputs the model never read in full. What is not fixed is stated in the paper.
- **Outcomes that never vary** (e.g. a threshold every run passes) are flagged, and the paper must say that no conclusion follows from them.

## Figures chosen for the data
`paperfigs.py` draws publication figures matched to the kind of data: CI bands, bar charts with whiskers, heatmaps, network diagrams, pipelines, cellular-automata snapshots, agent trajectories, phase portraits, Pareto fronts, and animated GIFs.

## Built for local models
- **Works with any OpenAI-compatible server** (vLLM, LiteLLM, Ollama, LM Studio), and sizes its context and replies from the model's window.
- **Forgiving with tool calls:** it repairs broken JSON, reads Qwen-style and Python-style calls, uses a tool call drafted in the model's reasoning, and asks again when a reply is prose.
- **Handles models that over-reason:** it switches thinking off (adding `/no_think` when the server ignores the switch) and writes the paper in sections if one reply can't hold it.
- **Keeps itself out of loops:** repeated tasks are dropped, progress is measured from real changes, and a stalled build ends instead of burning hours.
- **Gets full text past paywalls legitimately:** when a publisher blocks it, it finds an open-access copy via OpenAlex, arXiv, or Europe PMC.

## It works on by itself
- **Another way when something fails.** When tasks keep failing, a step is blocked, or a hypothesis stays undecided, a scout searches papers, documentation, and issue reports for another way to the same goal, and the lead plans with it.
- **New ideas.** When the paper is written, the scout says what the results make worth doing next, each idea with its reason, plan, and sources.
- **Autopilot.** It goes on with the best idea, iteration after iteration, until the time you gave it is up or nothing is worth doing. `--autopilot suggest` leaves the choice to you, and `--autopilot off` ends with the first paper.
- **It learns how to work.** After a run it notes what to do differently next time, and every later run gets those notes.

## Safe to leave alone
- **A sandbox for agents' commands** on macOS, and on Linux with `bubblewrap`: they write only in the run's folders, cannot read your keys or personal folders, and cannot control other programs. `--allow-read` opens a folder, and `--sandbox off` turns it off.
- **Your API keys stay with agen1.** They are never passed to the commands agents run.

## Iterate and correct
- **`agen1 eval`** runs six questions with known answers and scores the results, so you can compare models and versions; `--score` checks any finished run.
- **`--write-only`** writes the paper again from what a run saved, when the model server failed at the end.
- **`--refine`** starts a new iteration that targets what the last one didn't achieve.
- **`agen1 feedback`** passes corrections to agents while a run is going and to later runs.
- **Long-term memory** (mem0, optional) carries findings and lessons across runs.
- **Every step in your browser:** `agen1 ui` shows every task, every engineer, and every step live, with the command, the output, and what the model was shown and answered. Start, stop, and steer runs there.
- **In the terminal:** `agen1 watch` and `agen1 status` show progress. Every benchmark run is logged and every score is tied to a git commit.
- **Test every benchmark you have:** `agen1 bench --all` runs those of every past run and says why any failed; `--check` finds the problems without running anything, including benchmarks whose own code says their numbers are made up.

## Try it in 90 seconds, offline
```bash
agen1 run "Can binary search speed up membership queries?" --demo --seconds 90 --run-dir runs/demo
```

*agen1's papers are AI-generated drafts: check their claims, code, and citations before you use them.*
