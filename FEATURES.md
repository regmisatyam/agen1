# agen1: what it can do

agen1 is an autonomous research lab that runs on your own model. Give it a question and a time budget. It reads the literature, builds and runs experiments, and writes an IEEE-style paper with real figures, measured results, and checked citations.

## From question to paper
- **Study plan first.** It works out the real goal, the key questions, the success criteria, and the figures the paper needs, then checks progress against that plan.
- **Parallel literature research.** Researchers search arXiv, Semantic Scholar, OpenAlex, and the web, read full-text PDFs, and save findings tied to a source, with checked quotes.
- **Experiments, not just reviews.** A scientist turns the findings into testable hypotheses. A lead and its engineers write the code, benchmarks, and experiments, run them on your machine, and record the results.
- **A real paper.** `paper.md` and `paper.html` follow IEEE structure, with numbered references, figures and tables, an opening notice that it is an automated draft, not peer reviewed, and a verification-record appendix.

## Research integrity built in
- **Pre-registration.** Each hypothesis's metric and target are fixed before any result exists, and later changes are reported as deviations.
- **Measured numbers only.** Every number in a recorded result must match a value a program produced (benchmark runs, process logs, `results/` files), and keeps where it was found. Numbers typed into shell commands, code, or files don't count. A "supported" verdict is refused when the registered criterion isn't met.
- **Clean-copy re-run.** At the end, the benchmarks are re-run from the committed code with up to three seeds; all must agree. It's a re-run, not an independent replication.
- **Automated code review.** A reviewer checks for leakage, hard-coded results, unfair baselines, statistical errors, and simulation bookkeeping bugs, and must quote the code it blames.
- **Fact-checked draft.** Every cited sentence is compared with its source and corrected or removed if the source doesn't support it; anything left unsupported or unchecked is marked and reported.
- **Outcomes that never vary** (e.g. a threshold every run passes) are flagged, and the paper must say that no conclusion follows from them.

## Figures chosen for the data
`paperfigs.py` draws publication figures matched to the kind of data: CI bands, bar charts with whiskers, heatmaps, network diagrams, pipelines, cellular-automata snapshots, agent trajectories, phase portraits, Pareto fronts, and animated GIFs.

## Built for local models
- **Works with any OpenAI-compatible server** (vLLM, LiteLLM, Ollama, LM Studio), and sizes its context and replies from the model's window.
- **Forgiving with tool calls:** it repairs broken JSON, reads Qwen-style and Python-style calls, uses a tool call drafted in the model's reasoning, and asks again when a reply is prose.
- **Handles models that over-reason:** it switches thinking off (adding `/no_think` when the server ignores the switch) and writes the paper in sections if one reply can't hold it.
- **Keeps itself out of loops:** repeated tasks are dropped, progress is measured from real changes, and a stalled build ends instead of burning hours.
- **Gets full text past paywalls legitimately:** when a publisher blocks it, it finds an open-access copy via OpenAlex, arXiv, or Europe PMC.

## Iterate and correct
- **`--refine`** starts a new iteration that targets what the last one didn't achieve.
- **`agen1 feedback`** passes corrections to agents while a run is going and to later runs.
- **Long-term memory** (mem0, optional) carries findings and lessons across runs.
- **Live view:** `agen1 watch` and `agen1 status` show progress. Every benchmark run is logged and every score is tied to a git commit.

## Try it in 90 seconds, offline
```bash
agen1 run "Can binary search speed up membership queries?" --demo --seconds 90 --run-dir runs/demo
```

*agen1's papers are AI-generated drafts: check their claims, code, and citations before you use them.*
