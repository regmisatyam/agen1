# Agen1 Research

A local-first autonomous research lab for your terminal. Give it a question and a time budget, and it will:

1. **Research** the literature with parallel agents (Semantic Scholar, OpenAlex, Brave, page and PDF reading), saving source-linked findings.
2. **Hypothesize**: turn those findings into testable, computational hypotheses.
3. **Build and run**: an engineer agent with a real terminal writes benchmarks first, then the system, runs experiments, and records measured results. You can check the benchmarks at any time while it works.
4. **Write** a cited paper covering the literature, hypotheses, setup, and measured results.

It runs against any OpenAI-compatible model server (vLLM, Ollama, LM Studio), keeps long-term memory across runs with [mem0](https://github.com/mem0ai/mem0), and records everything it does to disk.

> **New here?** Follow [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md): install, offline demo, first live run, in about ten minutes.

```
 session (--hours / --seconds)
 ├─ research ─────────────┤├─ build: hypotheses → benchmarks → code → experiments ─┤├─ write ─┤
 │  --research-time (40%)  ││  the rest of the session                               ││ ≤ 5 min │
 │  unused time rolls over ─┘│  benchmarks re-run every --bench-interval              ││  paper  │
```

## Quick start

Python **3.11+**. The core has no third-party dependencies.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[all]'        # PDF reading + mem0 memory; plain `pip install -e .` also works

# Offline demo: synthetic research, then a real (tiny) build with a measured benchmark
agen1 run "Can binary search speed up membership queries?" --demo --seconds 90 --run-dir runs/demo
agen1 status runs/demo
cat runs/demo/BENCHMARKS.md runs/demo/paper.md
open runs/demo/paper.html        # the paper with its figures, in a browser
```

The demo needs no model or keys. Its literature is synthetic; its build is real: it writes `project/system.py`, a benchmark, measures it, and records the result.

## The interactive session

Run `agen1` with no command, like `claude`, and set up the run before you start it:

```text
$ agen1
agen1 · autonomous research lab
  model   llm1 at http://172.40.1.35/ai/v1  ✓
  session 1h: research up to 24m, then build and benchmark, then write · reasoning off
  context nothing attached
Type a research question to start. @path attaches a file. /help lists commands.
› /time 2d
› /reasoning off
› /hypothesis Text-guided pruning keeps 95% of VQA accuracy at a third of the visual tokens
› How well does SparseVLM-style visual token pruning hold up? @notes/sparsevlm.pdf @papers/
```

Typing a question starts the run in the same terminal; `Ctrl+C` stops it and writes the paper (twice stops at once), and you are back at the prompt. `@path` attaches a file or a folder's supported files (text, Markdown, PDF, DOCX, CSV, JSON, HTML). Tab completes commands, options, models, and paths.

| Command | What it sets |
| --- | --- |
| `/time 2h` · `90m` · `1h30m` · `2d` | Session length |
| `/research 40%` · `45m` | Research share; the rest builds and benchmarks |
| `/build on\|off` | Build phase (off: literature paper only) |
| `/reasoning on\|off` | Model thinking before answers |
| `/url <base-url>` · `/model [id]` | Model server; `/model` alone lists what it serves |
| `/add <path…>` · `/proposal <path…>` · `/files [clear]` | Supporting files and scope-setting proposals |
| `/hypothesis [text\|clear]` | Your own hypotheses instead of the model's |
| `/workers n` · `/memory auto\|local\|cloud\|off` | Researchers and long-term memory |
| `/access full\|restricted` | Full (default): research agents also get a shell, and file tools reach the whole computer |
| `/set [option value]` | Any `run` option, e.g. `/set request_timeout 180`; `/set` alone lists them |
| `/runs` · `/resume [n\|dir]` · `/status [n\|dir]` | List, continue, or inspect runs in `./runs` |
| `/config` · `/reset` · `/doctor` · `/verbose` · `/demo` · `/help` · `/quit` | |

Settings persist in `~/.agen1/settings.json` (`AGEN1_SETTINGS` moves it), so `/url`, `/model`, `/time` and the rest are remembered; saved settings override environment variables. Options on the command line apply to one session: `agen1 --hours 2 --no-reasoning` opens the session with them, and `agen1 "your question" --hours 2` also starts the run at once. Files and hypotheses belong to the next run only. The session shows a compact log without raw model traffic (`/verbose on` shows it); `events.jsonl` keeps everything.

## Connect your model

```bash
cp .env.example .env            # then edit: AGEN1_BASE_URL, AGEN1_MODEL, and any API keys
agen1 doctor                    # checks keys, optional features, and that the model is served
```

`agen1` loads `./.env` automatically; variables already exported in your shell win. For vLLM specifics see [docs/VLLM.md](docs/VLLM.md).

## Run research that builds and tests something

The same run from the command line, for scripts:

```bash
agen1 run "How do Bloom filters trade false-positive rate for memory against exact hash sets?" \
  --hours 2 --research-time 40m --run-dir runs/bloom \
  --no-reasoning --request-timeout 180 --stall-seconds 600
```

Then, from another terminal, while it works:

```bash
agen1 watch runs/bloom          # live dashboard: phase, time left, hypotheses, benchmarks, activity
agen1 bench runs/bloom          # run the benchmarks yourself, right now, on a snapshot of the code
cat runs/bloom/BENCHMARKS.md    # scoreboard: latest, best, target, trend for each benchmark
git -C runs/bloom/project log --oneline   # one commit per automatic benchmark run
```

`Ctrl+C` stops the agents and still writes the paper. Re-running the same `--run-dir` resumes it.

### Splitting the time

`--research-time` sets how much of the session goes to literature research; the rest (minus a writing reserve of 20%, at most five minutes) builds and runs the system.

| Command | Research | Build | Write |
| --- | --- | --- | --- |
| `--hours 1` (default `--research-time 40%`) | up to 24 min | ≥ 31 min | 5 min |
| `--hours 4 --research-time 1h` | up to 60 min | ≥ 175 min | 5 min |
| `--hours 2 --research-time 0%` | skipped: builds on saved evidence | 115 min | 5 min |
| `--hours 1 --research-only` | 55 min | none | 5 min |

Research **may finish early** once its assignments are covered and every retrieved source is read; its unused time rolls over to the build phase. Research is never cut short by building. Accepted forms: `40%`, `90s`, `45m`, `1.5h`. Set a default with `AGEN1_RESEARCH_TIME` in `.env`.

Supply your own hypotheses instead of the model's with `--hypothesis "..."` (repeatable). On resume, the saved `hypotheses.json` is reused unless you pass new ones.

## The build phase

After research, a *scientist* proposes up to `--max-hypotheses` (default 3) testable hypotheses from the evidence, each with an experiment, baseline, metric, and goal, and saves them to `hypotheses.json`. Then engineers work in `run_dir/project/` with these tools:

| Tool | What it does |
| --- | --- |
| `shell` | Any bash command in the project, up to `--command-timeout` (default 900 s). Output keeps its start and end. Once `project/.venv` exists, its `python`/`pip` come first on `PATH`. |
| `start_process` / `process_status` / `stop_process` | Long-running background jobs (training, servers), logged to `project/.agen1/logs/`. |
| `write_file` / `append_file` / `edit_file` / `read_file` / `list_files` | Atomic file writes, writing long files in parts, exact-snippet edits, chunked reads. |
| `run_benchmarks` | Run `benchmarks.json` now and see the metrics. |
| `record_result` | Record a hypothesis verdict (`supported`, `refuted`, `inconclusive`) with measured metrics: n, means, confidence intervals, p-values. |
| `add_figure` / `add_table` | Put a finished plot (PNG, JPG, SVG) or results table (CSV, TSV, Markdown) in the paper, with a caption. Saved in `figures.json`; the latest version of each file is used when the paper is written. |
| `search_papers` / `search_arxiv` / `search_web` / `fetch_page` / `download_paper` / `read_source` | Look things up: papers and their full text, library docs, sources found during research. |
| `recall` | Search long-term memory (when mem0 is on). |

The work is split between a **lead engineer**, which plans one to three small, self-contained tasks at a time, and **engineers**, one per task, each starting fresh with only that task's context and ending with a report the lead plans from (see [the agents](#the-agents-and-the-context-each-one-gets)). The order is **benchmarks first** (enforced: while `benchmarks.json` does not exist, a benchmarks task runs before any other), then the system in small tested steps against a baseline, then experiments and `record_result` for every hypothesis. The lead cannot end the build while hypotheses are untested or benchmarks fail and more than two minutes remain (it is refused up to three times). Task reports are saved in `tasks.json`. Experiments that need a language model can use `AGEN1_BASE_URL` and `AGEN1_MODEL`, which are set in the engineers' environment.

Engineers are told to work like a published study: the hypothesis's baseline under the same conditions, a swept independent variable (for example several context lengths), at least five seeds or samples per condition when runs are short, raw per-trial results saved under `project/results/`, mean ± standard deviation with 95% confidence intervals, and a significance test against the baseline (paired t-test, Wilcoxon, or bootstrap) with its p-value and effect size. They plot results with matplotlib (error bars, baseline shown, labeled axes) and register the figures and summary tables with `add_figure` and `add_table`. The lead cannot end the build while results have no figure or table. Engineers and the scientist are told the computer's CPU, memory, and GPU (CUDA, or `mps` on Apple silicon), so they plan experiments that fit it.

> **Permissions:** engineers run commands **with your OS user's permissions**: the internet, `pip`, `git clone`, model downloads, and every file your user can reach. The project directory is its working directory, not a sandbox. With `--access full` (the default) research agents can also run shell commands and file tools reach the whole computer; `--access restricted` (or `/access restricted`) takes the research agents' shell away and keeps their files in the run directory. Run agen1 as a dedicated user, in a container or VM, when that matters. Use `--research-only` to disable building entirely.

### Benchmarks you can check while it writes

The engineer's first job is `project/benchmarks.json`:

```json
{"benchmarks": [
  {"name": "accuracy", "command": "python bench/accuracy.py", "metric": "accuracy",
   "goal": "max", "target": 0.9, "hypothesis": "H1", "timeout": 300}
]}
```

Each command prints its metrics as a JSON object on its **last line**, such as `{"accuracy": 0.91, "latency_ms": 12}`. Lines like `accuracy=0.91` also work. A run's status is one of:

| Status | Meaning |
| --- | --- |
| `pass` | exit code 0, metric found, target met (or no target) |
| `below_target` | metric found but short of `target` (in the direction of `goal`) |
| `no_metric` | exit code 0 but the named metric was not printed |
| `fail` | non-zero exit code |
| `timeout` | ran past its `timeout` |

Benchmarks run in three ways, and every run is appended to `benchmarks/history.jsonl` and summarized in `BENCHMARKS.md`:

- **Automatically**, every `--bench-interval` seconds (default 300) while project files have changed, on a **snapshot copy** of the project, so the agent's half-finished edits and the benchmark never collide. Each automatic run commits the project to its own git repository (`project/.git`, hooks disabled, never the repository the run directory sits in), so every score maps to exact code. If git is missing or cannot create the repository, checkpoints are skipped and the log says why.
- **By the engineer** with `run_benchmarks`, and once more at the end of the build (`final`).
- **By you**, any time: `agen1 bench RUN_DIR` (snapshot; `--in-place` to run in `project/`; `--only NAME`; `--list`). Exit code 0 means every benchmark passed and 4 means at least one did not.

Benchmark commands are code written by the AI. `agen1 bench` executes it with your permissions.

## Long-term memory (mem0)

With `pip install -e '.[memory]'` (mem0 plus the local, CPU-only fastembed embedder), every run:

- **recalls** memories related to its topic, which the planner, scientist, and engineer see as unverified leads (researchers and the engineer can also call `recall`);
- **stores** its model-read findings, hypotheses, experiment results, and a build lesson (what worked, what the benchmarks showed).

So a run on a related topic next week starts from what earlier runs learned, including failed approaches.

| Setting | Default | Notes |
| --- | --- | --- |
| `--memory` | `auto` | `auto` = local mem0 if installed, else off. `local`, `cloud` (Mem0 platform, needs `MEM0_API_KEY`; sends text to Mem0's servers), `off`. Always off with `--demo`. |
| `--memory-dir` / `AGEN1_MEMORY_DIR` | `~/.agen1/memory` | Local Qdrant store and history database. Nothing is written to `~/.mem0`. |
| `--memory-user` | `agen1` | Namespace. Runs sharing it recall each other. |
| `AGEN1_MEMORY_EMBEDDER` | `fastembed` (BAAI/bge-small-en-v1.5) | Or `ollama:nomic-embed-text`, `huggingface:<model>`, `openai:<model>` (uses `AGEN1_BASE_URL` unless `AGEN1_MEMORY_EMBEDDER_URL` is set). Unknown models need `AGEN1_MEMORY_EMBEDDER_DIMS`. |
| `--memory-infer` | off | Let mem0 use your model to extract and merge facts. Slower; by default findings are stored verbatim. |
| `--memory-config FILE` | — | A complete mem0 config (JSON) replacing the local defaults. |

The first local run downloads the embedding model (~70 MB) from Hugging Face. mem0's telemetry is turned off (`MEM0_TELEMETRY=False`) unless you set it yourself. Memory failures never stop a run: after three in a row it switches off for the session and says so in the log. The local store allows one process at a time, so two concurrent runs (or `agen1 memory` during a run) cannot both use it; the second continues without memory.

```bash
agen1 memory search "bloom filter false positives"     # what do earlier runs know?
agen1 memory add "Our lab's GPU has 24 GB; keep models under 7B"   # seed it with your own facts
agen1 memory list
```

## Supply a proposal or reference material

```bash
agen1 run "How might a lid affect the cooling rate of a cup of water?" \
  --proposal examples/cooling-proposal.md --material examples/cooling-data.csv \
  --material /path/to/reference-paper.pdf --hours 1 --run-dir runs/cooling
```

`--proposal` supplies goals, scope, and constraints; `--material` supplies notes, papers, or datasets. Both become citable sources; agents read further with `read_material`. Supported: `.txt .md .markdown .rst .csv .tsv .json .jsonl .html .htm`, PDF (with the `pdf` extra, first 30 pages, no OCR), and DOCX. Each input is limited to 20 MB and 200,000 extracted characters. Snapshots are stored under `materials/`. Supplied claims are treated as unverified, and document text never authorizes actions. To add files later, stop the run, then `agen1 add-material --run-dir runs/cooling --material more.txt` and resume.

## What each phase does automatically

1. **Planner** splits the question into one assignment per researcher, using saved evidence and recalled memories.
2. **Researchers** search, read, and save source-linked notes. A watchdog cancels agents with no progress within `--stall-seconds`; three identical calls, eight unproductive actions, ten actions without a note, or four consecutive failures also stop one. A model-based reviewer can redirect or stop workers every 30 s.
3. **Research restarts**: if a researcher fails or sources remain unread, research restarts while research time remains (up to `--max-restarts`), alternating `agents-simplified` (reasoning off, smaller context) and `direct` (the engine searches and asks the model about one source at a time; if the model is down it saves labelled verbatim excerpts).
4. **Scientist** proposes hypotheses (falls back to yours, or to one generic hypothesis, if the model fails).
5. **Lead and engineers** build and test as described above, with automatic benchmark runs and git checkpoints. If the lead cannot produce a plan, a default task is used: benchmarks first, then the next untested hypothesis.
6. **Writer** produces the paper from every note (or analyst digests of them) plus the hypotheses, benchmark measurements, recorded results, and figures and tables. Citations must be real source IDs, or an honest fallback paper is assembled from the saved files instead. A hypothesis without a recorded result is reported as untested. See [the paper](#the-paper).

## The paper

`paper.md` is written like an IEEE paper, and `paper.html` is the same paper as one self-contained page (figures embedded) to read, share, or print to PDF from a browser.

- **Structure.** With experiments: Abstract, Index Terms, I. Introduction (with contributions), II. Related Work, III. Methodology, IV. Experimental Setup, V. Results, VI. Discussion, VII. Limitations and Threats to Validity, VIII. Conclusion and Future Work. A literature-only run gets a survey structure (Background, Review Method, Findings with a comparison table, Open Problems). Both end with the references, and a build adds **Appendix A. Reproducibility**: the git commit of `project/`, the computer, the agent's model and time, where every measurement is logged, and each benchmark's command.
- **Figures and tables.** The engineers' registered figures and tables, plus ones agen1 makes from what it measured itself: a chart of each benchmark's value across its runs with the target line (`figures/benchmark-*.svg`), a table of benchmark results, and a table of hypotheses and verdicts. The writer places each with a marker where it belongs and discusses it; any it does not place go before the Discussion. Figures are numbered Fig. 1, 2, …; tables Table I, II, ….
- **References.** The writer cites source IDs, which are checked against the retrieved sources and then numbered [1], [2], … in order of first citation. The reference list is in IEEE style, built from the search APIs' metadata: authors as initials and surname (et al. after six), “Title,” *Venue*, vol., no., pp., year, and DOI, or arXiv number, or for web pages the site, access date, and URL. Only cited sources are listed; each keeps its source ID in an HTML comment, so it can be traced to `sources.json`.
- Researchers have `search_arxiv` besides Semantic Scholar, OpenAlex, and Brave, and `download_paper` fetches full text for any arXiv or open-access paper, so findings can come from methods and results sections rather than abstracts.

## The agents, and the context each one gets

Every agent role sees only what its job needs, sized from the model's real context window, so a long run never has to squeeze everything into one prompt.

| Agent | Job | What it sees |
| --- | --- | --- |
| Planner | split the question into assignments | topic, recalled memories, a summary of saved evidence |
| Researchers (parallel) | search, read, save source-linked notes | its assignment, its own conversation, its action log, recent shared notes and sources |
| Reviewer | redirect or stop circling researchers | each researcher's recent calls and outcomes, shared evidence |
| Extractor | pull findings from one source (direct research) | that one source |
| Analysts (parallel) | condense notes that outgrow a window into cited digests | one slice of the notes each |
| Scientist | propose testable hypotheses | every note, or analyst digests when they do not fit |
| Lead engineer | plan the next 1–3 build tasks | hypotheses, recorded results, benchmark standings with hints, task reports, file list |
| Engineers (one per task) | build, run, measure, report | its task, its hypothesis, the latest task reports, its own conversation |
| Compactor | summarize an agent's oldest turns | the turns being compacted and the earlier summary |
| Writer | write the paper | every note (or digests), hypotheses, measurements, results |

Engineers start each task with a fresh memory and hand back a report, so a multi-hour build is a chain of short, focused conversations rather than one that keeps growing. A failed task (looping, six failed steps in a row) is reported to the lead with its last error and actions, and the lead plans a smaller step with a different approach. Failures never end the build: it keeps fixing until build time runs out, pausing between attempts (15 s, doubling to 5 min) after more than `--max-restarts` failures in a row, so a model or server outage is not hammered.

## Context window and compaction

- **The window is detected.** With `--context-limit 0` (the default) agen1 asks the server: vLLM lists `max_model_len` under `/models`; behind gateways such as LiteLLM, which do not, it sends one request with an impossible `max_tokens`, which the server refuses without generating, naming its limit. `agen1 doctor` shows the result. If the server does not say, agen1 assumes 100,000 tokens. An explicit `--context-limit` (or `AGEN1_CONTEXT_LIMIT`) wins, but never above what the server reports.
- **Token counts are calibrated.** The server's own `prompt_tokens` replace the starting estimate of 3 characters per token, so "near the limit" means near the real limit.
- **Compaction happens near the limit, not before.** When an agent's next request would pass `--compact-at` (default 0.8) of the window, a compactor agent summarizes its oldest turns into the conversation's opening message and keeps the newest turns verbatim (about 30% of the window). The agent's one-line-per-action log stays in every request, so it never redoes work. If summarizing fails, the oldest turns are dropped and the log still lists them.
- **Requests are laid out for prefix caching.** System prompt, task (plus any summary), and conversation turns come first and only grow; the changing status (time left, action log, evidence, benchmarks) is appended to the newest message. vLLM's automatic prefix caching then reuses the whole history, so a long context costs little to continue.
- **Evidence too large for one request is digested.** When the notes do not fit the writer's (or scientist's) window, analyst agents each condense a slice in parallel, keeping numbers and `[S…]` citations; citations of unknown sources are removed. If digests still do not fit, digests are digested (up to three levels). Shortening each note is the last resort.
- **Last line of defense:** if the server still reports an overflow, the request is cut to fit and retried, and the limit the server names is adopted for the rest of the session.
- `--max-tokens` (default 0, no cap) is separate: an optional total across the whole session.
- `--context-chars` (default 40,000) bounds the evidence carried in each status update and the size of one tool result in a conversation; the rest of the window is for the conversation itself.

`status.json` and `agen1 watch` show the window, the largest prompt so far, and how many compactions happened; `summary.json` records `context_limit`, `peak_prompt_tokens`, `compactions`, `compacted_turns`, and `trimmed_requests`.

## Outputs

| File | Contents |
| --- | --- |
| `paper.md`, `paper.html` | The research paper (or an explicit fallback) with figures, tables, and IEEE references; the HTML is self-contained |
| `figures/`, `figures.json` | The paper's figures, and the figures and tables the engineers registered |
| `BENCHMARKS.md` | Live benchmark scoreboard |
| `benchmarks/history.jsonl`, `benchmarks/latest.json` | Every benchmark run: status, metrics, output tail, trigger |
| `hypotheses.json` | Hypotheses with experiment, baseline, metric, goal, citations |
| `results.json` | Recorded verdicts with metrics and the benchmark standings at that moment |
| `build.json` | Build summary: results, benchmarks, how the build ended, files |
| `tasks.json` | Every engineer task: title, outcome, report, last actions |
| `project/` | The code the engineer wrote (a git repository) |
| `status.json` | Live status (phase, time left, workers, builder, benchmarks), then the final summary |
| `summary.json` | Final metrics, schedule, rounds, tool usage, build results |
| `activity.md` / `events.jsonl` | Human-readable and structured logs of every action, result, error, and intervention |
| `plan.json`, `state.json`, `sources.json` | Assignments, checkpointed evidence and notes, source metadata |
| `materials/`, `materials.json` | Imported file snapshots and provenance |
| `workspace/` | Downloaded PDFs and research-agent files |

Known secrets (environment variables named `*API_KEY*`, `*TOKEN*`, `*SECRET*`, `*PASSWORD*`, and bearer tokens) are redacted from logs and from files the agents write. Run directories can still contain sensitive research material.

## Command reference

| Command | Purpose |
| --- | --- |
| `agen1 [QUESTION] [options]` | The interactive session (see above) |
| `agen1 run TOPIC [options]` | Start (or, with an existing `--run-dir`, resume) a session without the prompt |
| `agen1 watch RUN_DIR` | Live dashboard; `Ctrl+C` leaves it, the run continues |
| `agen1 status RUN_DIR [--json]` | One-shot view of a run |
| `agen1 bench RUN_DIR [--only NAME] [--in-place] [--list]` | Run the benchmarks now |
| `agen1 memory search\|add\|list [TEXT]` | Inspect or seed long-term memory |
| `agen1 add-material --run-dir DIR --proposal/--material FILE` | Import files into a stopped run |
| `agen1 doctor` | Check keys, optional features, and model connectivity |

Main `run` options: `--hours`/`--seconds`, `--research-time`, `--research-only`, `--hypothesis`, `--max-hypotheses`, `--command-timeout`, `--bench-interval`, `--base-url`, `--model`, `--workers`, `--llm-concurrency`, `--request-timeout`, `--stall-seconds`, `--max-restarts`, `--no-reasoning`, `--context-limit`, `--compact-at`, `--max-output-tokens`, `--max-tokens`, `--access full|restricted` (default full: research agents also get a shell, and file tools reach the whole computer), `--memory*`, `--verbose`, `--demo`. See `agen1 run --help`.

Exit codes for `run`: `0` findings or results were recorded; `2` the session completed without any; `1` configuration or execution error. None certifies scientific quality.

## Recovery and persistence

- HTTP failures and rate limits are retried (up to three attempts, honoring `Retry-After` up to 60 s). Model replies are streamed, so slow replies stay alive and a cut-off draft is kept and labelled.
- Model replies are parsed leniently: code fences, prose around JSON, raw newlines inside JSON strings, arguments beside `"tool"`, OpenAI-style `{"type":"function",...}` and `tool_calls`, Qwen `<function=...><parameter=...>` calls, and arrays of up to five actions.
- A JSON reply cut off at the output limit is regenerated with twice the room (up to 16,384 tokens), and long replies get proportionally longer request deadlines. `--max-output-tokens` defaults to a size from the context window (8,192 for windows of 128k and up) instead of a fixed 2,048, which cut off engineers writing whole files.
- An unusable reply is not kept in the conversation, where the model would copy it; the agent is told what was wrong (cut off at the output limit, invalid JSON and where, no tool named) and, for long files, to write them in parts with `append_file`. Tool errors are returned to the agent so it can change approach.
- An empty reply from a reasoning model triggers a retry with `enable_thinking: false` and a larger output budget. `--no-reasoning` starts that way.
- Paper search works without a Semantic Scholar key and falls back to OpenAlex (`OPENALEX_API_KEY` optional).
- Evidence, hypotheses, results, and benchmark history are checkpointed as they change. Resume starts a new time budget and plan, reusing evidence and hypotheses; it does not restore in-flight conversations or processes. A process lock prevents two runs in one directory.

## Development

```bash
python -m unittest discover -s tests -v
```

The suite covers research, recovery, deadlines, materials, HTTP, and the build phase: time splitting, context-window detection and calibration, compaction (summarized or dropped), the cache-friendly request layout, analyst digests, the end-to-end demo build, the lead and engineer task loop, failed-task recovery, refusal to end the build early, automatic snapshot benchmarks with git checkpoints, benchmark parsing and statuses, background processes, path confinement, mem0 call shapes and failure handling, and the CLI commands. `tests/test_http.py` binds a local port, so it fails in sandboxes that forbid that.

Modules: `engine.py` (scheduling, research, writing), `context.py` (conversations, compaction, analyst digests), `builder.py` (hypotheses, lead, and engineers), `benchmarks.py` (manifest, runs, scoreboard), `processes.py` (commands and background jobs), `memory.py` (mem0), `tools.py` (research tools), `network.py` (model client and HTTP), `storage.py` (evidence and logs), `dashboard.py` (`status`/`watch`), `cli.py`. `demo.py` is a synthetic transport for offline demos and tests.
