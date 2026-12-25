# Agen1 Research

An autonomous research agent with mixture of expert for your research problem. Give it a question and a time budget, and it will:

1. **Plan** the study from your question: the main goal, the key questions, success criteria, whether answering it needs code at all, how to split the time, whether figures would help, and what the paper should contain.
2. **Research** the literature with parallel agents (arXiv, Semantic Scholar, OpenAlex, Brave, full-text PDFs, and the web in [agen1's own browser](#agen1s-own-browser)), saving source-linked findings, then follow up on the questions still unanswered.
3. **Choose how to find out**: measure, test hypotheses, explore, build something, derive it, repeat a published result, or only read, whichever suits the question. It questions itself on the way, asks other models, and changes its way when the findings call for that. See [How it thinks](#how-it-thinks).
4. **Build and run** (when the question needs it): engineer agents with a real terminal write benchmarks first, then the system, run experiments with baselines, seeds, and significance tests, and draw figures suited to the data. You can check the benchmarks at any time while it works.
5. **Write and fact-check** an IEEE-style paper with figures, tables, and numbered references, checking every cited claim against its source.
6. **Refine**: `/refine` starts a new iteration where the paper fell short, and `/feedback` corrects the agents when they get something wrong.
7. **Go on by itself**: when something keeps failing it looks for another way, and when the paper is written it finds out what is worth doing next and goes on with the best idea until its time is up. See [Autopilot](#autopilot).

`agen1 ui` shows all of it [in your browser](#see-every-step-in-your-browser): every task, every engineer, and every step, live.

It runs against any OpenAI-compatible model server (vLLM, Ollama, LM Studio), keeps long-term memory across runs with [mem0](https://github.com/mem0ai/mem0), and records everything it does to disk.

> **New here?** Follow [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md): install, offline demo, first live run, in about ten minutes.

```
 session (--hours / --seconds)
 ├─ research ─────────────┤├─ build: its aims → benchmarks → code → experiments ───┤├─ write ─┤
 │  --research-time (auto) ││  the rest of the session                               ││ ≤ 5 min │
 │  unused time rolls over ─┘│  benchmarks re-run every --bench-interval              ││  paper  │
```

## Install

One command, no clone needed (macOS and Linux; Windows via WSL2):

```bash
curl -fsSL https://agen1.satym.me/install | sh
```

It installs [uv](https://docs.astral.sh/uv/) if you don't have it, which gives agen1 its own Python 3.11+ (downloaded if needed), and puts `agen1` on your `PATH`. Already use a Python tool manager? Any of these does the same:

```bash
uv tool install 'agen1[all]'
pipx install 'agen1[all]'
pip install 'agen1[all]'       # into the current environment
```

`[all]` adds PDF reading and mem0 memory; plain `agen1` is the dependency-free core. Update with `agen1 update`, check with `agen1 --version`, remove with `uv tool uninstall agen1` (or `pipx uninstall agen1`).

For pages that need JavaScript, and for web search without an API key, also install [agen1's own browser](#agen1s-own-browser) (needs Node.js): `agen1 browser install`.

Developing agen1 itself? Clone the repository and `pip install -e '.[all]'` in a virtualenv.

## Quick start

```bash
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
  model   llm1 at http://cstem.caldwell.edu/ai/v1  ✓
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
| `/research auto` · `40%` · `45m` | Research share; the rest builds and benchmarks (auto: the study plan decides) |
| `/build auto\|on\|off` | Build phase: auto lets agen1 decide from the question; off writes a literature paper only |
| `/browser auto\|show\|off` | agen1's own browser: hidden, with its window open, or not used |
| `/reasoning on\|off` | Model thinking before answers |
| `/url <base-url>` · `/model [id]` | Model server; `/model` alone lists what it serves |
| `/add <path…>` · `/proposal <path…>` · `/files [clear]` | Supporting files and scope-setting proposals |
| `/way [name\|auto]` | [How it works](#how-it-thinks) on this session's questions; alone, it lists the ways. auto: agen1 chooses |
| `/think on\|off` · `/advisors auto\|none\|<models>` | Whether it stops to question itself, and which other models it asks |
| `/hypothesis [text\|clear]` | Your own hypotheses instead of the model's |
| `/workers n` · `/memory auto\|local\|cloud\|off` | Researchers and long-term memory |
| `/access full\|restricted` | Full (default): research agents also get a shell, and file tools reach what the sandbox allows |
| `/set [option value]` | Any `run` option, e.g. `/set request_timeout 180`; `/set` alone lists them |
| `/runs` · `/resume [n\|dir]` · `/status [n\|dir]` | List, continue, or inspect runs in `./runs` |
| `/ui` | Open the lab [in your browser](#see-every-step-in-your-browser): every task, engineer, and step |
| `/autopilot on\|suggest\|off` | How far a run goes [by itself](#autopilot): on with its best idea after the paper, only list ideas, or neither |
| `/ideas [text]` · `/ideas dismiss I3` | What the latest run could do next, and the ways it found around failures; add an idea of your own, or drop one |
| `/next [n]` | Look for new ideas in the latest run (or run *n*), and with autopilot on, go on with the best |
| `/refine [n] [focus]` | A new iteration of the latest run (or run *n*), researching and building where its paper fell short; `/refine I3` takes up idea I3 |
| `/feedback <text>` · `/feedback always <text>` · `/feedback [clear]` | Correct the latest run's agents, or every run's; list or forget corrections |
| `/config` · `/reset` · `/doctor` · `/verbose` · `/demo` · `/help` · `/quit` | |

Settings persist in `~/.agen1/settings.json` (`AGEN1_SETTINGS` moves it), so `/url`, `/model`, `/time` and the rest are remembered; saved settings override environment variables. Options on the command line apply to one session: `agen1 --hours 2 --no-reasoning` opens the session with them, and `agen1 "your question" --hours 2` also starts the run at once. Files and hypotheses belong to the next run only. The session shows a compact log without raw model traffic (`/verbose on` shows it); `events.jsonl` keeps everything.

## See every step in your browser

```bash
agen1 ui                # every run in ./runs, also those started in a terminal; agen1 ui runs/bloom opens one
```

It prints an address and opens it. The page needs nothing to be installed and loads nothing from the internet.

| Tab | What it shows |
| --- | --- |
| **Work** | What each agent is doing now, and phase by phase what each one did: the planner, every researcher, every engineer with its task and how it ended, the reviewers, the writer. Open an agent for its steps as they happen, and a step for its command or call, the output, what the model was shown, and what it answered. Filter by engineers, researchers, or problems, or search |
| **Thinking** | What it thinks the answer is and how sure it is, how that changed, why it works the way it does, the questions it asks itself, and what other models said |
| **Ideas** | What the run could do next and the ways it found around failures, each with its reason, plan, and sources. Choose, add, or drop one, and see what the lab has learned about how to work |
| **Results** | Each hypothesis or other aim with its target, measurement, verdict, and what speaks against it; benchmarks, figures, tables, and checks |
| **Paper** | The paper of every iteration |

You can also start a study there, write to the agents while they work, stop a run (it writes its paper from what it has; a second time stops it at once), continue it, and change its autopilot.

Only your computer can open the page, and only with the key in the address it printed. The browser remembers the key, so next time `http://127.0.0.1:8321` is enough. `--port` or `AGEN1_UI_PORT` changes the port. `Ctrl+C` closes the page; runs go on.

## How it thinks

Not every question needs a hypothesis. "How much faster is it?" wants a number, "What controls it?" a look around first, and "Design a format that..." something that works. agen1 chooses the way that suits the question:

| Way | It suits a question such as | What it sets out to do | Verdicts |
| --- | --- | --- | --- |
| `read` | What is known about it? What happened? | Nothing is run: a paper from published evidence | |
| `measure` | How much, how fast, which is best? | Measurements (M1, ...), without a target or a guess to defend | answered |
| `test` | Is it so, and why? | Hypotheses (H1, ...), each with a target it can miss | supported, refuted |
| `explore` | What happens here? What controls it? | Explorations (E1, ...): a wide look first. What stands out becomes a hypothesis, tested on fresh data | explored |
| `build` | Can you make something that ...? | Requirements (R1, ...) that the thing it builds has to meet, on cases not used while building | met, not met |
| `derive` | What follows from it? What is the bound? | Derivations (D1, ...), checked by separate code and a search for counterexamples | holds, fails |
| `replicate` | Does this published result hold? | Published results (P1, ...), repeated as described, then with one thing changed | reproduced, not reproduced |

Everything may also end inconclusive, and one study can have aims of several kinds. `--way measure` (or `/way measure`) chooses for it.

**It questions itself.** At four moments it stops and thinks, and each time writes down what it believes, how sure it is, and what would change its mind:

1. **Before the plan:** what is really asked, what it takes for granted, which ways could work, and what it has to find out (questions W1, W2, ...).
2. **After the reading:** which questions are answered, what surprised it, and whether another way would suit better now.
3. **After the results:** what they mean, which explanations there are, and what to run next. This happens after each round of experiments.
4. **Before the paper:** its answer, the strongest objection to it, and an honest reply, if there is one.

The open questions go to the researchers, the engineers, and the scout. It may change its way at most twice, never when you chose it, and it goes from reading to measuring only while 15 minutes or more are left.

**It asks other models.** At these moments it also asks up to three other models on your server, those of other families first (after the reading only when it has a question for them). Each answers alone and is not told what agen1 or the others think, because models that see an answer tend to agree with it. Then agen1 weighs their reasons. It does not count votes, and a disagreement that matters becomes a question to look up or measure. Before the paper, they look for what is wrong with its answer. Engineers and the scout can ask them too. When your server has fewer than two other models, agen1 also asks its own model once more, as a doubter that does not know what it said before.

```bash
agen1 run "..." --advisors none                          # ask nobody else
agen1 run "..." --advisors qwen3:32b,mistral-small       # these two on your server
export ANTHROPIC_API_KEY=...                             # or one on another server, with the variable that holds its key
agen1 run "..." --advisors claude-opus-5-6@https://api.anthropic.com/v1#ANTHROPIC_API_KEY
```

- **Privacy.** By default only your own model server is asked. Models you name elsewhere get your question, what the run read and measured, and what it asks and concludes. The files you supply and the findings taken from them are not sent there, but a result or an answer that rests on them can tell something of what is in them.
- **Cost and time.** Services that are paid for by use, and models that only such services offer, are asked only when you name them. Every token counts toward `--max-tokens`. On a server that holds one model in memory at a time, such as Ollama on a small computer, each question to another model means loading it, so `--advisors none` can be much faster there.
- **What it thinks is not evidence.** Neither its beliefs nor what other models say is a source, and no recorded number may come from them. Researchers are told what it wants to know, not what it expects. Before the evidence is in, it may be "leaning" at most. It may call an answer "sure" only when every aim is decided, the checks found nothing against the results, and it has a reply to the strongest objection.

Thinking takes at most a fifth of the session, and sessions under 10 minutes go without. When a thought fails, the work goes on without it. `--no-think` turns it off. The thoughts are in `mind.json`, on the page's Thinking tab, and in short in the paper's appendix.

## Autopilot

A run does not wait to be told what to do when something fails or when its paper is written:

- **Another way when something fails.** After two failed engineering tasks in a row, a step that is blocked, or work that changes nothing, a *scout* searches papers, documentation, and issue reports for another way to the same goal, and the lead plans with what it found. It does the same when research comes back empty twice, and once for each hypothesis that ends undecided. The registered targets and conditions stay as they are.
- **What to do next.** When the paper is written, the scout looks at the results for what they make worth doing: an effect without an explanation, an open objection, a simpler method, a question nobody asked. Each idea says why, how, and what you would know afterwards.
- **Going on.** With autopilot on, the lab takes up the best idea as the next iteration, as `/refine` does, and the new paper covers the whole study. It ends when the time or tokens are used up, nothing is worth doing, two ideas in a row decided nothing, or you stop it.
- **Learning from itself.** At the end it reads its own log and notes what to do differently next time in `~/.agen1/lessons.json`. Every later run gets these notes. The page lists them, and you can remove any.

| `--autopilot` | When something fails | After the paper |
| --- | --- | --- |
| `on` (the default) | looks for another way | goes on with the best idea while 15 minutes or more are left |
| `suggest` | looks for another way | lists ideas; which comes next is your choice |
| `off` | tries again, as the lead plans | ends |

`--hours` and `--max-tokens` cover all iterations together, so **a run now uses the time you give it**; `--autopilot off` ends it with the first paper. The setting can be changed while a run works, and `AGEN1_AUTOPILOT` sets your default. An idea you choose comes first, whatever the setting. The scout only searches and reads: an idea does nothing until the lab or you take it up.

```bash
agen1 ideas runs/bloom                                 # the list, with reasons and plans
agen1 ideas runs/bloom --add "Try counting filters"    # your own idea: a run that is working takes it up next
agen1 ideas runs/bloom --autopilot suggest             # change a run while it works
agen1 run --run-dir runs/bloom --refine I3 --hours 2   # take up idea I3 of a finished run
agen1 run --run-dir runs/bloom --next --hours 2        # look for new ideas in a finished run, and go on
agen1 stop runs/bloom                                  # stop a run from another terminal; it still writes its paper
```

## Connect your model

> **Caldwell University students:** connected to the *Cougar Net* network, you can use the university's AI server: set `AGEN1_BASE_URL=http://cstem.caldwell.edu/ai/v1` (or `/url http://cstem.caldwell.edu/ai/v1` in the session), then `/model` to pick a model.

```bash
mkdir -p ~/.agen1 && curl -fsSL https://raw.githubusercontent.com/regmisatyam/agen1/master/.env.example -o ~/.agen1/.env
# then edit ~/.agen1/.env: AGEN1_BASE_URL, AGEN1_MODEL, and any API keys
agen1 doctor                    # checks keys, optional features, and that the model is served
```

`agen1` loads `./.env` (per project) and then `~/.agen1/.env` (everywhere) automatically; variables already exported in your shell win, then `./.env`. For vLLM specifics see [docs/VLLM.md](docs/VLLM.md).

## Run research that builds and tests something

The same run from the command line, for scripts:

```bash
agen1 run "How do Bloom filters trade false-positive rate for memory against exact hash sets?" \
  --hours 2 --research-time 40m --run-dir runs/bloom \
  --no-reasoning --request-timeout 180 --stall-seconds 600
```

Then, from another terminal, while it works:

```bash
agen1 ui runs/bloom             # every task, engineer, and step in your browser
agen1 watch runs/bloom          # live dashboard: phase, time left, hypotheses, benchmarks, activity
agen1 bench runs/bloom          # run the benchmarks yourself, right now, on a snapshot of the code
cat runs/bloom/BENCHMARKS.md    # scoreboard: latest, best, target, trend for each benchmark
git -C runs/bloom/project log --oneline   # one commit per automatic benchmark run
```

`Ctrl+C` stops the agents and still writes the paper. Re-running the same `--run-dir` resumes it. When the paper is written early, the run goes on with its best idea until the two hours are over (see [Autopilot](#autopilot)).

### What agen1 decides, and how to decide it yourself

The planner reads your question and decides how to answer it. Its decisions, each with its reason, are in the log and in `plan.json` under `strategy`:

| Decision | How it shows | Your override |
| --- | --- | --- |
| **Whether to write code.** A question about what happened, what is known, or what something means gets a literature paper, and the whole session goes to research. A question whose answer has to be measured gets a build phase. The planner also estimates how long the experiment would take; one that cannot fit the session is made smaller or replaced by published evidence. After reading, the scientist may still find that no experiment here would help, and the time goes back to research. | `needs_code`, `code_reason` | `--build` or `--research-only` |
| **How to go about it:** measure, test, explore, build, derive, or repeat a published result (see [How it thinks](#how-it-thinks)) | `way`, `way_reason` | `--way` |
| **How to split the time**, when there is a build | `research_share` | `--research-time` |
| **Whether figures would help** | `needs_figures`, `figures_reason` | `/feedback` |
| **What the paper contains.** Sections are chosen for the study, then revised by an editor once the results are in. The editor may also leave out a figure that adds nothing, or chart numbers the sources report (only numbers found in those sources). An introduction, limitations, and an answer are always there, and method and results whenever experiments ran. | `paper` | `--proposal` with the outline you want |

If the model gives no usable plan, agen1 asks once more and says what was wrong, then plans by rule from the wording of the question.

### Splitting the time

`--research-time` sets how much of the session goes to literature research; the rest (minus a writing reserve of 20%, at most five minutes) builds and runs the system. With `auto`, the default, the study plan sets the share. A value in `.env` (`AGEN1_RESEARCH_TIME=40%`) counts as your choice, so remove it or set it to `auto` to let agen1 decide.

| Command | Research | Build | Write |
| --- | --- | --- | --- |
| `--hours 1 --research-time 40%` | up to 24 min | ≥ 31 min | 5 min |
| `--hours 4 --research-time 1h` | up to 60 min | ≥ 175 min | 5 min |
| `--hours 2 --research-time 0%` | skipped: builds on saved evidence | 115 min | 5 min |
| `--hours 1 --research-only` | 55 min | none | 5 min |

Research **may finish early** once its assignments are covered and every retrieved source is read; its unused time rolls over to the build phase. Research is never cut short by building. Accepted forms: `auto`, `40%`, `90s`, `45m`, `1.5h`. Set a default with `AGEN1_RESEARCH_TIME` in `.env`.

Supply your own hypotheses instead of the model's with `--hypothesis "..."` (repeatable). On resume, the saved `hypotheses.json` is reused unless you pass new ones.

## agen1's own browser

agen1 has its own browser, an [Electron](https://www.electronjs.org) app that only its agents and you use. Install it once (it needs Node.js with npm, and downloads Electron into `~/.agen1/browser`):

```bash
agen1 browser install
agen1 browser                                     # open it yourself
agen1 run "your question" --browser show          # watch the agents browse, one tab each
```

On Linux the browser needs a display, even when it stays hidden. On a server, install `xvfb` and start agen1 with `xvfb-run --auto-servernum agen1 run ...`; without a display agen1 reads pages without JavaScript and says so in the log.

With it, agents can `browse` pages that need JavaScript, `click` links, `type_text` into a site's search box, `scroll`, and `go_back`. `fetch_page` uses it by itself for pages that show nothing without JavaScript. Web search uses the Brave API when `BRAVE_SEARCH_API_KEY` is set, and a search page in the browser otherwise or when the API fails; `AGEN1_SEARCH=browser` always searches in the browser, and `AGEN1_SEARCH_URL` names another search page (`https://…?q={query}`). Every page read is saved as a source and cited like any other.

The browser itself, not only the prompts, limits what agents can do in it:

- **Reading only.** Agents cannot sign in, fill in password or payment fields, submit forms that send data (POST), upload, download, or grant a page permissions.
- **Public pages only.** Addresses on your computer or private network, names that point there, and the model server are refused.
- **No way around a "no".** At a CAPTCHA or bot check, or after HTTP 401, 403, or 429, the agent stops, and the browser does not open that site again in the run. agen1 looks for an open-access copy instead. The browser says what it is in its user agent. Search engines may refuse automated visits too; then web search pauses for 15 minutes, and a Brave API key is the way to avoid it.
- **Nothing shared.** It starts with an empty profile that is deleted afterwards, agents' tabs are kept apart from yours, and it does not receive the API keys in your environment.

## The build phase

After research, a *scientist* sets up what the study has to find out: up to `--max-hypotheses` (default 3) testable hypotheses, or measurements, requirements, and so on where the [way of working](#how-it-thinks) asks for them. Each has an experiment, a baseline, and a metric. A hypothesis also has a goal, a target, and the values expected if it is true and if it is false; a measurement and an exploration have none of these, only the range that would surprise nobody. What this README says of hypotheses holds for the other kinds of aims too, unless it says otherwise. The engine checks that the target tells those two apart (see [Integrity of the experiments](#integrity-of-the-experiments)) and saves them to `hypotheses.json`. Then engineers work in `run_dir/project/` with these tools:

| Tool | What it does |
| --- | --- |
| `shell` | Any bash command in the project, up to `--command-timeout` (default 900 s). Output keeps its start and end. Once `project/.venv` exists, its `python`/`pip` come first on `PATH`. |
| `start_process` / `wait` / `process_status` / `stop_process` | Long-running background jobs (training, servers), logged to `project/.agen1/logs/`. `wait` returns when a job ends or its log shows a pattern, so nobody polls it. |
| `write_file` / `append_file` / `edit_file` / `read_file` / `list_files` | Atomic file writes, writing long files in parts, exact-snippet edits, chunked reads. |
| `run_benchmarks` | Run `benchmarks.json` now and see the metrics. |
| `record_result` | Record a verdict (`supported`, `refuted`, or `inconclusive` for a hypothesis; other aims have [words of their own](#how-it-thinks)) with measured metrics: n, means, confidence intervals, p-values. The engine checks the numbers and the verdict (see [Integrity of the experiments](#integrity-of-the-experiments)). |
| `add_figure` / `add_table` | Put a finished plot (PNG, JPG, SVG) or results table (CSV, TSV, Markdown) in the paper, with a caption. Saved in `figures.json`; the latest version of each file is used when the paper is written. |
| `search_papers` / `search_arxiv` / `search_web` / `fetch_page` / `download_paper` / `read_source` | Look things up: papers and their full text, library docs, sources found during research. |
| `browse` / `click` / `type_text` / `scroll` / `go_back` | Use [agen1's own browser](#agen1s-own-browser) (when it is installed). |
| `amend_criterion` | Correct a success criterion that cannot test its statement, in the open (see [Integrity of the experiments](#integrity-of-the-experiments)). |
| `recall` | Search long-term memory (when mem0 is on). |
| `ask` | Ask [other models](#how-it-thinks) for their opinion, when there are any: at most three times per task. An answer is never evidence, and no number may be taken from it. |

The work is split between a **lead engineer**, which keeps a plan of the whole build, and **engineers**, one per step, each starting fresh with only that step's context and ending with a report the lead plans from (see [the agents](#the-agents-and-the-context-each-one-gets)).

**The plan** is saved in `workplan.json` and continues after a restart. Each step says what to do, which steps it depends on, and how to tell it is done, as conditions the engine checks itself: a file with enough data rows, a benchmark that reports a value, a recorded result, a registered figure or table, a command that exits with 0. An engineer that calls a step finished while a condition does not hold is told which one and goes on. A step whose conditions already hold is not run, and neither is a "final verification" of finished work. A step that makes something again (kind `fix`, or a title such as "Re-run H1" or "Regenerate the figures") needs results, data files, figures, or tables newer than its planning, and is only skipped when they are already newer than the data and the code they come from. Steps run in order without asking the lead again; the lead revises the plan when a step fails, a review finds a problem, or the plan runs out. If the lead cannot give a plan, the engine makes one by rule: benchmarks, each hypothesis tried small and then in full, figures. When every hypothesis has its result, the plan may be extended at most twice. With little time left, recording what was measured comes before everything else.

The order is **benchmarks first** (enforced: while `benchmarks.json` does not exist, a benchmarks task runs before any other), then the system in small tested steps against a baseline, then experiments and `record_result` for every hypothesis. The lead cannot end the build while hypotheses are untested or benchmarks fail and more than two minutes remain (it is refused up to three times). Time to record results is kept back: an engineer still working when only that is left is told to stop experimenting and record what was measured, and serious problems the final checks find get one more repair when time allows. Every task must change something that counts: tasks that only read, grep, or audit documents are ruled out, a planned task that is alike to two earlier ones is not run (the lead is told which), and progress is measured from contents, not reported (rewriting the same file is not progress): after 5 tasks in a row that changed no code, benchmark, file under `results/` or `figures/`, recorded result, or figure, the lead is redirected, and after 12 the build ends and the paper is written. When the run builds, a study plan that calls itself a survey or puts running code out of scope is corrected. Task reports are saved in `tasks.json`. Experiments that need a language model can use `AGEN1_BASE_URL` and `AGEN1_MODEL`, which are set in the engineers' environment.

Engineers are told to work like a published study: the hypothesis's baseline under the same conditions, a swept independent variable (for example several context lengths), at least five seeds or samples per condition when runs are short, raw per-trial results saved under `project/results/`, mean ± standard deviation with 95% confidence intervals, and a significance test against the baseline (paired t-test, Wilcoxon, or bootstrap) with its p-value and effect size. The statistics come from `paperstats.py`, a tested toolkit agen1 copies into every project: it pairs samples by their condition rather than by position, refuses to compute from too few samples, and reports a crossover or best setting at the end of the tested range as a bound ("at or below 64, the smallest value tested"). They draw figures with `paperfigs.py`, a matplotlib toolkit agen1 copies into every project, choosing each figure for its data, and register the figures and summary tables with `add_figure` and `add_table`. The lead cannot end the build while results have no figure or table, unless the study plan says it needs none. Engineers and the scientist are told the computer's CPU, memory, and GPU (CUDA, or `mps` on Apple silicon), so they plan experiments that fit it.

> **Permissions:** agents run shell commands, on your computer, in a **sandbox** where one is available: macOS has one built in, and Linux needs `bubblewrap` (`apt install bubblewrap`). `agen1 doctor` says whether yours works. Commands write only in the run's own folders, a temporary folder, and package and model caches. They cannot read your personal folders (Documents, Desktop, Downloads, Mail, browser profiles, ...), your SSH, cloud, and other keys, or `.env` files, and cannot control other programs. They can use the internet, `pip`, `git clone`, and model downloads. API keys and tokens in the environment are never passed to them; `AGEN1_PASS_ENV=HF_TOKEN,WANDB_API_KEY` hands over the ones an experiment needs.
>
> - `--allow-read PATH` (or `AGEN1_ALLOW_READ`) opens a folder to agents, such as a dataset in Documents.
> - `--sandbox on` refuses to start without a sandbox, and `--sandbox off` (or `AGEN1_SANDBOX=off`, or `/sandbox off`) runs commands **with your full permissions**. With `auto`, the default, a computer that has none also runs them with your permissions, and the log says so.
> - `--access restricted` also takes the research agents' shell away and keeps their files in the run directory. `--research-only` builds nothing.
>
> A sandbox is a strong limit, not a guarantee. For untrusted models or material, also use a separate user, a container, or a VM.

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
| `pass` | exit code 0, metric found, target met |
| `measured` | exit code 0, metric found, no target to meet |
| `below_target` | metric found but short of `target` (in the direction of `goal`) |
| `no_metric` | exit code 0 but the named metric was not printed |
| `fail` | non-zero exit code |
| `timeout` | ran past its `timeout` |

A benchmark without a target that measures its hypothesis's own metric is judged by the hypothesis's target. A run that gave no value also says why and what to do about it: a missing module, command, script, or data file, too little memory, no network, wrong arguments, a crash with its error, or a timeout beside other jobs. A benchmark whose own script calls its numbers placeholders or simulated accuracy, latency, and the like is marked as possibly made up, whatever its status, and cannot support a hypothesis; so is one that only prints numbers typed into it. `python` works in benchmark commands even where only `python3` is installed.

Benchmarks run in three ways, and every run is appended to `benchmarks/history.jsonl` and summarized in `BENCHMARKS.md`:

- **Automatically**, every `--bench-interval` seconds (default 300) while project files have changed, on a **snapshot copy** of the project, so the agent's half-finished edits and the benchmark never collide. Each automatic run commits the project to its own git repository (`project/.git`, hooks disabled, never the repository the run directory sits in), so every score maps to exact code. If git is missing or cannot create the repository, checkpoints are skipped and the log says why.
- **By the engineer** with `run_benchmarks`, and once more at the end of the build (`final`).
- **By you**, any time: `agen1 bench RUN_DIR` (snapshot; `--in-place` to run in `project/`; `--only NAME`; `--list`). Exit code 0 means every benchmark passed or was measured, and 4 means at least one did not.

To test the benchmarks of **all** your runs at once:

```bash
agen1 bench --all --check          # run nothing: what would stop them, or makes them meaningless?
agen1 bench --all                  # run every benchmark of every run in runs/, and report them together
agen1 bench --all --clean          # the same from the committed code, without its saved results
```

`--check` reports missing scripts, programs, and Python modules, numbers that may be made up, hypotheses no benchmark measures, and criteria that seem to point the wrong way. `--all` takes another folder as its argument, goes on when one run is broken, and writes `BENCHMARKS-ALL.md` and `.json` there. `--clean` finds benchmarks that only read an old number. `--max-seconds N` stops any one benchmark after that long, and `--no-save` leaves the runs' histories alone.

Benchmark commands are code written by the AI, so `agen1 bench` runs them in the same sandbox as the agents (`--sandbox`, `--allow-read`).

### Scored test questions

```bash
agen1 eval --list                        # the questions, what each tests, and how long they take
agen1 eval                               # run all six (about an hour) and score them
agen1 eval --only speed --only history   # some of them
agen1 eval -- --model NAME               # options after -- go to every run, to compare models
agen1 eval --score runs/bloom runs/*/    # run nothing: score finished runs
```

Unit tests show that the parts work; `agen1 eval` shows whether whole runs do. Its six questions have known answers, and each tests another decision: a question of history that needs no code, a medical question whose answer is no, two that must be measured, one with a false premise, and one whose experiment is far too big for this computer. The checks read the run's files and ask no model: the decision and the answer, leftovers of instructions in the paper, claims without support, untested hypotheses, made-up or impossible numbers, bounds reported as values, benchmarks that do not reproduce, and the kinds of sources. A paper that rests on made-up numbers scores at most 50%. The report in `runs/eval/` compares each question with the report before it. `--least 0.8` exits with 4 when a run scores lower, for use in scripts.

### Integrity of the experiments

An engineer that grades its own work can talk itself into a result. agen1 does not let it:

- **Pre-registration.** When the scientist saves the hypotheses, each one is frozen in `preregistration.json` with its metric, goal, target, baseline, and analysis plan, before any experiment runs (a revised hypothesis in a `/refine` iteration is registered afresh). Each benchmark's metric, goal, and target are frozen at its first measured value. A later change is a **deviation**: it is recorded and reported in the paper, and the benchmark is still judged by the registered goal and target, or by the new target when it is stricter. Lowering the target after a disappointing number changes nothing.
- **Criteria that can fail, and for the right reason.** For each hypothesis the scientist states the metric's value expected if the statement is true and if it is false. The target must accept the first and reject the second. If it does not, the scientist is asked once to fix it; then the engine does, before anything is registered. In an old run without those values, an engineer who finds a criterion with no target, or with a goal pointing away from the statement ("lower" registered as "at least"), may correct it with `amend_criterion`. Earlier results stop counting, the experiment runs again, and the paper reports the change. Moving a target in the same direction is always refused.
- **Aims without a target.** A measurement or an exploration cannot be "supported", because it claims nothing. A value outside the range the scientist expected is looked at more closely. What an exploration finds is only a guess, so it is stated as a hypothesis and tested on data that did not suggest it. Where the time was too short for that, `/refine` takes it up.
- **Measured numbers only.** Every metric passed to `record_result` must match, to the precision it is given with (0.82 for 0.8234), a number the engine captured from a program: a benchmark run, a background-process log, or a data file under `project/results/`. Numbers anywhere else in the project do not count, and neither do numbers the engineers typed: files written with `write_file`, `append_file`, or `edit_file` (unless a program rewrote them since), and any decimal written out in a shell command or in code, so `echo 0.95 > results/acc.txt` or a hard-coded `print(0.95)` is refused (every command is logged in `project/.agen1/commands.jsonl`). A metric is read as a percentage of a measured fraction only when its name says so (`accuracy_pct`), and as arithmetic on the other metrics recorded with it only when its name says that (`gain`, `delta`, `ratio`, `speedup`, ...). Setup values such as `n` or `seeds` may also come from the code. Each recorded metric keeps where it was found (`provenance` in `results.json`: a file, a benchmark, `setup`, or `derived`). A metric nothing measured is refused, with instructions to save it from the analysis. Numbers in the summary that nothing measured are kept but marked `(unverified)`, and the writer is told not to report them. This is a provenance check, not proof: a program can still compute a wrong number, which is what the code review is for.
- **Verdict check.** `supported` is refused while a registered criterion is unmet: a benchmark tied to the hypothesis misses its registered target, the hypothesis misses its own registered target, or none of the reported p-values (any metric named like `p`, `p_value`, `wilcoxon_p`) survives Holm correction at the registered alpha. Every result is checked again against the final measurements, and the paper's results table shows each check.
- **Registered conditions.** Each hypothesis names the alternatives it compares (`GPT-2`, `Qwen2.5-0.5B`) and how its metric follows from them. The engine looks for each one in the saved results. `supported` and `refuted` are refused while one was never measured, and a stand-in such as `gpt2_style_mean` does not count. A result recorded as inconclusive without it is a deviation, which the paper reports.
- **Skeptic.** Before hypotheses are registered (with at least 10 minutes left), a skeptic looks for what would keep them from answering their question: systems lumped together that the sources describe as different, a manipulation that changes nothing, a number the sources already settle. The scientist revises once. When every hypothesis has its result, the skeptic compares the verdicts with the registered plan, the mean of every condition as the engine computes it from the raw rows, and the cited sources. Serious findings reopen the result. Every finding must quote what it rests on, or it is dropped.
- **Surprises and inert manipulations.** An effect opposite to the prediction, or far beyond it, is pointed out to the engineer and the writer. So is a manipulation that leaves at least 90% of the items unchanged.
- **Follow-up hypotheses.** With build time left (at least 30 minutes, and 15% of the build), the scientist proposes up to two hypotheses that explain the results: the mechanism behind the main effect, or where it stops. They are registered before their own experiments, and the paper says that they came after the first results. `--follow-ups` sets the rounds (default 3, 0 for none). Your own `--hypothesis` statements are never added to.
- **Outcomes that never vary.** A results table under `project/results/` whose outcome column has the same value in every row while other columns vary (a threshold every run passes, a metric at a floor or ceiling) cannot tell conditions apart. The lead and engineers see it in their status, `record_result` warns about it, and the writer must say that no conclusion follows from it.
- **Outdated figures and tables.** agen1 finds the script that makes each registered figure or table and remembers the contents of the result files it reads. When those change, the figure or table no longer counts as done, and once the results stand the engine plans a step that makes it again. A table that is still older than its data is left out of the paper, with the reason in the appendix; a figure says so in its caption. Saving the same rows again changes nothing.
- **Faults in the data.** Some faults do not show in the numbers, so the engine looks for them in the files: test items that are copies of a few (50 questions with only 8 different sets of outcomes, so n is 8), one condition with different outcomes in different result files (a baseline redefined under the same name, or files from older code), and a text encoder that cuts long inputs while nothing saved says how much was cut. The lead and the engineers see them with what to do, the skeptic decides which verdicts rest on them, and the appendix states those that are left.
- **Code review.** Once the first result is recorded (with at least 15 minutes left, or 40% of a shorter build), and again when every hypothesis has its result, before anything optional is planned, a code reviewer reads the experiment code (the benchmarks' scripts first) for data leakage, hard-coded or cached results, benchmarks that measure the wrong thing, unfair baselines, statistical mistakes, and bugs that change the numbers, and simulation accounting (a cost paid for an action that did not happen, a resource counted twice, a cap that silently stops a process). It must quote the code it blames; an issue whose quote is not in the file is dropped. Critical or major problems reopen the results they concern: the lead has to have them fixed and recorded again (up to three reviews, never of unchanged code), and the code is reviewed once more at the end if it changed. Saved in `code_review.json`.
- **Clean-copy re-run.** After the final benchmark run, the committed code (`git archive` of the project's last commit) is copied to a fresh directory without `results/`, `figures/`, and logs, with the virtualenv, data, models, and checkpoints linked, and every benchmark runs again with `AGEN1_SEED=1`, then `2` and `3` while the time left allows (engineers seed their random generators from `AGEN1_SEED`). A benchmark that only reads saved results fails there. Each is marked reproduced only when every seed agrees, otherwise not reproduced (the other side of its target), differs (more than 15% apart, without a target), failed, or unfinished, in `reproduction.json`. It is a re-run of the same code on the same machine, not an independent replication, and the paper says so. The build keeps time for this at the end: about twice what one benchmark run takes.

The paper's appendix reports the pre-registration and its deviations, the re-run, the code review, and the results review, and the writer must report deviations, conditions that never ran, failed checks, results that did not reproduce, serious code problems, and objections left open. Each of them is also something `/refine` sets out to fix.

### Figures chosen for the data

`project/paperfigs.py` (`import paperfigs as pf`) draws paper-ready figures, one IEEE column or a page wide, in a colour order that colour-blind readers can tell apart:

| Data | Figure |
| --- | --- |
| a metric against a swept variable | `pf.line_ci`: the mean over seeds with a 95% CI band, the baseline grey and dashed |
| methods or conditions compared | `pf.bars_ci` (CI whiskers and every trial as a dot), `pf.grouped_bars` |
| spreads of trials, training runs | `pf.distribution` (violin, box, histogram, ECDF), `pf.curves` |
| matrices: attention, weights, confusion, 2-D sweeps | `pf.heatmap`, `pf.confusion` |
| neural networks, embeddings | `pf.network` (neurons and connections, optionally weighted), `pf.embedding` (PCA) |
| the method or system | `pf.pipeline`: boxes and arrows for the overview figure |
| graphs | `pf.graph` (networkx when installed) |
| cellular automata, lattices, fields | `pf.snapshots` (small multiples over time), `pf.spacetime` |
| artificial life, cells, agent-based models | `pf.cells` (membranes and nuclei, coloured by type or state), `pf.trajectories`, `pf.population` |
| dynamical systems, trade-offs | `pf.vector_field` (phase portrait), `pf.pareto` |
| a running simulation | `pf.animate`: a GIF for the repository |

`python paperfigs.py figures/gallery` in a project draws an example of each. The planner proposes the figures the study needs, the scientist plans them for each hypothesis, and the lead makes sure they are drawn.

## Long-term memory (mem0)

With the `memory` extra (included in `agen1[all]`) (mem0 plus the local, CPU-only fastembed embedder), every run:

- **recalls** memories related to its topic, which the planner, scientist, and engineer see as unverified leads (researchers and the engineer can also call `recall`);
- **stores** its model-read findings, hypotheses, experiment results, its answer and how sure it was, and a build lesson (what worked, what the benchmarks showed).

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

## Write a paper again

When the model server fails while the paper is written, agen1 saves a plain list of the evidence instead and says so. Nothing is lost: `agen1 run --run-dir DIR --write-only` researches and builds nothing, and writes the paper from the run's saved findings, results, and figures. The earlier paper is kept beside it as `paper.before-<time>.md`.

## Refine and correct a run

A finished run tells you what it could not show. `/refine` (or `agen1 run --run-dir DIR --refine ["focus"]`) starts the next iteration of the same run:

1. The paper, plan, hypotheses, results, figures, and fact-check of the current iteration are copied to `iterations/<n>/`.
2. agen1 reads what did not succeed: hypotheses refuted, inconclusive, or never tested; benchmarks that failed or missed their targets; failed engineering approaches; claims the fact-checker removed; and the open problems in the paper's own Conclusion, Discussion, and Limitations. The list is shown before the run starts, saved in `refinement.json`, and given to every agent with your focus text.
3. The planner plans research around those gaps (why it failed, what works instead), and the scientist keeps each supported hypothesis with its result, revises the others under the same ID (revision 2, which needs a new result), or replaces them. The lead is told which approaches failed so it does not repeat them.
4. The new paper says what the earlier iteration found and left open, what changed, and compares results where the same hypothesis or benchmark was measured. Evidence, code, and benchmark history carry over.

`/feedback <text>` (or `agen1 feedback RUN_DIR "text"`) corrects a run's agents, for example *"Reference [3] does not report 128K tokens; the 1M-token claim is invented."* Corrections are saved in the run's `feedback.json` and reach every agent (planner, researchers, scientist, lead, engineers, writer, fact-checker) at its next step, including a run already working in another terminal. They are also stored in long-term memory, so later runs on related topics learn from them. `/feedback always <text>` (or `agen1 feedback --always "text"`) applies to every run, from `~/.agen1/feedback.json`.

Against hallucination and confabulation, agen1 also checks itself:

- **Quoted notes.** A researcher's note can carry a quote from its source; the quote is checked against the source's saved text, and a quote that is not there is refused, so the researcher must read again.
- **Fact-check.** After the writer drafts the paper, a fact-checker compares every sentence that cites a source with that source's saved text and the notes on it, and every number in the Abstract, Results, Discussion, and Conclusion with the experiment records. It sees only the evidence for each claim. Unsupported, overstated, or contradicted claims are rewritten to what the evidence supports or removed. At most 40% of the checked claims are removed, since a checker that rejects most of a paper may itself be wrong; the rest stay but are marked in the text as unsupported, and the paper's opening notice says the check failed. Claims left unchecked when writing time runs out are counted and reported too. The outcome goes in `verification.json` and the paper's appendix, and each problem becomes feedback for the next iteration.
- **Opening notice.** Every paper starts with a notice: *automated draft, not peer reviewed*, how long the agent spent on research, building, and writing, the fact-check's outcome, and the re-run's. With fewer than five runs per condition the writer reports the individual values instead of p-values or confidence intervals.

## What each phase does automatically

1. **Mind** thinks the question through before anything is planned, and again after the reading, after the results, and before the paper (see [How it thinks](#how-it-thinks)). **Planner** then works out the study: the main goal, the deliverable, the study type and domain, 3 to 6 key questions, success criteria, whether code and figures are needed, the paper's sections, and the risks (see [What agen1 decides](#what-agen1-decides-and-how-to-decide-it-yourself)); then one assignment per researcher, each naming the questions it answers. All of it is saved in `plan.json`, and every later agent works toward that goal.
2. **Researchers** search, read, and save source-linked notes. A watchdog cancels agents with no progress within `--stall-seconds`; three identical calls, eight unproductive actions, ten actions without a note, or four consecutive failures also stop one. A model-based reviewer can redirect or stop workers every 30 s.
3. **Gap review**: when the assignments are done and at least 3 minutes of research remain, a reviewer checks the findings against the key questions and sends researchers after the unanswered or weakly supported ones (up to two follow-up rounds).
4. **Research restarts**: if a researcher fails or sources remain unread, research restarts while research time remains (up to `--max-restarts`), alternating `agents-simplified` (reasoning off, smaller context) and `direct` (the engine searches with the key questions and asks the model about one source at a time, the ones that bear on the question first; if the model is down it saves labelled verbatim excerpts). A successor is told what the earlier researcher tried, why it stopped, and what to do instead.
5. **Scientist** sets up the hypotheses, or the measurements, requirements, or other aims that the way of working asks for (falls back to yours, or to one made from the question, if the model fails), or says why no experiment here would help.
6. **Lead and engineers** build and test as described above, with automatic benchmark runs and git checkpoints. The hypotheses are pre-registered first, a code reviewer checks the experiments before the build may end, and the benchmarks are reproduced in a clean copy at the end (see [Integrity of the experiments](#integrity-of-the-experiments)).
7. **Editor** decides what the paper contains now that the results are in: its sections, and which figures and tables help the reader. It cannot leave out the engine's own results table, and whatever it leaves out is listed in the appendix with the reason.
8. **Writer** produces the paper from every note (or analyst digests of them) plus the hypotheses, benchmark measurements, recorded results, and figures and tables. Citations must be real source IDs, or an honest fallback paper is assembled from the saved files instead. A hypothesis without a recorded result is reported as untested. The paper states the research questions and answers each, and its conclusion says whether each success criterion was met. See [the paper](#the-paper).
9. **Fact-checker** checks the draft's claims against their sources and the measurements, as described in [Refine and correct a run](#refine-and-correct-a-run).
10. **Scout** looks for another way when something keeps failing, and after the paper for what is worth doing next; with autopilot on, the next iteration follows (see [Autopilot](#autopilot)).

## The paper

`paper.md` is written like an IEEE paper, and `paper.html` is the same paper as one self-contained page (figures embedded) to read, share, or print to PDF from a browser.

- **Structure.** An abstract and index terms, then the sections the planner and the editor chose for this study, numbered in IEEE style. An introduction, limitations, and a conclusion are always among them, and method and results when experiments ran. Without a usable outline, a paper with experiments has Introduction, Related Work, Methodology, Experimental Setup, Results, Discussion, Limitations, and Conclusion, and a literature-only run gets a survey structure. Both end with the references, and a build adds **Appendix A. Verification record**: the git commit of `project/`, the computer, the agent's model and time, where every measurement is logged, and each benchmark's command.
- **Figures and tables.** The engineers' registered figures and tables, plus ones agen1 makes from what it measured itself: a chart of each benchmark's value across its runs with the target line (`figures/benchmark-*.svg`), a table of benchmark results, and a table of hypotheses and verdicts. The writer places each with a marker where it belongs and discusses it; any it does not place go before the Discussion. Figures are numbered Fig. 1, 2, …; tables Table I, II, ….
- **References.** The writer cites source IDs, which are checked against the retrieved sources and then numbered [1], [2], … in order of first citation. The reference list is in IEEE style, built from the search APIs' metadata: authors as initials and surname (et al. after six), “Title,” *Venue*, vol., no., pp., year, and DOI, or arXiv number, or for web pages the site, access date, and URL. Only cited sources are listed; each keeps its source ID in an HTML comment, so it can be traced to `sources.json`.
- Researchers have `search_arxiv` besides Semantic Scholar, OpenAlex, and Brave, and `download_paper` fetches full text for any arXiv or open-access paper, so findings can come from methods and results sections rather than abstracts. When a source has no PDF link, or a publisher refuses the download or the page (HTTP 403, a bot check, a JavaScript-only page), agen1 looks the DOI up in OpenAlex and reads a legitimate open-access copy instead: a repository PDF, arXiv, or Europe PMC's full text. A PDF served as a web page is read as a PDF, and binary data is never saved as a source. After a Semantic Scholar 429, searches use OpenAlex for a while (60 s, doubling to 15 min) instead of collecting more 429s.
- **Writing in parts.** If the paper cannot be written in one reply (the reply is cut off, reasoning uses up the output budget, or it cites no source), it is written a few sections per reply, each reply seeing the parts before it, instead of falling back to a list of notes. A citation of a source ID that was never retrieved is removed rather than discarding the draft.

## The agents, and the context each one gets

Every agent role sees only what its job needs, sized from the model's real context window, so a long run never has to squeeze everything into one prompt. Every agent also sees the study's goal and key questions, and the corrections from `/feedback` and fact-checking.

| Agent | Job | What it sees |
| --- | --- | --- |
| Mind | question the study: what is really asked, what to believe and how surely, which way of working suits, what to find out next | the question, its own earlier thoughts, the findings, the results and what speaks against them, and what other models said |
| Other models | give an independent view, and look for what is wrong with the answer | the question, the findings in brief, the results, and the lab's questions to them; never what the lab or the others think, except the answer they are to attack |
| Planner | plan the study: goal, key questions, success criteria, code or not, figures or not, the paper's sections, assignments | topic, recalled memories, a summary of saved evidence, corrections, and in a refinement what failed |
| Researchers (parallel) | search, read, save source-linked notes | its assignment, its own conversation, its action log, recent shared notes and sources |
| Reviewer | redirect or stop circling researchers | the study plan, each researcher's recent calls and outcomes, shared evidence |
| Gap reviewer | send researchers after unanswered key questions | the study plan and every finding |
| Extractor | pull findings from one source (direct research) | that one source |
| Analysts (parallel) | condense notes that outgrow a window into cited digests | one slice of the notes each |
| Scientist | set up hypotheses, or the aims of another way of working | every note, or analyst digests when they do not fit, and what the mind expects and wants to know |
| Lead engineer | keep the build's plan | hypotheses, recorded results, benchmark standings with hints, the plan with what each step still misses, reports, file list |
| Engineers (one per task) | build, run, measure, report | its task, its hypothesis, the latest task reports, its own conversation |
| Compactor | summarize an agent's oldest turns | the turns being compacted and the earlier summary |
| Editor | choose the paper's sections, figures, and tables | the study plan, findings in brief, results, captions |
| Writer | write the paper | the study plan, corrections, every note (or digests), hypotheses, measurements, results, figures and tables |
| Code reviewer | find leakage, cached results, unfair baselines, and statistical mistakes in the experiment code | the hypotheses, recorded results, `benchmarks.json`, and the code, benchmark scripts first |
| Skeptic | find designs that cannot answer their question, and verdicts that do not answer it | the hypotheses, the findings, the cited sources; later also the results and the mean of every condition |
| Scout | find other ways around failures, and what is worth doing next | what failed and what was tried, or the results and what the paper leaves open; findings in brief, the ideas so far |
| Fact-checker | check each cited or measured claim of the draft | a batch of claims, each with only its cited sources' notes and closest passages, or the experiment records |

Engineers start each task with a fresh memory and hand back a report, so a multi-hour build is a chain of short, focused conversations rather than one that keeps growing. A failed task (looping, six failed steps in a row) is reported to the lead with its last error and actions, and the lead plans a smaller step with a different approach. Failures never end the build: it keeps fixing until build time runs out, pausing between attempts (15 s, doubling to 5 min) after more than `--max-restarts` failures in a row, so a model or server outage is not hammered. When the model server itself is down or restarting, every agent waits for it together (up to 15 minutes, at most a third of the time left) instead of losing its task.

## Context window and compaction

- **The window is detected.** With `--context-limit 0` (the default) agen1 asks the server: vLLM lists `max_model_len` under `/models`; behind gateways such as LiteLLM, which do not, it sends one request with an impossible `max_tokens`, which the server refuses without generating, naming its limit. `agen1 doctor` shows the result. If the server does not say, agen1 assumes 100,000 tokens. An explicit `--context-limit` (or `AGEN1_CONTEXT_LIMIT`) wins, but never above what the server reports.
- **Token counts are calibrated.** The server's own `prompt_tokens` replace the starting estimate of 3 characters per token, so "near the limit" means near the real limit.
- **Compaction happens near the limit, not before.** When an agent's next request would pass `--compact-at` (default 0.8) of the window, a compactor agent summarizes its oldest turns into the conversation's opening message and keeps the newest turns verbatim (about 30% of the window). The agent's one-line-per-action log stays in every request, so it never redoes work. If summarizing fails, the oldest turns are dropped and the log still lists them.
- **Requests are laid out for prefix caching.** System prompt, task (plus any summary), and conversation turns come first and only grow; the changing status (time left, action log, evidence, benchmarks) is appended to the newest message. vLLM's automatic prefix caching then reuses the whole history, so a long context costs little to continue.
- **Evidence too large for one request is digested.** When the notes do not fit the writer's (or scientist's) window, analyst agents each condense a slice in parallel, keeping numbers and `[S…]` citations; citations of unknown sources are removed. If digests still do not fit, digests are digested (up to three levels). Shortening each note is the last resort.
- **Last line of defense:** if the server still reports an overflow, the request is cut to fit and retried, and the limit the server names is adopted for the rest of the session.
- `--max-tokens` (default 0, no cap) is separate: an optional total across the whole session.
- **The window is used, not a fixed slice of it.** Each agent request carries up to `--compact-at` (80%) of the whole window: on a 200K-token window, about 160K tokens of evidence, code, and history before compaction, with the reply's room still free. Each role takes shares of that budget: a researcher's status carries a fifth of it as shared evidence (every note that fits, not only the newest 20), one tool result up to a third, and an engineer's status about a third as the project's current code. Sources keep their whole text (up to 100,000 characters, a full paper), and `read_source`/`read_file` pages are sized to the window when the agent gives no limit, so on a large window a paper is read in one step and the extractor reads all of it. `--context-chars N` (or `AGEN1_CONTEXT_CHARS`) sets the budget in characters instead; the startup `context` event and `status.json` (`request_chars`) show it. Larger prompts take longer to prefill and more server memory: on slow hardware, lower `--compact-at` or set `--context-chars`.
- **Code is written in parts, against the real file.** Engineers write any file longer than one part (at most 250 lines, fewer when the reply limit is small; the startup `context` event names the size) as `write_file` then `append_file`, one part per reply, each ending after a complete function or class; a 32K or 64K output limit does not change this, so no reply runs for minutes and none is lost to a cut. Every write returns the file's outline (each class and function with its line), its last 20 numbered lines, and whether it parses (Python and JSON); an edit returns the lines around it. Each engineer step also shows the project's current code, most recently changed first (whole files while they fit, outlines after), so engineers continue files, call functions, and copy `edit_file` snippets from the code as it is, even after their conversation was compacted. A write cut off at the output limit is not lost: its complete lines are written, and the engineer is told where the file now ends and to continue with `append_file`.

`status.json` and `agen1 watch` show the window, the largest prompt so far, and how many compactions happened; `summary.json` records `context_limit`, `peak_prompt_tokens`, `compactions`, `compacted_turns`, and `trimmed_requests`.

## Outputs

| File | Contents |
| --- | --- |
| `paper.md`, `paper.html` | The research paper (or an explicit fallback) with figures, tables, and IEEE references; the HTML is self-contained |
| `figures/`, `figures.json` | The paper's figures, and the figures and tables the engineers registered |
| `plan.json` | The study plan: goal, deliverable, key questions, success criteria, planned figures, risks, assignments |
| `verification.json` | The fact-check: claims checked, supported, corrected, removed, and each problem |
| `preregistration.json` | Hypotheses and benchmark criteria as registered before their results, and every deviation |
| `reproduction.json` | The clean-copy re-run of every benchmark: original and re-run values, and the verdict |
| `code_review.json` | The code reviewer's issues, each with the code it quotes, its severity, and a fix |
| `results_review.json` | The skeptic's objections to the verdicts, each with what it quotes, its severity, and the experiment that would settle it |
| `feedback.json` | Corrections for this run, from you (`/feedback`) and the fact-checker |
| `iterations/<n>/`, `refinement.json` | Earlier iterations' papers and results; what the current refinement set out to fix |
| `ideas.json`, `autopilot.json` | The run's ideas, each with its reason, plan, state, and what came of it; how far the run goes by itself |
| `BENCHMARKS.md` | Live benchmark scoreboard |
| `benchmarks/history.jsonl`, `benchmarks/latest.json` | Every benchmark run: status, metrics, output tail, trigger |
| `mind.json` | What the lab thinks: its answer and how sure it is, how that changed, the way of working and why, its questions, and what other models said at each moment |
| `hypotheses.json` | Hypotheses, or other aims, with experiment, baseline, metric, goal, citations |
| `results.json` | Recorded verdicts with metrics and the benchmark standings at that moment |
| `build.json` | Build summary: results, benchmarks, how the build ended, files |
| `workplan.json` | The build's plan: every step, its conditions, attempts, and state |
| `tasks.json` | Every engineer task: title, outcome, report, the conditions checked, last actions |
| `project/` | The code the engineer wrote (a git repository), with agen1's figure and statistics toolkits, `paperfigs.py` and `paperstats.py` |
| `status.json` | Live status (phase, time left, workers, builder, benchmarks), then the final summary |
| `summary.json` | Final metrics, schedule, rounds, tool usage, build results |
| `activity.md` / `events.jsonl` | Human-readable and structured logs of every action, result, error, and intervention; `agen1 ui` reads the second |
| `console.log` | What the process printed, for a run started in the browser |
| `plan.json`, `state.json`, `sources.json` | Assignments, checkpointed evidence and notes, source metadata |
| `materials/`, `materials.json` | Imported file snapshots and provenance |
| `workspace/` | Downloaded PDFs and research-agent files |

Known secrets (environment variables named `*API_KEY*`, `*TOKEN*`, `*SECRET*`, `*PASSWORD*`, and bearer tokens) are redacted from logs and from files the agents write. Run directories can still contain sensitive research material.

## Command reference

| Command | Purpose |
| --- | --- |
| `agen1 [QUESTION] [options]` | The interactive session (see above) |
| `agen1 run TOPIC [options]` | Start (or, with an existing `--run-dir`, resume) a session without the prompt |
| `agen1 ui [FOLDER\|RUN_DIR] [--port N] [--no-open]` | The lab in your browser: every task, engineer, and step, live; start, stop, and steer runs |
| `agen1 ideas RUN_DIR [--add TEXT] [--choose ID] [--dismiss ID] [--autopilot on\|suggest\|off]` | A run's ideas for what comes next, and how far it goes by itself |
| `agen1 stop RUN_DIR` | Ask a run to stop and write its paper; a second time, to stop at once |
| `agen1 watch RUN_DIR` | Live dashboard; `Ctrl+C` leaves it, the run continues |
| `agen1 status RUN_DIR [--json]` | One-shot view of a run |
| `agen1 bench RUN_DIR [--only NAME] [--in-place] [--clean] [--check] [--list]` | Run the benchmarks now |
| `agen1 bench --all [FOLDER] [--check] [--clean] [--max-seconds N] [--no-save]` | Run the benchmarks of every run |
| `agen1 eval [--only ID] [--list] [--score RUN...] [--least SHARE] [-- OPTIONS]` | Run questions with known answers and score them, or score finished runs |
| `agen1 browser [ADDRESS]` · `agen1 browser install` | Open agen1's own browser, or install it |
| `agen1 feedback RUN_DIR [TEXT] [--clear]` · `agen1 feedback --always TEXT` | Correct a run's agents (or every run's), or list the corrections |
| `agen1 memory search\|add\|list [TEXT]` | Inspect or seed long-term memory |
| `agen1 add-material --run-dir DIR --proposal/--material FILE` | Import files into a stopped run |
| `agen1 doctor` | Check keys, optional features, and model connectivity |

Main `run` options: `--hours`/`--seconds`, `--research-time`, `--autopilot on|suggest|off`, `--refine [FOCUS|IDEA]`, `--next` and `--write-only` (with `--run-dir`), `--build`, `--research-only`, `--way auto|read|measure|test|explore|build|derive|replicate`, `--advisors auto|none|MODEL,...`, `--no-think`, `--browser auto|show|off`, `--hypothesis`, `--max-hypotheses`, `--follow-ups`, `--command-timeout`, `--bench-interval`, `--base-url`, `--model`, `--workers`, `--llm-concurrency`, `--request-timeout`, `--stall-seconds`, `--max-restarts`, `--no-reasoning`, `--context-limit`, `--compact-at`, `--context-chars`, `--max-output-tokens`, `--max-tokens`, `--access full|restricted` (default full: research agents also get a shell, and file tools reach what the sandbox allows), `--sandbox auto|on|off`, `--allow-read PATH`, `--memory*`, `--verbose`, `--demo`. See `agen1 run --help`.

Exit codes for `run`: `0` findings or results were recorded; `2` the session completed without any; `1` configuration or execution error. None certifies scientific quality.

## Recovery and persistence

- HTTP failures and rate limits are retried (up to three attempts, honoring `Retry-After` up to 60 s). Model replies are streamed, so slow replies stay alive and a cut-off draft is kept and labelled.
- Model replies are parsed leniently: code fences, prose around JSON, raw newlines inside JSON strings, invalid escapes such as `\d` in code, trailing commas, a final `}` or `]` left off (not in a reply cut off at the output limit), Python-style dicts (`{'tool': ...}`, `True`, `None`), arguments beside `"tool"`, OpenAI-style `{"type":"function",...}` and `tool_calls`, Qwen `<function=...><parameter=...>` calls, and arrays of up to five actions. When the answer holds no tool call but the server returned reasoning beside it, the last tool call drafted in the reasoning is run.
- A JSON reply cut off at the output limit is regenerated with twice the room (up to 16,384 tokens), and long replies get proportionally longer request deadlines. `--max-output-tokens` defaults to a size from the context window (8,192 for windows of 128k and up) instead of a fixed 2,048, which cut off engineers writing whole files.
- An unusable reply is not kept in the conversation, where the model would copy it; the agent is told what was wrong (cut off at the output limit, invalid JSON and where, no tool named) and, for long files, to write them in parts with `append_file`. A `write_file`/`append_file` reply cut off at the output limit keeps its complete lines (see Context window). Tool errors are returned to the agent so it can change approach.
- Researcher and engineer requests list their tools in the OpenAI `tools` field, and a reply's `tool_calls` are run like JSON actions in its text. Some models call tools in their own format, and servers drop such a call when a request lists no tools, returning only the reasoning before it. A reply with no answer text whose output tokens exceed its reasoning tokens is treated as such a dropped call, never as an answer filed as reasoning. Servers that reject the field get JSON-text requests for the rest of the session; `--no-native-tools` starts that way.
- Requests use `--temperature` 0.6 by default (`AGEN1_TEMPERATURE`). At 0.2 a reasoning model reviewing code repeated the same few lines until its output limit on every try; at 0.6 it finished.
- An empty reply from a reasoning model triggers a retry with `chat_template_kwargs` `enable_thinking: false` and `reasoning_effort: low` (templates read whichever they use: Qwen3 the first, gpt-oss-style templates the second); `--no-reasoning` starts that way. If the model keeps reasoning with thinking switched off (the server ignores the switch), requests also end with Qwen's `/no_think` soft switch. Only after both does a reply get a larger output budget, because more room just buys more reasoning. If the reasoning that filled the budget drafted a tool call, that call is run instead of paying for the reasoning again.
- A reply that plans in prose ("Let me start by searching for...") instead of calling a tool, or whose JSON cannot be repaired, gets one immediate follow-up asking for its first step as JSON, before it counts as an error. Unusable replies are counted apart from tool and server errors: from the second in a row, requests skip reasoning and ask for JSON output, and an agent stops only after 8 in a row (4 tool or server errors for a researcher, 6 for an engineer). From then on, requests that need JSON ask the server for JSON output (`response_format: {"type": "json_object"}`), dropped if the server rejects it or returns only whitespace. Every researcher and engineer prompt ends by asking for exactly one JSON action, after the evidence and project state.
- Paper search works without a Semantic Scholar key and falls back to OpenAlex (`OPENALEX_API_KEY` optional).
- Evidence, hypotheses, results, and benchmark history are checkpointed as they change. Resume starts a new time budget and plan, reusing evidence and hypotheses; it does not restore in-flight conversations or processes. A process lock prevents two runs in one directory.

## Development

```bash
python -m unittest discover -s tests -v
```

The suite covers research, recovery, deadlines, materials, HTTP, and the build phase: time splitting, context-window detection and calibration, compaction (summarized or dropped), the cache-friendly request layout, analyst digests, the end-to-end demo build, the lead and engineer task loop, failed-task recovery, refusal to end the build early, automatic snapshot benchmarks with git checkpoints, benchmark parsing and statuses, background processes, path confinement, mem0 call shapes and failure handling, and the CLI commands. `tests/test_http.py` binds a local port, so it fails in sandboxes that forbid that.

`tests/test_browser.py` also drives the real browser when Electron is installed, and `tests/test_sandbox.py` the real sandbox where the computer has one; they skip that part otherwise, unless `AGEN1_TEST_ALL=1` is set, as in CI.

Modules: `engine.py` (scheduling and research), `mind.py` (what the lab asks itself and believes), `counsel.py` (other models it asks), `ways.py` (ways of working, and kinds of aims with their verdicts), `aims.py` (how the scientist sets them up), `strategy.py` (what agen1 decides from the question, and planning by rule), `workplan.py` (the build's plan and the conditions of its steps), `criteria.py` (success criteria that test their hypothesis), `skeptic.py` (registered conditions, and the reviews of designs and results), `evidence.py` (outdated figures and tables, and faults in the data), `bench.py` (the `bench` command), `evaluate.py` (the `eval` command), `sandbox.py` (what agents' commands can reach), `standing.py` (kinds of sources), `paperstats.py` (the statistics toolkit copied into every project), `browser.py` and `browser_app/` (agen1's browser), `writer.py` (the paper, its notice and appendix, and the fact-check), `engine_base.py` (shared prompts and helpers), `context.py` (conversations, compaction, analyst digests), `builder.py` (hypotheses, lead, and engineers), `build_tools.py` (the engineers' tools), `build_shared.py` (build prompts and helpers), `benchmarks.py` (manifest, runs, scoreboard), `processes.py` (commands and background jobs), `memory.py` (mem0), `tools.py` (research tools), `network.py` (model client and HTTP), `storage.py` (evidence and logs), `dashboard.py` (`status`/`watch`), `scout.py` (other ways, what comes next, and lessons), `ideas.py` (the list of ideas), `autopilot.py` (whether a run goes on), `activity.py` (the log as agents and their steps), `ui.py` and `ui_app/` (the page in your browser), `cli.py`. `demo.py` is a synthetic transport for offline demos and tests.
