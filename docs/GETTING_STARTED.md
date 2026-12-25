# Getting started

From nothing to a live run that researches, builds, and benchmarks: about ten minutes, plus the run itself. Commands assume macOS or Linux (use WSL2 on Windows) and Python 3.11 or newer.

## 1. Install

```bash
curl -fsSL https://agen1.satym.me/install | sh
agen1 --version
```

The script installs [uv](https://docs.astral.sh/uv/) if needed, gives agen1 its own Python 3.11+, and puts `agen1` on your `PATH` (open a new terminal if it says it changed `PATH`). If you prefer, `uv tool install 'agen1[all]'` or `pipx install 'agen1[all]'` does the same.

`[all]` adds PDF reading (`pypdf`) and long-term memory (`mem0ai` + `fastembed`). For the core only, run the script with `AGEN1_EXTRAS=none`, or install `agen1` without extras. `agen1 update` upgrades it later.

Working on agen1's own code? Clone the repository, then `python3 -m venv .venv && source .venv/bin/activate && pip install -e '.[all]'`.

## 2. Try the offline demo (no model, no keys)

```bash
agen1 run "Can binary search speed up membership queries?" --demo --seconds 90 --run-dir runs/demo
```

You will see the whole pipeline in the terminal within a few seconds:

1. the lab thinks the question through, asks two other (made-up) models, and chooses how to answer it,
2. researchers search and take notes (synthetic sources),
3. the scientist saves a hypothesis to `hypotheses.json`,
4. the engineer writes `project/system.py`, a benchmark script, and `benchmarks.json`, runs the benchmark, and records a measured result,
5. a final benchmark run, a git checkpoint, and `paper.md`,
6. an idea for what to do next. With more time (`--hours 1` instead of `--seconds 90`) the lab takes it up at once, as a second iteration.

Look at what it produced:

```bash
agen1 ui runs/demo             # every task, engineer, and step in your browser; Ctrl+C closes it
agen1 status runs/demo
cat runs/demo/BENCHMARKS.md
agen1 bench runs/demo          # run the benchmark yourself
ls runs/demo/project
```

## 3. Point it at your model

> **Caldwell University students:** connected to the *Cougar Net* network, you can use the university's AI server: set `AGEN1_BASE_URL=http://cstem.caldwell.edu/ai/v1` (or `/url http://cstem.caldwell.edu/ai/v1` in the session), then `/model` to pick a model.

Any OpenAI-compatible server works: vLLM, Ollama (`http://127.0.0.1:11434/v1`), or LM Studio (`http://127.0.0.1:1234/v1`). The model must follow JSON instructions; native tool calling is not needed.

Create `~/.agen1/.env`, used from every directory (a `./.env` in the current directory is read first and wins):

```bash
mkdir -p ~/.agen1
curl -fsSL https://raw.githubusercontent.com/regmisatyam/agen1/master/.env.example -o ~/.agen1/.env
```

Edit it:

```bash
AGEN1_BASE_URL=http://127.0.0.1:8000/v1   # your server, ending in /v1
AGEN1_MODEL=your-served-model-id          # exactly as listed by GET /v1/models
LOCAL_LLM_API_KEY=                        # only if the server needs one
SEMANTIC_SCHOLAR_API_KEY=                 # optional, raises paper-search rate limits
BRAVE_SEARCH_API_KEY=                     # optional, web search through Brave's API
```

Optional, with Node.js installed: agen1's own browser. Agents then read pages that need JavaScript, and web search works without a Brave key.

```bash
agen1 browser install
```

`agen1` reads `./.env` and then `~/.agen1/.env` on every command. Anything you `export` in your shell takes precedence. Then check:

```bash
agen1 doctor
```

It lists which keys are set, whether PDF support, memory, and agen1's browser are installed, how the web is searched, the models your server offers, which of them agen1 asks for a second opinion, and the model's **context window** (for example `Context window: 200,000 tokens (reported by the server)`). Fix `AGEN1_MODEL` if it is not in the list. Runs use the reported window automatically; set `AGEN1_CONTEXT_LIMIT` only if the server does not report one, or to use less of it.

## 4. First live run

Start short, to see how your model and hardware behave:

```bash
agen1 run "How do Bloom filters trade false-positive rate for memory against exact hash sets?" \
  --seconds 900 --research-time 5m --run-dir runs/first \
  --no-reasoning --request-timeout 180 --stall-seconds 600
```

What the options mean:

| Option | Why |
| --- | --- |
| `--seconds 900` | the whole session: 15 minutes, including building and writing |
| `--research-time 5m` | literature research gets up to 5 minutes; building gets the next 7 (plus any research time left unused); the last 3 are reserved for writing. Leave it out and agen1 decides from the question, as it does whether to write code at all (`--build` and `--research-only` decide for it) |
| `--no-reasoning` | starts with thinking off; reasoning models otherwise spend their output budget thinking |
| `--request-timeout 180`, `--stall-seconds 600` | generous limits for a local model |

Or do the same interactively. `agen1` with no command opens a session that remembers your settings:

```text
$ agen1
› /url http://your-server/v1
› /model llm1
› /time 15m
› /research 5m
› /reasoning off
› /set request_timeout 180
› /set stall_seconds 600
› How do Bloom filters trade false-positive rate for memory against exact hash sets? @notes.md
```

Next time, `agen1` starts with the same server, model, and times; just type the question. `/help` lists every command, and `@path` attaches files.

## 5. Watch it, and check the benchmarks while it writes

Open a second terminal in the same folder (activate the venv again if you use one):

```bash
agen1 ui                          # opens your browser
```

The page shows what every agent is doing now, each engineer's task, and every step with its command and output, as they happen. The Thinking tab shows what the lab believes, how sure it is, and what it asks itself. You can write to the agents, stop the run, or start another there.

Prefer the terminal?

```bash
agen1 watch runs/first
```

The dashboard refreshes every few seconds: phase and time left, evidence counts, hypotheses with their verdicts, what the builder just did, the benchmark table, and recent activity. `Ctrl+C` closes the dashboard; the run continues.

Once the builder has written `benchmarks.json` (its first job), you can run the benchmarks yourself at any moment:

```bash
agen1 bench runs/first            # on a snapshot copy, so it never collides with the agent's edits
agen1 bench runs/first --list     # what each benchmark runs
cat runs/first/BENCHMARKS.md      # scoreboard: latest, best, target, trend
agen1 bench --all --check         # what would stop the benchmarks of any run in runs/? (runs nothing)
agen1 bench --all                 # run them all, with one report in runs/BENCHMARKS-ALL.md
git -C runs/first/project log --oneline   # a commit at every automatic benchmark run
tail -f runs/first/activity.md    # every action in plain text
```

## 6. Read the results

```bash
agen1 status runs/first
open runs/first/paper.html       # the paper with its figures and tables; print it to PDF from the browser
cat runs/first/paper.md          # the same paper in Markdown
cat runs/first/results.json
```

Before anything else, agen1 plans the study (`plan.json`: goal, key questions, success criteria, and under `strategy` what it decided about code, figures, time, and the paper's sections, with reasons). The build follows `workplan.json`, whose steps the engine checks itself. After writing, agen1 fact-checks every cited claim against its source (`verification.json`). In the build, success criteria are frozen before the results (`preregistration.json`), recorded numbers must come from program output, a code reviewer checks the experiments (`code_review.json`), and the benchmarks are re-run in a clean copy of the code with another seed (`reproduction.json`); the paper's appendix reports all of it. The paper follows an IEEE layout, with sections chosen for the study between the Introduction and the Conclusion, and a reproducibility appendix. Its figures are the engineers' plots plus charts agen1 draws from the benchmark history; its tables include the measured benchmark results and the hypothesis verdicts. Citations are numbered [1], [2], … with an IEEE-style reference list; each reference keeps its source ID in an HTML comment, so you can find it in `sources.json`. The paper reports only the measurements in `benchmarks/history.jsonl` and `results.json`. It is an AI-generated draft: check the citations, the code in `project/`, and whether the benchmarks really test the hypotheses.

### It chooses how to work, and questions itself

agen1 does not turn every question into a hypothesis. It measures, tests, explores, builds, derives, repeats a published result, or only reads, whichever suits the question, and may change its way when the findings call for that. On the way it asks itself what it believes and what would show it wrong, and it asks the other models on your server for their view. You can decide each of these:

```bash
agen1 run "Your question" --hours 2 --way measure       # numbers, without a hypothesis; also: test, explore, build, derive, replicate, read
agen1 run "Your question" --hours 2 --advisors none     # ask no other model, which is faster if your server has to load each one
agen1 run "Your question" --hours 2 --no-think          # do not stop to think between the phases
```

In a session, `/way`, `/advisors`, and `/think` do the same. The README has [the ways, and what other models are told](../README.md#how-it-thinks).

### It goes on by itself: autopilot

When the paper is written and 15 minutes or more are left, the lab does not stop: it looks at the results for what is worth doing next and goes on with the best idea, as another iteration, until the time is up. A run therefore uses the time you give it. The ideas are on the page's Ideas tab and in the terminal:

```bash
agen1 ideas runs/first                                  # what it could do next, and why
agen1 run --run-dir runs/first --refine I1 --hours 1    # take up idea I1 of a finished run
agen1 run "Your question" --hours 4 --autopilot suggest # list ideas, but leave the choice to you
agen1 run "Your question" --hours 4 --autopilot off     # end with the first paper
```

### Improve it: /refine and /feedback

If the paper got something wrong, tell the agents, then refine:

```text
› /feedback The claim that YaRN reaches 1M tokens is invented; its paper reports 128K.
› /refine use 5 seeds and a smaller model
```

`/refine` shows what the last iteration did not achieve (refuted or untested hypotheses, missed benchmark targets, failed approaches, open problems from its conclusion) and starts a new iteration that researches and builds there; the earlier paper is kept in `iterations/1/`. Corrections from `/feedback` reach every agent at its next step, even in a run that is working in another terminal (`agen1 feedback runs/first "..."`). `/feedback always <text>` applies to every run. The fact-checker's findings are added to the same list, and `agen1 status` shows the claim check and the corrections.

## 7. Longer runs, resuming, and your own hypotheses

```bash
# A working session: 1 hour of research, 3 of building
agen1 run "Your question" --hours 4 --research-time 1h --run-dir runs/my-study \
  --no-reasoning --request-timeout 180 --stall-seconds 600

# Test your own hypotheses instead of the model's
agen1 run "Your question" --hours 2 --run-dir runs/my-test \
  --hypothesis "Caching embeddings halves end-to-end latency" \
  --hypothesis "Quantizing to int8 costs less than 1% accuracy"

# Resume: same run directory, new time budget; evidence, hypotheses, and code are kept
agen1 run --run-dir runs/my-study --hours 2 --research-time 0%    # straight back to building

# Literature review only, the original behavior
agen1 run "Your question" --hours 1 --research-only --run-dir runs/review
```

Stop any run with `Ctrl+C`, with Stop on the page, or with `agen1 stop RUN_DIR`: agents stop, background processes are killed, and the paper is still written.

## 8. Turn on long-term memory (mem0)

If you installed `.[memory]` (or `.[all]`), memory is already on (`--memory auto`). Each run recalls what earlier runs found, hypothesized, measured, and learned, and stores its own. The first run downloads a small local embedding model (~70 MB).

```bash
agen1 memory search "bloom filter"          # what earlier runs remember
agen1 memory add "Experiments must run on CPU; no GPU on this machine"
```

Memory lives in `~/.agen1/memory` (change it with `AGEN1_MEMORY_DIR`). To use an embedder you already serve instead, set for example `AGEN1_MEMORY_EMBEDDER=ollama:nomic-embed-text`. `--memory off` disables memory for one run. See the README's memory section for every option.

## 9. How agen1 stays inside the context window

You do not need to tune anything for this, but it helps to know what the log and dashboard are telling you:

- Each agent gets the context its job needs, sized from the window: researchers their assignment, conversation, and the shared evidence; the lead engineer the project view and findings; each engineer one task plus the project's current code. On a 200K-token window an agent works with up to about 160K tokens (80%) before compacting; the startup `context` event says how many characters that is.
- Engineers write code in parts of at most 250 lines (the `context` event names the size), and every write shows them the file's outline and last lines, so each part continues the file as it really is. A write cut off at the output limit keeps its complete lines and continues with `append_file`.
- When an agent's next request would pass 80% of the window (`--compact-at 0.8`), a compactor agent summarizes its oldest turns and the run logs a `compaction` event; the dashboard counts them on its `Context:` line.
- When the notes outgrow the writer's window, analyst agents condense them in parallel into cited digests.
- Requests keep the growing conversation first and the changing status last, so vLLM's prefix caching reuses the history and long contexts stay fast.

Lower `--compact-at` (for example `0.5`) to keep prompts shorter and steps faster on slow hardware, or cap each request with `--context-chars` (for example `120000`); raise `--compact-at` (up to `0.95`) to let agents keep more verbatim history.

## 10. Before long unattended runs

- With autopilot on, the default, a run uses all the hours you give it. Set `--max-tokens` if your model is billed by the token: it covers all iterations together.
- Agents' shell commands run in a sandbox on macOS, and on Linux when `bubblewrap` is installed: they write only in the run's folders and cannot read your keys or personal folders. `agen1 doctor` says whether it works on your computer; without one they run **with your user's permissions**. If the data for your question is in a personal folder, add `--allow-read PATH`.
- Check that `agen1 doctor` reports your model's context window. If it says the server did not report one, set `AGEN1_CONTEXT_LIMIT` (vLLM `max_model_len`).
- If your GPU serves one request at a time, add `--llm-concurrency 1`.
- Allow outbound HTTPS to `api.semanticscholar.org`, `api.openalex.org`, `api.search.brave.com`, and the sites your topic needs. The engineer may also need PyPI to install packages.

## Troubleshooting

| Symptom | What to do |
| --- | --- |
| `doctor` cannot connect | Check `AGEN1_BASE_URL` (must end in `/v1`) and that the server is running and reachable from this machine. |
| `Requested model ... is not listed` | Copy an ID from the `Available models` line into `AGEN1_MODEL`. |
| `Model returned empty/non-text content` | Not a context-window problem. With `finish_reason=length`, a reasoning model used its whole output budget: add `--no-reasoning`, or raise `--max-output-tokens` and `--request-timeout`. With `finish_reason=stop` and reasoning on, the server's reasoning parser filed the answer as reasoning: turn reasoning off (`/reasoning off`, `--no-reasoning`) and agen1 uses that text as the answer. The `llm_retry` event in `events.jsonl` holds the text. |
| `ActionFormatError: Your last reply was cut off at the output limit` | The model tried to write more than one reply holds, even after a retry with twice the room. A cut-off `write_file`/`append_file` is saved up to its last complete line instead (a `recovery` event); other replies are told to write in parts with `append_file`. If it keeps happening, raise `--max-output-tokens`. |
| `ActionFormatError: ... not valid JSON` / `no JSON` | The model's reply was not an action. Look at the `llm_response` event before the error in `events.jsonl` to see what it wrote. |
| No build, only a literature paper | agen1 decided the question needs no code; `code_reason` in `plan.json` says why. `--build` (or `/build on`) makes it build. |
| It tests a hypothesis when you wanted a number, or the reverse | `way_reason` in `plan.json` says why. `--way` (or `/way`) chooses for it. |
| `... is asked no more: it failed 2 times in a row` | Another model that agen1 asks for its view did not answer in time. The run goes on without it. `--advisors` names others, or `none`. |
| `The search engine asked for a human visitor` | The search page turned agen1's browser away, and agen1 does not get around that. Set `BRAVE_SEARCH_API_KEY`, or another search page in `AGEN1_SEARCH_URL`. |
| The page says `Open the address that agen1 ui printed` | The browser does not have the key. Copy the whole address from the terminal, with the part after `#`. |
| Build phase skipped | Fewer than 30 seconds were left after research. Give the run more time or a smaller `--research-time`. |
| Benchmarks show `no_metric` | The benchmark did not print its metric. It must print a JSON object on its last line, e.g. `{"accuracy": 0.9}`. |
| Benchmarks show `fail` | The line below the result says why, such as a missing Python module, and what to do. `agen1 bench RUN_DIR --check` looks for such problems without running anything. |
| Memory shows `off (mem0 not installed)` | Reinstall with the extra: `uv tool install --force 'agen1[all]'` (or `pip install 'agen1[memory]'`). |
| Memory errors about a lock | Another process (a run, or `agen1 memory`) is using the local store; only one can at a time. |
| Paper is a fallback | See `summary.json` and the `error`/`recovery` events in `events.jsonl`. |
| Many `compaction` events, slow steps | The window is small or `--compact-at` is high. Check `agen1 doctor` reports the right window; lower `--compact-at` for faster steps. |
| `Context window: ... default; the server did not report one` | Set `AGEN1_CONTEXT_LIMIT` to the model's real window. |

More vLLM-specific advice: [VLLM.md](VLLM.md).
