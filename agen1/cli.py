import argparse
import asyncio
from dataclasses import replace
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time

from . import autopilot, bench, browser, counsel, evaluate, ideas, sandbox
from .config import Config, load_env_file
from .dashboard import read_json, render
from .materials import import_materials
from .demo import DemoHTTP
from .engine import Engine
from .memory import INSTALL_HINT, Memory, memory_dir, open_backend
from .network import DEFAULT_CONTEXT_LIMIT, HTTP, LLM, auto_output_tokens, code_part_lines
from .refine import add_feedback, clear_feedback, load_feedback, standing_path
from .storage import Journal, Store, request_stop, run_lock, running, take_stop
from .tools import Tools
from .ways import WAYS


DEFAULT_URL = 'http://127.0.0.1:11434/v1'
DEFAULT_MODEL = 'qwen2.5:14b'


DESCRIPTION = 'Autonomous, local-first research lab: literature research, then code, benchmarks, and a paper'
COMMANDS = ('run', 'ui', 'ideas', 'stop', 'add-material', 'status', 'watch', 'bench', 'eval', 'browser', 'feedback', 'memory', 'doctor')


def run_parser():
    """The run options alone: what `agen1` with no command takes to open a session."""
    p = argparse.ArgumentParser(prog='agen1', description=DESCRIPTION + '. With no command, agen1 opens an interactive session: '
                                'type a research question to start, /help for commands. Options given here apply to that session.')
    add_run_options(p)
    return p


def parser():
    p = argparse.ArgumentParser(prog='agen1', description=DESCRIPTION,
                                epilog='Run agen1 with no command, or with just a question and run options, for the interactive session.')
    commands = p.add_subparsers(dest='command', required=True)
    add_run_options(commands.add_parser('run', help='Start or resume a research run'))
    add_commands(commands)
    return p


def positive_seconds(value):
    seconds = float(value)
    if not 0 < seconds < float('inf'):
        raise argparse.ArgumentTypeError('must be a positive number of seconds')
    return seconds


def add_run_options(run):
    run.add_argument('topic', nargs='?', help='Research question; optional when resuming')
    duration = run.add_mutually_exclusive_group()
    duration.add_argument('--hours', type=float, help='Maximum session duration, including building and writing (default: 1 hour)')
    duration.add_argument('--seconds', type=float, help='Set a short duration in seconds, including building and writing')
    run.add_argument('--research-time', default=os.getenv('AGEN1_RESEARCH_TIME', 'auto'),
                     help='Time for literature research: auto lets the study plan decide, or give a share like 40%% or a duration like 45m, 1.5h, 900s. '
                          'The rest of the session builds and runs the system; unused research time rolls over to building (default: auto)')
    run.set_defaults(decide=True)
    building = run.add_mutually_exclusive_group()
    building.add_argument('--build', dest='must_build', action='store_true',
                          help='Always write and run code. By default agen1 decides from the question whether the study needs any')
    building.add_argument('--research-only', dest='build', action='store_false', help='Never write code: research and write a literature paper only')
    run.add_argument('--way', choices=('auto', *WAYS), default='auto',
                     help='How the study goes about its question. auto (default): agen1 chooses what suits it, and may change it when the findings ask for that. Or: '
                          + '; '.join(f'{way.id} ({way.title.lower()})' for way in WAYS.values()))
    run.add_argument('--advisors', default=os.getenv('AGEN1_ADVISORS', 'auto'), metavar='LIST',
                     help='Other models that agen1 asks for a second opinion. auto (default): up to three more that your model server lists; none; or your own list, '
                          'separated by commas: MODEL, MODEL@URL, or MODEL@URL#NAME, where NAME is the environment variable that holds its key. They are sent your question and what the run '
                          'has found so far; files that you supply go to no other server than your own (env: AGEN1_ADVISORS)')
    run.add_argument('--no-think', dest='think', action='store_false',
                     help='Do not stop between the phases to ask what is really asked, what is still doubtful, and whether another way of working would suit better')
    run.add_argument('--refine', nargs='?', const='', default=None, metavar='FOCUS',
                     help='Refine the run in --run-dir: archive its paper, then research and build again where it fell short '
                          '(refuted, inconclusive, or untested hypotheses, failed benchmarks, open problems, corrections). '
                          'Optional text says what to focus on; the ID of an idea on its list, such as I3, takes that idea up instead')
    run.add_argument('--autopilot', choices=ideas.MODES, default=None,
                     help='How far the run goes by itself. on: when something keeps failing, search for another way, and when the paper is written, go on with the best idea '
                          'while time is left. suggest: the same, but which idea comes next is yours to choose. off: neither. '
                          '--hours and --max-tokens cover all of it (env: AGEN1_AUTOPILOT; default: on)')
    run.add_argument('--next', dest='look_ahead', action='store_true',
                     help='With --run-dir: leave the study as it is, look for what is worth doing next, and with autopilot on go on with the best idea')
    run.add_argument('--write-only', action='store_true',
                     help="With --run-dir: research and build nothing, and write the paper again from the run's saved findings, results, and figures, "
                          'for example after the model server failed while the paper was written. The earlier paper is kept beside it')
    run.add_argument('--hypothesis', dest='hypotheses', action='append', default=[], help='Your own hypothesis to build and test; repeat for several. Otherwise the model proposes what to find out')
    run.add_argument('--max-hypotheses', type=int, default=3, help='Most hypotheses, measurements, or other aims the model may propose (default: 3)')
    run.add_argument('--follow-ups', type=int, default=3,
                     help='Rounds of up to two follow-ups, usually hypotheses, that explain the first results, while build time is left (default: 3; 0 for none)')
    run.add_argument('--command-timeout', type=float, default=900, help='Longest single build shell command in seconds; background processes are unlimited (default: 900)')
    run.add_argument('--bench-interval', type=float, default=300, help='Seconds between automatic benchmark runs while the builder works (default: 300)')
    run.add_argument('--proposal', type=Path, action='append', default=[], help='Research proposal file; repeat for multiple proposals')
    run.add_argument('--material', type=Path, action='append', default=[], help='Supporting material file; repeat for multiple files')
    run.add_argument('--run-dir', type=Path, help='Persistent output directory; existing evidence is resumed')
    run.add_argument('--base-url', default=os.getenv('AGEN1_BASE_URL', DEFAULT_URL), help='LLM API base URL (env: AGEN1_BASE_URL)')
    run.add_argument('--model', default=os.getenv('AGEN1_MODEL', DEFAULT_MODEL), help='LLM model ID (env: AGEN1_MODEL)')
    run.add_argument('--workers', type=int, default=3)
    run.add_argument('--llm-concurrency', type=int, default=2)
    run.add_argument('--request-timeout', type=float, default=60, help='Seconds per request; long model replies get more (default: 60)')
    run.add_argument('--max-steps', type=int, default=500, help='Per-agent action limit')
    run.add_argument('--max-tokens', type=int, default=0, help='Optional cap on LLM tokens across the whole session; 0 (default) leaves the time budget in charge')
    run.add_argument('--context-limit', type=int, default=os.getenv('AGEN1_CONTEXT_LIMIT') or '0',
                     help="The model's token window for one request, prompt and output together (env: AGEN1_CONTEXT_LIMIT). "
                          "Default 0 asks the server, falling back to 100000")
    run.add_argument('--compact-at', type=float, default=os.getenv('AGEN1_COMPACT_AT') or '0.8',
                     help="Compact an agent's conversation when a request would pass this share of the window (default: 0.8)")
    run.add_argument('--max-output-tokens', type=int, default=int(os.getenv('AGEN1_MAX_OUTPUT_TOKENS') or 0),
                     help='Most tokens in one model reply. Default 0 sizes it from the context window (8192 for windows of 128k+); '
                          'a reply cut off at this limit is retried with more room')
    run.add_argument('--context-chars', type=int, default=int(os.getenv('AGEN1_CONTEXT_CHARS') or 0),
                     help='Characters of evidence, code, and history each agent request may carry (env: AGEN1_CONTEXT_CHARS); '
                          '0, the default, sizes it from the context window: --compact-at of it')
    run.add_argument('--stall-seconds', type=float, default=180)
    run.add_argument('--max-restarts', type=int, default=5,
                     help='Recovery rounds for failed researchers. The build phase keeps fixing failed tasks until its time ends, '
                          'pausing between attempts after this many failures in a row (default: 5)')
    run.add_argument('--no-reasoning', action='store_true', help='Ask the server to skip model reasoning, or keep it low, from the start (chat_template_kwargs enable_thinking=false, reasoning_effort=low)')
    run.add_argument('--no-native-tools', dest='native_tools', action='store_false',
                     help="Do not list the agents' tools in the request's tools field; ask for tool calls as JSON text only")
    run.add_argument('--temperature', type=float, default=float(os.getenv('AGEN1_TEMPERATURE') or 0.6),
                     help='Sampling temperature of every request (env: AGEN1_TEMPERATURE; default: 0.6). '
                          'Low values can make reasoning models repeat themselves until the output limit')
    run.add_argument('--access', choices=('full', 'restricted'), default=os.getenv('AGEN1_ACCESS', 'full'),
                     help='full (default): research agents may also run shell commands, and file tools reach what the sandbox allows. '
                          'restricted: research agents get no shell and file tools stay in the run directory. '
                          'Engineers always run shell commands. --sandbox limits what all of them can reach')
    add_sandbox(run)
    # Older spellings of --access full, which is now the default.
    run.add_argument('--allow-shell', action='store_true', help=argparse.SUPPRESS)
    run.add_argument('--full-access', action='store_true', help=argparse.SUPPRESS)
    run.add_argument('--browser', choices=browser.MODES, default=os.getenv('AGEN1_BROWSER', 'auto'),
                     help="agen1's own browser for searching and reading the web: auto uses it hidden when it is installed (agen1 browser install), "
                          'show opens its window so you can follow along, off uses plain requests only (default: auto)')
    run.add_argument('--memory', choices=('auto', 'local', 'cloud', 'off'), default=os.getenv('AGEN1_MEMORY', 'auto'),
                     help='Long-term memory with mem0: auto uses local mem0 when installed; cloud uses MEM0_API_KEY (default: auto)')
    run.add_argument('--memory-dir', type=Path, default=None, help='Local memory store (env: AGEN1_MEMORY_DIR; default: ~/.agen1/memory)')
    run.add_argument('--memory-user', default=os.getenv('AGEN1_MEMORY_USER', 'agen1'), help='Memory namespace; runs sharing it recall each other (default: agen1)')
    run.add_argument('--memory-infer', action='store_true', help='Let mem0 use the model to extract and merge facts (slower; default stores findings verbatim)')
    run.add_argument('--memory-config', type=Path, default=None, help='JSON file with a full mem0 configuration, replacing the local defaults')
    run.add_argument('--verbose', action='store_true', help='Display full conversations and tool results in terminal')
    run.add_argument('--demo', action='store_true', help='Offline synthetic demonstration; no LLM or API keys required')


def add_sandbox(parser):
    parser.add_argument('--sandbox', choices=sandbox.MODES, default=os.getenv('AGEN1_SANDBOX', 'auto'),
                        help="Run agents' commands in a sandbox: they write only in the run's folders, a temporary folder, and package caches, cannot read your keys or "
                             'personal folders, and cannot control other programs. auto (default) uses it where it works (macOS; Linux with bubblewrap), on insists on it, off')
    parser.add_argument('--allow-read', type=Path, action='append', default=[Path(p) for p in os.getenv('AGEN1_ALLOW_READ', '').split(os.pathsep) if p], metavar='PATH',
                        help='A folder or file outside the run that sandboxed agents may read, such as a dataset; repeat for several (env: AGEN1_ALLOW_READ)')


def add_commands(commands):
    page = commands.add_parser('ui', help='Open the lab in your browser: every task, engineer, and step, live; ideas, results, and papers')
    page.add_argument('folder', type=Path, nargs='?', default=Path('runs'), help='The folder of runs, or one run (default: runs)')
    page.add_argument('--port', type=int, default=int(os.getenv('AGEN1_UI_PORT') or 8321), help='Port on this computer (default: 8321; the next free one when it is taken)')
    page.add_argument('--no-open', dest='open', action='store_false', help='Print the address without opening it')
    listed = commands.add_parser('ideas', help="A run's list of ideas: other ways around failures, and what is worth doing next")
    listed.add_argument('run_dir', type=Path)
    change = listed.add_mutually_exclusive_group()
    change.add_argument('--add', metavar='TEXT', help='Put an idea of your own on the list; the run takes it up next')
    change.add_argument('--choose', metavar='ID', help='Take up this idea next')
    change.add_argument('--dismiss', metavar='ID', help='Drop this idea; nothing like it is suggested again')
    change.add_argument('--autopilot', choices=ideas.MODES, help='Change how far the run goes by itself, also while it works')
    stop = commands.add_parser('stop', help='Ask a run to stop and write its paper from what it has; a second time, to stop at once')
    stop.add_argument('run_dir', type=Path)
    add = commands.add_parser('add-material', help='Import context into an existing stopped run')
    add.add_argument('--run-dir', type=Path, required=True)
    add.add_argument('--proposal', type=Path, action='append', default=[])
    add.add_argument('--material', type=Path, action='append', default=[])
    status = commands.add_parser('status', help='Show a run: phase, evidence, hypotheses, benchmarks, recent activity')
    status.add_argument('run_dir', type=Path)
    status.add_argument('--json', action='store_true', help='Print the raw summary/status/plan JSON instead')
    watch = commands.add_parser('watch', help='Live dashboard of a run in progress (Ctrl+C to leave; the run keeps going)')
    watch.add_argument('run_dir', type=Path)
    watch.add_argument('--interval', type=float, default=3, help='Refresh seconds (default: 3)')
    run_benchmarks = commands.add_parser('bench', help="Run the benchmarks of a run, or of every run, now; works while the agent is still writing code")
    run_benchmarks.add_argument('run_dir', type=Path, nargs='?', help='The run; with --all, the folder of runs (default: runs)')
    run_benchmarks.add_argument('--all', action='store_true', help='Run the benchmarks of every run in the folder and write one report')
    run_benchmarks.add_argument('--check', action='store_true', help='Run nothing: report missing scripts, programs, and Python modules, numbers that may be made up, hypotheses without a benchmark, '
                       'and success criteria that cannot test their hypothesis')
    run_benchmarks.add_argument('--clean', action='store_true', help='Run the committed code in a clean copy without its saved results')
    run_benchmarks.add_argument('--max-seconds', type=positive_seconds, help='Stop any one benchmark after this long')
    run_benchmarks.add_argument('--no-save', action='store_true', help="Show the results without adding them to the run's history or writing a report")
    run_benchmarks.add_argument('--only', action='append', default=[], metavar='NAME', help='Run only this benchmark; repeat for several')
    run_benchmarks.add_argument('--in-place', action='store_true', help='Run in project/ itself instead of a snapshot copy')
    run_benchmarks.add_argument('--list', action='store_true', help='List the benchmark definitions without running them')
    add_sandbox(run_benchmarks)
    evaluate = commands.add_parser('eval', help='Run research questions with known answers and score the results, or score finished runs')
    evaluate.add_argument('--only', action='append', default=[], metavar='ID', help='Run only this question; repeat for several (--list shows them)')
    evaluate.add_argument('--list', action='store_true', help='List the questions, what each tests, and how long they take')
    evaluate.add_argument('--score', type=Path, nargs='+', metavar='RUN', help='Run nothing: check these finished runs for leftovers, untested hypotheses, made-up numbers, weak sources, and more')
    evaluate.add_argument('--scale', type=positive_seconds, default=1, help='Multiply the time of every question (default: 1)')
    evaluate.add_argument('--least', type=float, default=0, metavar='SHARE', help='Exit with 4 when a run scores below this share, such as 0.8')
    evaluate.add_argument('--folder', type=Path, default=Path('runs') / 'eval', help='Where the runs and reports go (default: runs/eval)')
    evaluate.add_argument('options', nargs='*', help='After --: options for every run, such as -- --model NAME --no-reasoning')
    open_browser = commands.add_parser('browser', help="Open agen1's own browser, or install it")
    open_browser.add_argument('page', nargs='?', help='An address or search words to open; "install" downloads Electron with npm into ~/.agen1/browser')
    feedback = commands.add_parser('feedback', help="Correct a run's agents, e.g. a claim its sources do not support; they see it at their next step")
    feedback.add_argument('run_dir', type=Path, nargs='?', help='The run to correct; leave out with --always')
    feedback.add_argument('text', nargs='?', help='The correction; leave out to list the feedback')
    feedback.add_argument('--always', metavar='TEXT', help='A correction for every run, now and later')
    feedback.add_argument('--clear', action='store_true', help="Forget the run's feedback (or, without a run, the standing feedback)")
    memory = commands.add_parser('memory', help='Search or add to long-term memory (mem0)')
    memory.add_argument('action', choices=('search', 'add', 'list'))
    memory.add_argument('text', nargs='?', help='Query for search; memory text for add')
    memory.add_argument('--limit', type=int, default=10)
    memory.add_argument('--memory', choices=('local', 'cloud'), default='local')
    memory.add_argument('--memory-dir', type=Path, default=None)
    memory.add_argument('--memory-user', default=os.getenv('AGEN1_MEMORY_USER', 'agen1'))
    memory.add_argument('--memory-config', type=Path, default=None)
    memory.add_argument('--base-url', default=os.getenv('AGEN1_BASE_URL', DEFAULT_URL))
    memory.add_argument('--model', default=os.getenv('AGEN1_MODEL', DEFAULT_MODEL))
    doctor = commands.add_parser('doctor', help='Check configuration, optional features, and local model connectivity')
    doctor.add_argument('--base-url', default=os.getenv('AGEN1_BASE_URL', DEFAULT_URL))
    doctor.add_argument('--model', default=os.getenv('AGEN1_MODEL', DEFAULT_MODEL))


async def doctor(args):
    print(f'Python {sys.version.split()[0]} at {sys.executable}')
    for name in ('LOCAL_LLM_API_KEY', 'SEMANTIC_SCHOLAR_API_KEY', 'BRAVE_SEARCH_API_KEY', 'OPENALEX_API_KEY', 'MEM0_API_KEY'):
        print(f'{name}: {"set" if os.getenv(name) else "not set"}')
    pdf_hint = "not installed; uv tool install --force 'agen1[all]' (or pip install 'agen1[pdf]')"
    print(f'PDF extraction (pypdf): {"installed" if importlib.util.find_spec("pypdf") else pdf_hint}')
    mem0 = importlib.util.find_spec('mem0') is not None
    print(f'Long-term memory (mem0): {"installed" if mem0 else "not installed; " + INSTALL_HINT}; store: {memory_dir()}')
    if mem0 and os.getenv('AGEN1_MEMORY_EMBEDDER', 'fastembed').startswith('fastembed') and importlib.util.find_spec('fastembed') is None:
        print('  warning: the default embedder needs fastembed: ' + INSTALL_HINT)
    print(f'git (project checkpoints): {"found" if shutil.which("git") else "not found; build checkpoints are skipped"}')
    electron = browser.electron_path()
    print(f"agen1's browser (Electron): {electron or 'not installed; ' + browser.INSTALL_HINT}" + (f' ({reason})' if electron and (reason := browser.no_display()) else ''))
    print(f"Sandbox for agents' commands: {sandbox.unavailable() or 'works'}" + ('' if os.getenv('AGEN1_SANDBOX', 'auto') != 'off' else ' (AGEN1_SANDBOX=off turns it off)'))
    print('Web search: ' + ('Brave Search API' if os.getenv('BRAVE_SEARCH_API_KEY') and not (electron and os.getenv('AGEN1_SEARCH', '').lower() == 'browser') else
                            f"agen1's browser ({browser.search_url()})" if electron else 'none; install the browser or set BRAVE_SEARCH_API_KEY'))
    headers = {'Authorization': 'Bearer ' + os.environ['LOCAL_LLM_API_KEY']} if os.getenv('LOCAL_LLM_API_KEY') else {}
    print(f'Model server: {args.base_url}')
    data = await HTTP(10).json(args.base_url.rstrip('/') + '/models', headers=headers)
    models = [x['id'] for x in data.get('data', [])]
    print('Available models:', ', '.join(models) or '(none)')
    if args.model not in models:
        raise ValueError(f'Requested model {args.model} is not listed by the server')
    print(f'Model {args.model} is reachable. Research API credentials have not been validated remotely.')
    others, note = counsel.automatic(args.base_url, models, args.model)
    print('Asked for a second opinion:', f'{", ".join(others)}' + (f', and {args.model} once more as its own doubter' if len(others) == 1 else '') + ' (--advisors names others, or none)' if others else f'{note or "no other model listed"}; the lab asks {args.model} once more, as its own doubter')
    probe = Config('doctor', Path('.'), base_url=args.base_url, model=args.model, context_limit=0, request_timeout=30)
    limit = await LLM(probe, None, HTTP(30)).detect_context_limit()
    print(f'Context window: {limit:,} tokens (reported by the server)' if limit else
          f'Context window: not reported by the server; runs assume {DEFAULT_CONTEXT_LIMIT:,} tokens unless you set --context-limit or AGEN1_CONTEXT_LIMIT')


async def run(config, compact=False, following=False):
    """compact: the interactive session's console view, which leaves out raw model traffic. following: another iteration of
    the session at work, which needs no second introduction."""
    journal = Journal(config.run_dir, verbose=config.verbose, compact=compact, color=compact and sys.stdout.isatty())
    store = Store(config.run_dir, config.topic, journal)
    await import_materials(store, journal, config.proposal, config.material, timeout=config.request_timeout)
    http = DemoHTTP() if config.demo else HTTP(config.request_timeout)
    llm = LLM(config, journal, http)
    await resolve_context_limit(config, llm, journal)
    tools = Tools(config, store, journal, http)
    tools.browser = browser.for_run(config, journal)
    if config.allow_shell or config.build:
        tools.sandbox = sandbox.for_run(config, journal)
    memory = Memory.open(config, journal)
    engine = Engine(config, llm, tools, store, journal, memory)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, engine.interrupt)
    try:
        if config.demo:
            journal.event('coordinator', 'demo', 'OFFLINE DEMO: all retrieved evidence is synthetic')
        if config.allow_shell:
            journal.event('coordinator', 'permissions', 'Full access: research agents may also run shell commands (--access restricted, or /access restricted, turns it off)')
        if config.build:
            journal.event('coordinator', 'permissions', f'Engineers run shell commands in {config.run_dir / "project"}')
        if not following:
            journal.event('coordinator', 'watch', f'Follow along in your browser: agen1 ui {config.run_dir.parent}   or from another terminal: agen1 watch {config.run_dir}')
        if config.autopilot != 'off' and not following:
            journal.event('coordinator', 'autopilot', 'Autopilot is on: once the paper is written, the lab goes on with the best idea until its time is up (--autopilot suggest leaves the choice to you)'
                          if config.autopilot == 'on' else 'Autopilot suggests: what comes after the paper is your choice')
        return await engine.run()
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(sig)
        # The local store allows one client at a time, and the interactive session runs
        # several runs in one process.
        memory.close()
        await tools.close()


async def resolve_context_limit(config, llm, journal):
    """Use the window the server reports unless the user set one, and never more than the server allows."""
    requested = config.context_limit
    detected = None if config.demo else await llm.detect_context_limit()
    if requested and detected and requested > detected:
        journal.event('coordinator', 'context', f'--context-limit {requested:,} is more than the server allows; using its {detected:,}-token window')
        limit, source = detected, 'reported by the server'
    elif requested:
        limit, source = requested, 'set by you'
    else:
        limit, source = detected or DEFAULT_CONTEXT_LIMIT, 'reported by the server' if detected else 'default; the server did not report one'
    config.context_limit = llm.context_limit = limit
    if config.max_output_tokens * 2 > limit:
        raise ValueError(f'max_output_tokens must be at most half of the {limit}-token context window')
    output = f'{config.max_output_tokens:,} tokens (set by you)' if config.max_output_tokens else f'{auto_output_tokens(limit):,} tokens (sized from the window)'
    budget = (f'{config.context_chars:,} characters (set by you)' if config.context_chars
              else f'about {llm.working_chars(config.compact_at):,} characters ({config.compact_at:.0%} of the window)')
    journal.event('coordinator', 'context', f'Context window: {limit:,} tokens ({source}); each agent request carries up to {budget} of '
                  f'evidence, code, and history, and agents compact their context at {config.compact_at:.0%} of it; replies up to {output}; '
                  f'engineers write code in parts of at most {code_part_lines(llm.output_budget(False))} lines')


def run_directory(path):
    directory = path.expanduser().resolve()
    if not directory.is_dir():
        raise ValueError(f'No run directory at {directory}')
    return directory


def watch(args):
    directory = run_directory(args.run_dir)
    color = sys.stdout.isatty()
    try:
        while True:
            text = render(directory, color=color, width=shutil.get_terminal_size((110, 40)).columns)
            print(('\x1b[2J\x1b[H' if color else '') + text, flush=True)
            # Between two rounds of autopilot the status is complete for a moment, but the process goes on.
            if (read_json(directory / 'status.json', {}) or {}).get('phase') == 'complete' and not running(directory):
                print('\nRun complete. Paper: ' + str(directory / 'paper.md'))
                return 0
            if not color:
                print('-' * 40)
            time.sleep(max(.5, args.interval))
    except KeyboardInterrupt:
        return 0


async def memory_command(args):
    if args.action in ('search', 'add') and not args.text:
        raise ValueError(f'memory {args.action} needs text')
    try:
        backend, description = open_backend(args.memory, args.base_url, args.model, args.memory_dir, args.memory_config)
    except ImportError:
        raise ValueError(f'mem0 is not installed. {INSTALL_HINT}') from None
    memory = Memory(backend, args.memory_user, description=description)
    print(f'Memory: {description}; namespace {args.memory_user!r}')
    if args.action == 'add':
        if not await memory.remember(args.text, 'user-note', source='cli'):
            raise RuntimeError(f'Could not store the memory: {memory.last_error}')
        print('Stored.')
        return 0
    if args.action == 'list':
        found = await memory.guarded('get_all', filters={'user_id': args.memory_user}, top_k=args.limit)
        items = [{'memory': i.get('memory'), 'kind': (i.get('metadata') or {}).get('kind')} for i in (found or {}).get('results', [])] if isinstance(found, dict) else (found or [])
    else:
        items = await memory.recall(args.text, limit=args.limit)
    if memory.last_error:
        raise RuntimeError(memory.last_error)
    for item in items:
        score = f" ({item['score']})" if item.get('score') is not None else ''
        print(f"- [{item.get('kind') or 'memory'}]{score} {item['memory']}")
    if not items:
        print('No memories found.')
    return 0


def feedback_command(args):
    if args.always:
        add_feedback(args.always)
        print(f'Saved for every run in {standing_path()}.')
        return 0
    directory = run_directory(args.run_dir) if args.run_dir else None
    if args.clear:
        clear_feedback(directory)
        print('Cleared ' + (f'the feedback of {directory}' if directory else 'the standing feedback') + '.')
        return 0
    if args.text:
        if directory is None:
            raise ValueError('Give the run directory, then the correction')
        add_feedback(args.text, directory)
        print(f'Saved. The agents of {directory} see it at their next step; '
              f'agen1 run --run-dir {directory} --refine starts a new iteration that acts on it.')
        return 0
    items = load_feedback(directory)
    for item in items['standing']:
        print(f"- (always) {item['text']}")
    for item in items['run']:
        print(f"- ({'fact-check' if item.get('source') == 'verifier' else 'you'}, {item['time'][:10]}) {item['text']}")
    if not items['standing'] and not items['run']:
        print('No feedback yet.')
    return 0


def ideas_command(args):
    directory = run_directory(args.run_dir)
    if args.autopilot:
        ideas.set_mode(directory, args.autopilot)
        print(f'Autopilot of {directory}: {args.autopilot}')
        return 0
    idea = (ideas.add_own(directory, args.add) if args.add else ideas.choose(directory, args.choose) if args.choose else
            ideas.dismiss(directory, args.dismiss) if args.dismiss else None)
    if idea:
        print(f"{idea['id']} [{idea['status']}] {idea['title']}")
        if idea['status'] == 'chosen':
            print('The run takes it up when its current paper is written, if time is left.' if running(directory) else f"Take it up now: agen1 run --run-dir {directory} --refine {idea['id']} --hours 2")
        return 0
    found = ideas.load(directory)
    for idea in found:
        print(f"{idea['id']:<4} {idea['status']:<9} {idea['title']}" + (f"\n{'':14} way around a failure" if idea['kind'] == 'fallback' else ''))
        for key, label in (('why', 'why'), ('how', 'how'), ('gain', 'brings'), ('changes', 'changes'), ('outcome', 'came of it')):
            if idea.get(key):
                print(f"{'':14} {label}: {idea[key][:400]}")
    print((f"\nTake one up: agen1 run --run-dir {directory} --refine ID   " if found else 'No ideas yet.   ') + f'Look for more: agen1 run --run-dir {directory} --next')
    return 0


def stop_command(args):
    directory = run_directory(args.run_dir)
    if not running(directory):
        print(f'Nothing is running in {directory}')
        return 1
    request_stop(directory)
    print('Asked it to stop and write its paper from what it has. Once more stops it at once.')
    return 0


def run_config(values):
    """A validated Config from run options (argparse dests), resuming the topic of an existing run directory."""
    values = dict(values)
    values.pop('command', None)
    seconds = values.pop('seconds', None)
    values['hours'] = seconds / 3600 if seconds is not None else (values['hours'] if values.get('hours') is not None else 1)
    values['run_dir'] = Path(values.get('run_dir') or Path('runs') / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')).expanduser().resolve()
    existing = values['run_dir'] / 'state.json'
    if not values.get('topic') and existing.exists():
        values['topic'] = json.loads(existing.read_text())['topic']
    values['topic'] = values.get('topic') or ''
    if values.get('refine') is not None and not existing.exists():
        raise ValueError('--refine continues an existing run: give --run-dir of a finished or stopped run')
    if values.get('write_only') and not existing.exists():
        raise ValueError('--write-only needs --run-dir of a run that has saved findings')
    if values.get('write_only') and (values.get('refine') is not None or values.get('hypotheses') or values.get('proposal') or values.get('material')):
        raise ValueError('--write-only writes from what the run has saved; leave out --refine, --hypothesis, --proposal, and --material')
    if values.get('look_ahead') and not existing.exists():
        raise ValueError('--next needs --run-dir of an earlier run')
    if values.get('look_ahead') and (values.get('refine') is not None or values.get('write_only') or values.get('hypotheses') or values.get('proposal') or values.get('material')):
        raise ValueError('--next looks at the study as it is; leave out --refine, --write-only, --hypothesis, --proposal, and --material')
    ideas.named(values['run_dir'], values.get('refine'))  # an unknown ID is said now, not after the paper was archived
    if values.get('autopilot') is None:
        values['autopilot'] = ideas.mode(values['run_dir'], os.getenv('AGEN1_AUTOPILOT') or 'on')
    full = values.pop('access', 'full') == 'full'
    values['allow_shell'] = bool(values.get('allow_shell')) or full
    values['full_access'] = bool(values.get('full_access')) or full
    config = Config(**values)
    config.validate()
    return config


def execute(config, compact=False):
    """Run a session to the end, with autopilot on as many iterations as its time allows (autopilot.py), and print where
    the results are. Returns the exit code."""
    config.run_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    whole, started, tokens = replace(config), time.monotonic(), 0
    try:
        with run_lock(config.run_dir):
            # Asked for after an earlier session had ended, a stop is not meant for this one.
            take_stop(config.run_dir)
            ideas.set_mode(config.run_dir, config.autopilot)
            if idea := ideas.named(config.run_dir, config.refine):
                ideas.choose(config.run_dir, idea['id'])
            first = following = config
            while following:
                config = following
                summary = asyncio.run(run(config, compact=compact, following=config is not first))
                tokens += (summary.get('next') or {}).get('tokens', 0)
                following = None if take_stop(config.run_dir) else autopilot.next_round(whole, summary, time.monotonic() - started, tokens)
    except asyncio.CancelledError:
        print(f'Stopped before the paper was written. Evidence so far: {config.run_dir}', file=sys.stderr)
        return 130
    print(f"Artifacts: {config.run_dir}")
    print(f"Paper: {config.run_dir / 'paper.md'}   (with figures, ready to read or print: {config.run_dir / 'paper.html'})")
    if summary.get('build'):
        print(f"Code: {config.run_dir / 'project'}   Scoreboard: {config.run_dir / 'BENCHMARKS.md'}")
    if not summary.get('model_synthesis', True):
        print(f"The model did not write this paper, so it only lists the evidence. Write it again: agen1 run --run-dir {config.run_dir} --write-only")
    if not compact:
        print(f"Refine where it fell short: agen1 run --run-dir {config.run_dir} --refine   "
              f"Correct it: agen1 feedback {config.run_dir} \"...\"")
    if waiting := sum(i['status'] in ideas.OPEN for i in ideas.load(config.run_dir)):
        print(f"Ideas for what comes next ({waiting}): agen1 ideas {config.run_dir}")
    return 0 if summary['notes'] or (summary.get('build') or {}).get('results') else 2


def self_update():
    """Upgrade an installed agen1 with the tool that installed it (uv, pipx, or pip)."""
    import subprocess
    exe = Path(sys.executable).resolve().as_posix()
    if '/uv/tools/' in exe and shutil.which('uv'):
        command = ['uv', 'tool', 'upgrade', 'agen1']
    elif '/pipx/venvs/' in exe and shutil.which('pipx'):
        command = ['pipx', 'upgrade', 'agen1']
    else:
        command = [sys.executable, '-m', 'pip', 'install', '--upgrade', 'agen1[all]']
    print('Running: ' + ' '.join(command))
    try:
        return subprocess.call(command)
    except OSError as e:
        print(f'Error: {e}', file=sys.stderr)
        return 1


def main(argv=None):
    # Keys and endpoints in ./.env (or AGEN1_ENV_FILE) apply unless already set in the shell.
    load_env_file(os.getenv('AGEN1_ENV_FILE', '.env'))
    # Then the user-wide one, so an installed agen1 works from any directory.
    load_env_file(Path(os.getenv('AGEN1_HOME') or Path.home() / '.agen1') / '.env')
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] in (['--version'], ['-V'], ['version']):
        from . import __version__
        print(f'agen1 {__version__}')
        return 0
    if argv[:1] in (['update'], ['upgrade']):
        return self_update()
    # No command, or a question and options: the interactive session, like `claude`.
    if not argv or (argv[0] not in COMMANDS and argv[0] not in ('-h', '--help')):
        from .interactive import interactive
        return interactive(argv)
    args = parser().parse_args(argv)
    try:
        if args.command == 'doctor':
            asyncio.run(doctor(args))
            return 0
        if args.command == 'eval':
            return evaluate.command(args)
        if args.command == 'bench':
            return asyncio.run(bench.command(args, run_directory))
        if args.command == 'browser':
            return asyncio.run(browser.command(args))
        if args.command == 'watch':
            return watch(args)
        if args.command == 'memory':
            return asyncio.run(memory_command(args))
        if args.command == 'feedback':
            return feedback_command(args)
        if args.command == 'ideas':
            return ideas_command(args)
        if args.command == 'stop':
            return stop_command(args)
        if args.command == 'ui':
            from . import ui
            return ui.command(args)
        if args.command == 'add-material':
            directory = args.run_dir.expanduser().resolve()
            if not args.proposal and not args.material:
                raise ValueError('Provide at least one --proposal or --material file')
            if not (directory / 'state.json').is_file():
                raise ValueError('Run directory does not exist; use run with --proposal/--material to start it')
            with run_lock(directory):
                topic = json.loads((directory / 'state.json').read_text(encoding='utf-8'))['topic']
                journal = Journal(directory)
                store = Store(directory, topic, journal, new_session=False)
                ids = asyncio.run(import_materials(store, journal, args.proposal, args.material))
            print(f'Imported {len(ids)} new material(s). Resume the run to use them.')
            return 0
        if args.command == 'status':
            directory = run_directory(args.run_dir)
            if args.json:
                for name in ('summary.json', 'status.json', 'plan.json'):
                    path = directory / name
                    if path.exists():
                        print(f'{name}:\n{path.read_text()}')
            else:
                print(render(directory, color=sys.stdout.isatty(), width=shutil.get_terminal_size((110, 40)).columns))
            return 0
        return execute(run_config(vars(args)))
    except (ValueError, RuntimeError, OSError, KeyError) as e:
        print(f'Error: {e}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
