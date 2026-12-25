"""Build phase, benchmarks, time split, long-term memory, and the new CLI commands."""
import asyncio
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

from agen1 import memory as memory_module
from agen1.benchmarks import Benchmarks, judge, load_manifest, parse_metrics, render, snapshot, standings
from agen1.builder import BuildPhase, BuildTools, looping, normalize_hypotheses
from agen1.cli import main, parser, resolve_context_limit
from agen1.config import Config, load_env_file, parse_share
from agen1.demo import BENCH, MANIFEST, SYSTEM, DemoHTTP
from agen1.engine import Engine
from agen1.memory import Memory
from agen1.network import LLM, HTTPError
from agen1.processes import Processes, command_env, run_command
from agen1.storage import Journal, Store
from agen1.tools import Tools


TOPIC = 'Can binary search speed up membership queries?'
GIT = shutil.which('git') is not None


def reply(content):
    return {'choices': [{'message': {'content': content}, 'finish_reason': 'stop'}], 'usage': {'total_tokens': 50}}


class Scripted(DemoHTTP):
    """The offline demo, except that the engineers (and optionally the lead) follow scripts."""
    def __init__(self, actions=None, scientist=None, lead=None):
        self.actions, self.scientist, self.lead = list(actions or []), scientist, list(lead or [])
        self.prompts = {}

    async def json(self, url, **kwargs):
        if url.endswith('/chat/completions'):
            messages = kwargs['body']['messages']
            system = messages[0]['content']
            role = ('builder' if 'You are an engineer in' in system else 'lead' if 'You lead the engineering team' in system
                    else 'scientist' if 'testable hypotheses' in system else 'compactor' if 'You compress' in system
                    else 'analyst' if 'research analyst' in system else 'planner' if 'You plan literature research' in system
                    else 'writer' if 'Write a rigorous' in system else 'researcher')
            self.prompts.setdefault(role, []).append(messages)
            if role == 'builder' and (self.actions or not hasattr(self, 'demo_builder')):
                action = self.actions.pop(0) if self.actions else {'tool': 'finish', 'args': {'reason': 'script done'}}
                return reply(json.dumps(action(messages) if callable(action) else action))
            if role == 'lead' and self.lead:
                return reply(self.lead.pop(0))
            if role == 'scientist' and self.scientist is not None:
                return reply(self.scientist)
        return await super().json(url, **kwargs)


class DemoBuilder(Scripted):
    """Use the demo's own engineer script."""
    demo_builder = True

    def __init__(self):
        super().__init__([])


class FakeMem0:
    """Stands in for mem0.Memory: same call shapes as mem0 2.x."""
    def __init__(self, fail=False):
        self.items, self.calls, self.fail = [], [], fail

    def add(self, text, *, user_id=None, metadata=None, infer=True):
        self.calls.append(('add', text, user_id, metadata, infer))
        if self.fail:
            raise ConnectionError('vector store down')
        self.items.append({'memory': text, 'user_id': user_id, 'metadata': metadata})
        return {'results': [{'id': str(len(self.items)), 'memory': text, 'event': 'ADD'}]}

    def search(self, query, *, top_k=20, filters=None):
        self.calls.append(('search', query, top_k, filters))
        if self.fail:
            raise ConnectionError('vector store down')
        hits = [i for i in self.items if i['user_id'] == filters['user_id']]
        return {'results': [{'id': '1', 'memory': i['memory'], 'score': .9, 'metadata': i['metadata']} for i in hits[:top_k]]}


class Fixture(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name) / 'run'

    def engine(self, http, seconds=60, research_time='0%', memory=None, notes=True, **overrides):
        values = dict(hours=seconds / 3600, demo=True, build=True, research_time=research_time, supervisor_interval=.02,
                      request_timeout=5, max_restarts=1, workers=1)
        values.update(overrides)
        self.config = Config(TOPIC, self.directory, **values)
        self.config.validate()
        self.journal = Journal(self.directory, quiet=True)
        self.store = Store(self.directory, TOPIC, self.journal)
        self.sid, _ = self.store.source('Binary search analysis', 'https://example.invalid/bs', 'Binary search needs logarithmic comparisons.', 'fixture', evidence_type='abstract')
        if notes:
            self.store.note('Binary search needs O(log n) comparisons on sorted data.', [self.sid], 'researcher-1')
        tools = Tools(self.config, self.store, self.journal, http)
        return Engine(self.config, LLM(self.config, self.journal, http), tools, self.store, self.journal, memory)

    def events(self, kind=None):
        events = [json.loads(line) for line in (self.directory / 'events.jsonl').read_text().splitlines()]
        return [e for e in events if kind is None or e['kind'] == kind]


class StudyScopeTests(unittest.TestCase):
    def test_a_survey_plan_is_corrected_when_the_run_builds(self):
        from agen1.engine import fit_to_build
        study, changed = fit_to_build({'goal': 'g', 'study_type': 'survey', 'scope': 'Running the simulator is out of scope; we compare published results.'})
        self.assertEqual(study['study_type'], 'empirical')
        self.assertIn('running the experiment code (simulations included) is in scope', study['scope'])
        self.assertEqual(len(changed), 2)
        kept = {'goal': 'g', 'study_type': 'simulation', 'scope': 'Agent-based foraging models. Out of scope: field data and wet-lab work.'}
        self.assertEqual(fit_to_build(kept), (kept, []))


class TimeSplitTests(unittest.TestCase):
    def test_research_time_forms(self):
        self.assertEqual(parse_share('40%', 3600), 1440)
        self.assertEqual(parse_share('90s', 3600), 90)
        self.assertEqual(parse_share('45m', 3600), 2700)
        self.assertEqual(parse_share('1.5h', 3600), 5400)
        for bad in ('0.4', '40', 'soon', '120%'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_share(bad, 3600)

    def test_schedule_reserves_writing_and_gives_the_rest_to_building(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Config('t', Path(folder), hours=1, build=True, research_time='25%')
            journal = Journal(folder, quiet=True)
            store = Store(folder, 't', journal)
            engine = Engine(config, LLM(config, journal, DemoHTTP()), Tools(config, store, journal, DemoHTTP()), store, journal)
            self.assertEqual(engine.schedule(), {'research_seconds': 900, 'build_seconds': 2400, 'writing_reserve_seconds': 300})
            # A research share past the writing reserve is clamped, never eating the paper's time.
            config.research_time = '100%'
            engine = Engine(config, LLM(config, journal, DemoHTTP()), Tools(config, store, journal, DemoHTTP()), store, journal)
            self.assertEqual(engine.schedule()['build_seconds'], 0)
            config.build = False
            engine = Engine(config, LLM(config, journal, DemoHTTP()), Tools(config, store, journal, DemoHTTP()), store, journal)
            self.assertEqual(engine.schedule(), {'research_seconds': 3300, 'build_seconds': 0, 'writing_reserve_seconds': 300})

    def test_paper_reports_the_time_spent_not_the_budget(self):
        """The 48-hour grokking run was done in 13 hours, but its paper said it took 48: 19.2 h of
        research, 28.7 h of building, and 5 min of writing, which was the plan."""
        with tempfile.TemporaryDirectory() as folder:
            config = Config('t', Path(folder), hours=48, build=True, research_time='40%')
            journal = Journal(folder, quiet=True)
            store = Store(folder, 't', journal)
            engine = Engine(config, LLM(config, journal, DemoHTTP()), Tools(config, store, journal, DemoHTTP()), store, journal)
            now = time.monotonic()
            engine.started = now - 7200
            engine.phase_started = {'research': now - 7200, 'build': now - 7000, 'writing': now - 60}
            self.assertIn('in about 2.0 h of a 48.0 h budget: 3 min of literature research, 1.9 h of building and running '
                          'experiments, and 1 min of writing.', engine.notice())
            timing = engine.timing()
            self.assertEqual((timing['research_seconds'], timing['build_seconds'], timing['writing_seconds']), (200, 6940, 60))
            # A skipped build phase is not reported, and research runs until writing began.
            engine.phase_started = {'research': now - 7200, 'writing': now - 60}
            self.assertEqual(engine.timing()['build_seconds'], 0)
            self.assertIn('2.0 h of literature research, and 1 min of writing.', engine.notice())

    def test_validation_of_new_options(self):
        Config('t', Path('.'), build=True, full_access=True).validate()
        for bad in (dict(research_time='lots'), dict(memory='maybe'), dict(max_hypotheses=0), dict(hypotheses=['  ']),
                    dict(command_timeout=0), dict(memory_user='has space'), dict(full_access=True)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Config('t', Path('.'), **bad).validate()

    def test_cli_defaults_turn_on_building_memory_and_full_access(self):
        args = parser().parse_args(['run', 'topic'])
        self.assertTrue(args.build)
        from agen1.cli import run_config
        with tempfile.TemporaryDirectory() as temp:
            config = run_config({**vars(args), 'run_dir': Path(temp) / 'full'})
            self.assertEqual((config.allow_shell, config.full_access), (True, True))
            config = run_config(vars(parser().parse_args(['run', 'topic', '--access', 'restricted', '--run-dir', str(Path(temp) / 'r')])))
            self.assertEqual((config.allow_shell, config.full_access), (False, False))
        self.assertEqual((args.research_time, args.memory, args.max_hypotheses), ('auto', 'auto', 3))
        self.assertEqual((args.way, args.advisors, args.think), ('auto', 'auto', True), 'it chooses its way, thinks, and asks others')
        args = parser().parse_args(['run', 'topic', '--way', 'explore', '--advisors', 'big,small', '--no-think'])
        self.assertEqual((args.way, args.advisors, args.think), ('explore', 'big,small', False))
        self.assertFalse(parser().parse_args(['run', 'topic', '--research-only']).build)
        self.assertEqual(parser().parse_args(['run', 't', '--hypothesis', 'a', '--hypothesis', 'b']).hypotheses, ['a', 'b'])


class EnvFileTests(unittest.TestCase):
    def test_env_file_never_overrides_and_skips_empty_values(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / '.env'
            path.write_text('# comment\nexport AGEN1_T_A="quoted value"\nAGEN1_T_B=plain # trailing comment\nAGEN1_T_C=\nAGEN1_T_D=from-file\nnot a line\n')
            with patch.dict(os.environ, {'AGEN1_T_D': 'from-shell'}):
                loaded = load_env_file(path)
                self.assertEqual(sorted(loaded), ['AGEN1_T_A', 'AGEN1_T_B'])
                self.assertEqual((os.environ['AGEN1_T_A'], os.environ['AGEN1_T_B'], os.environ['AGEN1_T_D']), ('quoted value', 'plain', 'from-shell'))
                self.assertNotIn('AGEN1_T_C', os.environ)
            for key in ('AGEN1_T_A', 'AGEN1_T_B'):
                os.environ.pop(key, None)
        self.assertEqual(load_env_file('/nonexistent/.env'), [])


class BenchmarkTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run_dir = Path(self.temp.name)
        self.project = self.run_dir / 'project'
        self.project.mkdir()

    def manifest(self, *benchmarks):
        (self.project / 'benchmarks.json').write_text(json.dumps({'benchmarks': list(benchmarks)}))

    def test_manifest_validation_explains_the_format(self):
        self.assertEqual(load_manifest(self.project), [])
        for bad, message in (('not json', 'not valid JSON'), ('{"benchmarks": []}', 'non-empty'),
                             ('{"benchmarks": [{"name": "a b", "command": "x"}]}', 'name must'),
                             ('{"benchmarks": [{"name": "a", "command": ""}]}', 'command must'),
                             ('{"benchmarks": [{"name": "a", "command": "x", "goal": "up"}]}', 'goal must'),
                             ('{"benchmarks": [{"name": "a", "command": "x"}, {"name": "a", "command": "y"}]}', 'duplicate')):
            with self.subTest(bad=bad):
                (self.project / 'benchmarks.json').write_text(bad)
                with self.assertRaisesRegex(ValueError, message):
                    load_manifest(self.project)

    def test_metrics_come_from_the_last_json_line_or_name_value_lines(self):
        self.assertEqual(parse_metrics('noise\n{"acc": 0.5}\n{"acc": 0.9, "note": "x", "flag": true}\n'), {'acc': .9})
        self.assertEqual(parse_metrics('epoch 1\naccuracy=0.75\nMETRIC latency_ms: 12\n'), {'accuracy': .75, 'latency_ms': 12})
        self.assertEqual(parse_metrics('nothing here'), {})

    def test_python_dict_output_is_accepted_and_missing_metrics_explained(self):
        self.assertEqual(parse_metrics("{'avg_error': 8.5e-05, 'rows': [{'k': 1}]}"), {'avg_error': 8.5e-05})

    async def test_no_metric_results_say_what_was_printed(self):
        self.manifest({'name': 'fpr', 'command': 'echo \'{"underutilized_fpr": 0.0}\'', 'metric': 'fpr'})
        result = (await Benchmarks(self.run_dir, self.project).run('builder'))['results'][0]
        self.assertEqual(result['status'], 'no_metric')
        self.assertIn("printed ['underutilized_fpr'] but not 'fpr'", result['hint'])
        self.assertIn(result['hint'], (self.run_dir / 'BENCHMARKS.md').read_text())

    def test_statuses(self):
        bench = {'metric': 'acc', 'goal': 'max', 'target': .8}
        ok = {'timed_out': False, 'exit_code': 0}
        self.assertEqual(judge(bench, ok, {'acc': .9}), ('pass', .9))
        self.assertEqual(judge(bench, ok, {'acc': .5}), ('below_target', .5))
        self.assertEqual(judge(bench, ok, {}), ('no_metric', None))
        self.assertEqual(judge(bench, {'timed_out': False, 'exit_code': 1}, {'acc': .9}), ('fail', None))
        self.assertEqual(judge(bench, {'timed_out': True, 'exit_code': None}, {}), ('timeout', None))
        self.assertEqual(judge({**bench, 'goal': 'min', 'target': 10}, ok, {'acc': 12}), ('below_target', 12))
        self.assertEqual(judge({'metric': None, 'goal': 'max', 'target': None}, ok, {}), ('pass', None))

    async def test_runs_are_recorded_and_snapshots_leave_the_project_untouched(self):
        (self.project / '.venv' / 'bin').mkdir(parents=True)
        tool = self.project / '.venv' / 'bin' / 'agen1-test-tool'
        tool.write_text('#!/bin/sh\necho \'{"score": 3}\'\n')
        tool.chmod(0o755)
        self.manifest({'name': 'score', 'command': 'agen1-test-tool && touch made-by-benchmark', 'metric': 'score', 'target': 2, 'hypothesis': 'H1'},
                      {'name': 'latency', 'command': 'echo latency_ms=40', 'metric': 'latency_ms', 'goal': 'min', 'target': 50},
                      {'name': 'slow', 'command': 'sleep 5', 'timeout': 1})
        benchmarks = Benchmarks(self.run_dir, self.project)
        run = await benchmarks.run('user', use_snapshot=True)
        self.assertEqual([(r['name'], r['status'], r['value']) for r in run['results']],
                         [('score', 'pass', 3), ('latency', 'pass', 40), ('slow', 'timeout', None)])
        self.assertFalse((self.project / 'made-by-benchmark').exists())
        await benchmarks.run('builder', names=['score'])
        self.assertTrue((self.project / 'made-by-benchmark').exists())
        rows = {row['name']: row for row in standings([json.loads(l) for l in (self.run_dir / 'benchmarks' / 'history.jsonl').read_text().splitlines()])}
        self.assertEqual(rows['score']['runs'], 2)
        board = (self.run_dir / 'BENCHMARKS.md').read_text()
        self.assertIn('| score (H1) | pass | 3 |', board)
        self.assertIn('slow: timeout', board)
        with self.assertRaisesRegex(ValueError, 'Unknown benchmarks'):
            await benchmarks.run('user', names=['missing'])

    def test_best_follows_the_goal(self):
        records = [{'name': 'lat', 'status': 'pass', 'value': v, 'goal': 'min', 'time': 't', 'trigger': 'auto'} for v in (30, 10, 20)]
        self.assertEqual(standings(records)[0]['best'], 10)
        self.assertIn('30 → 10 → 20', render(records))

    def test_snapshot_links_environments_and_large_files(self):
        (self.project / 'pkg').mkdir()
        (self.project / 'pkg' / 'mod.py').write_text('x = 1')
        (self.project / '.venv').mkdir()
        (self.project / '.git').mkdir()
        big = self.project / 'weights.bin'
        with big.open('wb') as f:
            f.truncate(6_000_000)
        target = self.run_dir / 'snap'
        snapshot(self.project, target)
        self.assertTrue((target / 'pkg' / 'mod.py').is_file() and not (target / 'pkg' / 'mod.py').is_symlink())
        self.assertTrue((target / '.venv').is_symlink())
        self.assertTrue((target / 'weights.bin').is_symlink())
        self.assertFalse((target / '.git').exists())


class ProcessTests(unittest.IsolatedAsyncioTestCase):
    async def test_long_output_keeps_its_start_and_end(self):
        with tempfile.TemporaryDirectory() as folder:
            result = await run_command('seq 1 20000; echo FINAL-LINE; exit 3', folder, 10, limit=2000, head=500)
        self.assertEqual(result['exit_code'], 3)
        self.assertTrue(result['output'].startswith('1\n2\n'))
        self.assertIn('bytes of output omitted', result['output'])
        self.assertTrue(result['output'].rstrip().endswith('FINAL-LINE'))

    async def test_timeouts_are_reported_not_raised(self):
        with tempfile.TemporaryDirectory() as folder:
            started = time.monotonic()
            result = await run_command('echo begun; sleep 30 & sleep 30', folder, .5)
        self.assertTrue(result['timed_out'])
        self.assertIsNone(result['exit_code'])
        self.assertIn('begun', result['output'])
        self.assertLess(time.monotonic() - started, 5)

    async def test_background_processes(self):
        with tempfile.TemporaryDirectory() as folder:
            processes = Processes(folder, lambda: command_env(folder))
            started = await processes.start('trainer', 'echo epoch-1; sleep 30')
            self.assertEqual(started['log'], '.agen1/logs/trainer.log')
            with self.assertRaisesRegex(ValueError, 'already running'):
                await processes.start('trainer', 'true')
            with self.assertRaises(ValueError):
                await processes.start('bad name', 'true')
            for _ in range(50):
                if 'epoch-1' in processes.status('trainer')['log_tail']:
                    break
                await asyncio.sleep(.05)
            self.assertTrue(processes.status('trainer')['running'])
            self.assertIn('epoch-1', processes.status('trainer')['log_tail'])
            stopped = await processes.stop('trainer')
            self.assertFalse(processes.status('trainer')['running'])
            self.assertIsNotNone(stopped['exit_code'])
            await processes.start('quick', 'exit 7')
            await asyncio.sleep(.3)
            await processes.stop_all()
            self.assertEqual(processes.status('quick')['exit_code'], 7)


class BuildToolTests(Fixture):
    async def asyncSetUp(self):
        self.engine_ = self.engine(DemoBuilder())
        # As during the build phase, so tool timeouts are bounded by build time rather than the (zero) research share.
        self.engine_.phase_deadline = self.engine_.build_deadline
        self.tools = BuildTools(self.engine_)
        self.tools.hypotheses = normalize_hypotheses([{'statement': 'Faster', 'metric': 'speed up!', 'citations': ['Snope']}], [], self.store.state['sources'].keys(), 3)

    async def test_files_stay_in_the_project_and_writes_report_changes(self):
        with self.assertRaises(PermissionError):
            await self.tools.execute('builder', 'write_file', {'path': '../escape.txt', 'content': 'x'})
        (self.tools.project / 'link').symlink_to(self.directory)
        with self.assertRaises(PermissionError):
            await self.tools.execute('builder', 'read_file', {'path': 'link/state.json'})
        first = await self.tools.execute('builder', 'write_file', {'path': 'src/app.py', 'content': 'print(1)\nprint(2)\n'})
        again = await self.tools.execute('builder', 'write_file', {'path': 'src/app.py', 'content': 'print(1)\nprint(2)\n'})
        self.assertEqual((first['changed'], again['changed'], again['progress']), (True, False, False))
        with self.assertRaisesRegex(ValueError, 'not found'):
            await self.tools.execute('builder', 'edit_file', {'path': 'src/app.py', 'old': 'print(3)', 'new': 'x'})
        with self.assertRaisesRegex(ValueError, 'appears 2 times'):
            await self.tools.execute('builder', 'edit_file', {'path': 'src/app.py', 'old': 'print(', 'new': 'x'})
        await self.tools.execute('builder', 'edit_file', {'path': 'src/app.py', 'old': 'print(2)', 'new': 'print(3)'})
        self.assertEqual((self.tools.project / 'src' / 'app.py').read_text(), 'print(1)\nprint(3)\n')
        listing = await self.tools.execute('builder', 'list_files', {})
        self.assertTrue(any(f.startswith('src/app.py') for f in listing['files']))
        with self.assertRaisesRegex(ValueError, 'Unknown tool'):
            await self.tools.execute('builder', 'format_disk', {})

    async def test_shell_uses_the_project_virtualenv_and_reports_failures(self):
        tool = self.tools.project / '.venv' / 'bin' / 'only-in-venv'
        tool.parent.mkdir(parents=True)
        tool.write_text('#!/bin/sh\necho "venv tool ran in $(pwd)"\n')
        tool.chmod(0o755)
        result = await self.tools.execute('builder', 'shell', {'command': 'only-in-venv && echo $AGEN1_MODEL'})
        self.assertEqual(result['exit_code'], 0)
        self.assertIn(f'venv tool ran in {self.tools.project}', result['output'])
        self.assertIn(self.config.model, result['output'])
        failed = await self.tools.execute('builder', 'shell', {'command': 'echo oops >&2; exit 2'})
        self.assertEqual((failed['exit_code'], failed['progress']), (2, False))
        self.assertIn('oops', failed['output'])
        slow = await self.tools.execute('builder', 'shell', {'command': 'sleep 5', 'timeout': .3})
        self.assertTrue(slow['timed_out'])
        self.assertIn('start_process', slow['message'])

    async def test_figures_and_tables_are_registered_for_the_paper(self):
        project = self.tools.project
        (project / 'figures').mkdir()
        (project / 'figures' / 'sweep.png').write_bytes(b'\x89PNG first')
        (project / 'results').mkdir()
        (project / 'results' / 'summary.csv').write_text('method,context,mean,ci95\nbaseline,4096,0.61234567,0.02\nours,4096,0.7,0.0199\n')
        caption = 'Retrieval accuracy against context length, method versus baseline; n = 5 seeds; error bars are 95% CIs.'
        for args, error in (({'path': 'results/summary.csv', 'caption': caption}, 'image file'),
                            ({'path': 'figures/missing.png', 'caption': caption}, 'does not exist'),
                            ({'path': 'figures/sweep.png', 'caption': 'A plot'}, 'caption must say'),
                            ({'path': 'figures/sweep.png', 'caption': caption, 'hypothesis': 'H7'}, 'hypothesis must be one of')):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                await self.tools.execute('builder', 'add_figure', args)
        figure = await self.tools.execute('builder', 'add_figure', {'path': 'figures/sweep.png', 'caption': caption, 'hypothesis': 'h1'})
        self.assertEqual(figure['registered'], 'figure-1')
        self.assertEqual((self.directory / figure['file']).read_bytes(), b'\x89PNG first')
        table = await self.tools.execute('builder', 'add_table', {'path': 'results/summary.csv', 'caption': 'Mean accuracy per method at 4,096 tokens over 5 seeds.'})
        self.assertIn('| baseline | 4096 | 0.6123 | 0.02 |', table['preview'])
        # Re-registering updates the entry; a later plot reaches the paper without registering again.
        await self.tools.execute('builder', 'add_figure', {'path': 'figures/sweep.png', 'caption': caption + ' Updated.'})
        (project / 'figures' / 'sweep.png').write_bytes(b'\x89PNG second')
        self.tools.refresh_artifacts()
        saved = json.loads((self.directory / 'figures.json').read_text())
        self.assertEqual([(a['id'], a['hypothesis']) for a in saved], [('figure-1', ''), ('table-1', '')])
        self.assertTrue(saved[0]['caption'].endswith('Updated.'))
        self.assertEqual((self.directory / 'figures' / 'figure-1.png').read_bytes(), b'\x89PNG second')

    async def test_results_need_a_known_hypothesis_verdict_and_summary(self):
        self.assertEqual(self.tools.hypotheses[0]['metric'], 'speed_up_')
        self.assertEqual(self.tools.hypotheses[0]['citations'], [])
        for args, message in (({'hypothesis': 'H9', 'verdict': 'supported', 'summary': 'x' * 30}, 'one of H1'),
                              ({'hypothesis': 'H1', 'verdict': 'probably', 'summary': 'x' * 30}, 'verdict'),
                              ({'hypothesis': 'H1', 'verdict': 'supported', 'summary': 'short'}, 'summary'),
                              ({'hypothesis': 'H1', 'verdict': 'supported', 'summary': 'x' * 30, 'metrics': [1]}, 'metrics')):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, message):
                await self.tools.execute('builder', 'record_result', args)
        # The numbers come from what the experiment wrote, not from the engineer.
        (self.tools.project / 'results').mkdir()
        (self.tools.project / 'results' / 'run.json').write_text('{"speedup": 0.9}')
        recorded = await self.tools.execute('builder', 'record_result', {'hypothesis': 'h1', 'verdict': 'Refuted',
            'summary': 'Ran 100 trials against a linear baseline on synthetic data.', 'metrics': {'speedup': .9, 'note': 'n'}})
        self.assertEqual(recorded['untested'], [])
        saved = json.loads((self.directory / 'results.json').read_text())
        self.assertEqual((saved[0]['hypothesis'], saved[0]['verdict'], saved[0]['metrics']), ('H1', 'refuted', {'speedup': .9, 'note': 'n'}))

    def test_loops_need_repeats_with_nothing_new_in_between(self):
        self.assertTrue(looping(['A', 'A', 'A']))
        self.assertTrue(looping(['A', 'B', 'A', 'B', 'A']))
        self.assertTrue(looping(['A', 'X', 'Y', 'A', 'A', 'A']))
        self.assertFalse(looping(['sleep', 'poll1', 'sleep', 'poll2', 'sleep']))
        self.assertFalse(looping(['A', 'A', 'B']))

    def test_user_hypotheses_are_kept_verbatim(self):
        known = {'S1'}
        result = normalize_hypotheses([{'statement': 'rewritten', 'experiment': 'run it', 'citations': ['S1', 'S2'], 'goal': 'min', 'target': 3}],
                                      ['My exact claim', 'Second claim'], known, 1)
        self.assertEqual([(h['id'], h['statement'], h['origin']) for h in result], [('H1', 'My exact claim', 'user'), ('H2', 'Second claim', 'user')])
        self.assertEqual((result[0]['citations'], result[0]['goal'], result[0]['target'], result[1]['metric']), (['S1'], 'min', 3, 'score'))
        self.assertEqual(normalize_hypotheses('junk', [], known, 3), [])
        self.assertEqual(len(normalize_hypotheses([{'statement': f's{i}'} for i in range(5)], [], known, 2)), 2)


class BuildPhaseTests(Fixture):
    async def test_demo_pipeline_from_hypothesis_to_measured_result_and_paper(self):
        engine = self.engine(DemoBuilder())
        summary = await engine.run()
        self.assertFalse((self.directory / 'plan.json').exists(), 'research time 0% skips research')
        hypotheses = json.loads((self.directory / 'hypotheses.json').read_text())['hypotheses']
        self.assertEqual((hypotheses[0]['id'], hypotheses[0]['citations']), ('H1', [self.sid]))
        results = json.loads((self.directory / 'results.json').read_text())
        self.assertEqual(results[0]['verdict'], 'supported')
        self.assertGreaterEqual(results[0]['metrics']['speedup'], 2)
        self.assertEqual(summary['build']['results'], {'H1': 'supported'})
        triggers = [json.loads(l)['trigger'] for l in (self.directory / 'benchmarks' / 'history.jsonl').read_text().splitlines()]
        self.assertEqual(triggers, ['builder', 'final'])
        self.assertIn('speedup (H1)', (self.directory / 'BENCHMARKS.md').read_text())
        paper = (self.directory / 'paper.md').read_text()
        self.assertIn('Results (synthetic demo)', paper)
        self.assertTrue(summary['model_synthesis'])
        status = json.loads((self.directory / 'status.json').read_text())
        self.assertEqual(status['phase'], 'complete')
        self.assertEqual((self.directory / 'project' / 'system.py').read_text(), SYSTEM)
        if GIT:
            log = subprocess.run(['git', '-C', str(self.directory / 'project'), 'log', '--format=%s'], capture_output=True, text=True).stdout
            self.assertIn('final state of the build phase', log)
        fallback = engine.fallback_paper()
        self.assertIn('## Hypotheses', fallback)
        finished, _ = engine.finish_paper(fallback, *engine.paper_artifacts()[1:])
        colons, _ = engine.finish_paper('# T\n\n## Abstract:\nShort.\n\n## I. Introduction: \nWhy: because.', *engine.paper_artifacts()[1:])
        self.assertIn('## Abstract\nShort.\n\n## I. Introduction\nWhy: because.', colons)
        self.assertIn('| speedup | H1 | pass |', finished)
        # A paper: numbered citations, IEEE references, figures and tables in place, an appendix, and HTML.
        self.assertNotRegex(paper.split('## References')[0], r'\[S[0-9a-f]{10}\]')
        self.assertRegex(paper, r'\[1\] .*Accessed: .*\[Online\]\. Available: https://')
        self.assertIn('![Fig. 1. Benchmark speedup for H1 over 2 runs', paper)
        self.assertLess(paper.index('Fig. 1 shows'), paper.index('![Fig. 1.'), 'the figure goes where the writer put its marker')
        self.assertIn('**Table I.** *DEMO: the time of each search for the same queries', paper)
        self.assertIn('**Table II.** *Benchmark results measured by the engine', paper)
        self.assertNotIn('[[F1]]', paper)
        self.assertIn('## Appendix A. Verification record', paper)
        self.assertIn('**Automated draft, not peer reviewed.**', paper)
        self.assertIn('`python3 bench/speed.py`', paper)
        svg = (self.directory / 'figures' / 'benchmark-speedup.svg').read_text()
        self.assertIn('target 2', svg)
        html = (self.directory / 'paper.html').read_text()
        self.assertIn('<img src="data:image/svg+xml;base64,', html)
        self.assertIn('<div class="references">', html)
        self.assertNotIn('<!--', html)
        # The writer's cited claims were fact-checked against their sources, and the paper says so.
        verification = json.loads((self.directory / 'verification.json').read_text())
        self.assertGreater(verification['checked'], 0)
        self.assertIn('- **Claim check:** an automated fact-checker compared', paper)
        self.assertTrue((self.directory / 'project' / 'paperfigs.py').is_file(), 'every build gets the figure toolkit')
        # The criteria were registered before the results, the result was checked against them, and the
        # benchmarks were reproduced in a clean copy of the committed code.
        self.assertEqual(json.loads((self.directory / 'preregistration.json').read_text())['benchmarks']['speedup']['target'], 2)
        self.assertEqual(results[0]['check']['met'], True)
        reproduction = json.loads((self.directory / 'reproduction.json').read_text())
        self.assertEqual(reproduction['benchmarks'][0]['verdict'], 'reproduced')
        for line in ('- **Pre-registration:** 1 hypothesis was registered', '- **Re-run check:** 1 of 1 benchmarks reproduced', '| registered criteria met |'):
            self.assertIn(line, paper)

    async def test_unused_research_time_rolls_over_to_building(self):
        # 40% of 80s is 32s of research, leaving a 32s build share; research finishes in seconds,
        # so the build phase starts early with far more than its share.
        engine = self.engine(DemoBuilder(), seconds=80, research_time='40%')
        await engine.run()
        phase = next(e for e in self.events('phase') if e['summary'].startswith('Build phase:'))
        self.assertGreater(int(phase['summary'].split(': ')[1].split('s')[0]), 40)
        self.assertTrue((self.directory / 'plan.json').exists())
        self.assertTrue((self.directory / 'results.json').exists())

    async def test_a_failed_task_is_reported_and_the_next_engineer_starts_fresh(self):
        actions = [{'tool': 'write_file', 'args': {'path': 'notes.txt', 'content': 'kept'}}] + [{'tool': 'shell', 'args': {'command': 'false'}}] * 3 + [
            {'tool': 'list_files', 'args': {}}, {'tool': 'finish', 'args': {'reason': 'recovered'}}]
        http = Scripted(actions)
        summary = await self.engine(http, max_restarts=1).run()
        tasks = json.loads((self.directory / 'tasks.json').read_text())
        self.assertEqual([(t['id'], t['outcome']) for t in tasks], [(1, 'failed'), (2, 'done')])
        self.assertIn('Repeated an identical action', tasks[0]['report'])
        self.assertEqual(tasks[1]['report'], 'recovered')
        self.assertEqual(summary['build']['restarts'], 1)
        self.assertEqual((self.directory / 'project' / 'notes.txt').read_text(), 'kept')
        # The second engineer starts with a fresh conversation that carries the failed task's report.
        second = http.prompts['builder'][4]
        self.assertEqual([m['role'] for m in second], ['system', 'user'])
        self.assertIn('#1 [failed]', second[1]['content'])
        # The lead saw the report too, and the untested hypothesis.
        self.assertIn('#1 [failed]', http.prompts['lead'][1][1]['content'])
        self.assertIn('untested: ["H1"]', http.prompts['lead'][1][1]['content'])

    async def test_failed_tasks_do_not_end_the_build(self):
        # Four tasks in a row fail (the same failing command three times each), then one succeeds.
        http = Scripted([{'tool': 'shell', 'args': {'command': 'false'}}] * 12,
                        lead=[json.dumps({'tasks': [{'title': f'try {i}', 'instructions': 'run it'}]}) for i in range(5)])
        engine = self.engine(http, max_restarts=1)
        engine.pause = AsyncMock()
        summary = await engine.run()
        tasks = json.loads((self.directory / 'tasks.json').read_text())
        self.assertEqual([t['outcome'] for t in tasks[:5]], ['failed'] * 4 + ['done'])
        self.assertNotIn('failed tasks in a row', summary['build']['builder'])
        # Past --max-restarts failures in a row the build backs off before planning again.
        self.assertEqual([call.args[0] for call in engine.pause.await_args_list[:3]], [15, 30, 60])
        self.assertIn('The last 2 tasks failed', http.prompts['lead'][2][1]['content'])
        # A failed task reports what it was doing, so the next plan can differ.
        self.assertIn('Last actions: shell(false) -> exit 1', tasks[0]['report'])

    async def test_cut_off_and_malformed_replies_get_specific_feedback(self):
        content = 'x = 1\n' * 50
        cut_off = {'choices': [{'message': {'content': '{"tool":"write_file","args":{"path":"big.py","content":"' + content[:80]}, 'finish_reason': 'length'}],
                   'usage': {'total_tokens': 50}}

        class Server(Scripted):
            sent, seen = [], []

            async def json(self, url, **kwargs):
                body = kwargs.get('body') or {}
                if url.endswith('/chat/completions') and 'You are an engineer in' in body['messages'][0]['content']:
                    self.sent.append(body['max_tokens'])
                    self.seen.append(body['messages'])
                    if len(self.sent) <= 3:
                        return cut_off
                    if len(self.sent) == 4:
                        return reply('<tool_call>\n<function=write_file>\n<parameter=path>\nbig.py\n</parameter>\n<parameter=content>\n' + content + '</parameter>\n</function>\n</tool_call>')
                return await super().json(url, **kwargs)
        http = Server([{'tool': 'finish', 'args': {'reason': 'written in parts'}}])
        engine = self.engine(http, max_output_tokens=1024, context_limit=200000)
        await engine.run()
        # A cut-off reply is regenerated with more room, then the agent is told why it failed.
        self.assertEqual(http.sent[:3], [1024, 2048, 4096])
        retry = http.seen[3]
        self.assertTrue(all('"content":"x = 1' not in m['content'] for m in retry if m['role'] == 'assistant'), 'the broken reply is not kept')
        self.assertIn('cut off at the output limit', retry[-1]['content'])
        self.assertIn('append_file', retry[-1]['content'])
        # Qwen-style XML tool calls are understood.
        self.assertEqual((self.directory / 'project' / 'big.py').read_text(), content.rstrip('\n'))
        self.assertIn('was cut off', ' '.join(e['summary'] for e in self.events('error')))

    async def test_audit_loop_is_cut_short(self):
        """Iteration 2 of the inkling run: 297 tasks in 48 hours, most of them variants of
        "Audit research brief against success criteria" that changed no code and ran nothing."""
        from agen1.builder import STALE_END, STALE_REDIRECT
        audits = [json.dumps({'tasks': [{'title': f'Audit research brief against success criteria{suffix}',
                                         'instructions': 'grep the research_brief documents for each success criterion and write an audit report'}]})
                  for suffix in ['', ' (v2)', ' again', ', round 4'] * 10]
        write = {'tool': 'write_file', 'args': {'path': 'research_brief/audit.md', 'content': '# Audit\nAll criteria present.'}}
        http = Scripted([write, {'tool': 'finish', 'args': {'reason': 'audited'}}] * 40, lead=audits)
        engine = self.engine(http, seconds=3600)
        engine.pause = AsyncMock()
        summary = await asyncio.wait_for(engine.run(), timeout=60)
        tasks = json.loads((self.directory / 'tasks.json').read_text())
        self.assertEqual(len(tasks), STALE_END, 'documents are not progress')
        self.assertIn('stopped making progress', summary['build']['builder'])
        interventions = ' '.join(e['summary'] for e in self.events('intervention'))
        self.assertIn('Dropped 1 repeated tasks: Audit research brief', interventions)
        self.assertIn(f'{STALE_REDIRECT} tasks in a row without progress', interventions)
        lead_prompts = [m[1]['content'] for m in http.prompts['lead']]
        self.assertTrue(any('repeat earlier ones, so they were not run' in p for p in lead_prompts))
        self.assertTrue(any('Reading, grepping, and auditing documents are not progress' in p for p in lead_prompts))

    async def test_code_changes_and_results_count_as_progress(self):
        from agen1.builder import BuildPhase
        engine = self.engine(Scripted())
        phase = BuildPhase(engine)
        before = phase.progress_mark()
        (phase.tools.project / 'notes.md').write_text('audit')
        self.assertEqual(phase.progress_mark(), before)
        (phase.tools.project / 'sim.py').write_text('x = 1\n')
        after_code = phase.progress_mark()
        self.assertNotEqual(after_code, before)
        (phase.tools.project / 'results').mkdir()
        (phase.tools.project / 'results' / 'trials.csv').write_text('seed,value\n0,1\n')
        self.assertNotEqual(phase.progress_mark(), after_code)

    async def test_an_outcome_that_never_varies_is_flagged(self):
        """Iteration 2 of the inkling run: final_population_size spanned 52-73, so final_pop >= 50 held in
        100% of runs, and fifteen audits missed that it could not vary."""
        from agen1.builder import BuildPhase
        from agen1.integrity import flat_outcomes
        engine = self.engine(Scripted())
        phase = BuildPhase(engine)
        phase.tools.hypotheses[:] = [{'id': 'H1', 'statement': 'Faster food regrowth keeps populations above 50.', 'metric': 'final_pop_ge_50', 'goal': 'max'}]
        results = phase.tools.project / 'results'
        results.mkdir()
        (results / 'sweep.csv').write_text('seed,r,final_pop,final_pop_ge_50,n_agents\n' + ''.join(f'{s},0.004,{52 + s},1,210\n' for s in range(20)))
        self.assertEqual(flat_outcomes(phase.tools.project), [{'file': 'results/sweep.csv', 'column': 'final_pop_ge_50', 'value': '1', 'rows': 20}])
        self.assertIn('final_pop_ge_50 is 1 in all 20 rows', phase.project_view())
        recorded = await phase.tools.record_result('H1', 'inconclusive', 'Ran 20 seeds at r=0.004 against no regrowth.', {'final_pop_ge_50': 1})
        self.assertIn('never varies', recorded['warning'])
        self.assertEqual(phase.tools.results[-1]['flat_outcomes'][0]['column'], 'final_pop_ge_50')

    async def test_polling_a_growing_log_is_not_a_loop(self):
        poll = {'tool': 'process_status', 'args': {'name': 'job'}}
        actions = [{'tool': 'start_process', 'args': {'name': 'job', 'command': 'for i in 1 2 3 4 5 6; do echo tick $i; sleep .15; done'}},
                   {'tool': 'shell', 'args': {'command': 'sleep .2'}}, poll,
                   {'tool': 'shell', 'args': {'command': 'sleep .2'}}, poll,
                   {'tool': 'shell', 'args': {'command': 'sleep .2'}}, poll,
                   {'tool': 'finish', 'args': {'reason': 'watched the job'}}]
        await self.engine(Scripted(actions)).run()
        tasks = json.loads((self.directory / 'tasks.json').read_text())
        self.assertEqual((tasks[0]['outcome'], tasks[0]['report']), ('done', 'watched the job'))

    async def test_ending_the_build_is_refused_while_work_is_left(self):
        done = lambda reason: json.dumps({'tasks': [], 'done': True, 'reason': reason})
        http = Scripted(lead=[done('too early'), done('still early'), done('really'), done('giving up')])
        engine = self.engine(http, seconds=600)
        summary = await engine.run()
        self.assertEqual(summary['build']['builder'], 'giving up')
        self.assertIn('Your previous reply ended the build, but H1 have no recorded result', http.prompts['lead'][1][1]['content'])
        self.assertEqual(sum('Refused to end the build' in e['summary'] for e in self.events('intervention')), 3)
        self.assertIn('- **H1**: not tested in this session.', engine.fallback_paper())

    async def test_benchmarks_come_first_even_when_the_lead_plans_experiments_first(self):
        manifest = json.dumps({'benchmarks': [{'name': 'ok', 'command': 'echo ok=1', 'metric': 'ok'}]})
        plan = json.dumps({'tasks': [{'title': 'Run the H1 experiment', 'hypothesis': 'H1', 'instructions': 'Implement and record it.'}]})
        http = Scripted([{'tool': 'write_file', 'args': {'path': 'benchmarks.json', 'content': manifest}}, {'tool': 'finish', 'args': {'reason': 'benchmarks ready'}},
                         {'tool': 'finish', 'args': {'reason': 'experiment done'}}],
                        lead=[plan, json.dumps({'tasks': [], 'done': True, 'reason': 'enough'})])
        await self.engine(http).run()
        tasks = json.loads((self.directory / 'tasks.json').read_text())
        self.assertEqual([t['title'] for t in tasks], ['Write benchmarks', 'Run the H1 experiment'])
        self.assertTrue(any('running a benchmarks task before' in e['summary'] for e in self.events('intervention')))

    async def test_an_unusable_plan_falls_back_to_benchmarks_first(self):
        http = Scripted([{'tool': 'finish', 'args': {'reason': 'benchmarks written'}}], lead=['no plan', 'still no plan', json.dumps({'tasks': [], 'done': True, 'reason': 'ok'})])
        await self.engine(http).run()
        tasks = json.loads((self.directory / 'tasks.json').read_text())
        self.assertEqual(tasks[0]['title'], 'Write benchmarks')
        self.assertIn('Your task #1: Write benchmarks', http.prompts['builder'][0][1]['content'])

    async def test_benchmarks_rerun_automatically_on_a_snapshot_with_git_checkpoints(self):
        bench = 'import json, pathlib; pathlib.Path("touched").write_text("x"); print(json.dumps({"ok": 1}))'
        actions = [{'tool': 'write_file', 'args': {'path': 'bench.py', 'content': bench}},
                   {'tool': 'write_file', 'args': {'path': 'benchmarks.json', 'content': json.dumps({'benchmarks': [{'name': 'ok', 'command': 'python3 bench.py', 'metric': 'ok'}]})}},
                   {'tool': 'shell', 'args': {'command': 'sleep 1.5'}},
                   lambda messages: {'tool': 'shell', 'args': {'command': 'ls'}},
                   {'tool': 'finish', 'args': {'reason': 'done'}}]
        await self.engine(Scripted(actions), bench_interval=.4).run()
        records = [json.loads(l) for l in (self.directory / 'benchmarks' / 'history.jsonl').read_text().splitlines()]
        auto = [r for r in records if r['trigger'] == 'auto']
        self.assertTrue(auto)
        self.assertEqual(auto[0]['status'], 'measured')
        if GIT:
            log = subprocess.run(['git', '-C', str(self.directory / 'project'), 'log', '--format=%s'], capture_output=True, text=True).stdout
            self.assertIn('benchmarks: ok: measured 1', log)

    async def test_status_stays_live_during_the_build(self):
        seen = []

        def peek(messages):
            seen.append(json.loads((self.directory / 'status.json').read_text()))
            return {'tool': 'finish', 'args': {'reason': 'done'}}
        await self.engine(Scripted([{'tool': 'shell', 'args': {'command': 'sleep .3'}}, peek])).run()
        self.assertEqual(seen[0]['phase'], 'build')
        self.assertEqual(seen[0]['hypotheses'][0]['id'], 'H1')
        # Written while the shell command ran: the builder is mid-step, not yet logged.
        self.assertTrue(seen[0]['builder']['active'])
        self.assertGreaterEqual(seen[0]['builder']['steps'], 1)
        self.assertEqual(json.loads((self.directory / 'status.json').read_text())['phase'], 'complete')

    @unittest.skipUnless(GIT, 'git not installed')
    async def test_checkpoints_never_commit_into_an_enclosing_repository(self):
        parent = Path(self.temp.name)
        subprocess.run(['git', 'init', '-q', str(parent)], check=True)
        subprocess.run(['git', '-C', str(parent), '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '--allow-empty', '-m', 'parent'], check=True)
        engine = self.engine(DemoBuilder())
        phase = BuildPhase(engine)
        await phase.init_git()
        self.assertTrue(phase.git)
        await phase.checkpoint('inside project')
        project = phase.tools.project
        self.assertIn('inside project', subprocess.run(['git', '--git-dir', str(project / '.git'), 'log', '--format=%s'], capture_output=True, text=True).stdout)
        # The agent deletes or breaks the project's repository: nothing may reach the parent.
        (project / 'new.txt').write_text('x')
        shutil.rmtree(project / '.git')
        await phase.checkpoint('after deletion')
        (project / '.git').mkdir()
        (project / '.git' / 'HEAD').write_text('garbage')
        await phase.checkpoint('after corruption')
        parent_log = subprocess.run(['git', '-C', str(parent), 'log', '--format=%s'], capture_output=True, text=True).stdout.split()
        self.assertEqual(parent_log, ['parent'])
        self.assertEqual(subprocess.run(['git', '-C', str(parent), 'diff', '--cached', '--name-only'], capture_output=True, text=True).stdout, '')

    async def test_scientist_failure_falls_back_to_user_hypotheses(self):
        http = Scripted([{'tool': 'finish', 'args': {'reason': 'done'}}], scientist='no json at all')
        await self.engine(http, hypotheses=['Caching halves latency']).run()
        saved = json.loads((self.directory / 'hypotheses.json').read_text())['hypotheses']
        self.assertEqual([(h['id'], h['statement'], h['origin']) for h in saved], [('H1', 'Caching halves latency', 'user')])
        self.assertEqual(len(self.events('recovery')) >= 2, True)

    async def test_build_only_run_without_notes_still_gets_a_model_paper(self):
        summary = await self.engine(DemoBuilder(), notes=False).run()
        self.assertEqual(summary['notes'], 0)
        self.assertTrue(summary['model_synthesis'])
        self.assertEqual(summary['build']['results'], {'H1': 'supported'})

    async def test_stop_during_build_skips_final_benchmarks_and_still_writes(self):
        engine = None

        def stop(messages):
            engine.request_stop()
            return {'tool': 'list_files', 'args': {}}
        engine = self.engine(Scripted([stop]))
        summary = await engine.run()
        self.assertTrue(summary['stopped_by_user'])
        self.assertTrue((self.directory / 'paper.md').exists())
        self.assertFalse(any(e['summary'].startswith('speedup') for e in self.events('final')))


LITELLM_LIMIT = ("HTTP 400 from 172.0.0.1: {\"error\":{\"message\":\"litellm.BadRequestError: OpenAIException - max_tokens=1000000000 cannot be "
                 "greater than max_model_len=max_total_tokens=200000. Please request fewer output tokens.\"}}")


class WriteAgainTests(Fixture):
    async def test_the_paper_is_written_again_from_what_the_run_saved(self):
        await self.engine(DemoBuilder()).run()
        first = json.loads((self.directory / 'summary.json').read_text())
        # As if the model server had gone away at the end: only the list of evidence is left.
        (self.directory / 'paper.md').write_text('# only evidence')
        (self.directory / 'summary.json').write_text(json.dumps({**first, 'model_synthesis': False, 'elapsed_seconds': 5000}))
        http = DemoBuilder()
        summary = await self.engine(http, notes=False, write_only=True, decide=True).run()
        paper = (self.directory / 'paper.md').read_text()
        self.assertIn('Results (synthetic demo)', paper)
        self.assertIn('**Table I.**', paper, 'the measured results are in it')
        self.assertFalse({'planner', 'builder', 'lead', 'scientist'} & http.prompts.keys(), 'nothing is planned or built')
        self.assertFalse([e for e in self.events() if e['agent'].startswith('researcher')], 'nothing is researched')
        self.assertEqual([p.read_text() for p in self.directory.glob('paper.before-*.md')], ['# only evidence'])
        self.assertEqual((summary['model_synthesis'], summary['elapsed_seconds'], summary['build']['results']), (True, 5000, {'H1': 'supported'}))
        self.assertIn('written_again', json.loads((self.directory / 'summary.json').read_text()))

    async def test_a_run_stopped_while_building_still_gets_its_results_into_the_paper(self):
        await self.engine(DemoBuilder()).run()
        (self.directory / 'build.json').unlink()
        summary = await self.engine(DemoBuilder(), notes=False, write_only=True).run()
        self.assertEqual(summary['build']['results'], {'H1': 'supported'})

    def test_the_option_needs_a_run_with_findings(self):
        for argv in (['run', 'topic', '--write-only', '--run-dir', self.temp.name], ['run', '--write-only']):
            with redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main(argv), 1)
            self.assertIn('--write-only needs --run-dir', err.getvalue())


class RecordingTimeTests(Fixture):
    """In two live runs of 12 minutes one task used up the build, and nothing it had measured was recorded."""
    TASK = {'id': 1, 'title': 'Run it', 'instructions': 'Run the experiment', 'hypothesis': 'H1', 'kind': 'experiment', 'done_when': []}

    def phase(self, http, settled=False):
        engine = self.engine(http, seconds=3600)
        engine.phase_deadline = time.monotonic() + 400
        phase = BuildPhase(engine)
        phase.build_seconds = 400
        phase.tools.hypotheses[:] = [{'id': 'H1', 'statement': 'Faster', 'metric': 'speedup', 'goal': 'max', 'target': 2}]
        if settled:
            phase.tools.results.append({'hypothesis': 'H1', 'verdict': 'supported', 'summary': '', 'metrics': {}})
        return engine, phase

    async def test_an_engineer_whose_time_is_up_records_what_was_measured(self):
        seen = []

        def use_up_the_time(messages):
            seen.append(engine.remaining())
            engine.phase_deadline = time.monotonic()
            return {'tool': 'shell', 'args': {'command': 'echo never'}}

        def record(messages):
            seen.append(engine.remaining())
            self.assertIn('H1 has no recorded result', messages[-1]['content'] + messages[-2]['content'])
            return {'tool': 'record_result', 'args': {'hypothesis': 'H1', 'verdict': 'inconclusive', 'summary': 'The sweep was stopped before it finished.'}}

        engine, phase = self.phase(Scripted([use_up_the_time, record]))
        end = engine.phase_deadline
        await phase.run_task(self.TASK)
        self.assertEqual([r['verdict'] for r in phase.tools.results], ['inconclusive'])
        self.assertAlmostEqual(seen[0], 300, delta=5)
        self.assertAlmostEqual(seen[1], 400, delta=5)
        self.assertEqual(engine.phase_deadline, end)

    async def test_the_time_is_given_back_once_everything_is_recorded(self):
        seen = []
        look = lambda action: lambda messages: seen.append(engine.remaining()) or action
        engine, phase = self.phase(Scripted([look({'tool': 'record_result', 'args': {'hypothesis': 'H1', 'verdict': 'inconclusive', 'summary': 'Too little was measured to say.'}}),
                                             look({'tool': 'finish', 'args': {'reason': 'done'}})]))
        report = await phase.run_task(self.TASK)
        self.assertAlmostEqual(seen[0], 300, delta=5)
        self.assertAlmostEqual(seen[1], 400, delta=5)
        self.assertEqual(report['outcome'], 'done')

    async def test_no_time_is_kept_back_once_everything_is_recorded(self):
        seen = []
        engine, phase = self.phase(Scripted([lambda m: seen.append(engine.remaining()) or {'tool': 'finish', 'args': {'reason': 'done'}}]), settled=True)
        await phase.run_task(self.TASK)
        self.assertAlmostEqual(seen[0], 400, delta=5)

    def test_a_short_build_also_gets_a_recording_step(self):
        engine, phase = self.phase(Scripted())
        phase.record_before_the_end()
        self.assertEqual(phase.workplan.steps, [])
        engine.phase_deadline = time.monotonic() + 100
        phase.record_before_the_end()
        self.assertEqual([s['title'] for s in phase.workplan.steps], ['Record what was measured'])


class LastRepairTests(Fixture):
    async def phase(self, seconds, issues):
        engine = self.engine(DemoBuilder(), seconds=seconds)
        engine.phase_deadline = engine.build_deadline
        phase = BuildPhase(engine)
        phase.build_seconds = seconds * .1
        phase.code_review = {'issues': issues, 'files': []}
        phase.tasks = []

        async def run_task(task):
            phase.tasks.append((task, engine.remaining()))
            (phase.tools.project / 'fixed.py').write_text('x = 1\n')
        phase.run_task = run_task
        return engine, phase

    MAJOR = [{'severity': 'major', 'file': 'a.py', 'line': 'p = ttest(a, b)', 'problem': 'The p-value treats repeats as samples.', 'fix': 'Pair by seed.', 'hypothesis': 'H1'}]

    async def test_time_left_after_the_last_checks_goes_to_what_they_found(self):
        engine, phase = await self.phase(600, self.MAJOR)
        self.assertTrue(await phase.last_repair(engine.build_deadline))
        (task, left), = phase.tasks
        self.assertIn('treats repeats as samples', task['instructions'])
        self.assertLess(left, engine.remaining() - 30, 'time stays for the benchmarks after it')
        self.assertEqual(engine.phase_deadline, engine.build_deadline)

    async def test_a_failed_clean_copy_is_not_forgotten_when_no_time_is_left_to_repeat_it(self):
        """In a live run a benchmark gave 0.010 and then 0.032 against a target of 0.02; after the repair the paper said "not run"."""
        from agen1 import evaluate, integrity
        engine, phase = await self.phase(600, [])
        row = {'name': 'bias', 'original': .01026, 'reproduced': .03174, 'values': [.03174, .01853], 'verdict': 'not reproduced'}
        phase.reproduction = {'seed': '1', 'seeds': ['1', '2'], 'copy': 'the committed code', 'benchmarks': [row], 'reproduced': 0, 'total': 1}
        phase.keep_earlier_reproduction()
        saved = json.loads((engine.config.run_dir / 'reproduction.json').read_text())
        self.assertTrue(saved['before_repair'])
        text = integrity.reproduction_text(saved)
        self.assertIn('0 of 1 benchmarks reproduced', text)
        self.assertIn('the repaired code was not run again', text)

        def check():
            return next(passed for name, passed, _ in evaluate.health(engine.config.run_dir) if name == 'benchmarks reproduce in a clean copy')
        for name, text in (('paper.md', '# Paper\n'), ('build.json', '{"results": []}'), ('hypotheses.json', '{"hypotheses": [{"id": "H1", "statement": "Unbiased"}]}')):
            (engine.config.run_dir / name).write_text(text)
        self.assertIs(check(), False)
        # Agreement before the repair says nothing for the repaired code.
        (engine.config.run_dir / 'reproduction.json').write_text(json.dumps({**saved, 'reproduced': 1}))
        self.assertIsNone(check())
        self.assertNotIn('repaired', integrity.reproduction_text({**saved, 'before_repair': False}))

    async def test_no_repair_without_a_problem_or_without_time(self):
        for seconds, issues in ((600, []), (600, [{**self.MAJOR[0], 'severity': 'minor'}]), (60, self.MAJOR)):
            engine, phase = await self.phase(seconds, issues)
            self.assertFalse(await phase.last_repair(engine.build_deadline))
            self.assertEqual(phase.tasks, [])


class ContextWindowTests(Fixture):
    def server(self, models=None, probe_error=None):
        calls = []

        class Server:
            async def json(self, url, **kw):
                calls.append((url, kw.get('body')))
                if url.endswith('/models'):
                    return {'data': models or [{'id': 'llm1'}]}
                if probe_error:
                    raise HTTPError(probe_error)
                return reply('OK')
        return Server(), calls

    def llm(self, http, **overrides):
        config = Config(TOPIC, self.directory, **{'model': 'llm1', 'base_url': 'http://llm.invalid/v1', 'context_limit': 0, **overrides})
        return config, LLM(config, Journal(self.directory, quiet=True), http)

    async def test_window_is_read_from_models_or_from_the_servers_refusal(self):
        http, calls = self.server(models=[{'id': 'other', 'max_model_len': 8000}, {'id': 'llm1', 'max_model_len': 131072}])
        self.assertEqual(await self.llm(http)[1].detect_context_limit(), 131072)
        self.assertEqual(len(calls), 1, 'no probe needed when /models says')
        # LiteLLM in front of vLLM lists no limit, but its refusal of an impossible max_tokens names it.
        http, calls = self.server(probe_error=LITELLM_LIMIT)
        self.assertEqual(await self.llm(http)[1].detect_context_limit(), 200000)
        self.assertEqual(calls[1][1]['max_tokens'], 10 ** 9)
        self.assertFalse(calls[1][1]['stream'])
        # A server that accepts anything (Ollama) gives no answer.
        http, _ = self.server()
        self.assertIsNone(await self.llm(http)[1].detect_context_limit())

    async def test_resolution_prefers_the_user_but_never_exceeds_the_server(self):
        journal = Journal(self.directory, quiet=True)
        for requested, probe, expected in ((0, LITELLM_LIMIT, 200000), (64000, LITELLM_LIMIT, 64000), (500000, LITELLM_LIMIT, 200000),
                                           (0, None, 100000), (32000, None, 32000)):
            with self.subTest(requested=requested, probe=bool(probe)):
                http, _ = self.server(probe_error=probe)
                config, llm = self.llm(http)
                config.context_limit = requested
                await resolve_context_limit(config, llm, journal)
                self.assertEqual((config.context_limit, llm.context_limit), (expected, expected))
        self.assertIn('more than the server allows', ' '.join(e['summary'] for e in self.events('context')))
        http, calls = self.server(probe_error=LITELLM_LIMIT)
        config, llm = self.llm(http, demo=True)
        await resolve_context_limit(config, llm, journal)
        self.assertEqual((config.context_limit, calls), (100000, []), 'the offline demo never probes')

    async def test_token_counts_from_the_server_calibrate_the_estimate(self):
        replies = []

        class Server:
            async def json(self, url, **kw):
                return {**reply('ok'), 'usage': {'total_tokens': 0, 'prompt_tokens': replies.pop(0)}}
        config, llm = self.llm(Server(), context_limit=200000)
        self.assertEqual(llm.context_limit, 200000)
        replies[:] = [10, 2000, 4000]
        await llm.chat('a', [{'role': 'user', 'content': 'x' * 100}])
        self.assertEqual(llm.chars_per_token, 3.0, 'short prompts are not measured')
        await llm.chat('a', [{'role': 'user', 'content': 'x' * 8000}])
        self.assertAlmostEqual(llm.chars_per_token, .95 * 4.0)
        await llm.chat('a', [{'role': 'user', 'content': 'x' * 8000}])
        self.assertAlmostEqual(llm.chars_per_token, .95 * 2.0, msg='the densest recent text sets the estimate')

    async def test_engineers_compact_near_the_limit_too(self):
        big = 'x' * 7000
        actions = [{'tool': 'write_file', 'args': {'path': 'big.txt', 'content': big}}] + [
            {'tool': 'read_file', 'args': {'path': 'big.txt', 'offset': i}} for i in range(6)] + [{'tool': 'finish', 'args': {'reason': 'read it'}}]
        http = Scripted(actions)
        engine = self.engine(http, context_limit=12000)
        await engine.run()
        compactions = [e for e in self.events('compaction') if e['agent'].startswith('engineer')]
        self.assertTrue(compactions)
        self.assertIn('compactor', http.prompts)
        after = [m for m in http.prompts['builder'] if m[1]['content'].startswith('Your task #1')][-1]
        self.assertIn('Demo summary', after[1]['content'])
        self.assertIn('Your task #1', after[1]['content'], 'the task stays in the opening message')
        self.assertLess(LLM.prompt_tokens(engine.llm, after), 12000)


class MemoryTests(Fixture):
    async def test_recall_and_remember_use_mem0_call_shapes(self):
        backend = FakeMem0()
        memory = Memory(backend, user='lab', infer=False)
        self.assertTrue(await memory.remember('Bisect beat linear scan by 90x', 'result', topic='search'))
        self.assertEqual(backend.calls[0][2:], ('lab', {'app': 'agen1', 'kind': 'result', 'topic': 'search'}, False))
        found = await memory.recall('bisect')
        self.assertEqual(found, [{'memory': 'Bisect beat linear scan by 90x', 'kind': 'result', 'topic': 'search', 'score': .9}])
        self.assertEqual(backend.calls[1][3], {'user_id': 'lab'})
        self.assertEqual(await Memory(backend, user='other').recall('bisect'), [])

    async def test_failures_are_never_fatal_and_disable_memory_after_three(self):
        journal = Journal(self.temp.name, quiet=True)
        memory = Memory(FakeMem0(fail=True), journal=journal)
        for _ in range(3):
            self.assertEqual(await memory.recall('x'), [])
        self.assertFalse(memory.enabled)
        self.assertFalse(await memory.remember('x', 'finding'))
        self.assertIn('vector store down', memory.last_error)

    def test_open_degrades_when_mem0_is_missing_or_broken(self):
        journal = Journal(self.temp.name, quiet=True)
        config = Config('t', Path(self.temp.name), memory='auto')
        with patch.object(memory_module, 'open_backend', side_effect=ImportError('no mem0')):
            memory = Memory.open(config, journal)
        self.assertEqual((memory.enabled, memory.description), (False, 'off (mem0 not installed)'))
        config.memory = 'local'
        with patch.object(memory_module, 'open_backend', side_effect=RuntimeError('qdrant locked')):
            self.assertFalse(Memory.open(config, journal).enabled)
        with patch.object(memory_module, 'open_backend', return_value=(FakeMem0(), 'fake')):
            self.assertTrue(Memory.open(config, journal).enabled)
            config.demo = True
            self.assertFalse(Memory.open(config, journal).enabled)

    async def test_each_run_releases_the_local_store_for_the_next(self):
        """The interactive session runs several runs in one process, and a local store's
        folder stays locked while any client has it open."""
        try:
            from qdrant_client import QdrantClient
        except ImportError:
            self.skipTest('qdrant-client is not installed')
        path = str(Path(self.temp.name) / 'qdrant')
        closed = []
        for number in (1, 2):
            backend = FakeMem0()
            backend.vector_store = type('Store', (), {'client': QdrantClient(path=path)})()
            backend.close = lambda number=number: closed.append(number)
            config = Config(TOPIC, Path(self.temp.name) / f'run{number}', demo=True, hours=.01)
            with patch.object(Memory, 'open', return_value=Memory(backend)), patch.object(Engine, 'run', AsyncMock(return_value=0)), \
                    redirect_stdout(io.StringIO()):
                from agen1.cli import run
                self.assertEqual(await run(config), 0)
        self.assertEqual(closed, [1, 2])
        memory = Memory(FakeMem0())
        memory.close()
        memory.close()
        self.assertFalse(memory.enabled)

    def test_missing_mem0_leaves_no_trace(self):
        target = Path(self.temp.name) / 'never-created'
        with patch('agen1.memory.importlib.util.find_spec', return_value=None), self.assertRaises(ImportError):
            memory_module.open_backend('local', 'http://llm/v1', 'm', target)
        self.assertFalse(target.exists())

    def test_local_config_keeps_everything_in_the_memory_directory(self):
        with patch.dict(os.environ, {'AGEN1_MEMORY_EMBEDDER': 'ollama:mxbai-embed-large', 'AGEN1_MEMORY_EMBEDDER_DIMS': '1024'}):
            config = memory_module.mem0_config('http://llm/v1', 'llm1', Path('/m'))
        self.assertEqual(config['embedder'], {'provider': 'ollama', 'config': {'model': 'mxbai-embed-large', 'embedding_dims': 1024, 'ollama_base_url': 'http://127.0.0.1:11434'}})
        self.assertEqual(config['vector_store']['config']['path'], '/m/qdrant')
        self.assertEqual(config['vector_store']['config']['collection_name'], 'agen1_1024')
        self.assertEqual(config['history_db_path'], '/m/history.db')
        self.assertEqual(config['llm']['config']['openai_base_url'], 'http://llm/v1')
        with patch.dict(os.environ, {'AGEN1_MEMORY_EMBEDDER': 'fastembed'}):
            default = memory_module.mem0_config('http://llm/v1', 'llm1', Path('/m'))
        self.assertEqual(default['embedder'], {'provider': 'fastembed', 'config': {'model': 'BAAI/bge-small-en-v1.5'}})
        self.assertEqual(default['vector_store']['config']['embedding_model_dims'], 384)
        with patch.dict(os.environ, {'AGEN1_MEMORY_EMBEDDER': 'ollama:custom'}), self.assertRaisesRegex(ValueError, 'DIMS'):
            memory_module.mem0_config('http://llm/v1', 'llm1', Path('/m'))
        with patch.dict(os.environ, {'AGEN1_MEMORY_EMBEDDER': 'word2vec'}), self.assertRaisesRegex(ValueError, 'provider'):
            memory_module.mem0_config('http://llm/v1', 'llm1', Path('/m'))

    async def test_runs_recall_earlier_lessons_and_store_their_own(self):
        backend = FakeMem0()
        backend.items.append({'memory': 'Earlier run: linear scans were the bottleneck', 'user_id': 'agen1', 'metadata': {'kind': 'lesson'}})
        http = DemoBuilder()
        engine = self.engine(http, seconds=80, research_time='40%', memory=Memory(backend, journal=None))
        engine.memory.journal = engine.journal
        await engine.run()
        self.assertIn('linear scans were the bottleneck', http.prompts['planner'][0][1]['content'])
        self.assertIn('recall(query: str)', http.prompts['researcher'][0][0]['content'])
        self.assertIn('linear scans were the bottleneck', http.prompts['scientist'][0][1]['content'])
        kinds = [call[3]['kind'] for call in backend.calls if call[0] == 'add']
        self.assertIn('finding', kinds)
        self.assertIn('hypothesis', kinds)
        self.assertIn('result', kinds)
        self.assertEqual(kinds[-1], 'lesson')
        recalled = await engine.tools.execute('researcher-1', 'recall', {'query': 'bottleneck'})
        self.assertTrue(recalled['memories'])

    async def test_recall_tool_is_hidden_and_refused_when_memory_is_off(self):
        http = DemoBuilder()
        engine = self.engine(http, seconds=80, research_time='40%')
        await engine.run()
        self.assertNotIn('recall(query: str)', http.prompts['researcher'][0][0]['content'])
        with self.assertRaisesRegex(ValueError, 'memory is off'):
            await engine.tools.execute('researcher-1', 'recall', {'query': 'x'})


class CommandTests(Fixture):
    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), patch.dict(os.environ, {'AGEN1_ENV_FILE': '/nonexistent'}):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    async def test_bench_status_and_memory_commands(self):
        await self.engine(DemoBuilder()).run()
        code, out, _ = await asyncio.to_thread(self.cli, 'bench', str(self.directory))
        self.assertEqual(code, 0)
        self.assertIn('speedup', out)
        self.assertIn('pass', out)
        code, out, _ = await asyncio.to_thread(self.cli, 'bench', str(self.directory), '--list')
        self.assertIn('python3 bench/speed.py', out)
        (self.directory / 'project' / 'benchmarks.json').write_text(json.dumps({'benchmarks': [{'name': 'broken', 'command': 'exit 1'}]}))
        code, out, _ = await asyncio.to_thread(self.cli, 'bench', str(self.directory))
        self.assertEqual(code, 4)
        self.assertIn('fail', out)
        code, out, _ = await asyncio.to_thread(self.cli, 'status', str(self.directory))
        self.assertEqual(code, 0)
        for text in ('Phase: complete', 'H1 [supported]', 'speedup', 'broken', 'Recent activity'):
            self.assertIn(text, out)
        code, _, err = await asyncio.to_thread(self.cli, 'bench', str(self.directory / 'missing'))
        self.assertEqual(code, 1)
        with patch('agen1.cli.open_backend', side_effect=ImportError):
            code, _, err = await asyncio.to_thread(self.cli, 'memory', 'search', 'anything')
        self.assertEqual(code, 1)
        self.assertIn("agen1[all]", err)
        with patch('agen1.cli.open_backend', return_value=(FakeMem0(), 'fake store')):
            code, out, _ = await asyncio.to_thread(self.cli, 'memory', 'add', 'Remember: use bisect')
            self.assertEqual(code, 0)

    def test_demo_cli_run_builds_by_default(self):
        code, out, _ = self.cli('run', TOPIC, '--demo', '--seconds', '60', '--research-time', '10%', '--run-dir', str(self.directory))
        self.assertEqual(code, 0)
        self.assertIn('Scoreboard:', out)
        self.assertTrue((self.directory / 'results.json').exists())
        code, out, _ = self.cli('run', TOPIC + ' again', '--demo', '--seconds', '5', '--research-only', '--run-dir', str(self.directory.parent / 'r2'))
        self.assertFalse((self.directory.parent / 'r2' / 'project').exists())


if __name__ == '__main__':
    unittest.main()
