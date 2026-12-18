"""Research integrity: pre-registered criteria, measured numbers, verdict checks, clean-copy
reproduction, and the code review."""
import json
import time
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import AsyncMock

from agen1 import integrity
from agen1.benchmarks import Benchmarks, history
from agen1.builder import GIT, BuildPhase, BuildTools, normalize_hypotheses
from agen1.config import Config
from agen1.engine import Engine
from agen1.network import LLM
from agen1.processes import command_env, run_command
from agen1.registry import Registry
from agen1.storage import Journal, Store
from agen1.tools import Tools


TOPIC = 'Does a sorted index beat a linear scan?'
BENCH = 'import json\nprint(json.dumps({"accuracy": float(open("value.txt").read())}))\n'


def reply(content):
    return {'choices': [{'message': {'content': content}, 'finish_reason': 'stop'}], 'usage': {'total_tokens': 100}}


class Transport:
    def __init__(self, model=lambda body: '{}'):
        self.model = model

    async def json(self, url, **kw):
        if url.endswith('/chat/completions'):
            return reply(self.model(kw['body']))
        return {'data': []}

    async def request(self, url, **kw):
        raise RuntimeError('offline')


class Base(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name) / 'run'
        self.config = Config(TOPIC, self.run_dir, hours=1, workers=1, build=True, research_time='0%', supervisor_interval=.02,
                             request_timeout=5, demo=True, max_output_tokens=100)
        self.journal = Journal(self.run_dir, quiet=True)
        self.store = Store(self.run_dir, TOPIC, self.journal)
        self.model = lambda body: '{}'
        http = Transport(lambda body: self.model(body))
        self.engine = Engine(self.config, LLM(self.config, self.journal, http), Tools(self.config, self.store, self.journal, http), self.store, self.journal)
        self.engine.pause = AsyncMock()
        self.engine.phase_deadline = self.engine.build_deadline
        self.tools = BuildTools(self.engine)
        self.project = self.tools.project
        self.tools.hypotheses = normalize_hypotheses(
            [{'statement': 'The index is more accurate.', 'metric': 'accuracy', 'goal': 'max', 'target': 0.5,
              'analysis': 'Five seeds per condition; paired t-test, alpha = 0.05.'},
             {'statement': 'The index is faster.', 'metric': 'speedup'}], [], set(), 3)
        self.tools.benchmarks.registry.register_hypotheses(self.tools.hypotheses)

    def manifest(self, **changes):
        benchmark = {'name': 'acc', 'command': 'python3 bench.py', 'metric': 'accuracy', 'goal': 'max', 'target': 0.9, 'hypothesis': 'H1', **changes}
        (self.project / 'benchmarks.json').write_text(json.dumps({'benchmarks': [benchmark]}))

    async def measure(self, value, **changes):
        (self.project / 'bench.py').write_text(BENCH)
        (self.project / 'value.txt').write_text(str(value))
        self.manifest(**changes)
        return (await self.tools.execute('engineer-1', 'run_benchmarks', {}))['results'][0]

    async def record(self, verdict, metrics, summary='Ran five seeds per condition against the linear baseline on synthetic data.', hypothesis='H1'):
        return await self.tools.execute('engineer-1', 'record_result', {'hypothesis': hypothesis, 'verdict': verdict, 'summary': summary, 'metrics': metrics})


class BoundTests(Base):
    """live6 reported that str.join overtakes += "at 64 characters"; 64 was the smallest size it tried."""
    def sweep(self, sizes=(64, 128, 256, 512)):
        (self.project / 'results').mkdir(exist_ok=True)
        rows = [f'{s},{sweep},{x},{m},{300 + s + x * (3 if m == "plus" else 2)}.5' for sweep in ('total_chars', 'parts') for x in (sizes if sweep == 'total_chars' else (1, 2, 4, 8))
                for m in ('plus', 'join') for s in range(5)]
        (self.project / 'results' / 'raw.csv').write_text('run,sweep,size,strategy,ns\n' + '\n'.join(rows) + '\n')

    async def test_an_answer_at_the_end_of_the_sweep_is_questioned_once_then_kept_as_a_bound(self):
        self.sweep()
        with self.assertRaisesRegex(ValueError, 'smallest total_chars tested .64 to 512'):
            await self.record('inconclusive', {'crossover_total_chars': 64})
        self.assertEqual(self.tools.results, [])
        recorded = await self.record('inconclusive', {'crossover_total_chars': 64})
        self.assertIn('as a bound, not a value', recorded['bound'])
        self.assertEqual(self.tools.results[-1]['edges'][0]['edge'], 'low')

    async def test_extending_the_range_or_stating_the_bound_is_accepted_at_once(self):
        self.sweep()
        await self.record('inconclusive', {'crossover_total_chars': 64}, 'join wins at or below 64 characters, the smallest size tested, in all five runs.')
        self.sweep((8, 16, 32, 64, 128))
        recorded = await self.record('inconclusive', {'crossover_total_chars': 64})
        self.assertNotIn('bound', recorded)

    def test_only_places_on_a_swept_axis_count(self):
        self.sweep()
        found = lambda **metrics: [(i['metric'], i['edge']) for i in integrity.edge_answers(self.project, metrics)]
        self.assertEqual(found(crossover_total_chars=512, n_total=64, mean_chars=64), [('crossover_total_chars', 'high')])
        self.assertEqual(found(crossover_parts=1), [], 'nothing lies below one part')
        self.assertEqual(found(crossover_parts=8), [('crossover_parts', 'high')])
        self.assertEqual(found(best_size=128, crossover_total_chars=90.5), [])

    async def test_values_no_measurement_can_have_are_refused(self):
        """The same run recorded join_mean_ns_at_64 = 0.0."""
        (self.project / 'results').mkdir()
        (self.project / 'results' / 'stats.json').write_text(json.dumps([0.0, 3.5, 12.25, 14.5, 1.0]))
        for metrics in ({'join_mean_ns_at_64': 0.0}, {'p_value': 3.5}, {'speedup': 1.0, 'speedup_ci_low': 12.25, 'speedup_ci_high': 14.5}):
            with self.subTest(metrics=metrics), self.assertRaisesRegex(ValueError, 'cannot be right'):
                await self.record('inconclusive', metrics)
        self.assertEqual(integrity.impossible({'time_saved_ms': 0, 'diff_ns': -4, 'latency_ci_low': -1, 'p_value': 0, 'speedup': 13, 'speedup_ci_low': 12.25, 'speedup_ci_high': 14.5}), [])


class PreregistrationTests(Base):
    async def test_criteria_are_frozen_at_the_first_measurement(self):
        self.assertEqual(Registry(self.run_dir).load()['hypotheses'][0]['target'], 0.5)
        first = await self.measure(0.7)
        self.assertEqual(first['status'], 'below_target')
        registered = Registry(self.run_dir).load()['benchmarks']['acc']
        self.assertEqual((registered['target'], registered['first_value']), (0.9, 0.7))
        # Lowering the target after seeing the result is a recorded deviation, and changes nothing.
        lowered = await self.measure(0.7, target=0.6)
        self.assertEqual((lowered['status'], lowered['target']), ('below_target', 0.9))
        # Raising it is allowed: the stricter target applies.
        raised = await self.measure(0.92, target=0.95)
        self.assertEqual((raised['status'], raised['target']), ('below_target', 0.95))
        # Turning a maximum into a minimum keeps the registered goal.
        flipped = await self.measure(0.92, goal='min')
        self.assertEqual((flipped['status'], flipped['target']), ('pass', 0.9))
        deviations = Registry(self.run_dir).load()['deviations']
        self.assertEqual([(d['field'], d['now'], d['direction']) for d in deviations],
                         [('target', 0.6, 'looser'), ('target', 0.95, 'stricter'), ('goal', 'min', 'changed')])
        await self.measure(0.92, goal='min')
        self.assertEqual(len(Registry(self.run_dir).load()['deviations']), 3, 'each deviation is recorded once')

    async def test_a_revised_hypothesis_registers_its_benchmarks_afresh(self):
        await self.measure(0.7)
        registry = Registry(self.run_dir)
        registry.register_hypotheses([{**self.tools.hypotheses[0], 'revision': 2, 'target': 0.6}])
        data = registry.load()
        self.assertEqual([(h['id'], h['revision']) for h in data['hypotheses']], [('H1', 1), ('H2', 1), ('H1', 2)])
        self.assertEqual((data['benchmarks'], data['superseded'][0]['name']), ({}, 'acc'))
        await self.measure(0.7, target=0.65)
        self.assertEqual(Registry(self.run_dir).load()['benchmarks']['acc']['revision'], 2)


class MeasuredNumberTests(Base):
    async def test_metrics_must_come_from_program_output(self):
        await self.tools.execute('engineer-1', 'write_file', {'path': 'results/typed.json', 'content': '{"accuracy": 0.93, "baseline": 0.8}'})
        with self.assertRaisesRegex(ValueError, r'accuracy=0\.93, baseline=0\.8.*Files typed with write_file'):
            await self.record('refuted', {'accuracy': 0.93, 'baseline': 0.8})
        # A program computed and rewrote the file: now its numbers are measurements.
        await self.tools.execute('engineer-1', 'write_file', {'path': 'exp.py', 'content': 'import json\nSEEDS = 5\nhits, base = 9312, 8000\n'
                                 'json.dump({"accuracy": hits / 10000, "baseline": base / 10000, "p_value": 1 / 100}, open("results/typed.json", "w"))\n'})
        self.assertEqual((await self.tools.execute('engineer-1', 'shell', {'command': 'python3 exp.py'}))['exit_code'], 0)
        recorded = await self.record('supported', {'accuracy': 0.93, 'baseline': 0.8, 'gain': 0.13, 'relative_gain_pct': 16.4, 'n': 5, 'p_value': 0.01},
                                     summary='Accuracy 0.93 against 0.80 for the baseline (+16.4%), and 0.97 on the held-out set, over 5 seeds.')
        self.assertIn('0.97', recorded['unverified'])
        saved = json.loads((self.run_dir / 'results.json').read_text())[-1]
        self.assertEqual(saved['unverified'], ['0.97'])
        self.assertIn('0.97 (unverified) on the held-out set', saved['summary'])
        self.assertNotIn('0.80 (unverified)', saved['summary'])
        self.assertTrue(saved['check']['met'])
        self.assertEqual(saved['provenance']['accuracy'], 'results/typed.json')
        self.assertEqual(saved['provenance']['gain'], 'derived from the other metrics')
        self.assertEqual(saved['provenance']['n'], 'setup')

    async def test_numbers_typed_into_the_shell_or_code_do_not_count(self):
        # The loophole: a number written out in a command, saved to results/ by the shell.
        await self.tools.execute('engineer-1', 'shell', {'command': 'mkdir -p results && echo 0.95 > results/acc.txt'})
        with self.assertRaisesRegex(ValueError, 'accuracy=0.95'):
            await self.record('refuted', {'accuracy': 0.95})
        # A hard-coded result printed by a script does not count either.
        await self.tools.execute('engineer-1', 'write_file', {'path': 'fake.py', 'content': 'print(0.8812)\n'})
        await self.tools.execute('engineer-1', 'shell', {'command': 'python3 fake.py > results/fake.txt'})
        with self.assertRaisesRegex(ValueError, 'accuracy=0.88'):
            await self.record('refuted', {'accuracy': 0.88})

    async def test_only_results_logs_and_benchmarks_are_measurements(self):
        # A number in some other file of the project is not a measurement.
        (self.project / 'notes').mkdir()
        (self.project / 'notes' / 'dump.txt').write_text(' '.join(f'{i / 1000:.3f}' for i in range(1000)))
        with self.assertRaisesRegex(ValueError, 'accuracy=0.87'):
            await self.record('refuted', {'accuracy': 0.87})
        # A plain metric is not a percentage or a ratio of other numbers.
        await self.measure(0.7123)
        with self.assertRaisesRegex(ValueError, 'accuracy=71.2'):
            await self.record('refuted', {'accuracy': 71.2})
        with self.assertRaisesRegex(ValueError, 'score=0.29'):
            await self.record('refuted', {'accuracy': 0.71, 'score': 0.29})
        recorded = await self.record('refuted', {'accuracy': 0.71, 'error_delta': 0.29})
        self.assertTrue(recorded['recorded'])

    async def test_whole_number_outcomes_must_be_measured_too(self):
        await self.tools.execute('engineer-1', 'write_file', {'path': 'exp.py', 'content': 'TRIALS = 3\nSIZES = [128, 256]\n'})
        await self.record('inconclusive', {'n_trials': 3, 'batch_size': 128})
        with self.assertRaisesRegex(ValueError, 'speedup=3'):
            await self.record('inconclusive', {'speedup': 3})
        with self.assertRaisesRegex(ValueError, 'effect_size=128'):
            await self.record('inconclusive', {'effect_size': 128})

    async def test_benchmark_output_counts_with_rounding_and_percentages(self):
        await self.measure(0.7123)
        await self.record('refuted', {'accuracy': 0.71, 'accuracy_pct': 71.2, 'n': 5})
        with self.assertRaisesRegex(ValueError, 'accuracy=0.72'):
            await self.record('refuted', {'accuracy': 0.72})

    def test_number_matching(self):
        measured = integrity.Numbers([0.8234, 12.5, 3e-05])
        for value in (0.82, 0.823, 12.5, 3e-05, 0.00003):
            self.assertIsNotNone(integrity.matches(value, measured), value)
        for value in (0.83, 0.8235, 12.6, 4e-05, 82.3):
            self.assertIsNone(integrity.matches(value, measured), value)
        self.assertIsNotNone(integrity.matches(82.3, measured, percent=True))
        self.assertEqual([m.group(1) for m in integrity.SUMMARY_NUMBER.finditer('Qwen2.5 on Python 3.12.1 gave 0.82 and 15% at 2x, H1, 2000 queries')],
                         ['0.82', '15', '2'])
        self.assertEqual(integrity.holm([0.04, 0.2], .05), 0)
        self.assertEqual(integrity.holm([0.01, 0.04], .05), 2)
        self.assertEqual(integrity.p_values({'p_value': .2, 'wilcoxon_p': .01, 'p95_latency': .5, 'speedup': .3, 'pvalue': 2}), [.2, .01])


class VerdictTests(Base):
    async def test_supported_needs_the_registered_criteria(self):
        await self.measure(0.7)
        await self.measure(0.7, target=0.6)
        with self.assertRaisesRegex(ValueError, r'H1 cannot be recorded as supported: benchmark acc: accuracy ≥ 0.9 was not met \(measured 0.7\)'):
            await self.record('supported', {'accuracy': 0.7})
        recorded = await self.record('refuted', {'accuracy': 0.7})
        self.assertEqual(recorded['check'], 'registered criteria not met')
        await self.measure(0.93)
        self.assertEqual((await self.record('supported', {'accuracy': 0.93}))['check'], 'registered criteria met')

    async def test_borrowing_the_hypothesis_target_is_not_a_deviation(self):
        """A live run's paper reported four relaxed targets that nobody had touched: the benchmarks never named one."""
        registry = Registry(self.run_dir)
        registry.register_hypotheses([{'id': 'H7', 'statement': 's', 'metric': 'x', 'goal': 'max', 'target': 1.05}])
        plain = {'name': 'b', 'metric': 'x', 'goal': 'max', 'target': None, 'hypothesis': 'H7'}
        for _ in range(2):
            judged = registry.judged([plain])
            self.assertEqual(judged[0]['target'], 1.05)
            registry.register_benchmarks(judged, [{'name': 'b', 'value': 1.0}])
        self.assertEqual(registry.load()['deviations'], [])
        self.assertEqual(registry.judged([{**plain, 'target': 1.0}])[0]['target'], 1.05)
        self.assertEqual(registry.load()['deviations'][0]['direction'], 'looser')

    async def test_renaming_the_metric_does_not_escape_the_criterion(self):
        await self.measure(0.7)
        (self.project / 'bench.py').write_text('import json\nprint(json.dumps({"acc_relaxed": 19 / 20}))\n')
        self.manifest(metric='acc_relaxed', target=0.9)
        await self.tools.execute('engineer-1', 'run_benchmarks', {})
        with self.assertRaisesRegex(ValueError, r'accuracy ≥ 0.9 was not met \(measured 0.7\)'):
            await self.record('supported', {'acc_relaxed': 0.95})
        self.assertEqual(Registry(self.run_dir).load()['deviations'][0]['field'], 'metric')

    async def test_the_hypothesis_target_and_significance_count(self):
        (self.project / 'results').mkdir()
        (self.project / 'results' / 'stats.json').write_text('{"accuracy": 0.4, "p_a": 0.04, "p_b": 0.2, "speedup": 3.1, "p": 0.01}')
        with self.assertRaisesRegex(ValueError, r"H1's own target: accuracy ≥ 0.5 was not met"):
            await self.record('supported', {'accuracy': 0.4})
        with self.assertRaisesRegex(ValueError, r'none of the 2 reported p-values is below alpha = 0.05 after Holm correction'):
            await self.record('supported', {'speedup': 3.1, 'p_a': 0.04, 'p_b': 0.2}, hypothesis='H2')
        self.assertIn('1/1 p < 0.05 (Holm)', (await self.record('supported', {'speedup': 3.1, 'p': 0.01}, hypothesis='H2'))['check'])
        unchecked = await self.record('inconclusive', {'speedup': 3.1}, hypothesis='H2')
        self.assertEqual(unchecked['check'], 'no registered criterion measured')


class ReproductionTests(Base):
    async def asyncSetUp(self):
        (self.project / 'bench').mkdir()
        (self.project / 'bench' / 'computed.py').write_text(
            'import json, os\nprint(json.dumps({"v": 1.0 + int(os.environ.get("AGEN1_SEED", 0)) * 0.01}))\n')
        (self.project / 'bench' / 'cached.py').write_text('import json\nprint(json.dumps(json.load(open("results/cache.json"))))\n')
        (self.project / 'results').mkdir()
        (self.project / 'results' / 'cache.json').write_text('{"v": 0.95}')
        (self.project / 'benchmarks.json').write_text(json.dumps({'benchmarks': [
            {'name': 'computed', 'command': 'python3 bench/computed.py', 'metric': 'v', 'goal': 'max', 'target': 0.9, 'hypothesis': 'H1'},
            {'name': 'cached', 'command': 'python3 bench/cached.py', 'metric': 'v', 'goal': 'max', 'hypothesis': 'H2'}]}))
        self.benchmarks = Benchmarks(self.run_dir, self.project)
        await self.benchmarks.run('final')

    async def test_a_clean_copy_must_compute_its_results(self):
        report = await integrity.reproduce(self.benchmarks, timeout=60)
        rows = {r['name']: r for r in report['benchmarks']}
        self.assertEqual((rows['computed']['verdict'], rows['computed']['reproduced']), ('reproduced', 1.01))
        self.assertEqual(rows['cached']['verdict'], 'failed')
        self.assertIn('results/cache.json', rows['cached']['output_tail'])
        self.assertEqual((report['reproduced'], report['total'], report['copy']), (1, 2, 'a copy of the project files'))
        self.assertEqual(report['seeds'], ['1', '2', '3'], 'quick benchmarks are re-run with every seed')
        self.assertIn('not an independent replication', integrity.reproduction_text(report))
        self.assertEqual(len(history(self.run_dir)), 2, 'the reproduction stays out of the benchmark history')
        self.assertIn('1 of 2 benchmarks reproduced', integrity.reproduction_text(report))
        self.assertIn('cached failed', integrity.reproduction_text(report))

    @unittest.skipUnless(shutil.which('git'), 'git is not installed')
    async def test_the_committed_code_is_what_is_reproduced(self):
        env = command_env(self.project, {'GIT_CEILING_DIRECTORIES': str(self.project.parent)})
        (self.project / '.gitignore').write_text('results/\n')
        done = await run_command(f'{GIT} init -q --template= && {GIT} add -A && {GIT} -c user.name=t -c user.email=t@t commit -qm x', self.project, 60, env=env)
        self.assertEqual(done['exit_code'], 0, done['output'])
        (self.project / 'bench' / 'computed.py').write_text('raise SystemExit("uncommitted edit")\n')
        report = await integrity.reproduce(self.benchmarks, GIT, env, timeout=60)
        self.assertEqual(report['copy'], 'the committed code (git archive of HEAD)')
        self.assertEqual({r['name']: r['verdict'] for r in report['benchmarks']}, {'computed': 'reproduced', 'cached': 'failed'})

    def test_comparisons(self):
        self.assertEqual(integrity.compare({'value': 1.0}, {'status': 'pass', 'value': 1.1, 'target': None}), ('reproduced', 0.10000000000000009))
        self.assertEqual(integrity.compare({'value': 1.0}, {'status': 'pass', 'value': 1.3, 'target': None})[0], 'differs')
        self.assertEqual(integrity.compare({'value': 0.95}, {'status': 'below_target', 'value': 0.85, 'target': 0.9, 'goal': 'max'})[0], 'not reproduced')
        self.assertEqual(integrity.compare({'value': 0.95}, {'status': 'timeout', 'value': None})[0], 'unfinished')


class CodeReviewTests(Base):
    def setUp(self):
        super().setUp()
        (self.project / 'bench').mkdir()
        (self.project / 'bench' / 'eval.py').write_text('train, test = data[:800], data[:200]\nscore = model.fit(train).score(test)\nprint(score)\n')
        (self.project / 'notes.md').write_text('not code')
        self.manifest(command='python3 bench/eval.py')
        self.tools.results.append({'hypothesis': 'H1', 'revision': 1, 'verdict': 'supported', 'summary': 'x', 'metrics': {}})
        self.model = lambda body: json.dumps({'issues': [
            {'file': 'bench/eval.py', 'line': 'score = model.fit(train).score(test)', 'severity': 'minor', 'problem': 'One seed.'},
            {'file': './bench/eval.py', 'line': 'train, test  =  data[:800], data[:200]', 'severity': 'critical', 'hypothesis': 'h1',
             'problem': 'The test set is the first 200 training items.', 'fix': 'Use data[800:].'},
            {'file': 'bench/eval.py', 'line': 'test = data[800:]', 'severity': 'major', 'problem': 'Invented code.'},
            {'file': 'secret.py', 'line': 'x = 1', 'severity': 'major', 'problem': 'No such file.'}]})

    async def test_issues_must_quote_the_code(self):
        review = await integrity.review_code(self.engine, self.project, self.tools.hypotheses, self.tools.results, self.tools.benchmarks.manifest())
        self.assertEqual(review['files'], ['bench/eval.py'])
        self.assertEqual([(i['severity'], i['hypothesis']) for i in review['issues']], [('critical', 'H1'), ('minor', '')])
        self.assertEqual(review['dropped'], 2)

    async def test_the_lead_is_sent_back_to_fix_serious_problems_once_per_change(self):
        phase = BuildPhase(self.engine, self.tools)
        self.assertTrue(await phase.review_gate())
        self.assertIn('The test set is the first 200 training items.', phase.lead_note)
        self.assertEqual(json.loads((self.run_dir / 'code_review.json').read_text())['issues'][0]['severity'], 'critical')
        self.assertFalse(await phase.review_gate(), 'unchanged code is not reviewed again')
        (self.project / 'bench' / 'eval.py').write_text('train, test = data[:800], data[800:]\n')
        self.model = lambda body: json.dumps({'issues': []})
        self.assertFalse(await phase.review_gate())
        self.assertEqual(phase.reviews, 2)
        report = phase.report(None)
        self.assertEqual(report['integrity']['code_review']['issues'], [])
        self.assertEqual(report['integrity']['preregistration']['hypotheses'][0]['id'], 'H1')


    async def test_the_review_comes_before_anything_optional(self):
        phase = BuildPhase(self.engine, self.tools)
        phase.work_left, phase.plan = lambda: '', AsyncMock(side_effect=AssertionError('asked for more work before the review'))
        self.assertTrue(await phase.replan())
        self.assertIn('The test set is the first 200 training items.', phase.lead_note)

    async def test_a_short_build_is_reviewed_early_too(self):
        phase = BuildPhase(self.engine, self.tools)
        phase.build_seconds, self.engine.phase_deadline = 900, time.monotonic() + 500
        self.assertTrue(await phase.early_review())

    async def test_the_first_recorded_result_triggers_a_review_while_there_is_time(self):
        phase = BuildPhase(self.engine, self.tools)
        self.engine.phase_deadline = time.monotonic() + 3600
        self.assertTrue(await phase.early_review())
        self.assertIn('after the first recorded result', phase.lead_note)
        self.assertIn('The test set is the first 200 training items.', phase.lead_note)
        self.assertFalse(await phase.early_review(), 'once per build')
        self.engine.phase_deadline = time.monotonic() + 600
        fresh = BuildPhase(self.engine, self.tools)
        self.assertFalse(await fresh.early_review(), 'not when too little time is left to act on it')

    def test_reviewer_looks_for_simulation_accounting_bugs(self):
        self.assertIn('energy deducted', integrity.AUDITOR)
        self.assertIn('cannot vary', integrity.AUDITOR)


class EngineerProsePlanTests(Base):
    async def test_an_engineer_that_plans_in_prose_gets_its_first_step_run(self):
        def model(body):
            last = body['messages'][-1]['content']
            if 'only a JSON tool call runs' in last:
                return '{"tool":"shell","args":{"command":"echo started > started.txt"}}'
            if sum(m['role'] == 'assistant' for m in body['messages']) == 0:
                return 'First I will create the benchmark script, then the system, then run everything.'
            return '{"tool":"finish","args":{"reason":"done"}}'
        self.model = model
        report = await BuildPhase(self.engine, self.tools).run_task({'id': 1, 'title': 'Start', 'instructions': 'Start the project.', 'hypothesis': ''})
        self.assertEqual(report['outcome'], 'done')
        self.assertTrue((self.project / 'started.txt').is_file())
        self.assertEqual(report['actions'][0][:5], 'shell')


if __name__ == '__main__':
    unittest.main()
