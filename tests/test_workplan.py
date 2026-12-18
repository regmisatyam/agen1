"""The study strategy, the persistent build plan, waiting for jobs, and the checks that end a step."""
import asyncio
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

from agen1 import bench, criteria, integrity
from agen1.benchmarks import history, load_manifest, stand_in
from agen1.builder import BuildPhase
from agen1.config import Config
from agen1.strategy import (complete_sections, normalize_strategy, paper_structure, question_needs_code, rule_study, share_of, sub_questions)
from agen1.workplan import parse_check, step_checks
from tests.test_build import Fixture, Scripted


def task(title, **fields):
    return {'title': title, 'instructions': f'Do this: {title}', **fields}


def plan(*tasks):
    return json.dumps({'tasks': list(tasks), 'done': False})


DONE = json.dumps({'tasks': [], 'done': True, 'reason': 'finished'})
FINISH = {'tool': 'finish', 'args': {'reason': 'finished the step'}}
MANIFEST = {'tool': 'write_file', 'args': {'path': 'benchmarks.json', 'content': json.dumps({'benchmarks': [{'name': 'ok', 'command': 'echo ok=1', 'metric': 'ok'}]})}}


class StrategyTests(unittest.TestCase):
    def config(self, topic='t', **values):
        return Config(topic, Path('.'), decide=True, **{'build': True, **values})

    def test_the_planner_decides_and_the_user_overrides(self):
        study = {'goal': 'g', 'study_type': 'survey'}
        decided = normalize_strategy({'needs_code': 'no', 'code_reason': 'It is history.', 'needs_figures': False}, study, self.config())
        self.assertEqual((decided['needs_code'], decided['needs_figures'], decided['decided_by']), (False, False, 'agen1'))
        for values, code in ((dict(must_build=True), True), (dict(hypotheses=['Caching helps']), True), (dict(build=False), False)):
            with self.subTest(values=values):
                decided = normalize_strategy({'needs_code': not code}, study, self.config(**values))
                self.assertEqual((decided['needs_code'], decided['decided_by']), (code, 'you'))
        self.assertTrue(normalize_strategy({'needs_code': False}, study, self.config(), has_experiments=True)['needs_code'])

    def test_rules_decide_when_the_planner_does_not(self):
        for question, code in (('Does quantization change the accuracy of small language models?', True),
                               ('How did open access policy change after 2010?', False),
                               ('What do philosophers mean by emergence?', False),
                               ('Is a bloom filter faster than a hash set for membership benchmarks?', True)):
            with self.subTest(question=question):
                self.assertEqual(question_needs_code(question)[0], code)
        self.assertFalse(question_needs_code('Benchmark sorting algorithms', 'survey')[0], 'the study type settles it')

    def test_shares_are_read_in_any_form_and_bounded(self):
        self.assertEqual([share_of(v) for v in (.4, 40, '40%', '0.05', 'most', None, 0)], [.4, .4, .4, .1, None, None, None])

    def test_a_question_becomes_a_study_without_a_model(self):
        self.assertEqual(sub_questions('Background text.\n1. How fast is the cache?\n2) What does it cost to run?'),
                         ['How fast is the cache?', 'What does it cost to run?'])
        study = rule_study('Which cache eviction algorithm has the best hit rate?', ['cache', 'eviction', 'algorithm'], self.config())
        self.assertEqual(study['study_type'], 'empirical')
        self.assertIn('cache eviction algorithm', study['questions'][1]['question'])

    def test_the_paper_keeps_the_parts_honesty_needs(self):
        chosen = [{'heading': 'Options', 'purpose': 'what can be chosen'}, {'heading': 'Recommendation', 'purpose': 'which one'}]
        self.assertEqual([s['heading'] for s in complete_sections(chosen, False)], ['Introduction', 'Options', 'Limitations', 'Recommendation'])
        self.assertEqual([s['heading'] for s in complete_sections(chosen, True)], ['Introduction', 'Options', 'Method', 'Results', 'Limitations', 'Recommendation'])
        opening = [{'heading': 'Question and Summary', 'purpose': 'what was asked and the short answer'}, {'heading': 'Options', 'purpose': 'what can be chosen'}]
        self.assertEqual([s['heading'] for s in complete_sections(opening, False)], ['Question and Summary', 'Options', 'Limitations', 'Conclusion'])
        structure = paper_structure([{'heading': 'How It Was Timed', 'purpose': 'the method'}, {'heading': 'What Was Measured', 'purpose': 'the results'}], True)
        self.assertIn('## II. How It Was Timed: the method; give the hypotheses', structure)
        self.assertIn('## III. What Was Measured: the results; for every hypothesis', structure)
        self.assertNotIn('. Results', structure)


class CheckTests(unittest.TestCase):
    def test_conditions_are_read_in_the_forms_models_write(self):
        for value, expected in (({'file': 'results/a.csv', 'min_rows': 5}, {'file': 'results/a.csv', 'min_rows': 5}),
                                ('file: results/a.csv', {'file': 'results/a.csv'}),
                                ('results/a.csv exists with every trial', {'file': 'results/a.csv'}),
                                ({'file': 'project/results/a.csv'}, {'file': 'results/a.csv'}), ('file: ./results/a.csv', {'file': 'results/a.csv'}),
                                ('H1 has a recorded result', {'result': 'H1'}),
                                ({'type': 'benchmark', 'name': 'acc'}, {'benchmark': 'acc'}),
                                ({'figure': True}, {'figure': True}),
                                ('the code is clean', None), ({'result': 'the main one'}, None), (7, None)):
            with self.subTest(value=value):
                self.assertEqual(parse_check(value), expected)

    def test_a_step_without_conditions_gets_those_of_its_kind(self):
        self.assertEqual(step_checks({'kind': 'experiment', 'hypothesis': 'H1'}, {'H1'}), ([{'result': 'H1'}], False))
        self.assertEqual(step_checks({'kind': 'build', 'done_when': ['H9 has a result']}, {'H1'}), ([], False))


class PlanTests(Fixture):
    def tasks(self):
        return json.loads((self.directory / 'tasks.json').read_text())

    async def test_a_plan_runs_in_order_without_asking_the_lead_again(self):
        write = lambda path: {'tool': 'write_file', 'args': {'path': path, 'content': 'x = 1\n'}}
        http = Scripted([MANIFEST, FINISH, write('a.py'), FINISH, write('b.py'), FINISH],
                        lead=[plan(task('Write the benchmark', id='x', done_when=[{'file': 'benchmarks.json'}]),
                                   task('Second', id='z', depends_on=['y'], done_when=[{'file': 'b.py'}]),
                                   task('First', id='y', done_when=[{'file': 'a.py'}])), DONE, DONE, DONE, DONE])
        await self.engine(http).run()
        self.assertEqual([t['title'] for t in self.tasks()[:3]], ['Write the benchmark', 'First', 'Second'])
        self.assertTrue(all(t['checks'][0]['met'] for t in self.tasks()[:3]))
        self.assertIn('S1 [done] Write the benchmark', http.prompts['lead'][1][1]['content'])
        steps = json.loads((self.directory / 'workplan.json').read_text())['steps']
        self.assertEqual([s['status'] for s in steps[:3]], ['done'] * 3)

    async def test_a_step_done_on_the_way_is_not_run_again(self):
        """In a live run one step registered the figures, and the next, "Figures and table", did it all over."""
        steps = [task('Benchmarks and data', done_when=[{'file': 'benchmarks.json'}]),
                 task('Plot', done_when=[{'file': 'benchmarks.json'}, {'command': 'test -f benchmarks.json'}]),
                 task('Tests', done_when=[{'file': 'benchmarks.json'}, {'command': 'exit 3'}])]
        await self.engine(Scripted([MANIFEST, FINISH, FINISH, FINISH, FINISH], lead=[plan(*steps), DONE, DONE, DONE, DONE]), seconds=600).run()
        self.assertEqual([t['title'] for t in self.tasks()[:2]], ['Benchmarks and data', 'Tests'])
        self.assertEqual(json.loads((self.directory / 'workplan.json').read_text())['steps'][1]['status'], 'done')

    async def test_an_engineer_cannot_finish_a_step_the_engine_sees_unfinished(self):
        http = Scripted([MANIFEST, FINISH, {'tool': 'write_file', 'args': {'path': 'results/r.csv', 'content': 'seed,v\n0,1\n1,2\n'}}, FINISH],
                        lead=[plan(task('Write the benchmark and data', done_when=[{'file': 'results/r.csv', 'min_rows': 2}])), DONE, DONE, DONE, DONE])
        await self.engine(http, seconds=600).run()
        first = self.tasks()[0]
        self.assertEqual((first['outcome'], first['steps']), ('done', 4))
        self.assertIn('results/r.csv does not exist', http.prompts['builder'][2][-1]['content'])

    async def test_a_blocked_engineer_may_finish_and_the_lead_hears_why(self):
        blocked = {'tool': 'finish', 'args': {'reason': 'Blocked: the dataset needs a licence.'}}
        http = Scripted([MANIFEST, blocked], lead=[plan(task('Get the benchmark data', done_when=[{'file': 'data.csv'}])), DONE, DONE, DONE, DONE])
        await self.engine(http, seconds=600).run()
        self.assertEqual(self.tasks()[0]['outcome'], 'incomplete')
        self.assertIn('needs a licence', http.prompts['lead'][1][1]['content'])
        self.assertIn('data.csv does not exist', http.prompts['lead'][1][1]['content'])

    async def test_steps_that_only_look_at_finished_work_are_not_run(self):
        """57 tasks in one session of the December 15 run, about 30 of them a final verification."""
        engine = self.engine(Scripted())
        phase = BuildPhase(engine)
        phase.tools.hypotheses[:] = [{'id': 'H1', 'statement': 's', 'metric': 'm', 'goal': 'max'}]
        (phase.tools.project / 'a.py').write_text('x = 1\n')
        sign_off = {**task('Final verification and sign-off'), 'done_when': [{'command': 'true'}], 'stated': True}
        satisfied = {**task('Write a.py'), 'done_when': [{'file': 'a.py'}], 'stated': True}
        useful = {**task('Final ablation'), 'done_when': [{'file': 'results/ablation.csv'}], 'stated': True}
        self.assertEqual(phase.workplan.worth_running(satisfied, 'H1 has no result'), 'its conditions already hold')
        self.assertEqual(phase.workplan.worth_running(sign_off, ''), 'it only looks at finished work')
        self.assertEqual(phase.workplan.worth_running(useful, ''), '')
        phase.work_left = lambda: ''
        self.assertEqual(phase.worthwhile([sign_off, satisfied, useful]), [useful])
        self.assertIn('would change nothing', self.events('intervention')[-1]['summary'])

    async def test_a_finished_study_is_extended_only_twice(self):
        engine = self.engine(Scripted(lead=[plan(task(f'More work number {n}', done_when=[{'file': f'extra{n}.py'}])) for n in 'abcdef']))
        engine.phase_deadline = time.monotonic() + 600
        phase = BuildPhase(engine)
        phase.work_left = lambda: ''
        phase.review_gate = AsyncMock(return_value=False)
        self.assertEqual([await phase.replan() for _ in range(3)], [True, True, False])
        self.assertIn('Every hypothesis has a recorded result', phase.lead_reason)

    async def test_writing_the_same_file_again_is_not_progress(self):
        phase = BuildPhase(self.engine(Scripted()))
        path = phase.tools.project / 'sim.py'
        path.write_text('x = 1\n')
        mark = phase.progress_mark()
        time.sleep(.01)
        path.write_text('x = 1\n')
        self.assertEqual(phase.progress_mark(), mark)
        # Linux stamps files every few milliseconds, so a quick edit can leave time and size as they were.
        stamp = path.stat().st_mtime_ns
        os.utime(path, ns=(stamp, stamp))
        mark = phase.progress_mark()
        path.write_text('x = 2\n')
        os.utime(path, ns=(stamp, stamp))
        self.assertNotEqual(phase.progress_mark(), mark)

    async def test_an_interrupted_plan_is_continued(self):
        phase = BuildPhase(self.engine(Scripted()))
        phase.workplan.revise([task('One'), task('Two')])
        phase.workplan.steps[0]['status'] = 'running'
        phase.workplan.save()
        later = BuildPhase(phase.engine)
        self.assertTrue(later.workplan.load())
        self.assertEqual(later.workplan.next()['title'], 'One')

    async def test_a_questioned_result_is_open_until_it_is_recorded_again(self):
        phase = BuildPhase(self.engine(Scripted()))
        tools = phase.tools
        tools.hypotheses[:] = [{'id': 'H1', 'statement': 's', 'metric': 'm', 'goal': 'max'}, {'id': 'H2', 'statement': 's', 'metric': 'm', 'goal': 'max'}]
        result = lambda hid: {'hypothesis': hid, 'revision': 1, 'verdict': 'refuted', 'metrics': {}, 'summary': '', 'time': ''}
        tools.results[:] = [result('H1'), result('H2')]
        self.assertEqual(tools.unsettled(), [])
        phase.question_results([{'hypothesis': 'H2', 'severity': 'major'}])
        self.assertEqual(tools.unsettled(), ['H2'])
        self.assertIn('questioned the result of H2', phase.work_left())
        tools.results.append(result('H2'))
        self.assertEqual(tools.unsettled(), [])


class WaitTests(Fixture):
    async def asyncSetUp(self):
        self.phase = BuildPhase(self.engine(Scripted(), seconds=600))
        self.phase.engine.phase_deadline = time.monotonic() + 600
        self.tools = self.phase.tools
        self.addAsyncCleanup(self.tools.processes.stop_all)

    async def test_wait_returns_when_the_job_ends_or_its_log_matches(self):
        await self.tools.execute('e', 'start_process', {'name': 'job', 'command': 'sleep .3; echo epoch 1 loss 0.5; sleep .5; echo finished'})
        matched = await self.tools.execute('e', 'wait', {'name': 'job', 'seconds': 20, 'until': r'epoch \d+'})
        self.assertTrue(matched['running'])
        self.assertIn('epoch 1', matched['ended_because'])
        ended = await self.tools.execute('e', 'wait', {'seconds': 20})
        self.assertEqual((ended['running'], ended['exit_code']), (False, 0))
        self.assertIn('finished', ended['log_tail'])

    async def test_sleeping_beside_a_running_job_is_refused(self):
        self.assertEqual((await self.tools.execute('e', 'shell', {'command': 'sleep 0.1'}))['exit_code'], 0)
        await self.tools.execute('e', 'start_process', {'name': 'train', 'command': 'sleep 30'})
        with self.assertRaisesRegex(ValueError, '"tool": "wait".*train'):
            await self.tools.execute('e', 'shell', {'command': 'sleep 300; tail log'})

    async def test_a_stop_ends_the_wait(self):
        await self.tools.execute('e', 'start_process', {'name': 'train', 'command': 'sleep 30'})
        waiting = asyncio.create_task(self.tools.execute('e', 'wait', {'name': 'train', 'seconds': 100}))
        await asyncio.sleep(.1)
        self.phase.engine.stop.set()
        result = await asyncio.wait_for(waiting, 5)
        self.assertTrue(result['running'])



class CriteriaTests(unittest.TestCase):
    LOWER = {'id': 'H2', 'statement': 'Coverage of the middle of a long input is lower than of its ends.', 'metric': 'middle_coverage', 'goal': 'max', 'target': .33}

    def test_a_criterion_must_tell_true_from_false(self):
        """December 15: "lower" was registered as at least 0.33, so strong support was recorded as refuted."""
        self.assertIn('speaks of less', criteria.suspicious(self.LOWER))
        wrong = {**self.LOWER, 'if_true': .2, 'if_false': .45}
        self.assertIn('which fails it', criteria.problem(wrong))
        fixed = criteria.repair(wrong)
        self.assertEqual((fixed['goal'], fixed['target'], criteria.problem(fixed)), ('min', .33, ''))
        self.assertIn('also met by 0.5', criteria.problem({**wrong, 'goal': 'max', 'target': .4, 'if_true': .8, 'if_false': .5}))
        self.assertEqual(criteria.repair({**wrong, 'target': None, 'if_true': .8, 'if_false': .5})['target'], .65)
        self.assertEqual(criteria.repair(self.LOWER), self.LOWER, 'nothing is guessed without the expected values')

    def test_an_amendment_corrects_a_mistake_but_never_moves_a_target(self):
        reason = 'The statement predicts a lower value, but the registered goal asks for a higher one.'
        new = criteria.amendment(self.LOWER, 'min', .33, .2, .45, reason)
        self.assertEqual((new['goal'], new['revision'], new['amended']['from']['goal']), ('min', 2, 'max'))
        gain = {'id': 'H1', 'statement': 'It is more accurate.', 'metric': 'acc', 'goal': 'max', 'target': .9}
        for h, args, problem in ((gain, ('max', .8, .85, .5), 'points the same way'),
                                 ({**gain, 'if_true': .95, 'if_false': .8}, ('min', .5, .2, .9), 'it stands'),
                                 (self.LOWER, ('min', .1, .2, .45), 'does not test the statement either')):
            with self.subTest(problem=problem), self.assertRaisesRegex(ValueError, problem):
                criteria.amendment(h, *args, reason)
        with self.assertRaisesRegex(ValueError, 'reason'):
            criteria.amendment(self.LOWER, 'min', .33, .2, .45, 'wrong')


class AmendmentTests(Fixture):
    async def test_an_amended_criterion_is_published_and_needs_a_new_result(self):
        phase = BuildPhase(self.engine(Scripted()))
        tools = phase.tools
        tools.hypotheses[:] = [dict(CriteriaTests.LOWER)]
        registry = tools.benchmarks.registry
        registry.register_hypotheses(tools.hypotheses)
        tools.results.append({'hypothesis': 'H2', 'revision': 1, 'verdict': 'refuted', 'metrics': {}, 'summary': '', 'time': ''})
        (tools.project / 'benchmarks.json').write_text(json.dumps({'benchmarks': [{'name': 'm', 'command': 'echo middle_coverage=0.21', 'metric': 'middle_coverage', 'target': .33, 'hypothesis': 'H2'}]}))
        self.assertEqual((await tools.benchmarks.run('builder'))['results'][0]['status'], 'below_target')
        await tools.execute('e', 'amend_criterion', {'hypothesis': 'H2', 'goal': 'min', 'target': .33, 'if_true': .2, 'if_false': .45,
                                                     'reason': 'The statement predicts a lower value, but the registered goal asks for a higher one.'})
        self.assertEqual(tools.untested(), ['H2'])
        self.assertEqual((await tools.benchmarks.run('builder'))['results'][0]['status'], 'pass')
        deviation = registry.load()['deviations'][0]
        self.assertEqual((deviation['direction'], deviation['after_measurement']), ('amended', True))
        self.assertEqual(json.loads((self.directory / 'hypotheses.json').read_text())['hypotheses'][0]['goal'], 'min')


class BenchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.runs = Path(temp.name)

    def run_dir(self, name, benchmarks, files=(), hypotheses=()):
        project = self.runs / name / 'project'
        project.mkdir(parents=True)
        (project / 'benchmarks.json').write_text(json.dumps({'benchmarks': benchmarks}))
        for path, text in files:
            (project / path).parent.mkdir(parents=True, exist_ok=True)
            (project / path).write_text(text)
        (self.runs / name / 'hypotheses.json').write_text(json.dumps({'hypotheses': list(hypotheses)}))
        return self.runs / name

    async def test_every_run_is_benchmarked_and_one_broken_run_does_not_stop_the_rest(self):
        self.run_dir('a', [{'name': 'ok', 'command': 'python -c "print(\'x=3\')"', 'metric': 'x', 'target': 2}, {'name': 'free', 'command': 'echo x=3', 'metric': 'x'}])
        self.run_dir('b', [{'command': ''}])
        self.run_dir('c', [{'name': 'lost', 'command': 'python bench/gone.py', 'metric': 'x'}, {'name': 'module', 'command': 'python3 -c "import no_such_module_x"', 'metric': 'x'}])
        (self.runs / 'notes').mkdir()
        rows = await bench.run_all(self.runs, show=lambda *a, **k: None)
        self.assertEqual([(r['run'], r['name'], r['status'], r.get('cause')) for r in rows],
                         [('a', 'ok', 'pass', None), ('a', 'free', 'measured', None), ('c', 'lost', 'fail', 'missing_script'), ('c', 'module', 'fail', 'missing_module')])
        report = (self.runs / 'BENCHMARKS-ALL.md').read_text()
        self.assertIn('no_such_module_x', report)
        self.assertIn('- b: ', report)

    async def test_python_works_where_only_python3_is_installed(self):
        with patch.dict(os.environ, {'PATH': '/usr/bin:/bin'}):
            run = self.run_dir('a', [{'name': 'ok', 'command': 'python -c "print(\'x=3\')"', 'metric': 'x'}])
            result = await bench.run_one(run, keep=False, show=lambda *a, **k: None)
        self.assertEqual(result['results'][0]['value'], 3)
        self.assertFalse((run / 'benchmarks').exists(), 'nothing is saved without keep')

    async def test_check_finds_what_would_stop_a_benchmark_without_running_it(self):
        run = self.run_dir('a', [{'name': 'lost', 'command': 'python bench/gone.py', 'metric': 'x'}, {'name': 'module', 'command': 'python bench/m.py', 'metric': 'x', 'hypothesis': 'H1'},
                                 {'name': 'program', 'command': 'no_such_program_x --fast', 'metric': 'x'}],
                           files=[('bench/m.py', 'import json\nimport helper\nopen("ran", "w")\n'), ('bench/helper.py', 'import no_such_module_x\ntry:\n    import optional_x\nexcept ImportError:\n    optional_x = None\n')],
                           hypotheses=[{'id': 'H1', 'statement': 's', 'metric': 'x'}, CriteriaTests.LOWER])
        count, problems = await bench.check(run)
        found = {name: text for name, text in problems}
        self.assertEqual(count, 3)
        self.assertIn('bench/gone.py does not exist', found['lost'])
        self.assertIn('no_such_module_x', found['module'])
        self.assertNotIn('helper', found['module'])
        self.assertNotIn('optional_x', found['module'])
        self.assertIn('no_such_program_x', found['program'])
        self.assertIn('speaks of less', found['H2'])
        self.assertNotIn('H1', found)
        self.assertFalse((run / 'project' / 'ran').exists())

    async def test_a_number_its_script_calls_made_up_is_not_a_pass(self):
        """A past run passed its target with `accuracy = 0.95` under the comment "Simulate accuracy"."""
        made_up = '# Simulate accuracy: baseline accuracy\nprint(\'{"x": 0.95}\')\n'
        measured = '# Simulates cell growth; the score is measured, not simulated accuracy\nimport math\nprint(\'{"x": %.2f}\' % math.cos(0.3176))\n'
        hypothesis = {'id': 'H1', 'statement': 's', 'metric': 'x', 'goal': 'max', 'target': .9}
        self.assertIn('typed in, not measured', stand_in('python bench/b.py', self.run_dir('typed', [], files=[('bench/b.py', 'print(\'{"x": 0.95}\')\n')]) / 'project'))
        for code, cause in ((made_up, 'stand_in'), (measured, None)):
            with self.subTest(cause=cause):
                run = self.run_dir(str(cause), [{'name': 'b', 'command': 'python bench/b.py', 'metric': 'x', 'goal': 'max', 'target': .9, 'hypothesis': 'H1'}],
                                   files=[('bench/b.py', code)], hypotheses=[hypothesis])
                rows = (await bench.run_one(run, show=lambda *a, **k: None))['results']
                self.assertEqual((rows[0]['status'], rows[0].get('cause')), ('pass', cause))
                self.assertEqual('made-up' in bench.totals(rows), bool(cause))
                self.assertEqual(any('bench/b.py line 1' in text for _, text in (await bench.check(run))[1]), bool(cause))
                verdict = integrity.assess(hypothesis, {'hypotheses': [], 'benchmarks': {}}, history(run), {'x': .95})
                self.assertEqual(verdict['met'], not cause)

    async def test_a_clean_copy_shows_a_benchmark_that_only_reads_an_old_number(self):
        run = self.run_dir('a', [{'name': 'reads', 'command': 'cat results/x.json', 'metric': 'x'}], files=[('results/x.json', '{"x": 5}')])
        quiet = lambda *a, **k: None
        self.assertEqual((await bench.run_one(run, keep=False, show=quiet))['results'][0]['value'], 5)
        self.assertEqual((await bench.run_one(run, mode='clean', keep=False, show=quiet))['results'][0]['status'], 'fail')

    async def test_a_failure_says_what_was_behind_it(self):
        run = self.run_dir('a', [{'name': 'reads', 'command': 'echo "{\\"error\\": \\"[Errno 2] No such file or directory: \'results/x.csv\'\\"}"; exit 1', 'metric': 'x'},
                                 {'name': 'slow', 'command': 'sleep 5', 'metric': 'x', 'timeout': 60}])
        reads, slow = (await bench.run_one(run, keep=False, cap=1, show=lambda *a, **k: None))['results']
        self.assertEqual((reads['cause'], 'results/x.csv' in reads['hint']), ('missing_file', True))
        self.assertIn('all that this run allowed it; its own limit is 60s', slow['hint'])

    def test_a_manifest_is_never_cut_silently(self):
        run = self.run_dir('a', [{'name': f'b{i}', 'command': 'true', 'metric': 'x'} for i in range(45)])
        self.assertEqual(len(load_manifest(run / 'project')), 45)


if __name__ == '__main__':
    unittest.main()
