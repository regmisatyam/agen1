import json
from pathlib import Path
import tempfile
import unittest

from agen1.activity import Activity, outcome
from agen1.config import Config
from agen1.demo import DemoHTTP
from agen1.engine import Engine
from agen1.network import LLM
from agen1.storage import Journal, Store
from agen1.tools import Tools


class Log(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.directory.name)
        self.journal = Journal(self.run_dir, quiet=True)
        self.activity = Activity(self.run_dir)

    def tearDown(self):
        self.directory.cleanup()

    def log(self, *events):
        for agent, kind, summary, data in events:
            self.journal.event(agent, kind, summary, **data)
        self.activity.update()

    def job(self, agent, which=-1):
        return self.activity.job([j['id'] for j in self.activity.jobs if j['agent'] == agent][which])


class JobTests(Log):
    def test_an_engineers_task_has_every_step_with_its_outcome(self):
        task = {'id': 1, 'title': 'Write benchmarks', 'kind': 'benchmark', 'hypothesis': 'H1', 'step': 'S1', 'instructions': 'x' * 50}
        self.log(('coordinator', 'start', 'Research topic: x', {'hours': 1, 'model': 'm'}),
                 ('lead', 'task', 'Task #1 to engineer-1: Write benchmarks', {'task': task}),
                 ('engineer-1', 'llm_request', 'Requesting', {'messages': ['secret prompt']}),
                 ('engineer-1', 'llm_response', 'Received', {'content': '{}'}),
                 ('engineer-1', 'tool_call', 'Calling shell: ls -la', {'tool': 'shell', 'args': {'command': 'ls -la'}}),
                 ('engineer-1', 'tool_result', 'shell completed (exit 0)', {'result': {'exit_code': 0, 'timed_out': False, 'seconds': 1.5, 'output': 'a\nb.py'}}),
                 ('engineer-1', 'tool_call', 'Calling shell: false', {'tool': 'shell', 'args': {'command': 'false'}}),
                 ('engineer-1', 'tool_result', 'shell completed (exit 1)', {'result': {'exit_code': 1, 'timed_out': False, 'seconds': .1, 'output': 'boom'}}),
                 ('builder', 'result', 'H1 supported: faster', {'result': {'hypothesis': 'H1'}}),
                 ('engineer-1', 'finished', 'All done', {'steps': 2, 'failed': False}),
                 ('lead', 'report', '#1 [done] Write benchmarks: All done', {'report': {'id': 1, 'outcome': 'incomplete', 'report': 'All done. The engine found these conditions unmet: a file'}}))
        job = self.job('engineer-1')
        self.assertEqual((job['title'], job['phase'], job['status'], job['about']['hypothesis'], job['about']['step']), ('Write benchmarks', 'build', 'incomplete', 'H1', 'S1'))
        self.assertIn('conditions unmet', job['text'])
        first, second, result = job['steps']
        self.assertEqual((first['tool'], first['text'], first['state'], first['outcome'], first['seconds']), ('shell', 'ls -la', 'ok', 'b.py', 1.5))
        self.assertEqual((second['state'], second['outcome']), ('failed', 'exit 1: boom'))
        self.assertEqual((result['kind'], result['text']), ('result', 'H1 supported: faster'))
        # Everything behind a step is read from the log when somebody opens it.
        self.assertEqual(self.activity.details(*first['at'])['data']['args'], {'command': 'ls -la'})
        self.assertEqual(self.activity.details(*first['result'])['data']['result']['output'], 'a\nb.py')
        self.assertEqual(self.activity.details(*first['asked'])['data']['messages'], ['secret prompt'])
        self.assertEqual(self.activity.details(*job['about']['at'])['data']['task']['instructions'], 'x' * 50)
        with self.assertRaisesRegex(ValueError, 'No event'):
            self.activity.details(first['at'][0] + 3, first['at'][1])

    def test_researchers_have_their_assignment_and_a_new_job_in_every_round(self):
        self.log(('coordinator', 'start', 'Research topic: x', {}),
                 ('coordinator', 'round', 'Research round 1: method agents', {'assignments': 1}),
                 ('researcher-1', 'assignment', 'Find A', {'task': 'Find A\nwith care', 'round': 1}),
                 ('researcher-1', 'tool_call', 'Calling search_web: a', {'tool': 'search_web', 'args': {'query': 'a'}}),
                 ('researcher-1', 'error', 'HTTPError: no', {'consecutive_errors': 1}),
                 ('supervisor', 'intervention', 'Stopping researcher-1: Repeated identical tool call three times', {}),
                 ('researcher-1', 'finished', 'Repeated identical tool call three times', {'steps': 2, 'failed': True}),
                 ('coordinator', 'round', 'Research round 2: method agents', {'assignments': 1}),
                 ('researcher-1', 'assignment', 'Find B', {'task': 'Find B', 'round': 2}))
        first, second = self.job('researcher-1', 0), self.job('researcher-1', 1)
        self.assertEqual((first['title'], first['status'], first['failed_steps']), ('Find A with care', 'failed', 1))
        self.assertEqual((first['steps'][0]['state'], first['steps'][0]['outcome']), ('failed', 'HTTPError: no'))
        self.assertIn('Stopping researcher-1', first['steps'][1]['text'])
        self.assertEqual((second['title'], second['status'], second['about']['round']), ('Find B', 'running', 2))

    def test_logs_from_before_assignments_were_recorded_take_them_from_the_plan(self):
        self.log(('coordinator', 'start', 'Research topic: x', {}),
                 ('planner', 'plan', 'Research assignments and writing budget saved', {'assignments': ['Find A', 'Find B']}),
                 ('coordinator', 'round', 'Research round 1: method agents', {'assignments': 2}),
                 ('researcher-2', 'tool_call', 'Calling search_web: b', {'tool': 'search_web', 'args': {'query': 'b'}}),
                 ('researcher-2', 'finished', 'Eight actions without new evidence or findings', {'steps': 1}),
                 ('researcher-1', 'finished', 'Research time budget reached', {'steps': 1}))
        self.assertEqual([(j['title'], j['status']) for j in (self.job('researcher-1'), self.job('researcher-2'))], [('Find A', 'stopped'), ('Find B', 'failed')])

    def test_the_lead_plans_again_after_each_task_and_reviews_that_fail_say_so(self):
        task = lambda n: ('lead', 'task', f'Task #{n}', {'task': {'id': n, 'title': f'Step {n}'}})
        report = lambda n: ('lead', 'report', f'#{n} [done]', {'report': {'id': n, 'outcome': 'done', 'report': 'ok'}})
        self.log(('coordinator', 'start', 'Research topic: x', {}), ('coordinator', 'phase', 'Build phase: 9s to turn research into code', {}),
                 ('lead', 'llm_request', 'Requesting', {}), ('lead', 'llm_response', 'Received', {}), ('lead', 'plan', 'Next tasks: Step 1', {'tasks': []}), task(1), report(1),
                 ('code-reviewer', 'error', 'Code review failed: empty', {}), ('lead', 'llm_request', 'Requesting', {}))
        leads = [j for j in self.activity.jobs if j['agent'] == 'lead']
        self.assertEqual([(j['status'], j['text']) for j in leads], [('done', 'Next tasks: Step 1'), ('running', '')])
        self.assertIsNotNone(leads[1]['thinking'])
        # What it concludes from a reply is one step with it.
        self.assertEqual([(s['kind'], s['text'], 'reply' in s, 'asked' in s) for s in leads[0]['steps']], [('note', 'Next tasks: Step 1', True, True)])
        self.log(task(2))
        self.log(('code-reviewer', 'review', 'Reviewed 2 code files', {'review': {}}), ('coordinator', 'complete', 'Run complete', {'elapsed_seconds': 5, 'tokens': 7}))
        self.assertEqual([j['status'] for j in self.activity.jobs if j['agent'] == 'code-reviewer'], ['failed', 'done'])
        self.assertEqual([j['id'] for j in self.activity.jobs if j['status'] == 'running'], [])
        self.assertEqual((self.activity.sessions[0]['tokens'], self.activity.phase), (7, 'build'))

    def test_an_agent_that_works_in_turns_is_at_work_only_during_them(self):
        shown = lambda: next((j['status'], j['count'], j['end'] is None) for j in self.activity.overview()['jobs'] if j['agent'] == 'planner')
        self.log(('coordinator', 'start', 'Research topic: x', {}), ('planner', 'llm_request', 'Requesting', {}))
        self.assertEqual(shown(), ('running', 0, True))
        # Sent once more, the request still waits for its reply.
        self.log(('planner', 'llm_retry', 'Unusable model reply; retrying', {}))
        self.assertEqual(shown(), ('running', 1, True))
        self.log(('planner', 'llm_response', 'Received', {}), ('planner', 'plan', 'Goal: y', {}))
        self.assertEqual(shown(), ('done', 2, False))
        self.log(('planner', 'llm_request', 'Requesting', {}))
        self.assertEqual(shown(), ('running', 2, True))
        self.log(('planner', 'error', 'The plan could not be used', {}))
        self.assertEqual(shown(), ('failed', 3, False))

    def test_long_work_of_the_engine_is_seen_while_it_goes_on(self):
        self.log(('coordinator', 'start', 'Research topic: x', {}), ('reproduction', 'start', 'Running the benchmarks again', {}))
        self.assertEqual((self.job('reproduction')['status'], self.job('reproduction')['last']['state']), ('running', 'running'))
        self.log(('reproduction', 'check', '2 of 3 benchmarks reproduced', {'reproduction': {'total': 3}}), ('benchmarks', 'start', 'Running every benchmark', {}), ('benchmarks', 'error', 'It failed', {}))
        self.assertEqual([(s['text'], s['state'], s['outcome']) for s in self.job('reproduction')['steps']], [('Running the benchmarks again', 'ok', '2 of 3 benchmarks reproduced')])
        self.assertEqual(self.activity.details(*self.job('reproduction')['steps'][0]['result'])['data'], {'reproduction': {'total': 3}})
        self.assertEqual([(self.job(a)['status'], self.job(a)['text']) for a in ('reproduction', 'benchmarks')], [('done', '2 of 3 benchmarks reproduced'), ('failed', 'It failed')])

    def test_a_benchmark_run_that_an_engineer_asked_for_is_one_step(self):
        ran = {'results': [{'name': 'speed', 'status': 'fail'}]}
        self.log(('coordinator', 'start', 'Research topic: x', {}), ('lead', 'task', 'Task #1', {'task': {'id': 1, 'title': 'Measure'}}),
                 ('engineer-1', 'tool_call', 'Calling run_benchmarks: ', {'tool': 'run_benchmarks', 'args': {}}), ('benchmarks', 'run', 'speed: fail', ran), ('engineer-1', 'tool_result', 'run_benchmarks completed', {'result': ran}))
        self.assertEqual([(s['kind'], s['outcome'], s['state']) for s in self.job('engineer-1')['steps']], [('tool', 'speed: fail', 'failed')])
        # One the engine makes itself, after the code changed, is a step of its own.
        self.log(('benchmarks', 'run', 'speed: fail', ran))
        self.assertEqual([(s['kind'], s['state']) for s in self.job('engineer-1')['steps']], [('tool', 'failed'), ('benchmark', 'failed')])

    def test_what_the_researchers_left_unread_is_read_one_source_at_a_time(self):
        self.log(('coordinator', 'start', 'Research topic: x', {}), ('coordinator', 'round', 'Research round 1: method direct', {}),
                 ('extractor', 'llm_request', 'Requesting', {}), ('extractor', 'llm_response', 'Received', {}), ('extractor', 'read', 'A paper: 2 findings', {'findings': ['a', 'b']}),
                 # Logs from before it said what it found have the model's replies.
                 ('extractor', 'llm_request', 'Requesting', {}), ('extractor', 'llm_response', 'Received', {}))
        self.assertEqual((self.job('extractor')['phase'], [(s['kind'], s['text']) for s in self.job('extractor')['steps']]), ('research', [('note', 'A paper: 2 findings'), ('reply', 'The model answered')]))

    def test_every_session_and_iteration_is_kept_apart(self):
        self.log(('coordinator', 'context', 'Context window: 1', {}), ('coordinator', 'start', 'Research topic: x', {'hours': 1}),
                 ('lead', 'task', 'Task #1', {'task': {'id': 1, 'title': 'First'}}), ('engineer-1', 'tool_call', 'Calling shell: x', {'tool': 'shell', 'args': {}}),
                 # The process was killed; the run is started again, as a new iteration.
                 ('coordinator', 'context', 'Context window: 1', {}), ('coordinator', 'start', 'Research topic: x', {'hours': 2}),
                 ('coordinator', 'refine', 'Iteration 2', {'refinement': {'iteration': 2, 'focus': 'I1: more', 'idea': {'id': 'I1', 'title': 'more'}}}),
                 ('lead', 'task', 'Task #1', {'task': {'id': 1, 'title': 'Second'}}))
        self.assertEqual([(s['n'], s['hours'], s.get('iteration')) for s in self.activity.sessions], [(1, 1, None), (2, 2, 2)])
        self.assertEqual(self.activity.sessions[1]['idea']['id'], 'I1')
        first, second = self.job('engineer-1', 0), self.job('engineer-1', 1)
        self.assertEqual((first['session'], first['status'], first['steps'][0]['state']), (1, 'stopped', 'stopped'))
        self.assertEqual((second['session'], second['title'], second['status']), (2, 'Second', 'running'))

    def test_benchmarks_the_user_runs_later_belong_to_the_finished_session(self):
        self.log(('coordinator', 'start', 'Research topic: x', {}), ('coordinator', 'complete', 'Run complete', {}), ('benchmarks', 'user', 'User ran benchmarks: a pass', {}))
        self.assertEqual((len(self.activity.sessions), self.job('benchmarks')['status'], self.job('benchmarks')['title']), (1, 'done', 'You ran the benchmarks'))


class ThoughtTests(Log):
    def test_each_moment_of_thought_is_a_job_with_whom_it_asked(self):
        answer = {'text': 'The index wins', 'sure': 'fairly sure'}
        self.log(('coordinator', 'start', 'Research topic: x', {}),
                 ('mind', 'thinking', 'Thinking before the plan', {'moment': 'before the plan'}), ('mind', 'llm_request', 'Requesting', {'messages': []}), ('mind', 'llm_response', 'Received', {'content': '{}'}),
                 ('mind', 'thought', 'Its own first thought (leaning), before it hears anybody: The index wins', {}),
                 ('counsel-1', 'asked', 'Asked large', {'by': 'mind'}), ('counsel-2', 'asked', 'Asked small', {'by': 'mind'}),
                 ('counsel-1', 'llm_request', 'Requesting large', {'messages': []}), ('counsel-1', 'llm_response', 'Received', {'content': '{}'}),
                 ('counsel-1', 'answered', 'large: It depends', {}), ('counsel-2', 'error', 'small did not answer within 9s', {}))
        job = self.job('mind')
        self.assertEqual((job['title'], job['phase'], job['status']), ('Think the question through, and choose how to work', 'plan', 'running'))
        self.log(('mind', 'moment', 'The index wins (fairly sure)', {'thought': {'moment': 'before the plan', 'answer': answer}}),
                 ('mind', 'thinking', 'Thinking after the results', {'moment': 'after the results'}), ('mind', 'moment', 'Nothing came of this thought', {}))
        first, second = self.job('mind', 0), self.job('mind', 1)
        self.assertEqual([(s['text'], s['state'], s.get('outcome')) for s in first['steps'] if s['kind'] == 'work'], [('Asked large', 'ok', 'large: It depends'), ('Asked small', 'failed', 'small did not answer within 9s')])
        self.assertIn('reply', first['steps'][1])
        self.assertEqual((first['status'], first['text'], second['status'], second['phase']), ('done', 'The index wins (fairly sure)', 'failed', 'build'))

    def test_what_an_engineer_asks_is_their_own_step(self):
        self.log(('coordinator', 'start', 'Research topic: x', {}), ('lead', 'task', 'Task #1', {'task': {'id': 1, 'title': 'A'}}), ('engineer-1', 'tool_call', 'Calling ask: Why is it flat?', {'tool': 'ask', 'args': {'question': 'Why is it flat?'}}),
                 ('counsel-1', 'asked', 'Asked large', {'by': 'engineer-1'}), ('counsel-1', 'answered', 'large: The labels', {}),
                 ('engineer-1', 'tool_result', 'ask completed', {'result': {'answers': [{'by': 'large', 'answer': 'The labels'}], 'note': 'Opinions'}}))
        self.assertEqual([j['agent'] for j in self.activity.jobs], ['engine', 'engineer-1'])
        self.assertEqual([(s['tool'], s['text'], s['outcome']) for s in self.job('engineer-1')['steps']], [('ask', 'Why is it flat?', 'large: The labels')])


class ReadingTests(Log):
    def test_only_what_is_new_is_read_and_only_what_changed_is_sent(self):
        self.log(('coordinator', 'start', 'Research topic: x', {}), ('lead', 'task', 'Task #1', {'task': {'id': 1, 'title': 'A'}}))
        first = self.activity.overview()
        self.assertEqual([j['agent'] for j in first['jobs']], ['engine', 'engineer-1'])
        self.assertEqual(self.activity.overview(first['version'])['jobs'], [])
        self.log(('engineer-1', 'tool_call', 'Calling shell: x', {'tool': 'shell', 'args': {}}))
        later = self.activity.overview(first['version'])
        self.assertEqual([(j['agent'], j['count'], j['last']['text']) for j in later['jobs']], [('engineer-1', 1, 'x')])
        self.assertNotIn('steps', later['jobs'][0])

    def test_a_line_that_is_still_being_written_waits_for_its_end(self):
        self.log(('coordinator', 'start', 'Research topic: x', {}))
        path = self.run_dir / 'events.jsonl'
        line = json.dumps({'time': '2026-01-01T00:00:00+00:00', 'agent': 'planner', 'kind': 'plan', 'summary': 'Goal: y', 'data': {}}) + '\n'
        with open(path, 'a') as log:
            log.write(line[:40])
        self.activity.update()
        self.assertEqual([j['agent'] for j in self.activity.jobs], ['engine'])
        with open(path, 'a') as log:
            log.write(line[40:])
        self.activity.update()
        self.assertEqual(self.job('planner')['text'], 'Goal: y')

    def test_a_log_made_anew_is_read_from_its_start_and_damage_is_passed_over(self):
        self.log(('coordinator', 'start', 'Research topic: x', {}), ('planner', 'plan', 'Goal: a long enough goal to make this log the longer one', {}))
        before = self.activity.version
        (self.run_dir / 'events.jsonl').write_text('not json\n{"time": "x", "agent": "a", "kind": "b"\n')
        self.assertGreater(self.activity.update(), before)
        self.assertEqual(self.activity.jobs, [])
        self.assertEqual(Activity(self.run_dir / 'nothing here').update(), 0)

    def test_outcomes_read_in_a_few_words(self):
        for tool, result, words, worked in (
                ('shell', {'exit_code': None, 'timed_out': True, 'message': 'Stopped after 900s'}, 'Stopped after 900s', False),
                ('wait', {'running': True, 'exit_code': None, 'log_tail': 'epoch 3\r'}, 'still running: epoch 3', True),
                ('search_web', {'results': [{'title': 'One'}, {'title': 'Two'}]}, '2 found: One; Two', True),
                ('run_benchmarks', {'results': [{'name': 'speed', 'status': 'pass', 'value': 2.5}]}, 'speed: pass 2.5', True),
                ('run_benchmarks', {'results': [{'name': 'speed', 'status': 'pass', 'value': 2.5}, {'name': 'size', 'status': 'fail', 'value': None}]}, 'speed: pass 2.5; size: fail', False),
                ('note', {'saved': False}, 'already known', True),
                ('write_file', {'written': 'a.py', 'lines': 3, 'syntax': 'ok', 'changed': True}, '3 lines', True),
                ('write_file', {'written': 'a.py', 'lines': 3, 'syntax': 'line 2: bad', 'changed': True}, '3 lines; syntax: line 2: bad', False),
                ('stop_process', {'exit_code': -15, 'stopped': True}, 'stopped', True), ('shell', {'exit_code': 0, 'output': ''}, 'no output', True),
                ('shell', {'exit_code': 0, 'output': '{\n  "p": 0.06\n}\n'}, '"p": 0.06', True), ('shell', {'exit_code': 1, 'output': '---\n'}, 'exit 1: ---', False),
                ('read_file', {'text': 'abc'}, '3 characters read', True), ('finish', {}, '', True), ('shell', None, '', True)):
            self.assertEqual(outcome(tool, result), (words, worked), tool)


class DemoRunTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_whole_run_can_be_followed_from_its_log(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Config('Which search is faster?', Path(directory) / 'run', hours=60 / 3600, demo=True, build=True, workers=2, research_time='40%', supervisor_interval=1)
            journal, http = Journal(config.run_dir, quiet=True), DemoHTTP()
            store = Store(config.run_dir, config.topic, journal)
            await Engine(config, LLM(config, journal, http), Tools(config, store, journal, http), store, journal).run()
            activity = Activity(config.run_dir)
            activity.update()
            by_agent = {}
            for job in activity.jobs:
                by_agent.setdefault(job['agent'], []).append(job)
            self.assertEqual([j['status'] for name in ('researcher-1', 'researcher-2', 'engineer-1') for j in by_agent[name]], ['done'] * 3)
            self.assertTrue(by_agent['researcher-1'][0]['title'].startswith('DEMO: examine synthetic evidence'))
            self.assertLessEqual({'planner', 'scientist', 'lead', 'writer'}, by_agent.keys())
            self.assertEqual([s['tool'] for s in by_agent['engineer-1'][0]['steps'] if s['kind'] == 'tool'],
                             ['write_file', 'write_file', 'write_file', 'run_benchmarks', 'record_result', 'add_table', 'finish'])
            self.assertEqual([j for j in activity.jobs if j['status'] == 'running'], [])
            self.assertEqual({j['phase'] for j in activity.jobs}, {'plan', 'research', 'build', 'paper'})


if __name__ == '__main__':
    unittest.main()
