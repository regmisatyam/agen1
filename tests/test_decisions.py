"""What agen1 decides for itself: the plan, what to read, whether an experiment would help, and what
the paper contains; and how it goes on when the model or its server does not cooperate."""
import json
import time
import unittest
from unittest.mock import AsyncMock, patch

from agen1.benchmarks import as_number
from agen1.builder import BuildPhase
from agen1.engine_base import Worker
from agen1.network import HTTPError
from tests.test_build import Fixture, Scripted, reply


class Planner(Scripted):
    """The demo, with scripted replies of the planner and the editor."""
    def __init__(self, plans=(), editor=None, **scripts):
        super().__init__(**scripts)
        self.plans, self.editor = list(plans), editor

    async def json(self, url, **kwargs):
        if url.endswith('/chat/completions'):
            messages = kwargs['body']['messages']
            system = messages[0]['content']
            if 'You plan literature research' in system and self.plans:
                self.prompts.setdefault('planner', []).append(messages)
                return reply(self.plans.pop(0))
            if 'You are the editor of a research paper' in system and self.editor is not None:
                self.prompts.setdefault('editor', []).append(messages)
                return reply(json.dumps(self.editor))
        return await super().json(url, **kwargs)


def study(**values):
    return json.dumps({'goal': 'Find out how the policy changed.', 'study_type': 'survey', 'questions': [{'id': 'Q1', 'question': 'What changed after 2010?'}],
                       'needs_code': False, 'code_reason': 'It is a question of history.', 'needs_figures': False,
                       'paper': [{'heading': 'Introduction', 'purpose': 'the question'}, {'heading': 'Before and After 2010', 'purpose': 'the change'}],
                       'assignments': [{'questions': ['Q1'], 'task': 'Find the policies.'}], **values})


class DecisionTests(Fixture):
    async def test_a_question_that_needs_no_code_gets_the_whole_session_for_research(self):
        engine = self.engine(Planner([study()]), research_time='auto', decide=True)
        summary = await engine.run()
        self.assertFalse(engine.building)
        self.assertFalse((self.directory / 'project').exists() and any((self.directory / 'project').glob('*.json')))
        paper = (self.directory / 'paper.md').read_text()
        self.assertIn('Binary search', paper + json.dumps(summary))
        decided = json.loads((self.directory / 'plan.json').read_text())['strategy']
        self.assertEqual((decided['needs_code'], decided['decided_by']), (False, 'agen1'))

    async def test_the_users_flag_wins_over_the_plan(self):
        engine = self.engine(Planner([study()]), research_time='auto', decide=True, must_build=True)
        await engine.plan()
        self.assertTrue(engine.building)

    async def test_an_experiment_must_fit_the_session(self):
        long = study(needs_code=True, study_type='empirical', build_minutes=600)
        for replies, expected in (([long, study(needs_code=False, study_type='survey')], (False, 2)), ([long, long], (False, 2)),
                                  ([study(needs_code=True, study_type='empirical', build_minutes=1)], (True, 1))):
            with self.subTest(expected=expected, replies=len(replies)):
                planner = Planner(list(replies))
                engine = self.engine(planner, research_time='auto', decide=True)
                await engine.plan()
                self.assertEqual((engine.strategy['needs_code'], len(planner.prompts['planner'])), expected)
        engine = self.engine(Planner([long]), research_time='auto', decide=True, must_build=True)
        await engine.plan()
        self.assertTrue(engine.strategy['needs_code'], 'the user decided')

    async def test_a_short_session_tests_fewer_hypotheses_and_does_not_read_on(self):
        """A 12-minute run read leftover sources for two minutes, planned three hypotheses, and recorded one."""
        names = [{'statement': f'Claim {i} about binary search speed holds.', 'experiment': 'time it', 'metric': f'm{i}', 'goal': 'max', 'target': 2, 'if_true': 3, 'if_false': 1} for i in range(3)]
        for seconds, count in ((400, 2), (4000, 3), (60, 1)):
            with self.subTest(seconds=seconds):
                self.setUp()
                engine = self.engine(Scripted(scientist=json.dumps({'hypotheses': names})), seconds=seconds, decide=True, must_build=True)
                engine.phase_deadline = engine.build_deadline
                self.assertEqual(len(await BuildPhase(engine).hypothesize()), count)
                engine.store.source('Binary search speed', 'https://example.org/unread', 'binary search speeds up membership queries', 'web', evidence_type='page_text')
                self.assertEqual('unread' in engine.restart_reason('agents'), seconds == 4000)

    async def test_numbers_the_scientist_wrote_as_text_are_read(self):
        """Live runs sent targets as "0.1" and expected values as ">= 20 (and crossover at N<=10)"; all were dropped, and the scientist was asked again."""
        for text, value in (('0.05', .05), ('>= 20 (and crossover at N<=10)', 20), ('crossover at <=64 parts', 64), ('>=2.0x', 2), ('-0.5', -.5), ('.5', .5), ('1e-3', .001), ('about 1,000', 1000),
                            (3, 3), (True, None), (None, None), ('10%', None), ('100k', None), ('ratio >= 2 at n=100', None), ('n* in [5,40]', None), ('much faster', None), (float('nan'), None)):
            with self.subTest(text=text):
                self.assertEqual(as_number(text), value)
        http = Scripted(scientist=json.dumps({'hypotheses': [{'statement': 'The fitted slope error is lower than a tenth.', 'experiment': 'simulate', 'metric': 'slope_error', 'if_true': '0.05',
                                                              'if_false': '>= 0.25 (no convergence)', 'goal': 'min', 'target': '0.1'}]}))
        engine = self.engine(http, decide=True, must_build=True)
        engine.phase_deadline = engine.build_deadline
        hypothesis, = await BuildPhase(engine).hypothesize()
        self.assertEqual([hypothesis[k] for k in ('target', 'if_true', 'if_false')], [.1, .05, .25])
        self.assertEqual(len(http.prompts['scientist']), 1, 'nothing has to be asked again')

    async def test_a_result_nothing_re_runs_is_pointed_out(self):
        engine = self.engine(Scripted(), decide=True)
        phase = BuildPhase(engine)
        phase.tools.hypotheses[:] = [{'id': 'H1', 'statement': 'Faster', 'metric': 'speedup', 'goal': 'max', 'target': 2}]
        recorded = await phase.tools.record_result('H1', 'inconclusive', 'It could not be measured in the time left.')
        self.assertIn('"hypothesis": "H1"', recorded['no_benchmark'])
        (phase.tools.project / 'benchmarks.json').write_text(json.dumps({'benchmarks': [{'name': 's', 'command': 'python b.py', 'metric': 'speedup', 'hypothesis': 'H1'}]}))
        self.assertNotIn('no_benchmark', await phase.tools.record_result('H1', 'inconclusive', 'It could not be measured in the time left.'))

    async def test_experiments_are_left_to_the_engineers(self):
        """A live run's planner told two researchers to build the benchmark harness, which no check would have covered."""
        engine = self.engine(Planner([study(needs_code=True, study_type='empirical')]), research_time='auto', decide=True)
        self.assertIn('Never assign building, running, or timing', engine.planning_request())
        self.assertNotIn('Never assign', self.engine(Planner(), build=False, decide=True).planning_request())

    async def test_a_planner_that_chose_code_keeps_its_scope(self):
        scope = 'Python sets and a Bloom filter. Out of scope: C++ implementations.'
        for flags, kept in ((dict(), True), (dict(must_build=True), False)):
            with self.subTest(flags=flags):
                engine = self.engine(Planner([study(needs_code=True, study_type='empirical', scope=scope)]), research_time='auto', decide=True, **flags)
                await engine.plan()
                self.assertEqual(engine.study['scope'] == scope, kept)

    async def test_an_unusable_plan_is_asked_for_once_more_with_the_reason(self):
        http = Planner(['I would start by searching.', study()])
        engine = self.engine(http, research_time='auto', decide=True)
        await engine.plan()
        self.assertEqual(engine.study['goal'], 'Find out how the policy changed.')
        self.assertEqual(len(http.prompts['planner']), 2)
        self.assertNotEqual(http.prompts['planner'][0][-1], http.prompts['planner'][1][-1])

    async def test_the_scientist_may_find_that_no_experiment_would_help(self):
        http = Planner(scientist=json.dumps({'hypotheses': [], 'no_experiment': 'The bound is proven, so measuring it here adds nothing.'}))
        engine = self.engine(http, decide=True, research_time='auto')
        await engine.run()
        self.assertIn('The bound is proven', engine.declined)
        self.assertFalse((self.directory / 'results.json').exists())
        self.assertTrue((self.directory / 'paper.md').exists())
        forced = self.engine(Planner(scientist=json.dumps({'hypotheses': [], 'no_experiment': 'No.'})), decide=True, must_build=True)
        self.assertTrue(await BuildPhase(forced).hypothesize(), '--build means an experiment is wanted')

    async def test_a_wrong_criterion_is_sent_back_to_the_scientist_and_then_repaired(self):
        bad = json.dumps({'hypotheses': [{'statement': 'Coverage of the middle is lower.', 'metric': 'coverage', 'goal': 'max', 'target': .33, 'if_true': .2, 'if_false': .45}]})
        http = Scripted(scientist=bad)
        engine = self.engine(http)
        engine.phase_deadline = time.monotonic() + 600
        hypothesis = (await BuildPhase(engine).hypothesize())[0]
        self.assertEqual(len(http.prompts['scientist']), 2)
        self.assertIn('which fails it', http.prompts['scientist'][1][-1]['content'])
        self.assertEqual((hypothesis['goal'], hypothesis['target']), ('min', .33))


class ReadingTests(Fixture):
    async def test_sources_that_do_not_bear_on_the_question_are_not_read(self):
        engine = self.engine(Scripted(), notes=False)
        engine.study = {'questions': [{'id': 'Q1', 'question': 'How fast is binary search for membership queries?'}]}
        self.store.source('Cooking with lentils', 'https://example.invalid/l', 'A recipe.', 'fixture', evidence_type='abstract')
        best, _ = self.store.source('Membership queries by binary search', 'https://example.invalid/m', 'Binary search speed for membership queries.', 'fixture', evidence_type='abstract')
        chosen = engine.worth_reading()
        self.assertEqual(chosen[0]['id'], best)
        self.assertNotIn('Cooking with lentils', [s['title'] for s in chosen])
        self.store.source('Membership queries by binary search, speed in practice', 'https://dev.to/x', 'Binary search speed for fast membership queries.', 'web', evidence_type='pdf_excerpt')
        docs, _ = self.store.source('Binary search', 'https://docs.python.org/3/library/bisect.html', 'Binary search.', 'web', evidence_type='page_text')
        order = [s['id'] for s in engine.worth_reading()]
        self.assertEqual(order[0], docs, 'documentation is read before a blog')

    def test_a_successor_hears_what_was_tried_and_what_to_do_instead(self):
        engine = self.engine(Scripted())
        worker = Worker('researcher-1', 'Find the numbers.')
        worker.stopped, worker.log = 'Repeated identical tool call three times', ['search_web(a) -> no results']
        first = engine.retry_assignment(worker)
        self.assertIn('search_web(a) -> no results', first)
        self.assertIn('other search terms', first)
        worker.task, worker.stopped = first, 'No findings saved in 12 actions'
        second = engine.retry_assignment(worker)
        self.assertEqual(second.count('An earlier researcher stopped'), 1, 'the history does not pile up')
        self.assertIn('save a note', second)


class OutageTests(Fixture):
    async def test_a_server_that_comes_back_costs_no_agent_its_task(self):
        engine = self.engine(Scripted(), seconds=600)
        engine.phase_deadline = time.monotonic() + 600
        engine.request_chat = AsyncMock(side_effect=[HTTPError('Connection failed to model.example: ConnectionRefusedError', True), 'answer'])

        async def no_wait(awaitable, timeout):
            awaitable.close()
            raise TimeoutError
        probes = AsyncMock(side_effect=[HTTPError('Connection failed to model.example: ConnectionRefusedError', True), {'data': []}])
        with patch.object(engine.llm.http, 'json', probes), patch('agen1.engine.asyncio.wait_for', no_wait):
            self.assertEqual(await engine.bounded_chat('lead', []), 'answer')
        self.assertEqual([e['kind'] for e in self.events() if e['kind'] in ('outage', 'recovery')], ['outage', 'recovery'])
        self.assertFalse(engine.server_down)

    async def test_other_errors_are_not_waited_for(self):
        engine = self.engine(Scripted(), seconds=600)
        engine.request_chat = AsyncMock(side_effect=HTTPError('HTTP 400: bad request', False))
        with self.assertRaises(HTTPError):
            await engine.bounded_chat('lead', [])
        self.assertEqual(engine.request_chat.await_count, 1)


class EditorTests(Fixture):
    def catalog(self, engine):
        return engine.label_artifacts([{'caption': 'Speed by size', 'file': 'figures/a.png', 'hypothesis': 'H1', 'made_by': 'engineer'},
                                       {'caption': 'A repeat of it', 'file': 'figures/b.png', 'hypothesis': 'H1', 'made_by': 'engineer'}],
                                      [{'caption': 'Every verdict', 'table': '| a |\n|---|\n| 1 |', 'hypothesis': None, 'made_by': 'engine'}])

    async def test_the_editor_chooses_but_cannot_hide_the_results_table(self):
        engine = self.engine(Planner(editor={'sections': [{'heading': 'When Sorting Pays', 'purpose': 'the results'}], 'leave_out': [
            {'marker': '[[FIGURE 2]]', 'reason': 'It repeats Figure 1.'}, {'marker': '[[TABLE 1]]', 'reason': 'It looks bad.'}], 'charts': []}), decide=True)
        engine.study = {'strategy': {'needs_figures': True, 'paper': []}}
        catalog, blocks, labels = self.catalog(engine)
        markers = [item['marker'] for item in catalog]
        http = engine.llm.http
        http.editor['leave_out'][0]['marker'], http.editor['leave_out'][1]['marker'] = markers[1], markers[2]
        structure, kept, _, _ = await engine.edit(None, catalog, blocks, labels)
        self.assertIn('When Sorting Pays', structure)
        self.assertEqual([item['caption'] for item in kept], ['Speed by size', 'Every verdict'])
        self.assertEqual([item['reason'] for item in engine.left_out], ['It repeats Figure 1.'])

    async def test_a_chart_of_published_numbers_shows_only_numbers_the_sources_give(self):
        engine = self.engine(Scripted(), decide=True)
        source, _ = self.store.source('Timings', 'https://example.invalid/t', 'It took 10 ms, 20 ms, and 1,300 ms.', 'fixture', evidence_type='page_text')
        row = lambda label, value: {'label': label, 'value': value, 'source': source}
        made = engine.literature_charts([{'caption': 'Reported times', 'rows': [row('a', 10), row('b', 20), row('c', 1300), row('d', 99)]}])
        self.assertIn('Published values, not measured here', made[0]['caption'])
        picture = (self.directory / made[0]['file']).read_text()
        self.assertIn('>c<', picture)
        self.assertNotIn('>d<', picture)
        # In a live run the editor credited every value to one wrong source.
        other, _ = self.store.source('Other', 'https://example.invalid/o', 'Method a, method b, and method c were compared.', 'fixture', evidence_type='page_text')
        text = self.store.source('Table', 'https://example.invalid/w', 'RAM: alpha 14.2, beta 18.7, gamma 16.1 GB.', 'fixture', evidence_type='page_text')[0]
        rows = [{'label': label, 'value': value, 'source': other} for label, value in (('Alpha', 14.2), ('Beta 2.5', 18.7), ('Gamma', 16.1))]
        self.assertEqual({r['source'] for r in engine.credited(rows)}, {text})
        self.assertEqual({r['source'] for r in engine.credited([{**r, 'label': 'Delta'} for r in rows])}, {other}, 'the source must name what the values describe')
        self.assertEqual(engine.literature_charts([{'caption': 'Made up', 'rows': [row('a', 10), row('b', 21), row('c', 31)]}]), [])


if __name__ == '__main__':
    unittest.main()
