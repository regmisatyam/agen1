"""The lab working by itself: other ways around failures, ideas for what comes next, going on with them, and what it learns."""
import asyncio
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import time
import unittest
from unittest.mock import AsyncMock, patch

from agen1 import autopilot, ideas, storage
from agen1.builder import BuildPhase, revise_hypotheses
from agen1.cli import main
from agen1.interactive import Session
from agen1.network import HTTPError
from tests.test_build import DemoHTTP, Fixture, Scripted, reply
from tests.test_workplan import DONE, MANIFEST, plan, task


def way(title, **fields):
    return {'tool': 'propose', 'args': {'title': title, 'how': f'First try it on ten rows: {title}', 'why': 'It avoids the cause.', **fields}}


def finish(reason='done', **fields):
    return {'tool': 'finish', 'args': {'reason': reason, **fields}}


SEARCH = {'tool': 'search_papers', 'args': {'query': 'another way'}}
STUCK = {'tool': 'read_file', 'args': {'path': 'missing.txt'}}


class Lab(Scripted):
    """Scripted engineers and lead, and a scout that follows `searches`: one list of actions for each search."""
    dead = False

    def __init__(self, searches=(), lessons=(), **scripts):
        super().__init__(**scripts)
        self.searches, self.lessons, self.asked, self.reviews = [list(s) for s in searches], list(lessons), [], []

    async def json(self, url, **kwargs):
        if url.endswith('/chat/completions'):
            messages = kwargs['body']['messages']
            if messages[0]['content'].startswith('You are the scout'):
                if self.dead:
                    raise HTTPError('server down')
                if not any(m['role'] == 'assistant' for m in messages):
                    self.asked.append(messages)
                    self.now = self.searches.pop(0) if self.searches else []
                return reply(json.dumps(self.now.pop(0) if self.now else finish()))
            if messages[0]['content'].startswith('You look back'):
                self.reviews.append(messages[1]['content'])
                return reply(json.dumps({'lessons': self.lessons}))
        return await super().json(url, **kwargs)


class LabFixture(Fixture):
    def setUp(self):
        super().setUp()
        root = Path(self.temp.name)
        environment = patch.dict(os.environ, {'AGEN1_LESSONS': str(root / 'lessons.json'), 'AGEN1_FEEDBACK': str(root / 'feedback.json'), 'AGEN1_SETTINGS': str(root / 'settings.json')})
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop('AGEN1_AUTOPILOT', None)

    def lab(self, http, **overrides):
        """An engine with an hour, in the middle of its work."""
        engine = self.engine(http, **{'seconds': 3600, 'autopilot': 'on', **overrides})
        engine.phase_deadline = time.monotonic() + 3400
        engine.pause = AsyncMock()
        return engine

    def listed(self, *fields):
        return [tuple(i.get(f) for f in fields) if len(fields) > 1 else i.get(fields[0]) for i in ideas.load(self.directory)]


class IdeaTests(LabFixture):
    def setUp(self):
        super().setUp()
        self.directory.mkdir()

    def test_an_idea_is_listed_once_and_a_dismissed_one_does_not_come_back(self):
        first = [ideas.normalize(item, 'next', {'S1'}) for item in (
            {'title': 'Measure recall with 1 bit per dimension', 'how': 'Quantize and search.', 'sources': ['S1', 'Sunknown'], 'gain': 'A limit.'}, {'title': 'No plan'}, 'not an idea')]
        self.assertEqual(first[1:], [None, None], 'without a plan it is a topic, not an idea')
        self.assertEqual(first[0]['sources'], ['S1'])
        self.assertEqual([i['id'] for i in ideas.add(self.directory, first[:1], iteration=1)], ['I1'])
        ideas.dismiss(self.directory, 'i1')
        again = ideas.normalize({'title': 'Measure the recall with 1 bit per dimension', 'how': 'x'}, 'next')
        self.assertEqual(ideas.add(self.directory, [again]), [])
        other = ideas.normalize({'title': 'Compare two rerankers on the same hits', 'how': 'x'}, 'next')
        self.assertEqual([i['id'] for i in ideas.add(self.directory, [other, other])], ['I2'], 'one list may hold the same idea twice')

    def test_what_you_choose_waits_in_the_order_you_chose_it(self):
        ideas.add(self.directory, [ideas.normalize({'title': t, 'how': 'x'}, 'next') for t in ('Alpha beta gamma', 'Delta epsilon zeta')])
        with patch('agen1.ideas.now', side_effect=[f'2026-12-22T10:00:0{i}+00:00' for i in range(9)]):
            own = ideas.add_own(self.directory, '  Try it with\n shorter lists  ')
            ideas.choose(self.directory, 2)
        self.assertEqual((own['id'], own['title'], own['status'], own['by']), ('I3', 'Try it with shorter lists', 'chosen', 'you'))
        self.assertEqual([i['id'] for i in ideas.waiting(self.directory)], ['I3', 'I2'])
        ideas.update(self.directory, 'I3', status='working')
        self.assertEqual(ideas.choose(self.directory, 'I3')['status'], 'working', 'work that has begun is not queued again')
        self.assertEqual([ideas.named(self.directory, text) for text in (None, '', 'I want larger models')], [None] * 3)
        self.assertEqual(ideas.named(self.directory, ' i2 ')['title'], 'Delta epsilon zeta')
        with self.assertRaisesRegex(ValueError, 'No idea I9; this run has I1, I2, I3'):
            ideas.named(self.directory, 'I9')
        with self.assertRaises(ValueError):
            ideas.add_own(self.directory, '  ')

    def test_lessons_hold_for_every_run_and_the_newest_come_first(self):
        self.assertEqual(len(ideas.note_lessons(['Install pandas before the first script that needs it.', 'Install pandas before the first script which needs it.', ''], run='a')), 1)
        ideas.note_lessons([f'Lesson {word} about {word}ing the {word}er' for word in ('bak', 'min', 'test', 'driv')], run='b')
        self.assertEqual([len(ideas.lessons()), ideas.lessons()[0]['run']], [5, 'a'])
        text = ideas.lessons_text(ideas.lessons(), 220)
        self.assertIn('driving', text)
        self.assertNotIn('pandas', text)
        self.assertEqual(ideas.lessons_text(ideas.lessons(), 40), '')
        self.assertTrue(ideas.forget(ideas.lessons()[0]['text']))
        self.assertFalse(ideas.forget('never noted'))
        ideas.note_lessons([f'{chr(97 + i % 26) * 5}{i} {i} unique{i}' for i in range(40)])
        self.assertEqual(len(ideas.lessons()), ideas.MAX_LESSONS)

    def test_a_damaged_file_is_an_empty_list(self):
        (self.directory / ideas.FILE).write_text('{"not": "a list"')
        self.assertEqual(ideas.load(self.directory), [])
        (self.directory / ideas.MODE_FILE).write_text('[]')
        self.assertEqual(ideas.mode(self.directory, 'suggest'), 'suggest')
        ideas.set_mode(self.directory, 'off')
        self.assertEqual(ideas.mode(self.directory, 'on'), 'off')
        with self.assertRaises(ValueError):
            ideas.set_mode(self.directory, 'always')


class ScoutTests(LabFixture):
    async def test_a_search_reads_then_proposes_and_nothing_else(self):
        http = Lab([[SEARCH, {'tool': 'shell', 'args': {'command': 'rm -rf .'}}, way('Use the small split of the dataset', sources=['S1']), way('Use the SMALL split of the dataset'), finish('That should do.')]])
        engine = self.lab(http)
        found = await engine.scout.fallback('Another way', 'Task 1: the download needs 400 GB', 600)
        self.assertEqual([(i['id'], i['kind'], i['title'], i['sources']) for i in found], [('I1', 'fallback', 'Use the small split of the dataset', [])])
        self.assertEqual(engine.scout.reason, 'That should do.')
        self.assertIn('the download needs 400 GB', http.asked[0][1]['content'])
        self.assertEqual([e['data']['tool'] for e in self.events('tool_call') if e['agent'] == 'scout-1'], ['search_papers', 'shell', 'propose', 'propose', 'finish'])
        self.assertEqual([e['summary'] for e in self.events('error')], ["ValueError: The scout has no tool 'shell'"])
        self.assertIn('already on the list', json.dumps(self.events('tool_result')))

    async def test_the_scout_names_what_comes_next_or_says_why_nothing_does(self):
        http = Lab([[way('Vary the list length'), way('Vary the key type'), finish('Length matters more.', next='I2')], [finish('The question is answered.')], [way('A third idea entirely'), finish('ok')]])
        engine = self.lab(http)
        self.assertEqual(len(await engine.scout.suggest(600)), 2)
        self.assertEqual([i['id'] for i in ideas.load(self.directory) if i.get('pick')], ['I2'])
        self.assertEqual(autopilot.decide(engine, 'on')['idea'], 'I2')
        await engine.scout.suggest(600)
        self.assertEqual([i['id'] for i in ideas.load(self.directory) if i.get('pick')], [], 'an earlier pick does not outlive the look that withdrew it')
        self.assertEqual(autopilot.decide(engine, 'on')['end'], 'The question is answered.')
        await engine.scout.suggest(600)
        self.assertEqual([i['id'] for i in ideas.load(self.directory) if i.get('pick')], ['I3'], 'without a word on it, the first proposal is next')

    async def test_a_dead_model_costs_three_tries_and_leaves_ideas_made_by_rule(self):
        http = Lab()
        http.dead = True
        engine = self.lab(http)
        with patch('agen1.engine.OUTAGE_WAIT', 0):
            self.assertEqual(await engine.scout.suggest(600), [])
        self.assertEqual(engine.scout.reason, '3 failed steps in a row')
        self.assertTrue(self.events('finished')[-1]['data']['failed'])
        (self.directory / 'hypotheses.json').write_text(json.dumps({'hypotheses': [{'id': 'H1', 'statement': 'Caching halves latency.'}]}))
        # That the paper is a mere list and nothing was noted is said elsewhere: it is no idea.
        (self.directory / 'summary.json').write_text(json.dumps({'model_synthesis': False, 'notes': 0}))
        made = engine.scout.suggest_by_rule()
        self.assertEqual([(i['by'], i['status']) for i in made], [('rule', 'new')])
        self.assertIn('H1', made[0]['title'])
        self.assertNotIn('idea', autopilot.decide(engine, 'on'), 'the lab does not go on by itself with what no one thought about')

    async def test_a_search_is_only_made_when_there_is_time_and_you_want_one(self):
        engine = self.lab(Lab())
        self.assertAlmostEqual(engine.scout.allowance(), .1 * engine.remaining(), delta=1)
        ideas.set_mode(self.directory, 'off')
        self.assertEqual(engine.scout.allowance(), 0, 'the setting can change while the run works')
        ideas.set_mode(self.directory, 'suggest')
        self.assertGreater(engine.scout.allowance(), 0)
        engine.phase_deadline = time.monotonic() + 1000
        self.assertEqual(engine.scout.allowance(), 0)

    async def test_the_lab_learns_from_what_went_wrong_and_only_from_that(self):
        http = Lab(lessons=['Install pandas before the first script that needs it.', 5, 'a', 'b', 'c'])
        engine = self.lab(http)
        engine.journal.event('coordinator', 'start', 'Research topic', hours=1)
        self.assertEqual(await engine.scout.look_back(), [])
        self.assertEqual(http.reviews, [], 'a session without trouble teaches nothing')
        for i in range(3):
            engine.journal.event('engineer-1', 'tool_call', 'Calling shell: python3 a.py', tool='shell', args={'command': 'python3 a.py'})
            engine.journal.event('engineer-1', 'tool_result', 'shell completed', result={'exit_code': 1, 'output': f"line {i}\nModuleNotFoundError: No module named 'pandas'"})
        engine.journal.event('supervisor', 'intervention', 'engineer-1 repeats itself')
        self.assertEqual(len(await engine.scout.look_back()), 3)
        self.assertIn("3 times, shell: python3 a.py -> exit 1: ModuleNotFoundError: No module named 'pandas'", http.reviews[0])
        self.assertIn('Install pandas', (Path(self.temp.name) / 'lessons.json').read_text())
        later = self.lab(Lab())
        later.lessons = ideas.lessons()
        self.assertIn('Install pandas before the first script', later.guidance(4000))
        self.assertLessEqual(len(later.guidance(1000)), 1000)


class AutopilotTests(LabFixture):
    async def test_who_decides_what_comes_next(self):
        engine = self.lab(Lab())
        ideas.add(self.directory, [ideas.normalize({'title': t, 'how': 'x'}, 'next') for t in ('Alpha beta gamma', 'Delta epsilon zeta')])
        ideas.pick(self.directory, 'I1')
        self.assertEqual({k: v for k, v in autopilot.decide(engine, 'on').items() if k != 'tokens'}, {'idea': 'I1', 'title': 'Alpha beta gamma', 'chosen_by': 'autopilot'})
        self.assertEqual(autopilot.decide(engine, 'suggest')['end'], 'What comes next is your choice')
        ideas.choose(self.directory, 'I2')
        for mode in ideas.MODES:
            self.assertEqual([autopilot.decide(engine, mode)[k] for k in ('idea', 'chosen_by')], ['I2', 'you'], f'your choice comes first with autopilot {mode}')
        engine.deadline = time.monotonic() + 600
        self.assertEqual([autopilot.decide(engine, 'on')[k] for k in ('end', 'waiting')], ['10 min left is too little for another round', 'I2'])
        with patch.multiple(engine.config, look_ahead=True, hours=.25):
            self.assertEqual([autopilot.decide(engine, 'on')[k] for k in ('end', 'waiting')], ['What comes next is your choice', 'I2'], 'you only asked for ideas')
        engine.deadline = time.monotonic() + 3600
        engine.config.max_tokens, engine.llm.tokens = 1000, 950
        self.assertEqual(autopilot.decide(engine, 'on')['end'], 'The token budget is used up')
        engine.config.max_tokens = 0
        engine.stop.set()
        self.assertEqual(autopilot.decide(engine, 'on')['end'], 'You stopped the run')

    async def test_after_two_ideas_in_vain_the_next_one_is_yours_to_choose(self):
        engine = self.lab(Lab())
        ideas.add(self.directory, [ideas.normalize({'title': t, 'how': 'x'}, 'next') for t in ('Alpha beta', 'Gamma delta', 'Epsilon zeta', 'Eta theta')])
        for number, status in ((1, 'done'), (2, 'failed'), (3, 'failed')):
            ideas.update(self.directory, f'I{number}', status=status, taken=number + 1)
        ideas.pick(self.directory, 'I4')
        self.assertIn('decided nothing', autopilot.decide(engine, 'on')['end'])
        ideas.choose(self.directory, 'I4')
        self.assertEqual(autopilot.decide(engine, 'on')['idea'], 'I4')
        ideas.update(self.directory, 'I4', status='done', taken=5)
        self.assertEqual(autopilot.in_vain(self.directory), 0)

    async def test_the_time_and_tokens_you_gave_cover_every_round(self):
        whole = self.lab(Lab(), max_tokens=1000, hypotheses=['Mine']).config
        following = autopilot.next_round(whole, {'next': {'idea': 'I3', 'tokens': 400}}, 1800, 400)
        self.assertEqual((following.refine, following.hours, following.max_tokens, following.hypotheses, following.run_dir), ('I3', .5, 600, [], whole.run_dir))
        self.assertEqual((whole.refine, whole.max_tokens), (None, 1000))
        self.assertIsNone(autopilot.next_round(whole, {'next': {'end': 'Nothing is worth it'}}, 10, 0))
        self.assertIsNone(autopilot.next_round(whole, {'next': {'idea': 'I3'}}, 3500, 0), 'no time is left')


class OtherWayTests(LabFixture):
    async def build(self, http, **overrides):
        engine = self.lab(http, **overrides)
        phase = BuildPhase(engine)
        phase.review = AsyncMock(return_value=None)
        # These builds register no figures; what counts here is which hypotheses still need a result.
        phase.work_left = lambda: ', '.join(phase.tools.doubted() + phase.tools.untested())
        # The benchmark is there already, so that the build begins with the lead's own first step.
        (phase.tools.project / 'benchmarks.json').write_text(MANIFEST['args']['content'])
        try:
            with patch('agen1.builder.TASK_ERROR_LIMIT', 1):
                await asyncio.wait_for(phase.run(), 40)
        finally:
            await engine.tools.processes.stop_all() if hasattr(engine.tools, 'processes') else None
        return engine, phase

    def lead_prompts(self, http):
        return [messages[1]['content'] for messages in http.prompts['lead']]

    async def test_after_two_failures_the_lead_gets_another_way_instead_of_a_third_try(self):
        http = Lab([[SEARCH, way('Use the ready-made wheel', changes='Nothing.'), finish('Best option')]],
                   actions=[STUCK, STUCK, finish('It works')],
                   lead=[plan(task('Compile it', hypothesis='H1')), plan(task('Compile it again', hypothesis='H1')), plan(task('Install the wheel', idea='I1')), DONE])
        engine, phase = await self.build(http)
        self.assertEqual(self.listed('id', 'kind', 'status', 'outcome'), [('I1', 'fallback', 'done', 'It works')])
        asked = http.asked[0][1]['content']
        for part in ('#1 [failed]', '#2 [failed]', 'Compile it again', 'missing.txt', 'The registered designs it is about'):
            self.assertIn(part, asked)
        prompts = self.lead_prompts(http)
        self.assertNotIn('scout', prompts[1])
        self.assertIn("The lab's scout looked for other ways around what failed, best first:\nI1: Use the ready-made wheel", prompts[2])
        self.assertIn('"idea":"I1"', prompts[2])
        self.assertNotIn("The lab's scout looked", prompts[3], 'the lead is told once')
        self.assertEqual(phase.searches, 1)

    async def test_replies_the_engine_could_not_read_are_no_reason_to_look_for_another_way(self):
        http = Lab([[way('Never asked for')]], actions=['no action', 'still none'] * 12, lead=[plan(task('One')), plan(task('Two')), DONE])
        with patch('agen1.engine.Engine.act_on_plan', AsyncMock(return_value=None)):
            engine, phase = await self.build(http)
        self.assertEqual({r['outcome'] for r in phase.reports[:2]}, {'failed'})
        self.assertEqual((http.asked, self.listed('id')), ([], []))

    async def test_what_blocks_a_task_is_looked_into_at_once(self):
        http = Lab([[way('Use the open mirror of the corpus'), finish('ok')]], actions=[finish('Blocked: the dataset is behind a login')], lead=[plan(task('Fetch the corpus')), DONE])
        await self.build(http)
        self.assertIn('Another way past what blocks', json.dumps(self.events('assignment')))
        self.assertIn('behind a login', http.asked[0][1]['content'])
        self.assertIn('Use the open mirror', self.lead_prompts(http)[1])

    async def test_with_autopilot_off_nothing_is_looked_for(self):
        http = Lab([[way('Never asked for')]], actions=[finish('Blocked: no data')], lead=[plan(task('Fetch')), DONE])
        await self.build(http, autopilot='off')
        self.assertEqual((http.asked, self.listed('id')), ([], []))

    async def test_a_way_you_choose_reaches_the_lead_while_the_build_runs(self):
        def choose(messages):
            ideas.add(self.directory, [ideas.normalize({'title': 'Sample ten thousand rows', 'how': 'Take every hundredth row.'}, 'fallback')])
            ideas.choose(self.directory, 'I1')
            return finish('Step finished')
        http = Lab(actions=[choose, finish('Sampled')], lead=[plan(task('First'), task('Second')), plan(task('Sample', idea='I1')), DONE])
        engine, phase = await self.build(http)
        self.assertIn('The user chose this from the list of ideas:\nI1: Sample ten thousand rows', self.lead_prompts(http)[1])
        self.assertNotIn('The user chose this', self.lead_prompts(http)[2])
        self.assertEqual(self.listed('status'), ['done'])

    async def test_an_undecided_hypothesis_gets_one_second_look(self):
        record = lambda verdict: {'tool': 'record_result', 'args': {'hypothesis': 'H1', 'verdict': verdict, 'summary': 'Measured twenty times; the spread is wider than the effect.', 'metrics': {}}}
        http = Lab([[way('Pair the trials by seed'), finish('Pairing removes the spread')]], actions=[record('inconclusive'), finish('Recorded'), record('inconclusive'), finish('Recorded again')],
                   lead=[plan(task('Measure', hypothesis='H1')), plan(task('Measure in pairs', hypothesis='H1', idea='I1')), DONE])
        engine, phase = await self.build(http, follow_ups=0)
        self.assertEqual(len(http.asked), 1, 'the second undecided result stands')
        self.assertIn('H1 stayed undecided. What was recorded: Measured twenty times', http.asked[0][1]['content'])
        self.assertIn('H1 is still undecided', self.lead_prompts(http)[1])
        self.assertIn('Then record the result again', self.lead_prompts(http)[1])
        self.assertEqual(len(phase.tools.results), 2)

    async def test_researchers_that_fail_twice_get_what_the_scout_found(self):
        http = Lab([[way('Search the proceedings by author'), finish('ok')]])
        engine = self.lab(http)
        state = type('State', (), {'name': 'researcher-1', 'task': 'Find the numbers' + '\n\nSecond attempt.', 'stopped': '3 failed steps in a row', 'log': ['search_web: x'], 'failed': True, 'last_error': ''})()
        found = await engine.other_ways([state])
        self.assertEqual([i['status'] for i in ideas.load(self.directory)], ['working'])
        again = engine.retry_assignment(state, found)
        self.assertIn('best first:\nI1: Search the proceedings by author', again)
        self.assertEqual(await engine.other_ways([state]), [], 'once a session')


class IdeaIterationTests(LabFixture):
    def test_an_idea_adds_to_the_study_and_leaves_its_results_alone(self):
        previous = [{'id': f'H{i}', 'statement': f'Statement {i}', 'metric': 'm', 'goal': 'max', 'target': 1} for i in range(1, 5)]
        results = {'H1': {'verdict': 'supported'}, 'H2': {'verdict': 'refuted'}, 'H3': {'verdict': 'inconclusive'}}
        items = [{'statement': 'New one', 'metric': 'n'}, {'revises': 'H2', 'statement': 'Statement 2, but true'}, {'revises': 'H3', 'statement': 'Statement 3, paired'}]
        found = {h['id']: h for h in revise_hypotheses(items, previous, results, (), 3, 'I7')}
        self.assertEqual({hid: (h['statement'], h.get('idea')) for hid, h in found.items() if hid in ('H1', 'H2', 'H3')},
                         {'H1': ('Statement 1', None), 'H2': ('Statement 2', None), 'H3': ('Statement 3, paired', 'I7')}, 'a refuted hypothesis is a result')
        self.assertNotIn('H4', found, 'what was never tested makes room')
        self.assertIn(('New one', 'I7'), [(h['statement'], h['idea']) for h in found.values() if h.get('idea')])

    def command(self, *args):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            code = main([*args])
        return code, out.getvalue()

    def test_the_demo_goes_on_with_its_own_idea_and_stops_when_nothing_is_left(self):
        run_dir = str(self.directory)
        code, out = self.command('run', 'Can binary search speed up membership queries?', '--demo', '--hours', '1', '--memory', 'off', '--run-dir', run_dir)
        self.assertEqual(code, 0, out[-3000:])
        self.assertEqual(self.listed('id', 'status', 'taken'), [('I1', 'done', 2)])
        self.assertIn('Going on with I1, the most promising idea', out)
        self.assertIn('The run ends here: DEMO: nothing else is worth the time.', out)
        summary = json.loads((self.directory / 'summary.json').read_text())
        self.assertEqual((summary['iteration'], sorted(summary['build']['results'])), (2, ['H1', 'H2']))
        self.assertEqual(summary['next']['end'], 'DEMO: nothing else is worth the time.')
        hypotheses = json.loads((self.directory / 'hypotheses.json').read_text())['hypotheses']
        self.assertEqual([(h['id'], h.get('idea')) for h in hypotheses], [('H1', None), ('H2', 'I1')])
        paper = (self.directory / 'paper.md').read_text()
        self.assertIn('**Iteration:** 2, taking up I1, which the lab chose itself', paper)
        self.assertIn('- H1: ', paper)
        self.assertTrue((self.directory / 'iterations' / '1' / 'paper.md').is_file())
        # What follows is asked of the same finished run.
        before = paper
        code, out = self.command('run', '--demo', '--run-dir', run_dir, '--next', '--seconds', '60', '--memory', 'off', '--autopilot', 'suggest')
        self.assertEqual(code, 0, out[-3000:])
        self.assertEqual((self.directory / 'paper.md').read_text(), before, '--next leaves the study as it is')
        summary = json.loads((self.directory / 'summary.json').read_text())
        self.assertEqual((sorted(summary['build']['results']), summary['next']['end']), (['H1', 'H2'], 'What comes next is your choice'))
        code, out = self.command('run', '--demo', '--run-dir', run_dir, '--refine', 'I9', '--seconds', '60')
        self.assertEqual((code, 'No idea I9' in out), (1, True))
        self.assertFalse((self.directory / 'iterations' / '2').exists(), 'an unknown idea archives nothing')

    async def test_an_idea_that_reading_answers_needs_no_experiment(self):
        http = Lab([[finish('Enough.')]], scientist=json.dumps({'hypotheses': [], 'no_experiment': 'The survey of 2024 answers it.'}))
        report = {'hypotheses': [{'id': 'H1', 'statement': 'Old'}], 'results': [{'hypothesis': 'H1', 'verdict': 'refuted', 'statement': 'Old', 'summary': 's', 'metrics': {}}],
                  'benchmarks': [], 'builder': 'done', 'files': [], 'tasks': [], 'restarts': 0, 'project': 'project'}
        engine = self.lab(http, refine='I1', research_time='20%', max_restarts=0, decide=True)
        for name, data in (('build.json', report), ('results.json', report['results']), ('hypotheses.json', {'hypotheses': report['hypotheses']})):
            (self.directory / name).write_text(json.dumps(data))
        (self.directory / 'paper.md').write_text('# Old paper\n\n## Limitations\nx')
        ideas.add(self.directory, [ideas.normalize({'title': 'Has anybody measured this on disks?', 'how': 'Look for studies.'}, 'next')])
        engine.synthesize = AsyncMock(return_value=True)
        await asyncio.wait_for(engine.run(), 40)
        self.assertEqual(engine.build_report['results'][0]['verdict'], 'refuted', 'the paper still has the results of before')
        self.assertEqual(engine.declined, 'The survey of 2024 answers it.')
        status, outcome = self.listed('status', 'outcome')[0]
        self.assertEqual((status, 'no experiment' in outcome), ('done', True))
        self.assertIn('This iteration takes up one idea', http.prompts['planner'][0][1]['content'])

    async def test_a_model_that_forms_no_hypothesis_gets_the_idea_itself_tested(self):
        engine = self.lab(Lab(scientist='no JSON at all'), refine='I1')
        (self.directory / 'hypotheses.json').write_text(json.dumps({'hypotheses': [{'id': 'H1', 'statement': 'Old'}]}))
        (self.directory / 'results.json').write_text(json.dumps([{'hypothesis': 'H1', 'verdict': 'supported', 'summary': 's'}]))
        (self.directory / 'paper.md').write_text('# Old paper')
        ideas.add(self.directory, [ideas.normalize({'title': 'Short lists favour a scan', 'how': 'Time lists of 4.'}, 'next')])
        engine.start_iteration()
        found = await BuildPhase(engine).hypothesize()
        self.assertEqual([(h['id'], h['statement'], h.get('idea')) for h in found if h.get('idea')], [('H2', 'Short lists favour a scan', 'I1')])
        self.assertIn('H1', [h['id'] for h in found])

    async def test_a_stopped_idea_waits_for_its_turn_again(self):
        engine = self.lab(Lab(), refine='I1')
        (self.directory / 'paper.md').write_text('# Old paper')
        ideas.add(self.directory, [ideas.normalize({'title': 'Alpha beta gamma', 'how': 'x'}, 'next')])
        engine.start_iteration()
        self.assertEqual(self.listed('status'), ['working'])
        engine.stop.set()
        engine.conclude_idea()
        self.assertEqual(self.listed('status'), ['chosen'])
        engine.stop.clear()
        engine.conclude_idea()
        self.assertEqual(self.listed('status'), ['failed'], 'nothing was found out')


class StopTests(LabFixture):
    async def test_a_stop_from_outside_writes_the_paper_and_a_second_one_ends_at_once(self):
        engine = self.lab(DemoHTTP(), research_time='90%')
        held = asyncio.Event()

        async def synthesize():
            held.set()
            await asyncio.sleep(30)
        engine.synthesize = synthesize
        session = asyncio.create_task(engine.run())
        await asyncio.sleep(.1)
        storage.request_stop(self.directory)
        await asyncio.wait_for(held.wait(), 20)
        self.assertTrue(engine.stop.is_set())
        self.assertFalse((self.directory / storage.STOP).exists(), 'a stop is used once')
        storage.request_stop(self.directory)
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(session, 10)

    def test_the_lock_says_whether_a_run_is_going_on(self):
        self.directory.mkdir()
        self.assertFalse(storage.running(self.directory))
        with storage.run_lock(self.directory):
            self.assertTrue(storage.running(self.directory))
            with self.assertRaisesRegex(ValueError, 'Another research process'), storage.run_lock(self.directory):
                pass
        self.assertFalse(storage.running(self.directory))


class CommandTests(LabFixture):
    def setUp(self):
        super().setUp()
        self.directory.mkdir()
        (self.directory / 'state.json').write_text(json.dumps({'topic': 'Membership queries', 'sources': {}, 'notes': []}))
        (self.directory / 'events.jsonl').write_text('')

    command = IdeaIterationTests.command

    def test_ideas_and_stop_from_another_terminal(self):
        run_dir = str(self.directory)
        self.assertIn('No ideas yet', self.command('ideas', run_dir)[1])
        self.assertIn('I1 [chosen] Try shorter lists', self.command('ideas', run_dir, '--add', 'Try shorter lists')[1])
        self.assertIn('I1 [dismissed]', self.command('ideas', run_dir, '--dismiss', 'I1')[1])
        self.assertIn('--refine I1', self.command('ideas', run_dir, '--choose', '1')[1])
        self.assertEqual(self.command('ideas', run_dir, '--choose', 'I7')[0], 1)
        self.command('ideas', run_dir, '--autopilot', 'suggest')
        self.assertEqual(ideas.mode(self.directory), 'suggest')
        self.assertEqual(self.command('stop', run_dir)[0], 1, 'nothing is running')
        with storage.run_lock(self.directory):
            self.assertEqual(self.command('stop', run_dir)[0], 0)
        self.assertTrue(storage.take_stop(self.directory))
        self.assertFalse(storage.take_stop(self.directory))

    def test_next_needs_a_run_and_nothing_else_to_do(self):
        code, out = self.command('run', 'A question', '--demo', '--next', '--run-dir', str(self.directory / 'new'))
        self.assertEqual((code, '--next needs --run-dir of an earlier run' in out), (1, True))
        code, out = self.command('run', '--demo', '--next', '--refine', '--run-dir', str(self.directory))
        self.assertEqual((code, 'leave out --refine' in out), (1, True))

    def test_the_interactive_session_lists_adds_and_drops_ideas(self):
        out = io.StringIO()
        session = Session([], stdout=out)
        session.last_run = self.directory
        with patch('agen1.interactive.Path', side_effect=lambda *a: Path(self.temp.name) / 'nowhere' if a == ('runs',) else Path(*a)):
            for line in ('/ideas', '/ideas Try shorter lists', '/ideas', '/ideas dismiss I1', '/autopilot suggest', '/autopilot', '/autopilot perhaps', '/next'):
                session.handle(line)
        text = out.getvalue()
        for part in ('no ideas yet', 'I1 is on the list of run', 'I1   chosen    Try shorter lists', 'Dropped I1', 'Autopilot suggests', 'Autopilot: suggest', 'must be one of on, suggest, off', 'has no paper yet'):
            self.assertIn(part, text)
        self.assertEqual(json.loads((Path(self.temp.name) / 'settings.json').read_text()), {'autopilot': 'suggest'})


if __name__ == '__main__':
    unittest.main()
