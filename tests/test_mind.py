"""The lab's mind: it questions itself, hears others who do not know its view, changes its mind for a reason, and never stands in the way of the work."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from agen1 import mind
from agen1.config import Config
from agen1.engine import Engine
from agen1.network import LLM, HTTPError
from agen1.storage import Journal, Store
from agen1.tools import Tools
from tests.test_build import FakeMem0, reply


QUESTION = 'How much faster is an index than a scan?'
FIRST = {'asked': 'Whether an index is worth building.', 'good_answer': 'A factor for each length of list.', 'assumptions': ['The list is searched often.'],
         'answer': 'The index wins by far.', 'sure': 'sure', 'because': 'It skips most items.', 'would_change': 'A scan that keeps up.',
         'ways': [{'way': 'measure', 'for': 'It asks how much.', 'against': 'It explains nothing.'}, {'way': 'test', 'for': 'A clear yes.', 'against': 'Nobody claims anything.'}, {'way': 'sing', 'for': 'x'}],
         'way': 'measure', 'why': 'It asks how much faster', 'would_change_way': 'A result nobody can explain.',
         'questions': [{'question': 'How much faster is the index on 5,000 items?', 'why': 'It is the answer.', 'settle': 'measure'}, {'question': 'Who has measured this before?', 'settle': 'read'},
                       {'question': 'Would anybody still choose a scan?', 'settle': 'ask'}]}
CLOSING = {'answer': 'The index is 100 times faster on long lists.', 'sure': 'sure', 'because': 'M1 measured it.', 'would_change': 'Another machine.',
           'objection': 'Only one length was timed.', 'reply': 'Published runs agree at other lengths.', 'changed': 'The factor was larger than expected.'}
MEASURED = {'hypotheses': [{'id': 'M1', 'kind': 'measurement', 'statement': 'Time per query of both.'}],
            'results': [{'hypothesis': 'M1', 'verdict': 'answered', 'summary': 'The index needs 1 ms, the scan 100 ms.', 'metrics': {'factor': 100}}], 'integrity': {'checks': {'M1': {'met': None}}}}


class Model:
    """Answers for the mind, one thought after the other, and for every other model by its name."""
    def __init__(self, thoughts, others):
        self.thoughts, self.others, self.requests = list(thoughts), others, []

    async def json(self, url, headers=None, body=None, **kwargs):
        if url.endswith('/models'):
            return {'data': [{'id': name} for name in self.others]}
        system, user = [m['content'] for m in body['messages'][:2]]
        who = 'mind' if system.startswith('You are the mind') else body['model']
        self.requests.append({'who': who, 'system': system, 'user': user, 'url': url, 'headers': headers, 'body': body})
        said = self.thoughts.pop(0) if who == 'mind' else self.others[who]
        said = said.pop(0) if isinstance(said, list) else await said() if callable(said) else said
        if isinstance(said, Exception):
            raise said
        return reply(said if isinstance(said, str) else json.dumps(said))

    def shown(self, who):
        return [r['system'] + '\n' + r['user'] for r in self.requests if r['who'] == who]


class Lab(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name) / 'run'

    async def lab(self, *thoughts, others=None, memory=None, **settings):
        """An engine whose mind has these thoughts, and which asks these other models: {name: what it says}."""
        config = Config(QUESTION, self.run_dir, **{'build': True, 'decide': True, 'think': True, 'request_timeout': 5, 'max_output_tokens': 500, 'advisors': ','.join(others or {}) or 'none', **settings})
        config.validate()
        self.model, journal = Model(thoughts, others or {}), Journal(self.run_dir, quiet=True)
        store = Store(self.run_dir, QUESTION, journal)
        self.engine = Engine(config, LLM(config, journal, self.model), Tools(config, store, journal, self.model), store, journal, memory)
        self.engine.phase_deadline = self.engine.build_deadline
        await self.engine.counsel.open()
        self.mind = self.engine.mind
        return self.mind

    def note(self, text, provider='test'):
        source, _ = self.engine.store.source(f'Source of: {text}', f'https://example.invalid/{len(text)}', text, provider, evidence_type='abstract')
        self.engine.store.note(text, [source], 'researcher-1')

    def events(self, *kinds):
        found = [json.loads(line) for line in (self.run_dir / 'events.jsonl').read_text().splitlines()]
        return [e for e in found if e['agent'] == 'mind' and e['kind'] in kinds]


class FirstThoughtTests(Lab):
    async def test_the_question_is_thought_through_before_anything_is_planned(self):
        lab = await self.lab(FIRST)
        entry = await lab.before_plan()
        saved = json.loads((self.run_dir / 'mind.json').read_text())
        self.assertEqual((saved['asked'], saved['way']['id'], [w['way'] for w in saved['way']['weighed']]), ('Whether an index is worth building.', 'measure', ['measure', 'test']))
        self.assertEqual([(q['id'], q['settle'], q['status']) for q in saved['questions']], [('W1', 'measure', 'open'), ('W2', 'read', 'open'), ('W3', 'ask', 'open')])
        self.assertEqual((saved['answer']['sure'], entry['moment']), ('leaning', mind.START), 'nobody is sure before the evidence is in')
        # The planner builds on it, and takes the way that was chosen.
        for words in ('What is really asked: Whether an index is worth building.', 'Way of working: measure (Measure and compare), because It asks how much faster', 'W1 (measure): How much faster'):
            self.assertIn(words, lab.plan_text())
        self.assertEqual(self.engine.chosen_way(), {'way': 'measure', 'why': 'It asks how much faster'})
        self.assertIn(lab.plan_text(), self.engine.planning_request())
        # The ways to choose from were on the table, and a session that is resumed goes on with what was thought.
        self.assertIn('- derive (Derive and check): it fits when', self.model.shown('mind')[0])
        self.assertIsNone(await lab.before_plan())
        again = await self.lab()
        self.assertEqual((await again.before_plan(), again.state['way']['id'], self.model.requests), (None, 'measure', []))

    async def test_researchers_hear_what_it_wants_to_know_and_not_what_it_expects(self):
        lab = await self.lab(FIRST)
        await lab.before_plan()
        said = self.engine.guidance()
        self.assertIn('W2 (read): Who has measured this before?', said)
        self.assertNotIn('W3', said, 'what only others can judge is nothing to look up')
        self.assertNotIn('index wins', said)
        self.assertNotIn('skips most items', self.engine.planning_request())
        # The scientist does: a guess is what an experiment is for.
        self.assertIn('It expects (leaning): The index wins by far.', lab.design_text())

    async def test_what_you_fixed_is_not_up_for_choice(self):
        lab = await self.lab(FIRST, way='derive')
        await lab.before_plan()
        self.assertEqual((lab.state['way']['id'], lab.state['way']['by']), ('derive', 'you'))
        self.assertIn('The way of working is fixed: derive', self.model.shown('mind')[0])
        self.assertNotIn('it fits when', self.model.shown('mind')[0])

    async def test_a_lab_that_only_reads_measures_nothing(self):
        lab = await self.lab(FIRST, build=False)
        await lab.before_plan()
        self.assertEqual({q['settle'] for q in lab.state['questions']}, {'read', 'ask'})
        self.assertEqual(lab.state['way']['id'], 'read')

    async def test_without_thinking_nothing_is_asked_or_told(self):
        lab = await self.lab(FIRST, think=False)
        self.assertEqual([await lab.before_plan(), await lab.before_paper(), lab.plan_text(), lab.open_text(), lab.design_text(), lab.answer_text(), self.model.requests], [None, None, '', '', '', '', []])
        self.assertFalse((self.run_dir / 'mind.json').exists())


class OthersTests(Lab):
    LARGE = {'answer': 'Hashing beats both.', 'because': 'It needs one step.', 'way': 'build', 'sure': 'fairly sure', 'overlooked': 'Sorting takes time.', 'replies': {'W3': 'Yes, for a single search.'}}
    SMALL = {'answer': 'That depends on the length.', 'question': 'How long is the list?', 'sure': 'guess', 'replies': 'none'}

    async def test_everybody_answers_alone_and_their_reasons_are_weighed(self):
        weighed = {'weighed': 'The small one is right that the length matters.', 'answer': 'The index wins on long lists.', 'settled': [{'id': 'w3', 'answer': 'Yes, for a single search.'}],
                   'questions': [{'question': 'From which length on does the index win?', 'settle': 'measure'}, {'question': 'How much faster is the index on 5,000 items', 'settle': 'measure'}]}
        lab = await self.lab(FIRST, weighed, others={'large': self.LARGE, 'small': self.SMALL})
        entry = await lab.before_plan()
        # Nobody was told what the lab thinks, or what anybody else does.
        for name, other in (('large', self.SMALL), ('small', self.LARGE)):
            shown, = self.model.shown(name)
            self.assertIn('W3: Would anybody still choose a scan?', shown)
            self.assertIn(QUESTION, shown)
            for words in ('index wins', 'skips most items', 'It asks how much', other['answer']):
                self.assertNotIn(words, shown, name)
        first, second = self.model.shown('mind')
        self.assertNotIn('Hashing', first)
        for words in ('The index wins by far.', 'Hashing beats both.', 'That depends on the length.', 'do not count heads'):
            self.assertIn(words, second)
        # What it took over, what it kept, and what became a question of its own.
        questions = {q['id']: q for q in lab.state['questions']}
        self.assertEqual((lab.state['answer']['text'], lab.state['way']['id']), ('The index wins on long lists.', 'measure'))
        self.assertEqual((questions['W3']['status'], questions['W3']['answer'], questions['W3']['heard']), ('answered', 'Yes, for a single search.', [{'by': 'large', 'text': 'Yes, for a single search.'}]))
        self.assertEqual((list(questions), questions['W4']['question']), (['W1', 'W2', 'W3', 'W4'], 'From which length on does the index win?'), 'a question it has already is not a new one')
        self.assertEqual([(v['by'], v.get('way')) for v in entry['views']], [('large', 'build'), ('small', None)])
        self.assertIn('heard large, small', self.events('moment')[-1]['summary'])

    async def test_a_reason_of_somebody_else_can_change_its_way(self):
        lab = await self.lab(FIRST, {'weighed': 'The large one is right: nobody can use a number without the tool.', 'way': 'build'}, others={'large': self.LARGE})
        await lab.before_plan()
        self.assertEqual((lab.state['way']['id'], lab.state['way']['why']), ('build', 'The large one is right: nobody can use a number without the tool.'))

    async def test_before_the_paper_they_look_for_the_strongest_objection(self):
        attack = {'objection': 'The scan was never compiled.', 'serious': True, 'check': 'Compile it.', 'sure': 'leaning'}
        lab = await self.lab(CLOSING, {'weighed': 'It is right.', 'objection': 'The scan was never compiled.', 'reply': ''}, others={'large': attack})
        self.note('Published runs report a factor of 90.')
        self.engine.build_report = MEASURED
        entry = await lab.before_paper()
        self.assertIn('The answer to look for objections to: The index is 100 times faster on long lists.', self.model.shown('large')[0])
        self.assertEqual((entry['views'][0]['objection'], entry['views'][0]['serious']), ('The scan was never compiled.', True))
        self.assertEqual((lab.state['answer']['objection'], lab.state['answer']['sure']), ('The scan was never compiled.', 'sure'), 'its own reply still stands')
        self.assertIn('M1 (measurement, answered): Time per query of both.', self.model.shown('mind')[0])

    async def test_an_answer_with_a_doubt_nobody_can_answer_is_not_sure(self):
        lab = await self.lab({**CLOSING, 'reply': ''})
        self.engine.build_report = MEASURED
        await lab.before_paper()
        self.assertEqual(lab.state['answer']['sure'], 'fairly sure')
        self.assertIn('Nobody has a good reply to it, so it stands.', lab.answer_text())

    async def test_an_answer_that_rests_on_an_open_result_is_not_sure(self):
        for change in ({'results': []}, {'results': [{**MEASURED['results'][0], 'verdict': 'inconclusive'}]}, {'integrity': {'checks': {'M1': {'questioned': 'The baseline never ran.'}}}}):
            with self.subTest(change=change):
                lab = await self.lab(CLOSING)
                self.engine.build_report = {**MEASURED, **change}
                await lab.before_paper()
                self.assertEqual(lab.state['answer']['sure'], 'fairly sure')

    async def test_the_answer_is_for_the_writer_and_for_the_studies_to_come(self):
        from agen1.memory import Memory
        store = FakeMem0()
        lab = await self.lab(CLOSING, memory=Memory(store))
        self.engine.build_report = MEASURED
        self.assertEqual(lab.answer_text(), '', 'what it thought earlier is no answer')
        entry = await lab.before_paper()
        self.assertTrue(lab.answer_text().startswith('Answer (sure): The index is 100 times faster on long lists.\nIt rests on: M1 measured it.'))
        self.assertIn('Reply: Published runs agree at other lengths.', lab.answer_text())
        await self.engine.remember_answer()
        self.assertIn("(sure): The index is 100 times faster on long lists. Because: M1 measured it.", store.items[-1]['memory'])
        # Resumed with nothing new, it has its answer already.
        self.assertIsNone(await lab.before_paper())
        self.assertEqual((len(self.model.requests), entry['moment']), (1, mind.ANSWER))

    async def test_what_rests_on_your_files_is_left_out_of_what_others_are_told(self):
        lab = await self.lab()
        self.note('Our sales fell by half.', provider='user')
        self.note('Sales fall in summer.')
        self.assertIn('Our sales fell by half.', lab.findings(5000))
        self.assertNotIn('Our sales', lab.findings(5000, outside=True))
        self.assertIn('Sales fall in summer.', lab.findings(5000, outside=True))
        self.assertEqual(['Our sales' in lab.findings(5000, supplied=True), 'summer' in lab.findings(5000, supplied=True)], [True, False])


class ChangeTests(Lab):
    def plan(self, way, code):
        self.engine.study = {'goal': 'Find out how much faster it is.', 'questions': [], 'strategy': {'way': way, 'needs_code': code, 'decided_by': 'agen1'}}
        self.engine.building = code

    async def test_what_was_read_can_turn_reading_into_measuring(self):
        lab = await self.lab({**FIRST, 'way': 'read'}, {'answer': 'Nobody has measured it.', 'sure': 'sure', 'way': 'measure', 'why': 'No source has a number', 'changed': 'I thought it was known.',
                                                         'settled': [{'id': 'W2', 'answer': 'Nobody.'}, {'id': 'W9', 'answer': 'x'}], 'dropped': [{'id': 'W3', 'why': 'It does not matter.'}]})
        await lab.before_plan()
        self.plan('read', False)
        self.assertIsNone(await lab.after_reading(), 'nothing was read, so there is nothing new to think about')
        self.note('No study reports a number.')
        entry = await lab.after_reading()
        self.assertEqual(entry['turned'], {'from': 'read', 'to': 'measure', 'why': 'No source has a number'})
        self.assertEqual((self.engine.way.id, self.engine.building, self.engine.strategy['needs_code'], self.engine.strategy['way_by']), ('measure', True, True, 'agen1'))
        self.assertEqual(json.loads((self.run_dir / 'plan.json').read_text())['strategy']['way'], 'measure')
        self.assertIn("changes from 'Read and compare' to 'Measure and compare': No source has a number", self.events('decision')[0]['summary'])
        self.assertEqual([(q['id'], q['status']) for q in lab.state['questions']], [('W1', 'open'), ('W2', 'answered'), ('W3', 'dropped')])
        self.assertEqual((lab.state['answer']['sure'], [a['text'] for a in lab.state['history']]), ('fairly sure', ['The index wins by far.']))
        self.assertIn('- before the plan (leaning): The index wins by far.\n- after the reading (fairly sure): Nobody has measured it.', lab.beliefs())

    async def test_it_does_not_change_what_you_chose_or_what_there_is_no_time_for(self):
        for settings, left in (({'way': 'read'}, 3000), ({'build': False}, 3000), ({}, 300)):
            with self.subTest(settings=settings, left=left):
                lab = await self.lab({'answer': 'It is unknown.', 'sure': 'guess', 'way': 'measure', 'why': 'No number'}, **settings)
                self.plan('read', False)
                self.engine.build_deadline = time.monotonic() + left
                self.note(f'No study reports a number, {settings} {left}.')
                self.assertNotIn('turned', await lab.after_reading())
                self.assertEqual((self.engine.way.id, self.engine.building), ('read', False))

    async def test_it_changes_its_way_twice_at_most(self):
        turns = [{'answer': f'Answer {way}.', 'way': way, 'why': f'Because of {way}'} for way in ('explore', 'test', 'build')]
        lab = await self.lab(*turns)
        self.plan('measure', True)
        for i in range(3):
            await lab.after_results(f'M1: result {i}', 'speed 2.0', '')
        self.assertEqual([(m.get('turned') or {}).get('to') for m in lab.state['moments']], ['explore', 'test', None])
        self.assertEqual(self.engine.way.id, 'test')

    async def test_results_are_thought_about_once_and_explained(self):
        measured = 'M1 (measurement, answered): Time.'
        lab = await self.lab({'answer': 'It is 100 times.', 'sure': 'sure', 'surprise': 'So much.', 'explanations': [{'why': 'The scan looks at every item.', 'test': 'Count the steps.'}, {'test': 'nothing'}, 'odd'], 'way': 'measure'})
        self.plan('measure', True)
        self.note('Published runs report a factor of 90.')
        entry = await lab.after_results(measured, 'factor 100', 'The clock is coarse.')
        self.assertIsNone(await lab.after_results(measured, 'factor 100', ''))
        self.assertEqual((entry['surprise'], entry['explanations']), ('So much.', [{'why': 'The scan looks at every item.', 'test': 'Count the steps.'}]))
        self.assertIn('Possible reason: The scan looks at every item. To test it: Count the steps.', lab.explanations_text())
        self.assertIn('The clock is coarse.', self.model.shown('mind')[0])


class TroubleTests(Lab):
    async def test_thinking_takes_only_a_part_of_the_time(self):
        lab = await self.lab(hours=1)
        self.assertEqual(lab.allowance(), 180)
        lab.spent = 460
        self.assertAlmostEqual(lab.allowance(), 80, places=3)
        lab.spent = 530
        self.assertEqual((lab.allowance(), lab.allowance(90)), (0, 90), 'the answer for the paper is still thought through')
        self.engine.phase_deadline = time.monotonic() + 50
        self.assertEqual(lab.allowance(), 0, 'with little time left the work goes first')
        self.assertEqual(self.engine.last_thought, 90)
        for minutes, moment, last in ((6, 0, 0), (12, 36, 30)):
            lab = await self.lab(hours=minutes / 60)
            self.assertEqual((round(lab.allowance()), round(lab.allowance(self.engine.last_thought)), round(self.engine.last_thought)), (moment, last, last), f'{minutes} minutes')

    async def test_a_reply_that_cannot_be_used_is_asked_for_once_more(self):
        lab = await self.lab('I would rather talk.', FIRST)
        self.assertEqual((await lab.before_plan())['way']['id'], 'measure')
        self.assertIn('Your previous reply could not be used', self.model.shown('mind')[1])

    async def test_a_mind_that_does_not_work_never_stops_the_lab(self):
        lab = await self.lab('No.', '[]', HTTPError('HTTP 500: broken'))
        self.assertIsNone(await lab.before_plan())
        self.assertEqual((lab.plan_text(), self.engine.chosen_way(), lab.state['moments']), ('', None, []))
        self.note('One finding.')
        self.assertIsNone(await lab.after_reading())
        self.note('Another one.')
        self.assertIsNone(await lab.after_reading(), 'after two silent moments it is not asked again')
        self.assertEqual(len(self.model.requests), 3)
        self.assertIn('the lab goes on without them', self.events('status')[-1]['summary'])
        self.assertEqual(len(self.events('moment')), 2, 'the log says that each of the two came to nothing')

    async def test_a_fault_in_what_comes_of_a_thought_is_noted_and_left(self):
        lab = await self.lab(FIRST)
        with patch.object(mind.Mind, 'absorb', side_effect=KeyError('way')):
            self.assertIsNone(await lab.before_plan())
        self.assertIn('The thought came to nothing: KeyError', self.events('error')[0]['summary'])

    async def test_strange_values_in_a_thought_do_no_harm(self):
        lab = await self.lab({'answer': ['a', 'list'], 'sure': None, 'way': {'id': 'measure'}, 'ways': 'all', 'assumptions': 'none', 'questions': [None, 'Is this a question at all?', {'question': 7}, {'why': 'x'}], 'settled': ['W1', {'id': None}], 'asked': 5})
        entry = await lab.before_plan()
        self.assertEqual(([q['question'] for q in lab.state['questions']], lab.state['answer'], lab.state['way'], lab.state['asked']), (['Is this a question at all?'], {}, {}, '5'))
        self.assertNotIn('answer', entry)

    def test_a_damaged_file_holds_no_thoughts(self):
        self.run_dir.mkdir()
        for content in ('', '{', '[]', '{"questions": {}, "answer": "yes", "moments": null}', '{"questions": [null, "why", {"id": "W1"}, {"id": "one", "question": "x", "settle": "read", "status": "open"}], "answer": {"text": 5}, "moments": [{}], "history": ["x"]}'):
            (self.run_dir / 'mind.json').write_text(content)
            self.assertEqual({k: v for k, v in mind.load(self.run_dir).items() if v}, {}, content)

    def test_how_sure_it_is_in_words_and_as_a_share(self):
        for said, understood in (('sure', 'sure'), ('Fairly sure', 'fairly sure'), ('not sure', 'guess'), ('uncertain', 'guess'), ('unsure', 'guess'), ('not fully sure', 'leaning'), ('fairly sure, as it follows from M1', 'fairly sure'), ('a guess', 'guess'), ('very confident', 'sure'), ('high', 'sure'), ('low', 'guess'),
                                 ('probably', 'fairly sure'), ('.95', 'sure'), (.5, 'leaning'), ('75%', 'fairly sure'), (30, 'guess'), ('', 'leaning'), (None, 'leaning')):
            self.assertEqual(mind.sureness(said), understood, said)
        self.assertEqual(mind.sureness('sure', 'leaning'), 'leaning')
        self.assertEqual(mind.sureness('a guess', 'fairly sure'), 'guess')

    def test_a_question_with_another_name_or_number_is_another_question(self):
        earlier = 'How much faster is the index on 5,000 items?'
        for question, same in (('How much faster is the index on 5000 items?', True), ('How much faster is an index on 5,000 items, and why?', True), ('How much faster is the index on 50 items?', False),
                               ('How much faster is the scan on 5,000 items?', False), ('How much faster is the index on 5,000 items in PyPy?', False), ('Why is that so?', False)):
            self.assertEqual(mind.repeats(question, earlier), same, question)

    async def test_its_list_of_questions_has_an_end(self):
        subjects = 'apples bridges clocks dragons engines forests glaciers harbours islands jungles kettles lanterns mirrors novels oceans'.split()
        lab = await self.lab(*({'answer': 'x', 'questions': [{'question': f'What is known about {subject} and their history?', 'settle': 'read'} for subject in part]} for part in (subjects[:7], subjects[7:])))
        await lab.before_plan()
        self.note('Something was read.')
        await lab.after_reading()
        self.assertEqual((len(lab.open()), len(lab.state['questions'])), (mind.MOST_OPEN, mind.MOST_OPEN))
        self.assertLess(len(lab.open_text(300)), 300)


if __name__ == '__main__':
    unittest.main()
