"""Ways of working: a study is measured, tested, explored, built, derived, repeated, or read, whichever suits its question, and each kind of aim keeps its own words."""
import json
from pathlib import Path
import unittest

from agen1 import aims, criteria, refine, ways
from agen1.activity import Activity
from agen1.builder import normalize_hypotheses, revise_hypotheses
from agen1.config import Config
from agen1.demo import DemoHTTP
from agen1.strategy import normalize_strategy, paper_structure
from agen1.ways import KINDS, WAYS
from tests.test_build import Fixture


def aim(kind, number=1, **fields):
    return {'id': f'{KINDS[kind].letter}{number}', **({} if kind == 'hypothesis' else {'kind': kind}), 'statement': 'Something about it.', 'metric': 'value', **fields}


class WordTests(unittest.TestCase):
    def test_a_question_says_what_it_wants(self):
        for topic, way in (('How much faster is an index than a scan?', 'measure'), ('Which of these databases is the fastest?', 'measure'), ('Compare four public search indexes', 'measure'),
                           ('Does sleep loss slow down reactions?', 'test'), ('Why do larger batches train worse?', 'test'), ('Which settings control grokking?', 'explore'), ('What does a small transformer learn about sorting?', 'explore'),
                           ('Design a compact format for nested documents', 'build'), ('How could SQL be extended for streams?', 'build'), ('Derive a bound on the error of a Bloom filter', 'derive'), ('Prove that this sort is stable', 'derive'),
                           ('Can the result of Smith et al. be reproduced?', 'replicate'), ('Replicate the lottery ticket experiments', 'replicate')):
            self.assertEqual(ways.rule_way(topic), way, topic)

    def test_a_way_is_understood_by_other_words(self):
        for said, way in (('measure', 'measure'), ('Measure and compare', 'measure'), ('EXPLORE, then test', 'explore'), ('Benchmarking? No: a comparison', 'measure'), ('literature review', 'read'), ('reproduce', 'replicate'), ('a proof', 'derive'),
                          ('sing', ''), ('', ''), (None, ''), (['test'], ''), ({'id': 'test'}, '')):
            self.assertEqual(ways.as_way(said), way, said)

    def test_every_verdict_is_said_and_read_in_the_words_of_its_kind(self):
        for kind in KINDS.values():
            for verdict, shown in kind.words.items():
                with self.subTest(kind=kind.name, verdict=verdict):
                    self.assertEqual((ways.word(aim(kind.name), verdict), ways.read_verdict(aim(kind.name), shown.upper()), ways.read_verdict(aim(kind.name), verdict)), (shown, verdict, verdict))
        self.assertEqual(ways.word(aim('requirement'), 'refuted'), 'not met')
        self.assertEqual(ways.read_verdict(aim('replication'), 'not_reproduced'), 'refuted')
        with self.assertRaisesRegex(ValueError, 'answered or inconclusive: M1 is a measurement'):
            # A number proves nothing right or wrong.
            ways.read_verdict(aim('measurement'), 'supported')

    def test_what_has_no_kind_is_a_hypothesis_as_before(self):
        old = {'id': 'H1', 'statement': 'It is faster.'}
        self.assertEqual((ways.kind_of(old).name, ways.is_open(old), ways.called([old, old]), ways.progress(1, [old, old]), ways.plain([old]), ways.guide([old])), ('hypothesis', False, 'hypotheses', '1/2 hypotheses tested', True, ''))
        mixed = [aim('measurement'), aim('hypothesis', 2)]
        self.assertEqual((ways.called(mixed), ways.called(mixed, 1), ways.progress(1, mixed), ways.called(mixed[:1])), ('aims', 'aim', '1/2 aims settled', 'measurement'))
        self.assertIn('M1 (measurement), H2 (hypothesis)', ways.guide(mixed))

    def test_an_id_with_the_wrong_letter_is_still_the_one_that_is_meant(self):
        ids = ['M1', 'H2', 'H10']
        self.assertEqual([ways.same_id(ids, wanted) for wanted in ('M1', 'H1', 'h1', '1', 'H10', 'H3', 'X1', '', None)], ['M1', 'M1', 'M1', 'M1', 'H10', '', '', '', ''])

    def test_every_way_says_when_it_fits_and_a_lab_that_runs_nothing_can_only_read(self):
        self.assertTrue(all(way.brief and way.fits and way.done for way in WAYS.values()))
        self.assertTrue(all(way.design and way.team and way.then for way in WAYS.values() if way.kind not in ('', 'hypothesis')))
        self.assertEqual([line.split()[1] for line in ways.catalogue().splitlines()], list(WAYS))
        self.assertEqual([line.split()[1] for line in ways.catalogue(False).splitlines()], ['read'])


class ChoiceTests(unittest.TestCase):
    def strategy(self, raw=None, topic='Is it so?', has_experiments=False, mind=None, **settings):
        return normalize_strategy(raw or {}, {}, Config(topic, Path('/tmp/x'), **{'build': True, 'decide': True, **settings}), has_experiments, mind)

    def chosen(self, *args, **settings):
        found = self.strategy(*args, **settings)
        return found['way'], found['needs_code'], found.get('way_by', '')

    def test_who_decides_and_in_which_order(self):
        thought = {'way': 'explore', 'why': 'Little is known'}
        planned = {'needs_code': True, 'way': 'build', 'way_reason': 'It asks for a tool'}
        self.assertEqual(self.chosen(planned, mind=thought, way='derive'), ('derive', True, 'you'))
        self.assertEqual(self.chosen(planned, mind=thought, hypotheses=['A beats B']), ('test', True, 'you'))
        self.assertEqual(self.chosen(planned, mind=thought), ('explore', True, 'agen1'))
        self.assertEqual(self.chosen(planned), ('build', True, 'agen1'))
        self.assertEqual(self.chosen({'needs_code': True}, has_experiments=True, topic='How much faster is it?'), ('test', True, 'rule'))
        self.assertEqual(self.chosen({'needs_code': True}, topic='How much faster is it?'), ('measure', True, 'rule'))

    def test_reading_is_a_way_of_its_own(self):
        self.assertEqual(self.chosen({'needs_code': True, 'way': 'test'}, mind={'way': 'read', 'why': 'It is a matter of history'}), ('read', False, ''))
        self.assertEqual(self.strategy({'needs_code': True}, mind={'way': 'read', 'why': 'It is a matter of history'})['code_reason'], 'It is a matter of history')
        # The planner knows the computer and the time; what the lab would like to measure may not be possible here.
        self.assertEqual(self.chosen({'needs_code': False, 'code_reason': 'It needs a telescope'}, mind={'way': 'measure', 'why': 'It asks how much'}), ('read', False, ''))
        self.assertEqual(self.chosen({'needs_code': True, 'way': 'measure', 'build_minutes': 5000}, hours=1), ('read', False, ''))
        self.assertEqual(self.chosen({'needs_code': True, 'way': 'measure'}, build=False, mind={'way': 'measure'}), ('read', False, ''))

    def test_a_choice_that_was_not_said_twice_still_counts(self):
        self.assertEqual(self.chosen({'way': 'measure', 'way_reason': 'It asks how much'}, topic='The history of tea'), ('measure', True, 'agen1'))
        self.assertEqual(self.chosen({'way': 'read'}, topic='How much faster is it?'), ('read', False, ''))
        # Asked to build, it builds, and says how in its own way.
        self.assertEqual(self.chosen({'needs_code': False}, must_build=True, topic='Prove that it ends'), ('derive', True, 'rule'))

    def test_what_contradicts_itself_is_refused(self):
        for settings, words in (({'way': 'sing'}, 'way must be auto, read, measure'), ({'way': 'measure', 'build': False}, 'does not go with --research-only'), ({'way': 'read', 'must_build': True}, 'does not go with --build'),
                                ({'way': 'derive', 'hypotheses': ['A beats B']}, '--hypothesis gives hypotheses to test')):
            with self.assertRaisesRegex(ValueError, words):
                Config('x', Path('/tmp/x'), **{'build': True, **settings}).validate()
        Config('x', Path('/tmp/x'), build=True, way='test', hypotheses=['A beats B']).validate()
        Config('x', Path('/tmp/x'), way='read').validate()


class AimTests(unittest.TestCase):
    def test_a_measurement_predicts_nothing(self):
        measured, tested = normalize_hypotheses([{'kind': 'measurement', 'statement': 'Time per query.', 'metric': 'ms', 'target': 5, 'if_true': 4, 'if_false': 9, 'expected': [8, '2']},
                                                 {'kind': 'hypothesis', 'statement': 'The index wins.', 'metric': 'ratio', 'target': 2, 'expected': [1, 2]}], [], set(), 3, kind='measurement')
        self.assertEqual((measured['id'], measured['kind'], measured['target'], measured['expected'], 'if_true' in measured), ('M1', 'measurement', None, [2, 8], False))
        self.assertEqual((tested['id'], 'kind' in tested, tested['target'], 'expected' in tested), ('H2', False, 2, False))
        self.assertEqual(criteria.review([measured]), [], 'a missing target is no fault of a measurement')
        self.assertIn('lies outside what was expected before it was measured: 2 to 8', criteria.surprise(measured, 40))
        self.assertEqual(criteria.surprise(measured, 5), '')
        with self.assertRaisesRegex(ValueError, 'M1 is a measurement: it has no criterion'):
            criteria.amendment(measured, 'max', 5, 6, 1, 'The registered criterion cannot test this statement at all.')

    def test_an_aim_is_of_the_kind_the_way_asks_for_unless_it_says_otherwise(self):
        items = [{'statement': 'It must work.'}, {'kind': 'nonsense', 'statement': 'It must be fast.'}, {'kind': 'Hypothesis', 'statement': 'The cache makes it fast.'}]
        self.assertEqual([h['id'] for h in normalize_hypotheses(items, [], set(), 5, kind='requirement')], ['R1', 'R2', 'H3'])
        self.assertEqual([h['id'] for h in normalize_hypotheses(items, [], set(), 5)], ['H1', 'H2', 'H3'])
        # What the user wrote is a hypothesis, word for word.
        self.assertEqual([(h['id'], h['statement'], h['origin']) for h in normalize_hypotheses(items, ['A beats B'], set(), 5, kind='requirement')], [('H1', 'A beats B', 'user')])

    def test_what_is_revised_stays_what_it_was_and_new_aims_go_on_counting(self):
        previous = [aim('measurement', 1), aim('hypothesis', 2), aim('exploration', 3)]
        results = {'M1': {'verdict': 'answered'}, 'H2': {'verdict': 'inconclusive', 'summary': 'Too few runs.'}, 'E3': {'verdict': 'inconclusive'}}
        items = [{'keep': 'H1'}, {'revises': 'M2', 'kind': 'measurement', 'statement': 'It wins above 100.', 'metric': 'ratio'}, {'kind': 'measurement', 'statement': 'The memory it needs.'}]
        revised = revise_hypotheses(items, previous, results, set(), 3)
        self.assertEqual([(h['id'], ways.kind_of(h).name, h.get('revision', 1)) for h in revised], [('M1', 'measurement', 1), ('H2', 'hypothesis', 2), ('M4', 'measurement', 1)])

    def test_each_way_asks_the_scientist_for_its_own_aims(self):
        for way in WAYS.values():
            if way.code:
                prompt, spare = aims.scientist_prompt(3, way), aims.fallback(way, 'How fast is it?')
                self.assertIn('testable hypotheses' if way.kind == 'hypothesis' else f'"kind":"{way.kind}"', prompt)
                made, = normalize_hypotheses([spare], [], set(), 1, kind=way.kind)
                self.assertEqual((ways.kind_of(made).name, [criteria.problem(made)]), (way.kind, ['']), 'the spare aim can be run as it is')
        self.assertIn('It predicts nothing and has no target', aims.scientist_prompt(3, WAYS['measure']))

    def test_the_paper_calls_things_what_they_are(self):
        sections = [{'heading': 'Introduction', 'purpose': ''}, {'heading': 'Method', 'purpose': ''}, {'heading': 'Results', 'purpose': ''}, {'heading': 'Conclusion', 'purpose': ''}]
        written = paper_structure(sections, True, aims=[aim('measurement'), aim('hypothesis', 2)])
        self.assertIn('measurements (M1, ...) and hypotheses (H1, ...)', written)
        self.assertIn('what they answer', paper_structure(sections, True, aims=[aim('measurement')]))
        self.assertIn('its verdict', paper_structure(sections, True))


class Turning(DemoHTTP):
    """The demo, whose mind chooses these ways: at the beginning, after the reading, and after the results."""
    def __init__(self, begin='read', read='', results=''):
        self.begin, self.read, self.results = begin, read, results

    async def json(self, url, **kwargs):
        answer = await super().json(url, **kwargs)
        if url.endswith('/chat/completions') and (system := kwargs['body']['messages'][0]['content']).startswith('You are the mind'):
            way = self.begin if 'Nothing is planned yet' in system else self.read if 'The lab has read' in system else self.results if 'The first results are in' in system else ''
            thought = {**json.loads(answer['choices'][0]['message']['content']), **({'way': way, 'why': f'Because of {way}'} if way else {})}
            if not way:
                thought.pop('way', None)
            answer['choices'][0]['message']['content'] = json.dumps(thought)
        return answer


class WholeStudyTests(Fixture):
    async def study(self, http=None, **settings):
        self.http = http or DemoHTTP()
        engine = self.engine(self.http, research_time='30%', **{'decide': True, 'think': True, 'supervisor_interval': 1, **settings})
        self.assertTrue((await engine.run())['model_synthesis'])
        return engine, json.loads((self.directory / 'plan.json').read_text())['strategy'], (self.directory / 'paper.md').read_text()

    async def test_an_exploration_is_followed_by_a_test_of_what_stood_out(self):
        engine, strategy, paper = await self.study(way='explore')
        self.assertEqual((strategy['way'], strategy['way_by']), ('explore', 'you'))
        self.assertEqual({r['hypothesis']: r['verdict'] for r in engine.build_report['results']}, {'E1': 'answered', 'H2': 'supported'})
        self.assertIn('Explored', paper.replace('explored', 'Explored'))
        mind = json.loads((self.directory / 'mind.json').read_text())
        self.assertEqual([m['moment'] for m in mind['moments']], ['before the plan', 'after the reading', 'after the results', 'after the results', 'before the paper'],
                         'it thinks about what it saw, and again about the test of it')
        self.assertEqual({q['status'] for q in mind['questions']} & {'answered'}, {'answered'})
        self.assertIn(mind['answer']['sure'], ('sure', 'fairly sure'))
        self.assertIn('**Way of working:** explore, then test, chosen by the user.', paper)
        self.assertRegex(paper, r'\*\*Thinking:\*\* the agent stopped 5 times to question itself and asked \d+ questions, of which \d+ were answered\. Its first guess \(leaning\)')
        self.assertEqual([one for one in refine.outcomes(self.directory)['unsuccessful'] if one.startswith(('E1', 'H2', 'What stood out'))], [], 'both are settled')
        # The page can follow every thought.
        activity = Activity(self.directory)
        activity.update()
        self.assertEqual([j['status'] for j in activity.jobs if j['agent'] == 'mind'], ['done'] * 5)

    async def test_a_study_that_only_read_starts_to_measure_when_nobody_has_measured_it(self):
        engine, strategy, paper = await self.study(Turning(read='measure'), seconds=3600)
        self.assertEqual((strategy['way'], strategy['needs_code'], strategy['way_by'], strategy['code_reason']), ('measure', True, 'agen1', 'Because of measure'))
        self.assertEqual({r['hypothesis']: r['verdict'] for r in engine.build_report['results']}, {'M1': 'answered'})
        self.assertIn("It began as 'read and compare' and changed to 'measure and compare'.", paper)
        self.assertIn("The way of working changes from 'Read and compare' to 'Measure and compare'", [e['summary'] for e in self.events('decision') if e['agent'] == 'mind'][0])

    async def test_what_came_out_can_turn_measuring_into_testing(self):
        engine, strategy, paper = await self.study(Turning(begin='measure', results='test'), seconds=3600)
        self.assertEqual((strategy['way'], engine.build_report['results'][0]['hypothesis'], ways.plain(engine.build_report['hypotheses'][1:])), ('test', 'M1', True))
        self.assertIn("It began as 'measure and compare' and changed to 'test hypotheses'.", paper)

    async def test_a_question_that_needs_no_experiment_gets_none(self):
        engine, strategy, paper = await self.study(way='read')
        self.assertEqual((strategy['way'], strategy['needs_code'], engine.build_report), ('read', False, None))
        self.assertFalse((self.directory / 'hypotheses.json').exists())
        self.assertIn('**Way of working:** read and compare, chosen by the user.', paper)

    async def test_a_thing_is_built_and_checked_against_what_it_must_do(self):
        engine, strategy, paper = await self.study(way='build', think=False)
        self.assertEqual([(r['hypothesis'], r['verdict']) for r in engine.build_report['results'] if r['hypothesis'] == 'R1'], [('R1', 'supported')])
        self.assertIn('met', paper)
        self.assertNotIn('R1 (supported', paper)
        self.assertFalse((self.directory / 'mind.json').exists())
        self.assertNotIn('**Thinking:**', paper)


if __name__ == '__main__':
    unittest.main()
