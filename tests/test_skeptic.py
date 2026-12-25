"""The skeptic: conditions that must really run, effects nobody explained, and the reviews that reopen a verdict.

Most cases come from the December 18 run on Nepali and English tokenizer cost. H3 was registered as GPT-2 against
Qwen2.5, was measured on the mean of o200k and cl100k, and was called refuted; the paper said "no deviations"."""
import json
import random
import time
import unittest
from unittest.mock import AsyncMock

from agen1 import criteria, evaluate, refine, skeptic, verify
from agen1.builder import BuildPhase, normalize_hypotheses
from agen1.registry import Registry
from test_integrity import Base


GAP = {'statement': 'GPT-2 has a much larger Nepali/English token ratio than Qwen2.5.', 'experiment': 'Tokenize 1,000 matched article pairs with each tokenizer.',
       'conditions': ['GPT-2', 'Qwen2.5-0.5B'], 'formula': 'ratio(GPT-2) - ratio(Qwen2.5-0.5B)', 'metric': 'gap', 'if_true': 2.0, 'if_false': .3, 'goal': 'max', 'target': 1.0}
SUMMARY = 'Tokenized matched Nepali and English article pairs with every tokenizer and compared the mean ratios.'


class Case(Base):
    def setUp(self):
        super().setUp()
        (self.run_dir / 'preregistration.json').unlink()
        self.register(GAP)

    def register(self, *items):
        self.tools.hypotheses[:] = normalize_hypotheses(list(items), [], set(self.store.state['sources']), 5)
        self.tools.benchmarks.registry.register_hypotheses(self.tools.hypotheses)

    def measure(self, gap=-.8465, **ratios):
        """Saved raw results: 30 rows for each tokenizer, and the analysis that names a mean after GPT-2."""
        folder = self.project / 'results'
        folder.mkdir(exist_ok=True)
        rows = [f'{name},pair_{i},{ratio + i / 100:.4f}' for name, ratio in ratios.items() for i in range(30)]
        (folder / 'token_counts.csv').write_text('tokenizer,pair_id,ratio\n' + '\n'.join(rows) + '\n')
        (folder / 'stats.json').write_text(json.dumps({'gpt2_style_mean_ratio': 2.8513, 'gap': gap, 'note': 'GPT-2 was left out'}))

    async def record(self, verdict, gap=-.8465, **extra):
        return await self.tools.execute('engineer-1', 'record_result', {'hypothesis': 'H1', 'verdict': verdict, 'summary': SUMMARY, 'metrics': {'gap': gap}, **extra})

    def phase(self, model=None, **sections):
        """A build phase over these tools whose model answers by role: skeptic, scientist."""
        self.asked = []

        def answer(body):
            system, role = body['messages'][0]['content'], ''
            role = 'skeptic' if 'You are the skeptic' in system else 'scientist' if 'testable hypotheses' in system else ''
            self.asked.append((role, body['messages']))
            replies = sections.get(role) or [{}]
            return json.dumps(replies.pop(0) if len(replies) > 1 else replies[0])
        self.model = answer
        phase = BuildPhase(self.engine, self.tools)
        phase.build_seconds = self.engine.remaining()
        return phase

    def roles(self):
        return [role for role, _ in self.asked]


class NameTests(unittest.TestCase):
    def test_a_label_names_a_condition_only_when_it_is_that_condition(self):
        for name, label in (('GPT-2', 'gpt2'), ('GPT-2', 'openai-community/gpt2'), ('GPT-2', 'gpt2_tokens'), ('Qwen2.5', 'qwen2.5-0.5b'), ('o200k', 'o200k_base'), ('BLOOM', 'bloom-560m'),
                            ('context 4096', 'context_length 4096'), ('the linear scan (baseline)', 'linear_scan_ms'), ('NFC', 'nfc')):
            with self.subTest(name=name, label=label):
                self.assertTrue(skeptic.is_called(name, label))
        for name, label in (('GPT-2', 'gpt2_style_mean_ratio'), ('GPT-2', 'gpt20'), ('GPT-2', 'o200k_base'), ('GPT-2 with a mark-aware regex', 'gpt2'), ('Qwen2.5', 'qwen2'), ('NFC', 'nfd'),
                            ('GPT-2', 'GPT-2 was left out'), ('GPT-2', 'gpt2 (not run)')):
            with self.subTest(name=name, label=label):
                self.assertFalse(skeptic.is_called(name, label))

    def test_what_sets_a_condition_apart_is_enough_when_the_label_says_nothing_else(self):
        broken, fixed = 'cl100k letters-only regex', 'cl100k mark-aware regex'
        self.assertTrue(skeptic.is_called(broken, 'letters_only', [fixed]))
        for label in ('cl100k', 'regex', 'mark_aware', 'o200k letters only'):
            self.assertFalse(skeptic.is_called(broken, label, [fixed]), label)
        # The size alone could be any setting.
        self.assertFalse(skeptic.is_called('Qwen2.5-0.5B', '0.5', ['Qwen2.5-7B']))
        self.assertEqual(skeptic.descriptions([broken, 'Qwen2.5-0.5B', 'the matched Nepali Wikipedia sample of 999 documents']), ['the matched Nepali Wikipedia sample of 999 documents'])

    def test_conditions_are_read_in_the_forms_models_write(self):
        self.assertEqual(skeptic.normalize_conditions(['GPT-2', {'name': 'Qwen2.5'}, 'gpt-2', 4096, None, True]), ['GPT-2', 'Qwen2.5', '4096'])
        self.assertEqual(skeptic.normalize_conditions('GPT-2'), [])

    def test_an_opposite_effect_is_remarkable_and_a_missed_target_is_not(self):
        h = {'metric': 'gap', 'if_true': 2.0, 'if_false': .3}
        self.assertIn('opposite to the prediction', criteria.surprise(h, -.8465))
        self.assertIn('far beyond', criteria.surprise(h, 30))
        for value in (.3, 1.1, 2.9, None):
            self.assertEqual(criteria.surprise(h, value), '')
        # A lower value was predicted: above the other end is the opposite.
        self.assertIn('opposite', criteria.surprise({'metric': 'error', 'if_true': 1, 'if_false': 2}, 3))


class ConditionTests(Case):
    async def test_a_verdict_needs_every_registered_condition(self):
        self.measure(o200k_base=1.55, cl100k_base=4.16, **{'qwen2.5-0.5b': 3.7})
        for verdict in ('refuted', 'supported'):
            with self.assertRaisesRegex(ValueError, 'cannot be recorded|GPT-2'):
                await self.record(verdict)
        self.assertEqual(self.tools.results, [])
        self.assertEqual(self.tools.missing_conditions(), {'H1': ['GPT-2']})
        # What was measured can still be recorded, as what it is.
        recorded = await self.record('inconclusive')
        self.assertIn('opposite to the prediction', recorded['surprise'])
        self.assertEqual([c['label'] for c in self.tools.results[-1]['conditions']], ['', 'qwen2.5-0.5b'])
        deviation = Registry(self.run_dir).load()['deviations'][-1]
        self.assertEqual((deviation['direction'], deviation['not_run'], deviation['now']), ('dropped', ['GPT-2'], 'Qwen2.5-0.5B'))
        # Once it has run, the verdict stands and the deviation is gone.
        self.measure(gap=2.88, gpt2=6.58, **{'qwen2.5-0.5b': 3.7})
        await self.record('supported', 2.88)
        self.assertEqual(Registry(self.run_dir).load()['deviations'], [])
        self.assertEqual(self.tools.missing_conditions(), {})

    async def test_another_label_is_accepted_when_it_is_in_the_results(self):
        self.measure(gap=2.88, base_tokenizer=6.58, **{'qwen2.5-0.5b': 3.7})
        with self.assertRaisesRegex(ValueError, "Nothing saved under results/ is labelled 'gpt-two'"):
            await self.record('supported', 2.88, conditions={'GPT-2': 'gpt-two'})
        with self.assertRaisesRegex(ValueError, 'registered no condition called llama'):
            await self.record('supported', 2.88, conditions={'Llama': 'base_tokenizer'})
        await self.record('supported', 2.88, conditions={'GPT-2': 'base_tokenizer'})
        self.assertIn("GPT-2: measured as 'base_tokenizer'", skeptic.conditions_text(self.tools.results[-1]['conditions']))
        self.assertEqual(self.tools.missing_conditions(), {}, 'the label given with the result is remembered')

    async def test_a_table_an_engineer_typed_measures_no_condition(self):
        self.measure(gap=2.88, **{'qwen2.5-0.5b': 3.7})
        await self.tools.execute('engineer-1', 'write_file', {'path': 'results/extra.csv', 'content': 'tokenizer,ratio\ngpt2,6.5\ngpt2,6.6\n'})
        self.assertEqual(self.tools.missing_conditions(), {'H1': ['GPT-2']})

    async def test_a_row_without_a_number_measures_nothing(self):
        self.measure(o200k_base=1.55, **{'qwen2.5-0.5b': 3.7})
        table = self.project / 'results' / 'token_counts.csv'
        table.write_text(table.read_text() + ''.join(f'gpt2,pair_{i},nan\n' for i in range(30)))
        self.assertEqual(self.tools.missing_conditions(), {'H1': ['GPT-2']})
        table.write_text(table.read_text().replace('gpt2,pair_3,nan', 'gpt2,pair_3,6.6'))
        self.assertEqual(self.tools.missing_conditions(), {})

    async def test_hypotheses_without_conditions_are_recorded_as_before(self):
        self.register({k: v for k, v in GAP.items() if k != 'conditions'})
        self.measure(o200k_base=1.55)
        await self.record('refuted')
        self.assertNotIn('conditions', self.tools.results[-1])

    async def test_the_lead_sees_what_has_not_run(self):
        self.measure(o200k_base=1.55, **{'qwen2.5-0.5b': 3.7})
        self.assertIn('Registered conditions that nothing saved so far measures: {"H1": ["GPT-2"]}', self.phase().project_view())


class MeasurementTests(Case):
    def normalized(self, changed):
        """Tokens of 40 documents under NFC and NFD; NFD changes the count in this many of them."""
        (self.project / 'results').mkdir(exist_ok=True)
        counts = [100 + 7 * i for i in range(40)]
        rows = [f'doc_{i},{norm},{count + (norm == "NFD" and i < changed)},{count // 3}' for i, count in enumerate(counts) for norm in ('NFC', 'NFD')]
        random.Random(0).shuffle(rows)
        (self.project / 'results' / 'norm.csv').write_text('doc_id,norm,tokens,word_count\n' + '\n'.join(rows) + '\n')

    async def test_a_manipulation_that_changes_nothing_is_named(self):
        self.normalized(changed=1)
        found, = skeptic.inert(self.project)
        self.assertEqual((found['a'], found['b'], found['outcome'], found['same'], found['rows']), ('NFC', 'NFD', 'tokens', .975, 40))
        # The word count is the same in both, which says only that the documents are.
        self.normalized(changed=30)
        self.assertEqual(skeptic.inert(self.project), [])

    async def test_only_the_hypothesis_about_the_manipulation_is_told(self):
        other = {'statement': 'NFD text needs more tokens than NFC text.', 'conditions': ['NFC', 'NFD'], 'metric': 'gap', 'goal': 'max', 'target': 1.1, 'if_true': 1.5, 'if_false': 1}
        for item, told in ((other, True), (GAP, False)):
            (self.run_dir / 'preregistration.json').unlink(missing_ok=True)
            self.register(item)
            self.measure(gap=.5, gpt2=6.58, **{'qwen2.5-0.5b': 3.7})
            self.normalized(changed=1)
            recorded = await self.record('refuted', .5)
            self.assertEqual('the manipulation did nothing here' in recorded.get('inert', ''), told)

    async def test_each_condition_is_summarized_from_the_raw_rows(self):
        self.measure(o200k_base=1.55, cl100k_base=4.16)
        text = skeptic.measurements(self.project)
        self.assertIn('tokenizer,n,mean ratio\ncl100k_base,30,4.305\no200k_base,30,1.695', text)
        self.assertIn('"gap": -0.8465', text)
        self.assertLessEqual(len(skeptic.measurements(self.project, 200)), 200)


class ReviewTests(Case):
    FINDING = {'hypothesis': 'H1', 'kind': 'substituted', 'severity': 'critical', 'problem': 'GPT-2 never ran.', 'quote': 'o200k_base,30,1.695', 'experiment': 'Tokenize the pairs with GPT-2.'}

    async def recorded(self):
        self.measure(o200k_base=1.55, cl100k_base=4.16, **{'qwen2.5-0.5b': 3.7})
        await self.record('inconclusive')

    async def test_a_serious_finding_reopens_the_result(self):
        await self.recorded()
        phase = self.phase(skeptic=[{'findings': [self.FINDING]}])
        self.assertTrue(await phase.results_gate())
        self.assertIn('questioned the result of H1', phase.work_left())
        self.assertIn('Tokenize the pairs with GPT-2', phase.lead_note)
        shown = self.asked[0][1][1]['content']
        for part in ('GPT-2: NOT MEASURED', 'cl100k_base,30,4.305', 'opposite to the prediction', 'ratio(GPT-2) - ratio(Qwen2.5-0.5B)'):
            self.assertIn(part, shown)
        self.assertEqual(phase.integrity()['checks']['H1']['questioned'], True)
        # The same results are not reviewed twice; new ones are, and the skeptic hears what it said before.
        self.assertFalse(await phase.results_gate())
        self.measure(gap=2.88, gpt2=6.58, o200k_base=1.55, **{'qwen2.5-0.5b': 3.7})
        await self.record('supported', 2.88)
        self.tools.results[-1]['time'] = '2999-01-01T00:00:00+00:00'
        self.assertEqual(phase.work_left().count('questioned'), 0)
        review = phase.integrity()['results_review']
        self.assertTrue(review['findings'][0]['recorded_again'])
        self.assertTrue(await phase.results_gate())
        self.assertIn('Raised by the earlier review', self.asked[-1][1][1]['content'])

    async def test_a_finding_must_quote_what_it_rests_on(self):
        await self.recorded()
        phase = self.phase(skeptic=[{'findings': [{**self.FINDING, 'quote': 'llama_base,30,9.1'}, {**self.FINDING, 'hypothesis': 'H7'}, {**self.FINDING, 'severity': 'bad'}, 'text']}])
        self.assertFalse(await phase.results_gate())
        self.assertEqual((phase.results_review['findings'], phase.results_review['dropped']), ([], 4))

    async def test_minor_findings_and_failed_reviews_do_not_hold_up_the_build(self):
        await self.recorded()
        self.assertFalse(await self.phase(skeptic=[{'findings': [{**self.FINDING, 'severity': 'minor'}]}]).results_gate())
        phase = self.phase()
        self.model = lambda body: 'no JSON at all'
        self.assertFalse(await phase.results_gate())
        self.assertIsNone(phase.results_review)

    async def test_reviews_end(self):
        await self.recorded()
        phase = self.phase(skeptic=[{'findings': [self.FINDING]}])
        for i in range(8):
            self.tools.results[-1]['time'] = f'2026-12-18T00:00:0{i}+00:00'
            await phase.results_gate()
        self.assertEqual(phase.result_reviews, 3)
        self.engine.phase_deadline = time.monotonic() + 100
        phase.result_reviews, phase.reviewed_results = 0, None
        self.assertFalse(await phase.results_gate(), 'no time is left to act on what it would find')

    async def test_what_is_left_open_reaches_the_paper_refine_and_the_score(self):
        await self.recorded()
        phase = self.phase(skeptic=[{'findings': [self.FINDING]}])
        await phase.review_results()
        self.engine.build_report = phase.report(None)
        (self.run_dir / 'build.json').write_text(json.dumps(self.engine.build_report))
        appendix = self.engine.appendix()
        self.assertNotIn('no deviations', appendix)
        self.assertIn('Registered for H1 but never run: GPT-2.', appendix)
        self.assertIn('it left these objections open: H1: GPT-2 never ran.', appendix)
        result = self.engine.experiments_payload()['recorded_results'][0]
        self.assertIn('registered conditions not run: GPT-2; questioned by the results review', result['verdict_check'])
        self.assertIn('NOT MEASURED', result['registered_conditions'])
        self.assertIn('opposite', result['surprise'])
        self.run_dir.joinpath('hypotheses.json').write_text(json.dumps({'hypotheses': self.tools.hypotheses}))
        missed = '\n'.join(refine.outcomes(self.run_dir)['unsuccessful'])
        self.assertIn('H1 was registered to compare GPT-2, Qwen2.5-0.5B, but GPT-2 never ran', missed)
        self.assertIn("The results review does not accept H1's verdict", missed)
        self.run_dir.joinpath('paper.md').write_text('# T\n\n## Abstract\nText.\n')
        failed = {name for name, passed, _ in evaluate.health(self.run_dir) if passed is False}
        self.assertLessEqual({'every registered condition was run', 'no open objection to a verdict'}, failed)


class DesignTests(Case):
    NEW = {'statement': 'A regex that keeps vowel signs inside words removes most of the Nepali penalty.', 'conditions': ['letters-only regex', 'mark-aware regex'],
           'formula': 'pieces(letters-only regex) / pieces(mark-aware regex)', 'metric': 'piece_ratio', 'if_true': 3, 'if_false': 1, 'goal': 'max', 'target': 2, 'follows': 'H1'}

    def fresh(self):
        self.tools.hypotheses[:] = []
        for name in ('hypotheses.json', 'preregistration.json'):
            (self.run_dir / name).unlink(missing_ok=True)

    async def test_the_skeptic_sends_a_design_back_once_before_it_is_registered(self):
        self.fresh()
        lumped = {**GAP, 'statement': 'GPT-2 and o200k have a larger ratio than Qwen2.5.', 'conditions': ['GPT-2-style tokenizers', 'Qwen2.5-0.5B']}
        problem = {'hypothesis': 'H1', 'problem': 'o200k already keeps vowel signs, so it does not belong with GPT-2.', 'quote': 'GPT-2 and o200k have a larger ratio', 'fix': 'Name them separately.'}
        phase = self.phase(scientist=[{'hypotheses': [lumped]}, {'hypotheses': [GAP]}], skeptic=[{'problems': [problem]}])
        hypotheses = await phase.hypothesize()
        self.assertEqual(hypotheses[0]['conditions'], ['GPT-2', 'Qwen2.5-0.5B'])
        self.assertEqual(self.roles(), ['scientist', 'skeptic', 'scientist'])
        self.assertIn('o200k already keeps vowel signs', self.asked[-1][1][-1]['content'])
        phase.tools.hypotheses[:] = hypotheses
        phase.register()
        self.assertEqual(Registry(self.run_dir).load()['hypotheses'][-1]['formula'], GAP['formula'])

    async def test_designs_without_conditions_are_asked_for_them_and_short_builds_skip_the_review(self):
        self.fresh()
        bare = {k: v for k, v in GAP.items() if k not in ('conditions', 'formula')}
        await self.phase(scientist=[{'hypotheses': [bare]}], skeptic=[{'problems': []}]).hypothesize()
        self.assertIn('no conditions are given', self.asked[-1][1][-1]['content'])
        self.fresh()
        described = {**GAP, 'conditions': [*GAP['conditions'], 'the matched Nepali Wikipedia sample of 999 documents']}
        await self.phase(scientist=[{'hypotheses': [described]}], skeptic=[{'problems': []}]).hypothesize()
        self.assertIn('descriptions, not labels', self.asked[-1][1][-1]['content'])
        self.fresh()
        self.engine.phase_deadline = time.monotonic() + 300
        await self.phase(scientist=[{'hypotheses': [bare]}]).hypothesize()
        self.assertEqual(self.roles(), ['scientist'])

    async def test_a_follow_up_explains_the_result_and_is_registered_first(self):
        self.measure(gap=2.88, gpt2=6.58, **{'qwen2.5-0.5b': 3.7})
        await self.record('supported', 2.88)
        phase = self.phase(scientist=[{'hypotheses': [{**GAP, 'statement': GAP['statement'] + ' Again.'}, self.NEW]}], skeptic=[{'findings': [], 'problems': []}])
        self.tools.artifacts.append({'id': 'F1', 'kind': 'figure', 'title': 'Ratios', 'caption': 'Ratios.', 'path': 'figures/r.png'})
        phase.review_gate = AsyncMock(return_value=False)
        self.assertTrue(await phase.replan())
        self.assertEqual([(h['id'], h['origin'], h.get('follows')) for h in self.tools.hypotheses], [('H1', 'model', None), ('H2', 'follow-up', 'H1')])
        self.assertEqual(self.tools.untested(), ['H2'])
        self.assertEqual([h['id'] for h in Registry(self.run_dir).load()['hypotheses']], ['H1', 'H2'])
        self.assertEqual([h['id'] for h in json.loads((self.run_dir / 'hypotheses.json').read_text())['hypotheses']], ['H1', 'H2'])
        self.assertIn('H2 was registered', phase.lead_note)
        request = next(messages for role, messages in self.asked if role == 'scientist')[1]['content']
        self.assertIn("GPT-2: measured as 'gpt2'", request)
        self.assertIn('gpt2,30,6.725', request)
        self.engine.build_report = phase.report(None)
        self.assertIn('H2 was added after the first results, to explain them, and registered before its own experiments.', self.engine.appendix())

    async def test_follow_ups_end_when_there_is_nothing_to_explain_or_no_time(self):
        self.measure(gap=2.88, gpt2=6.58, **{'qwen2.5-0.5b': 3.7})
        await self.record('supported', 2.88)
        phase = self.phase(scientist=[{'hypotheses': [], 'enough': 'The mechanism was measured.'}])
        self.assertFalse(await phase.follow_up())
        self.assertFalse(await phase.follow_up())
        self.assertEqual(self.roles(), ['scientist'], 'asked once')
        self.engine.phase_deadline, self.config.demo = time.monotonic() + 1200, False
        self.assertFalse(await self.phase(scientist=[{'hypotheses': [self.NEW]}]).follow_up())
        self.engine.phase_deadline = self.engine.build_deadline
        self.config.hypotheses = ['My own statement.']
        self.assertFalse(await self.phase(scientist=[{'hypotheses': [self.NEW]}]).follow_up(), "the user's hypotheses are not added to")
        self.assertEqual(self.asked, [])


class FactCheckTests(Case):
    def sources(self, *texts):
        return [self.store.source(f'Source {i}', f'https://example.invalid/{i}', text, 'fixture', evidence_type='abstract')[0] for i, text in enumerate(texts)]

    def test_every_cited_source_is_shown_and_a_twin_only_once(self):
        ids = self.sources(*(f'Paper {i} reports a ratio of {i}.5 for Nepali text.' for i in range(4)), 'BHARATI needs 1.28 tokens per word.')
        twin = self.store.source('Copy', 'https://example.invalid/copy', 'BHARATI needs 1.28 tokens per word.', 'fixture', evidence_type='abstract')[0]
        claim, = verify.claims('## Results\nBHARATI needs 1.28 tokens per word ' + ''.join(f'[{sid}]' for sid in ids + [twin]) + '.')
        self.assertEqual(claim['citations'], ids + [twin])
        shown = {item['id']: item['text'] for item in verify.evidence_for(self.store, claim)}
        self.assertEqual(shown[ids[4]], 'BHARATI needs 1.28 tokens per word.')
        self.assertEqual(shown[twin], f'the same text as {ids[4]}')

    async def test_a_placeholder_is_not_a_revision(self):
        sid, = self.sources('BHARATI needs 1.28 tokens per word.')
        draft = f'## Results\nBHARATI needs 1.28 tokens per word on Nepali text [{sid}].\n\nAnother sentence stays as it is.'
        self.model = lambda body: json.dumps({'checks': [{'claim': 1, 'verdict': 'unsupported', 'problem': 'not shown', 'revision': f'BHARATI needs [unverified] tokens per word [{sid}].'}]})
        checked, report = await verify.check(self.engine, draft)
        self.assertNotIn('[unverified]', checked)
        self.assertEqual((report['corrected'], report['removed']), (0, 1))
        for text in (f'A fact [{sid}].', 'A range of [1, 2].', 'See [[F1]].'):
            self.assertIsNone(verify.PLACEHOLDER.search(text))


if __name__ == '__main__':
    unittest.main()
