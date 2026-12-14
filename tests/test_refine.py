"""Refinement, feedback, fact-checking, the study plan's gap review, quoted notes, and the figure toolkit."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from agen1 import cli, refine
from agen1.builder import normalize_hypotheses, retest, revise_hypotheses
from agen1.config import Config
from agen1.engine import Engine
from agen1.interactive import Session
from agen1.network import LLM
from agen1.storage import Journal, Store
from agen1.tools import Tools
from agen1.verify import check, records_text, sentences, status


TOPIC = 'Long-context extension of open-weight LLMs'
PAGE = 'YaRN extends LLaMA 2 to 128K tokens. It keeps perplexity near 2.4 at 64K tokens on PG19. Training used 400 steps.'


def reply(content):
    return {'choices': [{'message': {'content': content}, 'finish_reason': 'stop'}], 'usage': {'total_tokens': 100}}


class Transport:
    def __init__(self, model):
        self.model = model

    async def json(self, url, **kw):
        if url.endswith('/chat/completions'):
            return reply(self.model(kw['body']))
        if 'semanticscholar' in url:
            return {'data': [{'paperId': 'p1', 'title': 'YaRN', 'url': 'https://paper.invalid', 'abstract': PAGE, 'authors': []}]}
        return {'web': {'results': []}}

    async def request(self, url, **kw):
        raise RuntimeError('offline')


class Base(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        environment = patch.dict(os.environ, {'AGEN1_FEEDBACK': str(self.root / 'standing.json'), 'AGEN1_SETTINGS': str(self.root / 'settings.json')})
        environment.start()
        self.addCleanup(environment.stop)
        self.run_dir = self.root / 'run'
        self.config = Config(TOPIC, self.run_dir, hours=1, workers=1, supervisor_interval=.02, request_timeout=5, demo=True, max_output_tokens=100)
        self.journal = Journal(self.run_dir, quiet=True)
        self.store = Store(self.run_dir, TOPIC, self.journal)

    def engine(self, model):
        http = Transport(model)
        engine = Engine(self.config, LLM(self.config, self.journal, http), Tools(self.config, self.store, self.journal, http), self.store, self.journal)
        engine.pause = AsyncMock()
        return engine

    def source(self):
        return self.store.source('YaRN', 'https://paper.invalid', PAGE, 'semantic_scholar', paper_id='p1', evidence_type='abstract')[0]

    def write(self, name, data):
        (self.run_dir / name).write_text(data if isinstance(data, str) else json.dumps(data))


class RefineTests(Base):
    def test_outcomes_name_what_did_not_succeed_and_each_iteration_is_archived(self):
        self.write('hypotheses.json', {'hypotheses': [{'id': 'H1', 'statement': 'Caching halves latency.'},
                                                      {'id': 'H2', 'statement': 'Int8 costs under 1% accuracy.', 'revision': 2},
                                                      {'id': 'H3', 'statement': 'Sparse attention scales.'}]})
        self.write('results.json', [{'hypothesis': 'H1', 'verdict': 'supported', 'summary': 'Latency fell 52% over 5 seeds.'},
                                    {'hypothesis': 'H2', 'verdict': 'supported', 'summary': 'The first design, since revised.'},
                                    {'hypothesis': 'H2', 'revision': 2, 'verdict': 'refuted', 'summary': 'Accuracy fell 3.1%.'}])
        self.write('build.json', {'benchmarks': [{'name': 'latency', 'status': 'pass'},
                                                 {'name': 'accuracy', 'status': 'below_target', 'latest': 0.7, 'best': 0.72, 'target': 0.9}],
                                  'tasks': [{'title': 'Train sparse model', 'outcome': 'failed', 'report': 'CUDA out of memory at 32K tokens'},
                                            {'title': 'Fine', 'outcome': 'done', 'report': ''}]})
        self.write('verification.json', {'issues': [{'claim': 'YaRN reaches 1M tokens [S1].', 'verdict': 'unsupported', 'problem': 'The source reports 128K.'}]})
        self.write('paper.md', '# T\n\n## V. Results\nNumbers.\n\n## VII. Limitations\nOnly one model size was tested.\n\n'
                               '## VIII. Conclusion and Future Work\nSparse attention remains open.\n\n## References\n[1] x\n')
        (self.run_dir / 'figures').mkdir()
        (self.run_dir / 'figures' / 'f.svg').write_text('<svg/>')
        brief = refine.outcomes(self.run_dir)
        missed = '\n'.join(brief['unsuccessful'])
        for part in ('H2 was refuted', 'Accuracy fell 3.1%', 'H3 was never tested', 'Benchmark accuracy ended below_target', 'target 0.9',
                     'YaRN reaches 1M tokens', 'The source reports 128K'):
            self.assertIn(part, missed)
        self.assertNotIn('H1', missed)
        self.assertNotIn('latency ended', missed)
        self.assertEqual(len(brief['standing']), 1)
        self.assertIn('CUDA out of memory', brief['failed_tasks'][0])
        self.assertIn('Only one model size', brief['open'])
        self.assertIn('Sparse attention remains open', brief['open'])
        self.assertNotIn('Numbers.', brief['open'])
        self.assertEqual((refine.archive(self.run_dir), refine.archive(self.run_dir)), (1, 2))
        self.assertTrue((self.run_dir / 'iterations' / '1' / 'paper.md').is_file())
        self.assertTrue((self.run_dir / 'iterations' / '2' / 'figures' / 'f.svg').is_file())
        prompt = refine.refinement_prompt({**brief, 'iteration': 3, 'focus': 'larger models'})
        for part in ('iteration 3', 'refining iteration 2', 'focus on: larger models', 'What did not succeed', 'do not repeat', 'Results that stand'):
            self.assertIn(part, prompt)

    def test_failed_integrity_checks_are_what_a_refinement_fixes(self):
        self.write('build.json', {'results': [{'hypothesis': 'H1', 'verdict': 'supported', 'check': {'met': False, 'problems': ['benchmark acc: accuracy ≥ 0.9 was not met (measured 0.8)']}}]})
        self.write('reproduction.json', {'benchmarks': [{'name': 'acc', 'verdict': 'not reproduced', 'original': 0.93, 'reproduced': 0.8},
                                                        {'name': 'speed', 'verdict': 'reproduced', 'original': 2, 'reproduced': 2.1}]})
        self.write('code_review.json', {'issues': [{'severity': 'critical', 'file': 'bench/eval.py', 'problem': 'The test set overlaps training.'},
                                                   {'severity': 'minor', 'file': 'x.py', 'problem': 'Style.'}]})
        self.write('preregistration.json', {'deviations': [{'benchmark': 'acc', 'field': 'target', 'registered': 0.9, 'now': 0.7, 'direction': 'looser'},
                                                           {'benchmark': 'acc', 'field': 'target', 'registered': 0.9, 'now': 0.95, 'direction': 'stricter'}]})
        missed = '\n'.join(refine.outcomes(self.run_dir)['unsuccessful'])
        for part in ('H1 was recorded as supported, but the final measurements miss its registered criteria: benchmark acc',
                     'Benchmark acc not reproduced when re-run in a clean copy', 'Code review (critical) of bench/eval.py: The test set overlaps training.',
                     "Benchmark acc's target was changed from 0.9 to 0.7 after its first result"):
            self.assertIn(part, missed)
        for absent in ('speed', 'Style.', 'to 0.95'):
            self.assertNotIn(absent, missed)

    def test_feedback_is_kept_per_run_and_for_every_run(self):
        refine.add_feedback('  Reference [3]   never reports 128K tokens. ', self.run_dir)
        refine.add_feedback('Reference [3] never reports 128K tokens.', self.run_dir)
        refine.add_feedback('The draft invented a 2x speedup.', self.run_dir, source='verifier')
        refine.add_feedback('Always give n and the confidence interval.')
        items = refine.load_feedback(self.run_dir)
        self.assertEqual([i['text'] for i in items['run']], ['Reference [3] never reports 128K tokens.', 'The draft invented a 2x speedup.'])
        prompt = refine.feedback_prompt(items)
        for part in ('(always) Always give n', '(user) Reference [3]', '(fact-check) The draft invented', 'confabulation'):
            self.assertIn(part, prompt)
        self.assertEqual(refine.feedback_prompt({'run': [], 'standing': []}), '')
        with self.assertRaises(ValueError):
            refine.add_feedback('   ', self.run_dir)
        refine.clear_feedback(self.run_dir)
        refine.clear_feedback()
        self.assertEqual(refine.load_feedback(self.run_dir), {'run': [], 'standing': []})

    async def test_feedback_given_while_a_run_works_reaches_its_agents(self):
        engine = self.engine(lambda body: '{}')
        engine.study = {'goal': 'Decide whether X holds.', 'questions': [{'id': 'Q1', 'question': 'Does X hold at 128K?'}]}
        self.assertNotIn('Corrections', engine.guidance())
        refine.add_feedback('S1 does not say 128K.', self.run_dir)
        guidance = engine.guidance()
        for part in ('Main goal of the study: Decide whether X holds.', '- Q1: Does X hold at 128K?', 'S1 does not say 128K.'):
            self.assertIn(part, guidance)

    async def test_feedback_survives_a_long_plan_and_a_long_refinement(self):
        # Iteration 3 of a real run: the plan and the list of earlier failures filled the limit, and
        # the user's instruction, placed last, was cut off for the planner, scientist, lead, and engineers.
        engine = self.engine(lambda body: '{}')
        engine.study = {'goal': 'Re-test H1 and H2. ' * 40, 'scope': 'Out of scope: running the simulator. ' * 20,
                        'questions': [{'id': f'Q{i}', 'question': 'What does the literature establish? ' * 10} for i in range(1, 6)],
                        'success_criteria': ['Each worker returns five full-text sources. ' * 5] * 5}
        engine.refinement = {'iteration': 3, 'unsuccessful': [f'H{i} was never tested: ' + 'x' * 600 for i in range(1, 5)],
                             'failed_tasks': ['Inspect brief state: ' + 'y' * 500] * 6, 'standing': ['H3 supported: ' + 'z' * 500]}
        instruction = 'Fix the simulator before anything else: reuse dead agents\' slots so births never stop.'
        refine.add_feedback(instruction, self.run_dir)
        for limit in (4000, 6000, 8000):  # engineers, planner/scientist/lead, researchers/writer
            guidance = engine.guidance(limit)
            self.assertLessEqual(len(guidance), limit)
            self.assertTrue(guidance.startswith('Corrections and instructions'))
            self.assertIn(f'- (user) {instruction}', guidance)
            self.assertIn('Main goal of the study: Re-test H1', guidance)

    def test_one_long_correction_is_shortened_not_dropped(self):
        prompt = refine.feedback_prompt({'run': [{'text': 'Fix the simulator. ' + 'detail ' * 1000}], 'standing': []}, 1000)
        self.assertLessEqual(len(prompt), 1000)
        self.assertIn('- (user) Fix the simulator.', prompt)
        self.assertTrue(prompt.endswith(' ...[cut]'))

    async def test_gap_review_sends_researchers_after_unanswered_questions(self):
        assignments, reviews = [], []

        def model(body):
            system = body['messages'][0]['content']
            if "You review a research team's progress" in system:
                reviews.append(body['messages'][1]['content'])
                return json.dumps({'answered': ['Q1'], 'gaps': [{'question': 'Q2', 'missing': 'no baseline numbers',
                                                                 'assignment': 'Find baseline perplexity at 64K.'}]} if len(reviews) == 1
                                  else {'answered': ['Q1', 'Q2'], 'gaps': []})
            if 'Your assignment:' in system:
                task = system.split('Your assignment: ')[1].split('\n')[0]
                turns = sum(m['role'] == 'assistant' for m in body['messages'])
                if turns == 0:
                    assignments.append(task)
                    return json.dumps({'tool': 'search_papers', 'args': {'query': 'yarn'}})
                if turns == 1:
                    sid = re.search(r'"(S[0-9a-f]{10})"', body['messages'][-1]['content']).group(1)
                    return json.dumps({'tool': 'note', 'args': {'text': f'{task}: perplexity 2.4 at 64K.', 'citations': [sid]}})
                return json.dumps({'tool': 'finish', 'args': {'reason': 'done'}})
            return '{}'
        engine = self.engine(model)
        engine.study = {'goal': 'Decide X.', 'questions': [{'id': 'Q1', 'question': 'How far does YaRN go?'}, {'id': 'Q2', 'question': 'What do baselines reach?'}]}
        await engine.research(['Find YaRN results.'])
        self.assertEqual(assignments, ['Find YaRN results.', 'Find baseline perplexity at 64K.'])
        self.assertIn('Q2: What do baselines reach?', reviews[0])
        self.assertEqual((len(reviews), engine.gap_rounds), (2, 2))

    async def test_note_quotes_are_checked_against_the_source(self):
        sid = self.source()
        tools = Tools(self.config, self.store, self.journal, Transport(lambda body: '{}'))
        for quote in ('YaRN extends LLaMA 2 to 1M tokens.', 'YaRN'):
            with self.subTest(quote=quote), self.assertRaisesRegex(ValueError, 'does not appear'):
                await tools.execute('researcher-1', 'note', {'text': 'YaRN reaches 1M tokens.', 'citations': [sid], 'quote': quote})
        saved = await tools.execute('researcher-1', 'note', {'text': 'YaRN reaches 128K.', 'citations': [sid], 'quote': 'yarn EXTENDS llama 2 to 128k  tokens'})
        self.assertTrue(saved['saved'])
        self.assertEqual(self.store.state['notes'][-1]['quote'], 'yarn EXTENDS llama 2 to 128k tokens')


class FactCheckTests(Base):
    async def test_unsupported_claims_are_corrected_or_removed(self):
        sid = self.source()
        self.store.note('YaRN keeps perplexity near 2.4 at 64K tokens.', [sid], 'researcher-1', quote='It keeps perplexity near 2.4 at 64K tokens on PG19.')
        draft = (f'# Paper\n\n## Abstract\nOur method reached 0.81 accuracy over 5 seeds.\n\n## II. Related Work\n'
                 f'YaRN extends LLaMA 2 to 128K tokens [{sid}]. YaRN extends LLaMA 2 to 1M tokens with no loss [{sid}]. '
                 f'YaRN was trained for 4000 steps [{sid}].\nYaRN is the best method ever devised [{sid}].\n\n'
                 f'| a | b |\n| --- | --- |\n| 1 [{sid}] | 2 |\n\n## V. Results\nThe speedup was 124 times the baseline.\n\n'
                 f'## References\n[1] Something from 2024 [{sid}].\n')
        asked = []

        def model(body):
            content = body['messages'][1]['content']
            asked.append(content)
            checks = []
            for claim in json.loads(content.split('\nExperiment records: ')[0])['claims']:
                sentence, n = claim['sentence'], claim['claim']
                if '128K' in sentence or '0.81' in sentence:
                    checks.append({'claim': n, 'verdict': 'supported'})
                elif '1M tokens' in sentence:
                    checks.append({'claim': n, 'verdict': 'contradicted', 'problem': 'The source says 128K.', 'revision': f'YaRN extends LLaMA 2 to 128K tokens, not more [{sid}].'})
                elif '4000 steps' in sentence:
                    checks.append({'claim': n, 'verdict': 'contradicted', 'problem': 'The source says 400 steps.', 'revision': ''})
                elif 'best method' in sentence:
                    checks.append({'claim': n, 'verdict': 'overstated', 'problem': 'No ranking.', 'revision': 'YaRN is strong [Sffffffffff].'})
                elif '124 times' in sentence:
                    checks.append({'claim': n, 'verdict': 'unsupported', 'problem': 'The records show 12.4.', 'revision': 'The speedup was 12.4 times the baseline.'})
            return json.dumps({'checks': checks})
        engine = self.engine(model)
        fixed, report = await check(engine, draft, {'recorded_results': [{'hypothesis': 'H1', 'metrics': {'accuracy': 0.81, 'speedup': 12.4}}]})
        self.assertEqual([report[k] for k in ('claims', 'checked', 'supported', 'corrected', 'removed')], [6, 6, 2, 2, 2])
        self.assertIn(f'YaRN extends LLaMA 2 to 128K tokens, not more [{sid}].', fixed)
        self.assertIn('The speedup was 12.4 times the baseline.', fixed)
        for gone in ('1M tokens', '4000 steps', 'best method', 'Sffffffffff'):
            self.assertNotIn(gone, fixed)
        self.assertIn(f'| 1 [{sid}] | 2 |', fixed, 'tables are not prose')
        self.assertIn('[1] Something from 2024', fixed, 'references are not checked')
        self.assertIn('Quote checked against the source', asked[0])
        self.assertIn('Experiment records:', asked[0])
        self.assertEqual({i['action'] for i in report['issues']}, {'corrected', 'removed'})

    async def test_claims_past_the_removal_cap_are_marked_not_kept_silently(self):
        sid = self.source()
        sentences = [f'YaRN invented claim number {i} that no source supports at all [{sid}].' for i in range(10)]
        draft = '# Paper\n\n## II. Related Work\n' + ' '.join(sentences) + '\n'

        def model(body):
            claims = json.loads(body['messages'][1]['content'].split('\nExperiment records: ')[0])['claims']
            return json.dumps({'checks': [{'claim': c['claim'], 'verdict': 'unsupported', 'problem': 'Not in the source.', 'revision': ''} for c in claims]})
        fixed, report = await check(self.engine(model), draft)
        self.assertEqual([report[k] for k in ('claims', 'checked', 'unchecked', 'removed', 'kept')], [10, 10, 0, 4, 6])
        self.assertEqual(fixed.count('unsupported by its evidence, per the automated fact-check'), 6)
        passed, line = status(report)
        self.assertFalse(passed)
        self.assertIn('6 unsupported claims remain, marked in the text', line)
        self.assertEqual(status(None)[0], False)
        self.assertTrue(status({'claims': 3, 'checked': 3, 'supported': 3, 'corrected': 0, 'removed': 0, 'kept': 0, 'unchecked': 0})[0])

    async def test_sentences_are_not_split_at_abbreviations(self):
        text = ('The gradient-norm curves (Fig. 7) show elevated norms at lr = 3e-3. Nanda et al. 2023 saw it too, e.g. Adam with wd = 1.0 vs. 3 seeds. '
                'It took 50 ms. The end!')
        self.assertEqual(sentences(text), ['The gradient-norm curves (Fig. 7) show elevated norms at lr = 3e-3.',
                                           'Nanda et al. 2023 saw it too, e.g. Adam with wd = 1.0 vs. 3 seeds.', 'It took 50 ms.', 'The end!'])
        removed = '# P\n\n## V. Results\nThe gradient-norm curves (Fig. 7) show norms of 4.2 at lr = 3e-3. Test accuracy was 0.98 over 3 seeds.\n'

        def model(body):
            group = json.loads(body['messages'][1]['content'].split('\nExperiment records: ')[0])['claims']
            return json.dumps({'checks': [{'claim': c['claim'], 'verdict': 'unsupported' if 'Fig.' in c['sentence'] else 'supported', 'revision': ''} for c in group]})
        fixed, report = await check(self.engine(model), removed, {'recorded_results': [{'hypothesis': 'H1', 'metrics': {'test': 0.98}}]})
        self.assertEqual((report['claims'], report['removed']), (2, 1))
        self.assertNotIn('Fig', fixed, 'the whole sentence goes, not the part before "Fig."')
        self.assertIn('Test accuracy was 0.98 over 3 seeds.', fixed)

    async def test_the_checker_sees_the_whole_records_and_the_tables(self):
        results = [{'hypothesis': f'H{i}', 'summary': 'x' * 3000, 'metrics': {'t_grok': 1000 + i}} for i in range(6)]
        experiments = {'hypotheses': [{'id': 'H5', 'statement': 'width'}], 'project_files': ['a.py'] * 50, 'recorded_results': results}
        tables = [{'label': 'Table I', 'caption': 'Widths', 'table': '| width | T_grok |\n| 32 | 2850 |'}]
        draft = '# P\n\n## V. Results\nWidth 32 grokked at 2,850 steps and H5 reached 1005 steps.\n'
        seen = []

        def model(body):
            seen.append(body['messages'][1]['content'])
            group = json.loads(seen[-1].split('\nExperiment records: ')[0])['claims']
            return json.dumps({'checks': [{'claim': c['claim'], 'verdict': 'supported'} for c in group]})
        await check(self.engine(model), draft, experiments, tables=tables)
        records = seen[0].split('\nExperiment records: ')[1]
        self.assertGreater(len(records), 18000, 'not cut at 8,000 characters')
        self.assertIn('"t_grok": 1005', records)
        self.assertIn('| 32 | 2850 |', records)
        self.assertLess(records.index('recorded_results'), records.index('project_files'), 'measurements first')
        self.assertNotIn('cut to fit', seen[0])
        text, whole = records_text(experiments, tables, 9000)
        self.assertEqual((len(text), whole), (9000, False))
        self.assertTrue(text.startswith('{"recorded_results"'))

    async def test_claims_the_cut_records_cannot_settle_stay_unchecked(self):
        draft = '# P\n\n## V. Results\nWidth 32 grokked at 2,850 steps over 3 seeds.\n'

        def model(body):
            content = body['messages'][1]['content']
            self.assertIn('cut to fit', content)
            group = json.loads(content.split('\nExperiment records: ')[0])['claims']
            return json.dumps({'checks': [{'claim': c['claim'], 'verdict': 'unchecked'} for c in group]})
        engine = self.engine(model)
        engine.llm.prompt_chars = lambda final=False: 20000
        fixed, report = await check(engine, draft, {'recorded_results': [{'summary': 'x' * 30000}]})
        self.assertEqual((fixed, report['checked'], report['unchecked'], report['removed']), (draft, 0, 1, 0))

    async def test_an_unusable_checker_leaves_the_draft_alone(self):
        sid = self.source()
        draft = f'# P\n\n## I. Introduction\nYaRN extends LLaMA 2 to 128K tokens [{sid}].\n'
        fixed, report = await check(self.engine(lambda body: 'not JSON at all'), draft)
        self.assertEqual((fixed, report['checked']), (draft, 0))


class RevisionTests(unittest.TestCase):
    def test_refined_hypotheses_keep_supported_results_and_revise_the_rest(self):
        previous = normalize_hypotheses([{'statement': 'A'}, {'statement': 'B'}, {'statement': 'C'}], [], set(), 3)
        results = {'H1': {'verdict': 'supported'}, 'H2': {'verdict': 'refuted', 'summary': 'B failed at 32K.'}}
        items = [{'keep': 'h1'}, {'revises': 'H2', 'statement': 'B with 5 seeds'}, {'keep': 'H2'}, {'statement': 'D'}, {'revises': 'H1', 'statement': 'A again'}]
        out = revise_hypotheses(items, previous, results, set(), 3)
        self.assertEqual([(h['id'], h['statement'], h.get('revision', 1)) for h in out],
                         [('H1', 'A', 1), ('H2', 'B with 5 seeds', 2), ('H4', 'D', 1), ('H5', 'A again', 1)])
        self.assertEqual((out[1]['origin'], out[1]['previous']), ('revised', {'statement': 'B', 'verdict': 'refuted', 'summary': 'B failed at 32K.'}))
        self.assertEqual([h['id'] for h in revise_hypotheses([{'statement': 'E'}], previous, results, set(), 3)], ['H1', 'H4'],
                         'a supported hypothesis stays even when the scientist leaves it out')
        self.assertEqual([h.get('revision', 1) for h in retest(previous, results)], [1, 2, 2])
        hypotheses = [{'id': 'H1', 'revision': 2}, {'id': 'H2'}]
        records = [{'hypothesis': 'H1', 'verdict': 'supported'}, {'hypothesis': 'H2', 'verdict': 'refuted'}, {'hypothesis': 'H9', 'verdict': 'supported'}]
        self.assertEqual(list(refine.current_results(hypotheses, records)), ['H2'], 'a revised hypothesis needs a new result')


class CommandTests(Base):
    def test_feedback_command_and_refine_option(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli.main(['feedback', str(self.run_dir), 'Claim 3 is invented.']), 0)
            self.assertEqual(cli.main(['feedback', '--always', 'Give n.']), 0)
            self.assertEqual(cli.main(['feedback', str(self.run_dir)]), 0)
            self.assertEqual(cli.main(['feedback', str(self.run_dir), '--clear']), 0)
        self.assertIn('(always) Give n.', out.getvalue())
        self.assertRegex(out.getvalue(), r'- \(you, \d{4}-\d\d-\d\d\) Claim 3 is invented\.')
        self.assertEqual(refine.load_feedback(self.run_dir)['run'], [])
        self.assertEqual(cli.parser().parse_args(['run', '--refine']).refine, '')
        self.assertEqual(cli.parser().parse_args(['run', '--refine', 'more seeds']).refine, 'more seeds')
        self.assertIsNone(cli.parser().parse_args(['run', 't']).refine)
        with self.assertRaisesRegex(ValueError, '--refine continues an existing run'):
            cli.run_config(vars(cli.parser().parse_args(['run', '--run-dir', str(self.root / 'none'), '--refine'])))

    def test_session_refine_and_feedback_commands(self):
        cwd = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, cwd)
        run = self.root / 'runs' / 'r1'
        run.mkdir(parents=True)
        (run / 'state.json').write_text(json.dumps({'topic': 'Topic A', 'sources': {}, 'notes': [], 'sessions': 1}))
        out = io.StringIO()
        session = Session([], stdout=out)
        session.handle('/feedback The 1M-token claim is invented.')
        session.handle('/feedback always Report n.')
        session.handle('/feedback')
        self.assertEqual(refine.load_feedback(run)['run'][0]['text'], 'The 1M-token claim is invented.')
        self.assertIn('always      Report n.', out.getvalue())
        with patch.object(Session, 'start') as start:
            session.handle('/refine')
            start.assert_not_called()
            self.assertIn('no paper yet', out.getvalue())
            (run / 'paper.md').write_text('# P\n\n## Conclusion\nScaling is open.\n')
            (run / 'hypotheses.json').write_text(json.dumps({'hypotheses': [{'id': 'H1', 'statement': 'Faster'}]}))
            session.handle('/refine 1 use more seeds')
            start.assert_called_once_with('Topic A', run.resolve(), refine='use more seeds')
        self.assertIn('H1 was never tested', out.getvalue())
        self.assertIn('2 corrections', out.getvalue())


@unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'matplotlib is not installed')
class FigureToolkitTests(unittest.TestCase):
    def test_every_kind_of_figure_draws(self):
        from agen1 import paperfigs as pf
        with tempfile.TemporaryDirectory() as temp:
            files = [Path(f) for f in pf.gallery(temp)]
            self.assertGreaterEqual(len(files), len(pf.GUIDE))
            for name in ('network.png', 'cells.png', 'snapshots.png', 'pipeline.png', 'heatmap.png', 'animation.gif'):
                self.assertIn(name, [f.name for f in files])
            self.assertTrue(all(f.stat().st_size > 2000 for f in files))
        mean, low, high, n = pf.mean_ci([1, 2, 3, 4, 5])
        self.assertEqual((mean, n), (3.0, 5))
        self.assertAlmostEqual(high - mean, 2.776 * 2.5 ** .5 / 5 ** .5, places=2)
        self.assertEqual([list(r) for r in pf.rows_of([[1, 2, 3], [4, 5, 6]], 3)], [[1, 4], [2, 5], [3, 6]], 'seeds-by-x arrays are turned around')
        fig, ax = pf.figure()
        self.assertEqual(pf.pareto(ax, {'a': (1, 0.5), 'b': (2, 0.9), 'c': (3, 0.8)}), ['a', 'b'])
        with self.assertRaisesRegex(ValueError, 'one list of per-seed values for each x'):
            pf.line_ci(ax, [1, 2, 3], [[1, 2], [3, 4]])
        pf.plt.close(fig)


if __name__ == '__main__':
    unittest.main()
