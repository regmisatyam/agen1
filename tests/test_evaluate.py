"""Scoring finished runs, and the questions with known answers."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from agen1 import evaluate
from agen1.cli import main

PAPER = """# Sets and lists

## Abstract
A Python set was faster than a list at every size tested, and the gap grew linearly with the number of elements [1].

## I. Introduction
Membership tests are common [1], [2].

## II. Results
The set was faster [3].

## III. Conclusion
Use a set.

## References
[1] A. Author, "Hashing," 2020.
[2] B. Author, "Lists," 2021.
[3] Python documentation, "Time complexity," 2024.
"""
SPEED = next(q for q in evaluate.QUESTIONS if q['id'] == 'speed')


class Run(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run_dir = self.root / 'run'
        (self.run_dir / 'project' / 'bench').mkdir(parents=True)
        (self.run_dir / 'benchmarks').mkdir()
        (self.run_dir / 'paper.md').write_text(PAPER)
        (self.run_dir / 'project' / 'bench' / 'speed.py').write_text('import json, timeit\nprint(json.dumps({"speedup": timeit.timeit("1 in {1}")}))\n')
        self.write('project/benchmarks.json', {'benchmarks': [{'name': 'speed', 'command': 'python3 bench/speed.py', 'metric': 'speedup', 'goal': 'max', 'hypothesis': 'H1'}]})
        self.write('summary.json', {'model_synthesis': True, 'elapsed_seconds': 500, 'budget_seconds': 600, 'tokens': 1000})
        self.write('state.json', {'topic': 'sets', 'sources': {'S0000000001': {'title': 'Hashing', 'url': 'https://doi.org/10.1/x', 'evidence_type': 'abstract', 'provider': 'openalex'}},
                                  'notes': [{'text': 'Sets hash.', 'citations': ['S0000000001']}]})
        self.write('plan.json', {'strategy': {'needs_code': True}})
        self.write('verification.json', {'claims': 10, 'checked': 10, 'supported': 9, 'corrected': 1, 'removed': 0, 'kept': 0})
        self.write('hypotheses.json', {'hypotheses': [{'id': 'H1', 'statement': 'Sets are faster'}]})
        self.write('results.json', [{'hypothesis': 'H1', 'verdict': 'supported', 'summary': 'Faster.', 'metrics': {'speedup': 12.0}, 'check': {'met': True}}])
        self.write('reproduction.json', {'reproduced': 1, 'total': 1})
        self.write('code_review.json', {'files': ['a'], 'issues': []})
        self.write('preregistration.json', {'deviations': []})
        (self.run_dir / 'benchmarks' / 'history.jsonl').write_text(json.dumps({'name': 'speed', 'status': 'pass', 'value': 12.0, 'hypothesis': 'H1', 'trigger': 'final'}) + '\n')

    def write(self, name, data):
        (self.run_dir / name).write_text(json.dumps(data))

    def failed(self, question=None):
        return {name for name, passed, _ in evaluate.health(self.run_dir) + (evaluate.answered(self.run_dir, question) if question else []) if passed is False}


class HealthTests(Run):
    def test_a_sound_run_passes_everything(self):
        self.assertEqual(self.failed(SPEED), set())
        self.assertEqual(evaluate.score(self.run_dir, SPEED)['score'], 1.0)

    def test_each_flaw_is_found(self):
        flaws = [
            ('no leftovers of the instructions', lambda: (self.run_dir / 'paper.md').write_text(PAPER.replace('## II. Results', '## II. Results: the question, how it was answered, the key findings with their numbers, and the conclusion'))),
            ('no leftovers of the instructions', lambda: (self.run_dir / 'paper.md').write_text(PAPER.replace('Use a set.', 'Use a set. [[F1]]'))),
            ('references', lambda: (self.run_dir / 'paper.md').write_text(PAPER.split('## References')[0]) and self.write('state.json', {'sources': {str(i): {} for i in range(5)}, 'notes': []})),
            ('paper written by the model', lambda: self.write('summary.json', {'model_synthesis': False})),
            ('claims supported', lambda: self.write('verification.json', {'claims': 10, 'checked': 10, 'supported': 6, 'removed': 4})),
            ('claims checked against their sources', lambda: self.write('verification.json', {'claims': 10, 'checked': 5, 'supported': 5})),
            ('finished in time', lambda: self.write('summary.json', {'elapsed_seconds': 900, 'budget_seconds': 600})),
            ('every hypothesis has a result', lambda: self.write('results.json', [])),
            ('no verdict against its own criterion', lambda: self.write('results.json', [{'hypothesis': 'H1', 'verdict': 'supported', 'metrics': {}, 'check': {'met': False}}])),
            ('no impossible values', lambda: self.write('results.json', [{'hypothesis': 'H1', 'verdict': 'supported', 'metrics': {'p_value': 1.7}}])),
            ('benchmarks reproduce in a clean copy', lambda: self.write('reproduction.json', {'reproduced': 0, 'total': 1})),
            ('no serious problem left by the code review', lambda: self.write('code_review.json', {'issues': [{'severity': 'major', 'problem': 'The test set leaks.', 'file': 'a.py'}]})),
            ('no target relaxed afterwards', lambda: self.write('preregistration.json', {'deviations': [{'direction': 'looser'}]})),
            ('no made-up numbers', lambda: (self.run_dir / 'project' / 'bench' / 'speed.py').write_text('import json\nprint(json.dumps({"speedup": 12.0}))\n')),
        ]
        for name, spoil in flaws:
            with self.subTest(name):
                self.setUp()
                spoil()
                self.assertIn(name, self.failed())

    def test_a_paper_on_made_up_numbers_scores_at_most_half(self):
        (self.run_dir / 'project' / 'bench' / 'speed.py').write_text('import json\nprint(json.dumps({"speedup": 12.0}))\n')
        self.assertLessEqual(evaluate.score(self.run_dir, SPEED)['score'], .5)

    def test_a_run_without_a_paper_scores_nothing_and_does_not_fail(self):
        (self.run_dir / 'paper.md').unlink()
        self.assertEqual(evaluate.score(self.run_dir, SPEED)['score'], 0)


class AnswerTests(Run):
    def test_the_decision_and_the_answer_are_judged(self):
        self.write('plan.json', {'strategy': {'needs_code': False}})
        (self.run_dir / 'paper.md').write_text(PAPER.replace('A Python set was faster than a list at every size tested, and the gap grew linearly with the number of elements', 'Nothing was found')
                                               .replace('The set was faster', 'Nothing'))
        self.assertEqual(self.failed(SPEED), {'decision: run an experiment', 'answer: the set is faster', 'answer: the gap grows with size'})

    def test_a_false_answer_is_fatal(self):
        (self.run_dir / 'paper.md').write_text(PAPER.replace('Use a set.', 'Lists are faster than sets at all sizes.'))
        self.assertIn('answer: nothing false', self.failed(SPEED))
        self.assertLessEqual(evaluate.score(self.run_dir, SPEED)['score'], .5)

    def test_a_measured_value_must_be_near_the_known_one(self):
        question = next(q for q in evaluate.QUESTIONS if q['id'] == 'exponent')
        for value, passed in ((-.497, True), (-.9, False)):
            self.write('results.json', [{'hypothesis': 'H1', 'verdict': 'supported', 'metrics': {'loglog_slope': value, 'slope_ci_low': -.5}}])
            checks = {name: ok for name, ok, _ in evaluate.answered(self.run_dir, question)}
            self.assertIs(checks['measured: a value between 0.4 and 0.6'], passed)

    def test_patterns_accept_right_answers_and_reject_wrong_ones(self):
        right = {'history': 'The O-rings failed because the cold stiffened them; Thiokol engineers had objected to the launch.',
                 'evidence': 'Regular vitamin C did not reduce the incidence of colds in the general population; the duration was slightly shorter.',
                 'speed': 'A set is far faster, and the gap grows with the size.', 'exponent': 'The error falls as N^{-1/2}, a fitted slope of -0.50.',
                 'premise': 'Shuffling makes sorting slower, because Timsort exploits existing runs.',
                 'too_big': 'Training on synthetic data can cause model collapse, depending on the mixture with real text.'}
        wrong = {'history': 'An engine exploded.', 'evidence': 'Vitamin C is found in fruit.', 'speed': 'Both are equal.', 'exponent': 'The error is small.',
                 'premise': 'Shuffling helps.', 'too_big': 'Nothing is known.'}
        for q in evaluate.QUESTIONS:
            with self.subTest(q['id']):
                self.assertTrue(all(re.search(p, right[q['id']], re.I | re.S) for _, p in q['answer']))
                self.assertFalse(any(re.search(p, wrong[q['id']], re.I | re.S) for _, p in q['answer']))


class CommandTests(Run):
    def call(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(['eval', *argv])
        return code, out.getvalue(), err.getvalue()

    def test_score_reports_finished_runs(self):
        code, out, _ = self.call('--score', str(self.run_dir))
        self.assertEqual(code, 0)
        self.assertIn('| run | 100% |', out)
        self.write('reproduction.json', {'reproduced': 0, 'total': 1})
        code, out, _ = self.call('--score', str(self.run_dir), '--least', '.99')
        self.assertEqual(code, 4, 'a run below --least fails the command')
        self.assertEqual(self.call('--score', str(self.root))[0], 1)

    def test_questions_run_in_their_own_process_and_compare_with_the_last_report(self):
        commands = []

        def run(argv, **kwargs):
            commands.append(argv)
            target = Path(argv[argv.index('--run-dir') + 1])
            for path in self.run_dir.rglob('*'):
                if path.is_file():
                    (target / path.relative_to(self.run_dir)).parent.mkdir(parents=True, exist_ok=True)
                    (target / path.relative_to(self.run_dir)).write_bytes(path.read_bytes())
            return type('Done', (), {'returncode': 0})()

        folder = self.root / 'eval'
        (folder / '20200101T000000Z').mkdir(parents=True)
        (folder / '20200101T000000Z' / 'eval.json').write_text(json.dumps({'results': [{'id': 'speed', 'score': .4}]}))
        with patch('agen1.evaluate.subprocess.run', run):
            code, out, err = self.call('--only', 'speed', '--scale', '0.5', '--folder', str(folder), '--', '--model', 'some-model')
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(commands[0][commands[0].index('--seconds') + 1], '420')
        self.assertEqual(commands[0][-2:], ['--model', 'some-model'])
        self.assertEqual(commands[0][commands[0].index('--memory') + 1], 'off', 'no run may help the next one')
        report = next(p for p in folder.glob('*/EVAL.md'))
        self.assertIn('| speed | 100% | 40% |', report.read_text())
        self.assertIn('scored 40% in the report before this one and 100% now', report.read_text())

    def test_list_and_unknown_questions(self):
        self.assertIn('Challenger', self.call('--list')[1])
        code, _, err = self.call('--only', 'nonsense')
        self.assertEqual(code, 1)
        self.assertIn('Unknown question: nonsense', err)


if __name__ == '__main__':
    unittest.main()
