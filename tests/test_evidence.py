"""Faults in the data itself (evidence.py), and the plan step that makes outdated figures and tables again.

The cases come from the December 21 run on memory retrieval. Its main table showed numbers five hours older than the
data; the lead planned "Regenerate figures and main table" three times, and each time the step was dropped because
the old files were there."""
import json
import os
import random
import time
import unittest

from agen1 import evidence, refine
from agen1.builder import BuildPhase
from agen1.workplan import makes_again
from test_integrity import Base

FIGURES = '''import csv, harness
rows = list(csv.DictReader(open("results/trials.csv")))
with open("results/main_table.csv", "w") as f:
    f.write("method,mrr\\n")
pf.save(fig, "figures/bars.png")
'''
CAPTION = 'Mean reciprocal rank of each method on 470 questions; error bars are 95% confidence intervals.'
MINUTE = 60


class Case(Base):
    def setUp(self):
        super().setUp()
        for folder in ('results', 'figures'):
            (self.project / folder).mkdir(exist_ok=True)
        self.start = time.time() - 600 * MINUTE

    def save(self, name, text, minute=None):
        """Write a project file as if this many minutes after the start; without one, now."""
        path = self.project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        if minute is not None:
            os.utime(path, (self.start + minute * MINUTE,) * 2)
        return path

    def table(self, name, conditions, items=60, minute=None, column='method', **more):
        """One row for each item and condition: conditions maps a name to a function from the item's number to its outcome."""
        rows = [f'q{i},{label},{outcome(i):.4f}' for label, outcome in conditions.items() for i in range(items)]
        return self.save(f'results/{name}', f'question_id,{column},mrr\n' + '\n'.join(rows) + '\n', minute)

    async def study(self):
        """Data, the script that draws it, and its registered table and figure."""
        self.save('harness.py', 'def rank(): return 1\n', 0)
        self.save('make_figures.py', FIGURES, 0)
        self.save('results/trials.csv', 'method,mrr\nACT-R,0.78\n', 10)
        self.save('results/main_table.csv', 'method,mrr\nACT-R,0.78\n', 11)
        self.save('figures/bars.png', 'png', 11)
        await self.tools.execute('engineer-1', 'add_table', {'path': 'results/main_table.csv', 'caption': CAPTION})
        await self.tools.execute('engineer-1', 'add_figure', {'path': 'figures/bars.png', 'caption': CAPTION})


class OutdatedTests(Case):
    async def test_a_table_is_outdated_when_its_data_changed_not_when_it_was_saved_again(self):
        await self.study()
        self.assertEqual(self.tools.outdated(), [])
        self.save('results/trials.csv', 'method,mrr\nACT-R,0.78\n', 90)
        self.assertEqual(self.tools.outdated(), [], 'a benchmark that saves the same rows again changes nothing')
        self.save('results/trials.csv', 'method,mrr\nACT-R,0.80\n', 100)
        old = self.tools.outdated()
        self.assertEqual([(o['id'], o['script'], o['changed']) for o in old], [('table-1', 'make_figures.py', ['results/trials.csv']), ('figure-1', 'make_figures.py', ['results/trials.csv'])])
        self.assertIn('run make_figures.py again', evidence.outdated_line(old[0]))
        self.save('results/main_table.csv', 'method,mrr\nACT-R,0.80\n', 101)
        self.assertEqual([o['id'] for o in self.tools.outdated()], ['figure-1'])
        # What was seen survives a restart, in figures.json.
        self.assertIn('made_from', json.loads((self.run_dir / 'figures.json').read_text())[0])

    async def test_only_the_code_that_saves_a_file_makes_it(self):
        await self.study()
        self.save('check.py', 'import csv\nprint(open("results/main_table.csv").read(), open("results/other.csv").read())\nopen("results/log.json", "w")\n', 200)
        self.save('results/other.csv', 'a\n1\n', 300)
        self.assertEqual(self.tools.outdated(), [])

    async def test_code_written_out_in_a_command_counts_too(self):
        await self.study()
        (self.project / 'make_figures.py').unlink()
        self.assertEqual(self.tools.outdated(), [])
        self.tools.log_command("python - <<'E'\n" + FIGURES + "E")
        self.save('results/trials.csv', 'method,mrr\nACT-R,0.80\n', 100)
        self.assertEqual([(o['id'], o['script']) for o in self.tools.outdated()], [('table-1', ''), ('figure-1', '')])

    async def test_the_paper_leaves_out_an_outdated_table_and_marks_an_outdated_figure(self):
        await self.study()
        self.save('results/trials.csv', 'method,mrr\nACT-R,0.80\n', 100)
        phase = BuildPhase(self.engine, self.tools)

        def shown():
            self.tools.refresh_artifacts()
            self.engine.build_report = phase.report(None)
            return [(c['label'], 'may not show the final numbers' in c['caption']) for c in self.engine.paper_artifacts()[0] if c['made_by'] == 'build agent']
        self.assertEqual(shown(), [('Fig. 1', True)])
        self.assertEqual(self.engine.appendix().count('it was made before results/trials.csv changed, and not made again'), 1)
        self.save('results/main_table.csv', 'method,mrr\nACT-R,0.80\n', 101)
        self.save('figures/bars.png', 'png2', 101)
        self.assertEqual(shown(), [('Fig. 1', False), ('Table I', False)])
        self.assertNotIn('Left out', self.engine.appendix())


class PlanTests(Case):
    def step(self, title, kind='figures', **check):
        return {'title': title, 'kind': kind, 'instructions': title, 'hypothesis': '', 'stated': True, 'done_when': [check]}

    async def test_the_steps_that_the_december_21_run_dropped_are_run(self):
        await self.study()
        phase = BuildPhase(self.engine, self.tools)
        fix = self.step('Fix spreading-activation bug in harness', 'fix', command='python -m unittest')
        rerun = self.step('Re-run H1 full + synthetic with fixed spreading', 'experiment', file='results/trials.csv')
        redraw = self.step('Regenerate figures and main table from fixed raw results', table='results/main_table.csv')
        plan = [fix, rerun, redraw]
        self.assertEqual(phase.worthwhile(plan), plan)
        # They are done when the files are newer than the plan, not because the old ones are there.
        steps = phase.workplan.revise(plan)
        self.assertIn('not been written again', phase.workplan.unmet(steps[1])[0])
        self.assertIn('not been made again', phase.workplan.unmet(steps[2])[0])
        self.save('results/trials.csv', 'method,mrr\nACT-R,0.80\n')
        self.assertEqual(phase.workplan.unmet(steps[1]), [])
        self.save('results/main_table.csv', 'method,mrr\nACT-R,0.80\n')
        self.assertEqual(phase.workplan.unmet(steps[2]), [])

    async def test_making_the_same_thing_again_is_still_dropped(self):
        await self.study()
        phase = BuildPhase(self.engine, self.tools)
        redraw = self.step('Regenerate the main table', table='results/main_table.csv')
        self.assertIn('newer than the data and the code', phase.workplan.worth_running(redraw, 'H1 has no result'))
        # A module that the script imports changed: the table may come out differently.
        self.save('harness.py', 'def rank(): return 2\n', 60)
        self.assertEqual(phase.workplan.worth_running(redraw, 'H1 has no result'), '')

    async def test_a_plain_step_whose_table_is_outdated_does_not_hold(self):
        await self.study()
        phase = BuildPhase(self.engine, self.tools)
        step = self.step('Main results table', table='results/main_table.csv')
        self.assertEqual(phase.workplan.worth_running(step, 'left'), 'its conditions already hold')
        self.save('results/trials.csv', 'method,mrr\nACT-R,0.80\n', 100)
        self.assertEqual(phase.workplan.worth_running(step, 'left'), '')
        self.assertIn('before results/trials.csv changed', phase.workplan.unmet(step)[0])

    async def test_a_fix_of_code_does_not_need_a_newer_file(self):
        await self.study()
        phase = BuildPhase(self.engine, self.tools)
        step = phase.workplan.revise([self.step('Fix the harness', 'fix', file='harness.py')])[0]
        self.assertEqual(phase.workplan.unmet(step), [])

    def test_titles_that_say_again(self):
        for title in ('Re-run H1', 'Regenerate figures/table from corrected raw results', 'Recompute the statistics', 'Update the main table', 'Draw Fig. 2 again', 'Redo the ablation'):
            self.assertTrue(makes_again({'title': title, 'kind': 'figures'}), title)
        for title in ('Record H1', 'Full LongMemEval run', 'Report the results', 'Figures and tables', 'Statistical analysis'):
            self.assertFalse(makes_again({'title': title, 'kind': 'figures'}), title)

    async def test_the_engine_has_outdated_figures_made_again_before_the_build_ends(self):
        await self.study()
        phase = BuildPhase(self.engine, self.tools)
        self.assertFalse(phase.redraw())
        self.save('results/trials.csv', 'method,mrr\nACT-R,0.80\n', 100)
        self.assertIn('Figures and tables to make again', phase.project_view())
        self.assertTrue(phase.redraw())
        step = phase.workplan.next()
        self.assertEqual(step['done_when'], [{'table': 'results/main_table.csv'}, {'figure': 'figures/bars.png'}])
        self.assertIn('- Run make_figures.py again: table-1 (results/main_table.csv), figure-1 (figures/bars.png) were made before results/trials.csv changed', step['instructions'])
        self.assertEqual(len(phase.workplan.unmet(step)), 2)
        for _ in range(9):
            phase.redraw()
        self.assertLessEqual(phase.redraws, 4)


class ItemTests(Case):
    def test_items_that_are_copies_of_a_few_are_found(self):
        chance = random.Random(1)
        kinds = [(chance.random(), chance.random()) for _ in range(8)]
        self.table('synthetic.csv', {'Embedding': lambda i: kinds[i % 8][0], 'ACT-R': lambda i: kinds[i % 8][1]}, items=50)
        found = evidence.repeated(self.project)
        self.assertEqual([(f['items'], f['distinct'], f['copies']) for f in found], [(50, 8, 6)])
        self.assertIn('so n is 8, not 50', evidence.repeated_line(found[0]))
        self.assertTrue(any('n is 8' in fault['fact'] for fault in self.tools.noticed()))

    def test_distinct_items_and_coarse_outcomes_are_not_copies(self):
        chance = random.Random(2)
        ranks = {(m, i): 1 / chance.choice([1, 1, 1, 1, 2, 3, 4, 5, 7, 10]) for m in 'ab' for i in range(300)}
        self.table('ranks.csv', {'a': lambda i: ranks['a', i], 'b': lambda i: ranks['b', i]}, items=300)
        # Right or wrong, for two methods: only four patterns are possible.
        self.table('binary.csv', {'a': lambda i: ranks['a', i] == 1, 'b': lambda i: ranks['b', i] == 1}, items=300)
        # Ratings from 1 to 5 by one judge.
        self.table('ratings.csv', {'a': lambda i: 1 + i % 5}, items=100)
        self.assertEqual(evidence.repeated(self.project), [])


class DriftTests(Case):
    def test_a_baseline_redefined_under_the_same_name(self):
        self.table('h4_trials.csv', {'Base-level only': lambda i: .9 + i % 7 / 100, 'Spreading': lambda i: .4 + i % 5 / 100}, minute=1)
        self.table('h4_fixed_trials.csv', {'Base-level only': lambda i: .45 + i % 7 / 100, 'Spreading': lambda i: .4 + i % 5 / 100}, minute=2, column='condition')
        found = evidence.drifted(self.project)
        self.assertEqual([(f['condition'], [v['files'] for v in f['versions']]) for f in found], [('Base-level only', [['results/h4_fixed_trials.csv'], ['results/h4_trials.csv']])])
        self.assertIn('0.479 in results/h4_fixed_trials.csv; 0.929 in results/h4_trials.csv', evidence.drifted_line(found[0]))

    def test_older_code_shows_even_when_the_mean_hardly_moves(self):
        same = lambda i: 1 / (1 + i % 6)
        old, new = (lambda i: .5 + i % 4 / 10), (lambda i: .5 + (i + i % 3) % 4 / 10)
        self.table('strata.csv', {'Embedding': same, 'ACT-R': old}, minute=1)
        self.table('h1_live.csv', {'Embedding': same, 'ACT-R': new}, minute=2)
        self.assertEqual([f['condition'] for f in evidence.drifted(self.project)], ['ACT-R'])

    def test_a_condition_named_in_two_columns_is_reported_once(self):
        for name, shift in (('old.csv', 0), ('new.csv', .3)):
            rows = [f'q{i},{cell},{label},{value + i % 7 / 100}' for cell, label, value in (('base', 'Base-level only', .2 + shift), ('S=1', 'Spreading', .7)) for i in range(40)]
            self.save(f'results/{name}', 'question_id,cell,condition,mrr\n' + '\n'.join(rows) + '\n')
        self.assertEqual(len(evidence.drifted(self.project)), 1)

    async def test_drawing_again_from_a_file_of_older_code_is_warned_about(self):
        await self.study()
        for name, shift in (('old.csv', 0), ('new.csv', .3)):
            self.table(name, {'ACT-R': lambda i: .2 + shift + i % 7 / 100, 'Embedding': lambda i: .3 + i % 5 / 100})
        self.save('results/trials.csv', 'method,mrr\nACT-R,0.80\n', 100)
        phase = BuildPhase(self.engine, self.tools)
        self.assertTrue(phase.redraw())
        self.assertIn("'ACT-R' does not give the same outcomes in every file", phase.workplan.next()['instructions'])

    def test_other_seeds_are_not_another_system(self):
        chance = random.Random(3)
        for run in range(4):
            draws = {(m, i): chance.gauss(.6, .1) for m in 'ab' for i in range(200)}
            self.table(f'run{run}.csv', {'a': lambda i: draws['a', i], 'b': lambda i: draws['b', i]}, items=200)
        self.assertEqual(evidence.drifted(self.project), [])

    async def test_the_engineer_who_records_a_result_hears_of_it(self):
        self.tools.hypotheses[0]['conditions'] = ['ACT-R', 'Embedding']
        for name, shift in (('old.csv', 0), ('new.csv', .3)):
            self.table(name, {'Embedding': lambda i: .2 + shift + i % 7 / 100, 'ACT-R': lambda i: .3 + i % 5 / 100})
        self.save('results/stats.json', json.dumps({'accuracy': .4321}))
        recorded = await self.record('refuted', {'accuracy': .4321})
        self.assertIn("'Embedding' does not give the same outcomes in every file", recorded['changed_condition'])


class InputTests(Case):
    def test_an_encoder_whose_limit_nobody_measured(self):
        self.save('harness.py', '# SentenceTransformer("x") is loaded below\n\nmodel = SentenceTransformer("all-MiniLM-L6-v2")\n')
        self.assertEqual([(c['file'], c['line']) for c in evidence.cut_inputs(self.project)], [('harness.py', 3)])
        self.save('results/inputs.json', json.dumps({'truncated_share': .98, 'tokens_read_share': .107}))
        self.assertEqual(evidence.cut_inputs(self.project), [])

    def test_projects_without_an_encoder(self):
        self.save('sim.py', 'import random\nprint(random.random())\n')
        self.assertEqual(self.tools.noticed(), [])


class ReportTests(Case):
    async def test_faults_reach_the_lead_the_skeptic_the_paper_and_the_next_iteration(self):
        self.save('harness.py', 'model = SentenceTransformer("all-MiniLM-L6-v2")\n')
        await self.measure(.7, target=None)
        await self.record('refuted', {'accuracy': .7})
        asked = []

        def model(body):
            asked.append(body['messages'][-1]['content'])
            return json.dumps({'findings': [{'hypothesis': 'H1', 'kind': 'unsound', 'severity': 'major', 'problem': 'Most of each input was never read.', 'quote': 'the model reads only the start of a long input'}]})
        self.model = model
        phase = BuildPhase(self.engine, self.tools)
        self.assertIn('Faults the engine found in the data', phase.project_view())
        self.assertIn('save truncated_share', phase.project_view())
        review = await phase.review_results()
        self.assertIn('Noticed by the engine:\n- harness.py:1', asked[-1])
        self.assertEqual([f['kind'] for f in review['findings']], ['unsound'])
        report = self.engine.build_report = phase.report(None)
        self.assertEqual(len(report['integrity']['data_faults']), 1)
        self.assertIn('faults_in_the_data', self.engine.integrity_payload())
        appendix = self.engine.appendix()
        self.assertIn('**Fault in the data:** harness.py:1', appendix)
        self.assertNotIn('save truncated_share', appendix, 'the paper states the fact, not what the engineers were told to do')
        self.assertNotIn('no deviations', appendix)
        self.assertIn('The results review does not accept the verdict on H1', appendix)
        (self.run_dir / 'build.json').write_text(json.dumps(report))
        self.assertTrue(any('Fault in the data' in line for line in refine.outcomes(self.run_dir)['unsuccessful']))


if __name__ == '__main__':
    unittest.main()
