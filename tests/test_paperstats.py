"""paperstats.py against reference values computed with SciPy, and against real SciPy where it is installed."""
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from agen1 import paperstats as ps

A = [12.1, 11.4, 13.3, 12.8, 10.9, 12.2, 13.9, 11.7]
B = [10.2, 10.9, 11.1, 12.5, 9.8, 10.7, 12.0, 11.9]


class ReferenceTests(unittest.TestCase):
    def near(self, value, expected, places=9):
        self.assertTrue(math.isclose(value, expected, rel_tol=10 ** -places), f'{value} is not {expected}')

    def test_comparisons(self):
        welch, paired = ps.compare(A, B, paired=False), ps.compare(A, B, paired=True)
        self.near(welch['p_value'], 0.03221889744094855)
        self.near(welch['df'], 13.935554753982107)
        self.near(welch['diff_ci_low'], 0.11269398773536743)
        self.near(welch['p_value_rank'], 0.04583953016516844)  # with ties: the normal approximation
        self.near(ps.mann_whitney(A[:4], B), 0.04848484848484849)
        self.near(paired['p_value'], 0.007348177673912972)
        self.near(paired['diff_ci_low'], 0.42117385758607007)
        self.near(paired['diff_ci_high'], 1.87882614241393)
        self.near(ps.wilcoxon([.3, -.1, .5, .7, .2, .9, 1.1, -.4]), 0.078125)
        self.near(ps.describe(A)['ci_high'], 13.122848848965626)

    def test_other_tests(self):
        self.near(ps.groups({'a': A, 'b': B, 'c': [9, 10, 11.05]})['p_value'], 0.021214912561848428)
        self.near(ps.correlation(A, B)['p_value'], 0.11980806653428402)
        self.near(ps.correlation(A, B, 'spearman')['r'], 0.6428571428571429)
        line = ps.fit(A, B)
        self.near(line['slope'], 0.5557145412269715)
        self.near(line['slope_ci_high'], 1.3058129817892674)
        self.near(ps.fit([1, 10, 100, 1000], [2, 200, 20000, 2e6], log=True)['slope'], 2)
        few = ps.proportions(3, 20, 11, 20)
        self.near(few['p_value'], 0.018701126042616586)
        self.near(few['rate_a_ci_low'], 0.05236874589621662)
        self.assertEqual(ps.wilson(0, 10)[0], 0)
        self.near(ps.t_critical(4), 2.7764451051977934)
        self.near(ps.t_p(27.79, 79), 1.55124578967385e-42, 7)

    def test_holm(self):
        for value, expected in zip(ps.holm([.01, .04, .03, .005]), [.03, .06, .06, .02]):
            self.near(value, expected)
        self.assertEqual(ps.holm({'H1': .04, 'H2': .9}), {'H1': .08, 'H2': .9})

    def test_against_scipy_when_it_is_installed(self):
        try:
            from scipy import stats
        except ImportError:
            self.skipTest('SciPy is not installed')
        rng = random.Random(3)
        for _ in range(60):
            n, m = rng.randint(3, 40), rng.randint(3, 40)
            a, b, c = ([round(rng.gauss(mu, 2), 1) for _ in range(k)] for mu, k in ((5, n), (6, m), (5.5, n)))
            self.near(ps.compare(a, b, paired=False)['p_value'], stats.ttest_ind(a, b, equal_var=False).pvalue, 8)
            self.near(ps.compare(a, c, paired=True)['p_value'], stats.ttest_rel(a, c).pvalue, 8)
            self.near(ps.groups({'a': a, 'b': b, 'c': c})['p_value'], stats.kruskal(a, b, c).pvalue, 8)
            self.near(ps.mann_whitney(a, b), stats.mannwhitneyu(a, b, method='exact' if len({*a, *b}) == n + m and min(n, m) <= 8 else 'asymptotic').pvalue, 8)


class HonestyTests(unittest.TestCase):
    """What an engineer got wrong by hand: each of these once reached, or nearly reached, a paper."""
    def rows(self, sizes=(64, 128, 256)):
        rng = random.Random(0)
        return [{'run': r, 'size': x, 'method': m, 'ns': 100 + x * (3 if m == 'plus' else 1) + rng.random()} for r in range(6) for x in sizes for m in ('plus', 'join')]

    def test_position_does_not_make_a_pair(self):
        rows = self.rows()
        with self.assertRaisesRegex(ValueError, 'several rows'):
            ps.pairs(rows, 'ns', 'method', 'join', 'plus', by=['size'])
        a, b = ps.pairs(random.Random(1).sample(rows, len(rows)), 'ns', 'method', 'join', 'plus', by=['run', 'size'])
        self.assertEqual(len(a), 18)
        self.assertTrue(all(x < y for x, y in zip(a, b)))
        with self.assertRaisesRegex(ValueError, 'no partner'):
            ps.pairs(rows[1:], 'ns', 'method', 'join', 'plus', by=['run', 'size'])

    def test_a_crossover_at_the_end_of_the_sweep_is_a_bound(self):
        rows = self.rows()
        sweep = {x: (ps.values(rows, 'ns', size=x, method='join'), ps.values(rows, 'ns', size=x, method='plus')) for x in (64, 128, 256)}
        found = ps.crossover(sweep)
        self.assertEqual((found['at'], found['edge'], found['text']), (64, 'low', 'at or below 64, the smallest value tested'))
        never = ps.crossover({x: (b, a) for x, (a, b) in sweep.items()})
        self.assertEqual((never['at'], never['edge']), (None, 'high'), 'never reached is not the largest size')
        inside = ps.crossover({32: ([5, 6, 5.5], [5.2, 5.9, 5.4]), **sweep})
        self.assertEqual((inside['at'], inside['after'], inside['edge']), (64, 32, ''))

    def test_the_best_setting_at_the_end_of_the_range_says_so(self):
        found = ps.best({1: [.5, .52, .51], 2: [.6, .61, .6], 4: [.8, .79, .81], 8: [.8, .81, .82]})
        self.assertEqual((found['at'], found['edge'], found['not_distinguishable']), (8, 'high', [4]))

    def test_what_cannot_be_computed_is_an_error_never_a_number(self):
        for call in (lambda: ps.describe([3.0]), lambda: ps.describe([1.0, None, 2.0]), lambda: ps.describe([1.0, float('nan')]), lambda: ps.compare([1, 1, 1], [1, 1, 1], paired=True),
                     lambda: ps.compare([1, 2], [1, 2, 3], paired=True), lambda: ps.ratio([1, 2, 3, 4, 5], [0, 1, 2, 3, 4], paired=False), lambda: ps.correlation([1, 1, 1, 1], [1, 2, 3, 4]),
                     lambda: ps.read('/nonexistent/*.csv')):
            with self.assertRaises(ValueError):
                call()

    def test_it_runs_without_anything_installed_and_its_numbers_can_be_recorded(self):
        with tempfile.TemporaryDirectory() as folder:
            script = ('import paperstats as ps, sys\nassert not {"numpy", "scipy"} & set(sys.modules)\n'
                      'rows = ps.read("raw.csv")\na, b = ps.pairs(rows, "ms", "method", "ours", "base", by="seed")\n'
                      'ps.save("results/h1.json", h1=ps.compare(a, b, paired=True), speedup=ps.ratio(b, a, paired=True), missing=float("nan"))\n'
                      'ps.table("results/summary.csv", rows, "ms", by=["method"])\n')
            (Path(folder) / 'paperstats.py').write_text(Path(ps.__file__).read_text())
            (Path(folder) / 'raw.csv').write_text('seed,method,ms\n' + ''.join(f'{s},ours,{10 + s * .1}\n{s},base,{20 + s * .3}\n' for s in range(6)))
            done = subprocess.run([sys.executable, '-S', '-c', script], cwd=folder, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            saved = json.loads((Path(folder) / 'results/h1.json').read_text())
            self.assertIsNone(saved['missing'])
            self.assertLess(saved['h1']['p_value'], .001)
            self.assertEqual((Path(folder) / 'results/summary.csv').read_text().splitlines()[0], 'method,n,ms_mean,ms_std,ms_ci_low,ms_ci_high')


if __name__ == '__main__':
    unittest.main()
