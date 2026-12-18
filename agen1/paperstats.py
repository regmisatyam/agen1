"""paperstats: the statistics a research paper reports, done the same correct way every time.

agen1 copies this file into every project, so analysis scripts can use it directly:

    import paperstats as ps

    rows = ps.read("results/raw_*.csv")                              # one row per trial; numbers are numbers
    a, b = ps.pairs(rows, "ns", "method", "ours", "baseline", by=["seed", "size"])
    result = ps.compare(a, b, paired=True)                           # means, 95% CIs, p, effect size
    speed = ps.ratio(b, a, paired=True)                              # how many times faster, with its 95% CI
    ps.save("results/analysis.json", h1=result, h1_speedup=speed)    # then record_result these numbers

It needs only Python's standard library. `python paperstats.py` prints the guide below. Every
function raises ValueError, saying why, when the data cannot support what is asked of it: too few
trials, pairs that do not belong together, missing values. It never returns a made-up number.
"""
import csv
import glob
import json
import math
from pathlib import Path
import random
from statistics import NormalDist, fmean, median, stdev
import sys


GUIDE = [
    ("one condition's trials", "describe(values)  -> n, mean, std, 95% CI, median"),
    ("two conditions measured on the same seeds or items", "a, b = pairs(rows, value, condition, 'ours', 'baseline', by=['seed']); compare(a, b, paired=True)"),
    ("two conditions measured on different samples", "compare(a, b, paired=False)  (Welch's t-test, Mann-Whitney beside it)"),
    ("how many times faster, smaller, or better", "ratio(a, b, paired=...)  -> mean(a) / mean(b) with a bootstrap 95% CI"),
    ("successes out of attempts", "proportions(k_a, n_a, k_b, n_b)  (Wilson intervals, Fisher's exact test)"),
    ("more than two conditions", "groups({'name': values, ...})  (Kruskal-Wallis), then compare() pairs of them and holm() the p-values"),
    ("several p-values in one study", "holm([p1, p2, ...]) or holm({'H1': p1, ...})  -> adjusted p-values"),
    ("whether two quantities go together", "correlation(x, y, method='spearman')"),
    ("how a cost grows: a slope, or a scaling exponent", "fit(x, y), or fit(x, y, log=True) for y ~ x^slope"),
    ("from where on one method beats another", "crossover({size: (ours, baseline), ...}, goal='min')"),
    ("which setting of a swept variable is best", "best({setting: values, ...}, goal='max')"),
    ("the paper's main results table", "table('results/summary.csv', rows, value='ns', by=['method', 'size'])"),
]
NORMAL = NormalDist()


def guide():
    print(__doc__)
    for data, call in GUIDE:
        print(f"- {data}:\n    {call}")


# --- Reading and pairing the raw results --------------------------------------------------------

def _value(text):
    text = text.strip()
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def read(pattern):
    """The rows of every CSV file that matches, as dictionaries with numbers converted."""
    paths = sorted(glob.glob(str(pattern)))
    if not paths:
        raise ValueError(f"no file matches {pattern}; run the experiment first")
    rows = []
    for path in paths:
        with open(path, newline="", encoding="utf-8") as file:
            rows += [{k: _value(v) if isinstance(v, str) else v for k, v in row.items()} for row in csv.DictReader(file)]
    if not rows:
        raise ValueError(f"{pattern} has no rows")
    return rows


def select(rows, **where):
    """The rows whose columns have these values: select(rows, method="ours", size=64)."""
    return [row for row in rows if all(row.get(k) == v for k, v in where.items())]


def values(rows, column, **where):
    """One column of the selected rows, as numbers."""
    return _numbers([row.get(column) for row in select(rows, **where)], column)


def pairs(rows, value, condition, a, b, by):
    """(values of a, values of b) matched by the columns in `by`, such as the seed and the item.

    Two measurements are a pair only when they share everything but the condition: the same seed, the
    same input. The i-th row of one condition and the i-th of the other are not a pair because of
    their position, so this refuses to guess."""
    by = [by] if isinstance(by, str) else list(by)
    if not by:
        raise ValueError("by must name the columns that make two measurements a pair, such as ['seed']; without one, compare(a, b, paired=False)")
    found = {a: {}, b: {}}
    for row in rows:
        if row.get(condition) in found:
            if missing := [c for c in by if c not in row]:
                raise ValueError(f"the rows have no column {', '.join(missing)}")
            key = tuple(row[c] for c in by)
            if key in found[row[condition]]:
                raise ValueError(f"{row[condition]} has several rows for {dict(zip(by, key))}, so {by} does not say which belong together; add the column "
                                 "that tells them apart (the trial number, if a trial ran both conditions), or compare(a, b, paired=False)")
            found[row[condition]][key] = row.get(value)
    if found[a].keys() != found[b].keys():
        lonely = len(found[a].keys() ^ found[b].keys())
        raise ValueError(f"{lonely} measurements have no partner in the other condition ({len(found[a])} of {a}, {len(found[b])} of {b}); run the missing trials")
    keys = sorted(found[a], key=repr)
    return _numbers([found[a][k] for k in keys], value), _numbers([found[b][k] for k in keys], value)


def _numbers(data, name="values", least=1):
    data = list(data)
    for item in data:
        if isinstance(item, (str, type(None))) or not math.isfinite(item):
            raise ValueError(f"{name} contains {item!r}, which is not a measurement; fix or explain the missing trial, do not drop it silently")
    if len(data) < least:
        raise ValueError(f"{name} has {len(data)} value{'s' * (len(data) != 1)}; at least {least} are needed")
    return [float(item) for item in data]


# --- Distributions ------------------------------------------------------------------------------

def _beta_fraction(a, b, x):
    """The continued fraction of the incomplete beta function (modified Lentz)."""
    tiny, c, d = 1e-300, 1.0, 1 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 10_000):
        for numerator in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)), -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d, c = 1 + numerator * d, 1 + numerator / c
            d, c = 1 / (d if abs(d) > tiny else tiny), c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return h


def _beta(a, b, x):
    """The regularized incomplete beta function."""
    if x <= 0 or x >= 1:
        return float(x >= 1)
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    return front * _beta_fraction(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - front * _beta_fraction(b, a, 1 - x) / b


def t_p(t, df):
    """The two-sided p-value of a t statistic."""
    if math.isinf(t):
        return 0.0
    x = df / (df + t * t)
    # For tiny p the direct form keeps its precision.
    return _beta(df / 2, .5, x)


def t_critical(df, level=.95):
    """The t value that a two-sided interval at this level reaches."""
    low, high = 0.0, 2.0
    while t_p(high, df) > 1 - level:
        high *= 2
    for _ in range(200):
        middle = (low + high) / 2
        if middle in (low, high):
            break
        low, high = (middle, high) if t_p(middle, df) > 1 - level else (low, middle)
    return (low + high) / 2


def _chi2_p(x, df):
    """The upper tail of the chi-squared distribution."""
    a, x = df / 2, x / 2
    if x <= 0:
        return 1.0
    front = math.exp(a * math.log(x) - x - math.lgamma(a))
    if x < a + 1:
        term = total = 1 / a
        n = a
        while abs(term) > abs(total) * 1e-16:
            n += 1
            term *= x / n
            total += term
        return max(0.0, 1 - front * total)
    tiny, b = 1e-300, x + 1 - a
    c, d = 1 / tiny, 1 / b
    h = d
    for i in range(1, 10_000):
        numerator = -i * (i - a)
        b += 2
        d, c = numerator * d + b, b + numerator / c
        d, c = 1 / (d if abs(d) > tiny else tiny), c if abs(c) > tiny else tiny
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return front * h


def _ranks(data):
    """(average ranks, the sizes of the ties)."""
    order = sorted(range(len(data)), key=data.__getitem__)
    ranks, ties, i = [0.0] * len(data), [], 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and data[order[j + 1]] == data[order[i]]:
            j += 1
        for k in order[i:j + 1]:
            ranks[k] = (i + j) / 2 + 1
        ties.append(j - i + 1)
        i = j + 1
    return ranks, ties


# --- Single conditions and comparisons ----------------------------------------------------------

def describe(data, level=.95):
    """n, mean, standard deviation, the mean's confidence interval (Student's t), and the median."""
    data = _numbers(data, least=2)
    mean, std = fmean(data), stdev(data)
    half = t_critical(len(data) - 1, level) * std / math.sqrt(len(data))
    return {"n": len(data), "mean": mean, "std": std, "ci_low": mean - half, "ci_high": mean + half, "median": median(data)}


def wilcoxon(differences):
    """The two-sided p-value of the Wilcoxon signed-rank test; exact for up to 25 untied pairs."""
    kept = [d for d in differences if d]
    if not kept:
        return 1.0
    ranks, ties = _ranks([abs(d) for d in kept])
    n, plus = len(kept), sum(r for r, d in zip(ranks, kept) if d > 0)
    if n <= 25 and len(kept) == len(differences) and max(ties) == 1:
        counts = [1] + [0] * (n * (n + 1) // 2)
        for rank in range(1, n + 1):
            for total in range(len(counts) - 1, rank - 1, -1):
                counts[total] += counts[total - rank]
        low = min(plus, n * (n + 1) / 2 - plus)
        return min(1.0, 2 * sum(counts[:int(low) + 1]) / 2 ** n)
    mean = n * (n + 1) / 4
    spread = math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - sum(t ** 3 - t for t in ties) / 48)
    return math.erfc(max(0.0, abs(plus - mean) - .5) / spread / math.sqrt(2)) if spread else 1.0


def mann_whitney(a, b):
    """The two-sided p-value of the Mann-Whitney U test; exact for small samples without ties."""
    n, m = len(a), len(b)
    ranks, ties = _ranks([*a, *b])
    u = sum(ranks[:n]) - n * (n + 1) / 2
    if max(ties) == 1 and min(n, m) <= 8 and n * m <= 2500:
        # ways[i][s]: how many orders of i and the m others give the statistic s.
        ways = [[1] + [0] * (n * m)] + [[0] * (n * m + 1) for _ in range(n)]
        for position in range(1, n + m + 1):
            for i in range(min(n, position), 0, -1):
                others = position - i
                if others <= m:
                    ways[i] = [ways[i][s] + (ways[i - 1][s - others] if s >= others else 0) for s in range(n * m + 1)]
        low = min(u, n * m - u)
        return min(1.0, 2 * sum(ways[n][:int(low) + 1]) / math.comb(n + m, n))
    total = n + m
    spread = math.sqrt(n * m / 12 * (total + 1 - sum(t ** 3 - t for t in ties) / (total * (total - 1))))
    return math.erfc(max(0.0, abs(u - n * m / 2) - .5) / spread / math.sqrt(2)) if spread else 1.0


def compare(a, b, *, paired, level=.95):
    """Compare condition a with condition b.

    paired=True when a[i] and b[i] share a seed or an item (pairs() makes sure of it), else False. Gives
    both means, the difference a - b with its confidence interval, the p-value of the t-test that
    fits (paired, or Welch's, which does not assume equal variances), the p-value of the rank test that
    fits (Wilcoxon or Mann-Whitney), and the standardized effect size."""
    a, b = _numbers(a, "a", 2), _numbers(b, "b", 2)
    mean_a, mean_b = fmean(a), fmean(b)
    if paired:
        if len(a) != len(b):
            raise ValueError(f"a has {len(a)} values and b has {len(b)}, so they are not pairs")
        differences = [x - y for x, y in zip(a, b)]
        spread, df = stdev(differences), len(a) - 1
        error, size_by = spread / math.sqrt(len(a)), spread
        test, rank_test, p_rank = "paired t-test", "Wilcoxon signed-rank", wilcoxon(differences)
    else:
        va, vb = stdev(a) ** 2 / len(a), stdev(b) ** 2 / len(b)
        error = math.sqrt(va + vb)
        df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if error else len(a) + len(b) - 2
        size_by = math.sqrt(((len(a) - 1) * stdev(a) ** 2 + (len(b) - 1) * stdev(b) ** 2) / (len(a) + len(b) - 2))
        test, rank_test, p_rank = "Welch t-test", "Mann-Whitney U", mann_whitney(a, b)
    difference = mean_a - mean_b
    if not error:
        raise ValueError("no trial differs from another, so there is no variation to test against; check that the trials really are separate runs "
                         "(different seeds), or report the values as deterministic without a p-value")
    half = t_critical(df, level) * error
    return {"test": test, "n_a": len(a), "n_b": len(b), "mean_a": mean_a, "mean_b": mean_b, "std_a": stdev(a), "std_b": stdev(b),
            "diff": difference, "diff_ci_low": difference - half, "diff_ci_high": difference + half, "t": difference / error, "df": df,
            "p_value": t_p(difference / error, df), "rank_test": rank_test, "p_value_rank": p_rank,
            "effect_size": difference / size_by, "effect_size_is": "Cohen's d of the paired differences" if paired else "Cohen's d",
            "significant": t_p(difference / error, df) < 1 - level}


def ratio(a, b, *, paired, level=.95, resamples=10_000, seed=0):
    """mean(a) / mean(b) with a bootstrap percentile interval; for a speedup, a is the baseline's time."""
    a, b = _numbers(a, "a", 5), _numbers(b, "b", 5)
    if paired and len(a) != len(b):
        raise ValueError(f"a has {len(a)} values and b has {len(b)}, so they are not pairs")
    if min(b) <= 0 or min(a) < 0:
        raise ValueError("a ratio of means needs positive measurements; report the difference with compare() instead")
    rng, found, places = random.Random(seed), [], range(len(a))
    for _ in range(resamples):
        if paired:
            chosen = rng.choices(places, k=len(a))
            found.append(sum(a[i] for i in chosen) / sum(b[i] for i in chosen))
        else:
            found.append(fmean(rng.choices(a, k=len(a))) / fmean(rng.choices(b, k=len(b))))
    found.sort()
    low, high = (1 - level) / 2 * (resamples - 1), (1 + level) / 2 * (resamples - 1)
    return {"ratio": fmean(a) / fmean(b), "ratio_ci_low": found[round(low)], "ratio_ci_high": found[round(high)], "n_a": len(a), "n_b": len(b),
            "method": f"{'paired ' if paired else ''}bootstrap percentile interval, {resamples} resamples"}


def wilson(k, n, level=.95):
    """The Wilson interval of a proportion: sound for few trials and for 0 or n successes."""
    if not (isinstance(k, int) and isinstance(n, int) and 0 <= k <= n and n > 0):
        raise ValueError("k successes out of n attempts must be whole numbers with 0 <= k <= n")
    z = NORMAL.inv_cdf((1 + level) / 2)
    middle, half = (k + z * z / 2) / (n + z * z), z / (n + z * z) * math.sqrt(k * (n - k) / n + z * z / 4)
    return max(0.0, middle - half) if k else 0.0, min(1.0, middle + half) if k < n else 1.0


def proportions(k_a, n_a, k_b, n_b, level=.95):
    """Compare k_a successes out of n_a with k_b out of n_b: Wilson intervals and Fisher's exact test."""
    (low_a, high_a), (low_b, high_b) = wilson(k_a, n_a, level), wilson(k_b, n_b, level)
    successes = k_a + k_b
    def log_p(k):
        comb = lambda n, r: math.lgamma(n + 1) - math.lgamma(r + 1) - math.lgamma(n - r + 1)
        return comb(n_a, k) + comb(n_b, successes - k) - comb(n_a + n_b, successes)
    seen = log_p(k_a)
    p = sum(math.exp(q) for k in range(max(0, successes - n_b), min(n_a, successes) + 1) if (q := log_p(k)) <= seen + 1e-7)
    return {"rate_a": k_a / n_a, "rate_a_ci_low": low_a, "rate_a_ci_high": high_a, "rate_b": k_b / n_b, "rate_b_ci_low": low_b, "rate_b_ci_high": high_b,
            "n_a": n_a, "n_b": n_b, "diff": k_a / n_a - k_b / n_b, "p_value": min(1.0, p), "test": "Fisher's exact test"}


def groups(samples):
    """Whether any of several conditions differs from the others (Kruskal-Wallis)."""
    samples = {name: _numbers(data, str(name), 2) for name, data in samples.items()}
    if len(samples) < 2:
        raise ValueError("groups() needs at least two conditions")
    everything = [x for data in samples.values() for x in data]
    ranks, ties = _ranks(everything)
    total, start, h = len(everything), 0, 0.0
    for data in samples.values():
        h += sum(ranks[start:start + len(data)]) ** 2 / len(data)
        start += len(data)
    correction = 1 - sum(t ** 3 - t for t in ties) / (total ** 3 - total)
    if not correction:
        raise ValueError("every measurement is the same, so there is nothing to test")
    h = (12 / (total * (total + 1)) * h - 3 * (total + 1)) / correction
    return {"test": "Kruskal-Wallis", "h": h, "df": len(samples) - 1, "p_value": _chi2_p(h, len(samples) - 1), "conditions": len(samples), "n": total}


def holm(p_values):
    """Holm-Bonferroni adjusted p-values, in the form they came: compare each with alpha directly."""
    if isinstance(p_values, dict):
        return dict(zip(p_values, holm(list(p_values.values()))))
    data = _numbers(p_values, "p_values")
    if any(not 0 <= p <= 1 for p in data):
        raise ValueError("p-values lie between 0 and 1")
    adjusted, worst = [0.0] * len(data), 0.0
    for position, i in enumerate(sorted(range(len(data)), key=data.__getitem__)):
        worst = max(worst, min(1.0, data[i] * (len(data) - position)))
        adjusted[i] = worst
    return adjusted


def correlation(x, y, method="pearson", level=.95):
    """Pearson's r (a straight line) or Spearman's (any steady rise or fall), with its interval and p."""
    x, y = _numbers(x, "x", 4), _numbers(y, "y", 4)
    if len(x) != len(y):
        raise ValueError(f"x has {len(x)} values and y has {len(y)}")
    if method not in ("pearson", "spearman"):
        raise ValueError("method must be pearson or spearman")
    if method == "spearman":
        x, y = _ranks(x)[0], _ranks(y)[0]
    mx, my = fmean(x), fmean(y)
    sx, sy = math.sqrt(sum((v - mx) ** 2 for v in x)), math.sqrt(sum((v - my) ** 2 for v in y))
    if not sx or not sy:
        raise ValueError("one of the two never varies, so they cannot correlate")
    r = max(-1.0, min(1.0, sum((u - mx) * (v - my) for u, v in zip(x, y)) / (sx * sy)))
    n = len(x)
    if abs(r) > 1 - 1e-15:
        return {"r": r, "r_ci_low": r, "r_ci_high": r, "p_value": 0.0, "n": n, "method": method}
    z, half = math.atanh(r), NORMAL.inv_cdf((1 + level) / 2) / math.sqrt(n - 3)
    return {"r": r, "r_ci_low": math.tanh(z - half), "r_ci_high": math.tanh(z + half), "p_value": t_p(r * math.sqrt((n - 2) / (1 - r * r)), n - 2), "n": n, "method": method}


def fit(x, y, log=False, level=.95):
    """The least-squares line through the points. log=True fits y ~ x^slope: the scaling exponent."""
    x, y = _numbers(x, "x", 3), _numbers(y, "y", 3)
    if len(x) != len(y):
        raise ValueError(f"x has {len(x)} values and y has {len(y)}")
    if log:
        if min(x) <= 0 or min(y) <= 0:
            raise ValueError("a log-log fit needs positive x and y")
        x, y = [math.log(v) for v in x], [math.log(v) for v in y]
    mx, my = fmean(x), fmean(y)
    sxx = sum((v - mx) ** 2 for v in x)
    if not sxx:
        raise ValueError("x never varies, so there is no slope")
    slope = sum((u - mx) * (v - my) for u, v in zip(x, y)) / sxx
    intercept = my - slope * mx
    left, total = sum((v - intercept - slope * u) ** 2 for u, v in zip(x, y)), sum((v - my) ** 2 for v in y)
    half = t_critical(len(x) - 2, level) * math.sqrt(left / (len(x) - 2) / sxx)
    return {"slope": slope, "slope_ci_low": slope - half, "slope_ci_high": slope + half, "intercept": intercept,
            "r_squared": 1 - left / total if total else 1.0, "n": len(x), "scale": "log-log" if log else "linear"}


# --- Sweeps ---------------------------------------------------------------------------------------

def _better(a, b, goal, paired, level):
    """Whether a is better than b beyond the confidence interval of their difference."""
    try:
        found = compare(a, b, paired=paired, level=level)
    except ValueError:
        # Deterministic measurements: the values themselves decide.
        if len(a) < 2 or len(b) < 2 or len(set(a)) > 1 or len(set(b)) > 1:
            raise
        return a[0] < b[0] if goal == "min" else a[0] > b[0]
    return found["diff_ci_high"] < 0 if goal == "min" else found["diff_ci_low"] > 0


def _goal(goal):
    if goal not in ("min", "max"):
        raise ValueError("goal must be 'min' (smaller is better) or 'max'")


def crossover(sweep, goal="min", paired=False, level=.95):
    """From which value of the swept variable on is the first method better than the second?

    sweep maps each tested value to (the method's trials, the baseline's trials). "at" is the smallest
    tested value from which on the method is better at every larger one, beyond the confidence interval.
    The true crossover lies between "after" and "at". When "at" is the smallest value tested, the true
    one may be smaller still: "edge" is "low", and the honest answer is "at or below". When the method is
    not better even at the largest value, "at" is None and "edge" is "high"."""
    _goal(goal)
    if len(sweep) < 3:
        raise ValueError("a crossover needs at least 3 values of the swept variable")
    tested = sorted(sweep)
    wins = [_better(*(_numbers(side, f"trials at {x}", 2) for side in sweep[x]), goal, paired, level) for x in tested]
    start = len(tested)
    while start and wins[start - 1]:
        start -= 1
    at = tested[start] if start < len(tested) else None
    edge = "low" if start == 0 else "high" if at is None else ""
    text = (f"at or below {at}, the smallest value tested" if edge == "low" else f"not reached up to {tested[-1]}, the largest value tested" if at is None
            else f"between {tested[start - 1]} and {at}")
    isolated = [x for x, won in zip(tested[:start], wins) if won]
    return {"at": at, "after": tested[start - 1] if start else None, "edge": edge, "text": text, "tested": tested,
            **({"also_better_at": isolated, "note": "the method also wins at some smaller values, so there is no single crossover"} if isolated else {})}


def best(sweep, goal="max", paired=False, level=.95):
    """Which tested setting has the best mean, which others cannot be told apart from it, and whether it
    is at the end of the range, where a setting beyond it may be better still ("edge")."""
    _goal(goal)
    if len(sweep) < 3:
        raise ValueError("finding the best setting needs at least 3 of them")
    sweep = {x: _numbers(data, f"trials at {x}", 2) for x, data in sweep.items()}
    tested = sorted(sweep)
    at = (min if goal == "min" else max)(tested, key=lambda x: fmean(sweep[x]))
    tied = [x for x in tested if x != at and not _better(sweep[at], sweep[x], goal, paired, level)]
    edge = "low" if at == tested[0] else "high" if at == tested[-1] else ""
    text = f"{at}" + (f", the {'smallest' if edge == 'low' else 'largest'} value tested, so a {'smaller' if edge == 'low' else 'larger'} one may be better" if edge else "")
    return {"at": at, "mean": fmean(sweep[at]), "not_distinguishable": tied, "edge": edge, "text": text, "tested": tested}


# --- Saving -----------------------------------------------------------------------------------------

def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value.item() if hasattr(value, "item") else value


def save(path, **results):
    """Write the results as JSON, print them, and return them. A value that could not be computed is null, never 0."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_plain(results), indent=2)
    path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return results


def table(path, rows, value, by, level=.95):
    """A CSV with n, mean, std, and the 95% CI of `value` for every combination of the columns in `by`."""
    by = [by] if isinstance(by, str) else list(by)
    found = {}
    for row in rows:
        found.setdefault(tuple(row[c] for c in by), []).append(row[value])
    lines = []
    for key in sorted(found, key=lambda k: [(isinstance(v, str), v) for v in k]):
        d = describe(_numbers(found[key], f"{value} at {dict(zip(by, key))}", 2), level)
        lines.append(dict(zip(by, key)) | {"n": d["n"]} | {f"{value}_{name}": f"{d[name]:.6g}" for name in ("mean", "std", "ci_low", "ci_high")})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)
    return lines


if __name__ == "__main__":
    guide()
