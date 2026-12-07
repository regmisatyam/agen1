"""paperfigs: research-paper figures with matplotlib.

agen1 copies this file into every project, so experiment scripts can use it directly:

    import paperfigs as pf

    fig, ax = pf.figure()                                         # one IEEE column wide
    pf.line_ci(ax, lengths, ours, label="Ours")                   # mean and 95% CI band over seeds
    pf.line_ci(ax, lengths, base, label="Baseline", baseline=True)
    pf.finish(ax, x="Context length (tokens)", y="Accuracy", logx=2)
    pf.save(fig, "figures/accuracy_vs_context.png")               # then add_figure it

Choose the figure by what the data is. `python paperfigs.py` prints the guide below;
`python paperfigs.py figures/gallery` draws an example of every kind, from the code in gallery().
Every function draws on an axes from figure(), except snapshots() and animate(), which
make their own figure. Only matplotlib and numpy are needed (networkx is used if installed).
"""
from pathlib import Path
import math
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize, TwoSlopeNorm, to_rgb
from matplotlib.ticker import PercentFormatter
import numpy as np


GUIDE = [
    ("a metric against a swept variable (context length, model size, noise level)", "line_ci(ax, x, trials, label, baseline=False)"),
    ("methods or conditions compared", "bars_ci(ax, labels, trials, baseline=None), or grouped_bars(ax, groups, series)"),
    ("the spread of per-trial values", "distribution(ax, samples, kind='violin' | 'box' | 'hist' | 'ecdf')"),
    ("training, learning, or convergence over steps", "curves(ax, steps, runs, label, smooth=0.6, logy=False)"),
    ("a matrix: attention, weights, correlations, a 2-D parameter sweep", "heatmap(ax, matrix, rows, cols, center=None, colorbar='label')"),
    ("classification errors", "confusion(ax, matrix, labels)"),
    ("embeddings or other high-dimensional points", "embedding(ax, points, labels)  (projects to 2-D with PCA)"),
    ("a neural network's architecture", "network(ax, [784, 256, 10], names, weights=None)"),
    ("a method, system, or pipeline: the paper's overview figure", "pipeline(ax, [(name, detail), ...], highlight=[...])"),
    ("a graph of nodes and edges", "graph(ax, edges, node_values=None)"),
    ("cellular automata, lattices, or fields at several times", "snapshots(frames, titles), or spacetime(ax, history) for 1-D"),
    ("cells, organisms, or agents: artificial life, agent-based models", "cells(ax, positions, radius, values=None, kinds=None, bounds)"),
    ("movement of agents or particles", "trajectories(ax, paths)"),
    ("populations or species over time", "population(ax, t, series, stacked=False)"),
    ("a 2-D dynamical system", "vector_field(ax, f, xlim, ylim, starts)"),
    ("a trade-off between two objectives (memory against accuracy)", "pareto(ax, points, maximize=(False, True))"),
    ("a simulation as it runs (for the repository; the paper shows snapshots)", "animate(frames, 'figures/run.gif')"),
]

# A categorical order that stays distinguishable for colour-blind readers; series take it in turn.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BASELINE = "#8c8c8c"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SEQUENTIAL = LinearSegmentedColormap.from_list("paper_blue", ["#f5f9ff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("paper_diverging", ["#0f4a96", "#519ced", "#efefef", "#f07a7b", "#b3292a"])
BINARY = ListedColormap(["#ffffff", INK])
# IEEE column and page widths, in inches.
WIDTHS = {"column": 3.5, "page": 7.16, "full": 7.16}
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980}


def style():
    """Paper defaults: small type, a light grid, no top or right spine, 200 dpi."""
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
        "figure.constrained_layout.use": True, "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"], "font.size": 8, "axes.titlesize": 8.5,
        "axes.titleweight": "bold", "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "axes.prop_cycle": matplotlib.cycler(color=COLORS), "lines.linewidth": 1.6,
        "lines.markersize": 4.5, "legend.frameon": False, "image.cmap": "viridis",
    })


style()


def figure(width="column", height=None, rows=1, cols=1, **kwargs):
    """A figure sized for the paper: width "column" (3.5 in), "page" (7.16 in), or inches.
    Returns (fig, ax), or (fig, axes) when rows or cols is above 1."""
    inches = float(WIDTHS.get(width, width))
    if height is None:
        height = inches * 0.66 if rows == cols == 1 else inches / cols * 0.8 * rows
    return plt.subplots(rows, cols, figsize=(inches, height), **kwargs)


# Statistics

def t_value(df, confidence=0.95):
    """Student t critical value for a two-sided interval."""
    try:
        from scipy import stats
        return float(stats.t.ppf(0.5 + confidence / 2, df))
    except ImportError:
        pass
    if confidence != 0.95:
        from statistics import NormalDist
        return NormalDist().inv_cdf(0.5 + confidence / 2)
    if df < 1:
        return math.nan
    # The largest tabulated df not above df: slightly wide, never too narrow.
    return T95[max(k for k in T95 if k <= df)]


def mean_ci(values, confidence=0.95):
    """Mean and confidence interval of per-trial values: (mean, low, high, n)."""
    data = np.asarray(values, dtype=float).ravel()
    data = data[np.isfinite(data)]
    n = len(data)
    if n == 0:
        return math.nan, math.nan, math.nan, 0
    mean = float(data.mean())
    if n == 1:
        return mean, mean, mean, 1
    half = t_value(n - 1, confidence) * float(data.std(ddof=1)) / math.sqrt(n)
    return mean, mean - half, mean + half, n


def pca(points, k=2):
    """Project points onto their first k principal components: (projected, explained shares)."""
    data = np.asarray(points, dtype=float)
    data = data - data.mean(axis=0)
    _, singular, vt = np.linalg.svd(data, full_matrices=False)
    shares = singular ** 2 / max(float((singular ** 2).sum()), 1e-12)
    return data @ vt[:k].T, shares[:k]


def rows_of(trials, count=None):
    """Per-condition arrays of trial values, from a list of lists, a 2-D array (conditions by
    trials, or trials by conditions), or one value per condition."""
    try:
        array = np.asarray(trials, dtype=float)
    except ValueError:
        array = None
    if array is not None and array.ndim == 2:
        if count is not None and array.shape[0] != count and array.shape[1] == count:
            array = array.T
        return list(array)
    if array is not None and array.ndim == 1:
        return [np.array([value]) for value in array]
    return [np.atleast_1d(np.asarray(item, dtype=float)).ravel() for item in trials]


def series_color(ax, color=None):
    """The next categorical colour for this axes, so each series keeps its colour."""
    if color is not None:
        return color
    used = getattr(ax, "_paperfigs_series", 0)
    ax._paperfigs_series = used + 1
    return COLORS[used % len(COLORS)]


def errors(stats):
    return np.array([[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]])


# Measurements

def line_ci(ax, x, trials, label=None, color=None, marker="o", band=True, baseline=False):
    """The mean of per-trial values at each x, with a shaded 95% CI band. trials: one list of
    per-seed values per x, or a seeds-by-x array. baseline=True draws the series grey and dashed.
    Returns [(mean, low, high, n)] per x."""
    x = list(x)
    rows = rows_of(trials, len(x))
    if len(rows) != len(x):
        raise ValueError(f"x has {len(x)} values but trials has {len(rows)} rows; give one list of per-seed values for each x")
    stats = [mean_ci(row) for row in rows]
    means, lows, highs = (np.array([s[i] for s in stats]) for i in range(3))
    color = BASELINE if baseline and color is None else series_color(ax, color)
    ax.plot(x, means, marker=marker, color=color, label=label, linestyle="--" if baseline else "-",
            markeredgecolor="white", markeredgewidth=0.8, zorder=3)
    if band and max(s[3] for s in stats) > 1:
        ax.fill_between(x, lows, highs, color=color, alpha=0.18, linewidth=0, zorder=2)
    return stats


def bars_ci(ax, labels, trials, baseline=None, color=None, points=True, horizontal=False):
    """Methods or conditions compared: a bar at each mean, 95% CI whiskers, and every trial as a
    dot. baseline: the label (or labels) to draw grey. Returns [(mean, low, high, n)] per label."""
    labels = [str(label) for label in labels]
    rows = rows_of(trials, len(labels))
    if len(rows) != len(labels):
        raise ValueError(f"{len(labels)} labels but {len(rows)} rows of trials")
    stats = [mean_ci(row) for row in rows]
    grey = {baseline} if isinstance(baseline, str) else set(baseline or ())
    colors = [BASELINE if label in grey else (color or COLORS[0]) for label in labels]
    where = np.arange(len(labels))
    whiskers = {"xerr" if horizontal else "yerr": errors(stats)}
    (ax.barh if horizontal else ax.bar)(where, [s[0] for s in stats], 0.6, color=colors, alpha=0.9, zorder=2,
                                        error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3}, **whiskers)
    if points:
        jitter = np.random.default_rng(0)
        for at, row in zip(where, rows):
            if len(row) > 1:
                spread = at + jitter.uniform(-0.14, 0.14, len(row))
                ax.scatter(*((row, spread) if horizontal else (spread, row)), s=9, color=INK, alpha=0.5, linewidths=0, zorder=3)
    if horizontal:
        ax.set_yticks(where, labels)
        ax.grid(axis="y", visible=False)
    else:
        ax.set_xticks(where, labels, rotation=20 if max(map(len, labels)) > 8 else 0, ha="right" if max(map(len, labels)) > 8 else "center")
        ax.grid(axis="x", visible=False)
    return stats


def grouped_bars(ax, groups, series, baseline=None):
    """Several methods across several groups (datasets, sizes). series maps each method to one
    list of per-trial values per group. Returns {method: [(mean, low, high, n)]}."""
    groups, names = [str(g) for g in groups], list(series)
    width, where, out = 0.8 / max(1, len(names)), np.arange(len(groups)), {}
    for i, name in enumerate(names):
        stats = [mean_ci(row) for row in rows_of(series[name], len(groups))]
        ax.bar(where - 0.4 + width * (i + 0.5), [s[0] for s in stats], width * 0.92, yerr=errors(stats), label=name, zorder=2,
               color=BASELINE if name == baseline else series_color(ax), error_kw={"ecolor": INK, "elinewidth": 0.9, "capsize": 2})
        out[name] = stats
    ax.set_xticks(where, groups)
    ax.grid(axis="x", visible=False)
    if len(names) > 1:
        ax.legend()
    return out


def distribution(ax, samples, kind="violin", baseline=None):
    """The spread of per-trial values: samples maps each name to its values.
    kind: "violin", "box", "hist" (overlaid), or "ecdf" (cumulative)."""
    names = list(samples)
    data = [np.asarray(samples[n], dtype=float).ravel() for n in names]
    data = [d[np.isfinite(d)] for d in data]
    colors = [BASELINE if n == baseline else series_color(ax) for n in names]
    if kind == "violin":
        parts = ax.violinplot(data, showmedians=True, showextrema=False)
        for body, color in zip(parts["bodies"], colors):
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(0.45)
        parts["cmedians"].set_color(INK)
        ax.set_xticks(range(1, len(names) + 1), names)
        ax.grid(axis="x", visible=False)
    elif kind == "box":
        box = ax.boxplot(data, tick_labels=names, patch_artist=True, medianprops={"color": INK},
                         flierprops={"markersize": 3, "markeredgecolor": MUTED})
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.5)
            patch.set_edgecolor(color)
        ax.grid(axis="x", visible=False)
    elif kind == "hist":
        bins = np.histogram_bin_edges(np.concatenate(data), bins="auto")
        for name, values, color in zip(names, data, colors):
            ax.hist(values, bins=bins, histtype="stepfilled", alpha=0.3, color=color, label=name)
            ax.hist(values, bins=bins, histtype="step", color=color, linewidth=1.1)
        ax.set_ylabel("Count")
    elif kind == "ecdf":
        for name, values, color in zip(names, data, colors):
            ordered = np.sort(values)
            ax.step(ordered, np.arange(1, len(ordered) + 1) / max(1, len(ordered)), where="post", color=color, label=name)
        ax.set_ylabel("Cumulative fraction")
    else:
        raise ValueError("kind must be violin, box, hist, or ecdf")
    if kind in ("hist", "ecdf") and len(names) > 1:
        ax.legend()


def smoothed(data, weight):
    """Exponential moving average along each run."""
    out = np.array(data, dtype=float)
    for j in range(1, out.shape[1]):
        out[:, j] = weight * out[:, j - 1] + (1 - weight) * out[:, j]
    return out


def curves(ax, steps, runs, label=None, color=None, smooth=0.0, logy=False):
    """Training or convergence curves: runs is seeds-by-steps (or one run). Draws the mean and a
    95% CI band across seeds; smooth (0 to 0.99) applies an exponential moving average."""
    steps = np.asarray(steps)
    data = np.atleast_2d(np.asarray(runs, dtype=float))
    if data.shape[1] != len(steps) and data.shape[0] == len(steps):
        data = data.T
    if smooth:
        data = smoothed(data, smooth)
    color = series_color(ax, color)
    mean = np.nanmean(data, axis=0)
    ax.plot(steps, mean, color=color, label=label)
    if data.shape[0] > 1:
        half = t_value(data.shape[0] - 1) * np.nanstd(data, axis=0, ddof=1) / math.sqrt(data.shape[0])
        ax.fill_between(steps, mean - half, mean + half, color=color, alpha=0.18, linewidth=0)
    if logy:
        ax.set_yscale("log")
    return mean


# Matrices and structure

def heatmap(ax, matrix, rows=None, cols=None, cmap=None, center=None, annotate=None, colorbar=None, fmt="{:.2g}", vmin=None, vmax=None):
    """A matrix as colour: attention or weight matrices, correlations, a 2-D parameter sweep.
    center: a value (such as 0) for signed data, drawn with a diverging scale around it.
    annotate: write each value (default for matrices up to 12 x 12). colorbar: its label, or False."""
    data = np.asarray(matrix, dtype=float)
    if center is not None:
        finite = data[np.isfinite(data)]
        span = max(abs(float(finite.min()) - center), abs(float(finite.max()) - center)) or 1.0
        image = ax.imshow(data, cmap=cmap or DIVERGING, norm=TwoSlopeNorm(center, center - span, center + span), aspect="auto", interpolation="nearest")
    else:
        image = ax.imshow(data, cmap=cmap or SEQUENTIAL, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if rows is not None:
        ax.set_yticks(range(len(rows)), [str(r) for r in rows])
    if cols is not None:
        long = max(len(str(c)) for c in cols) > 4
        ax.set_xticks(range(len(cols)), [str(c) for c in cols], rotation=45 if long else 0, ha="right" if long else "center")
    if annotate is None:
        annotate = data.size <= 144
    if annotate:
        for (i, j), value in np.ndenumerate(data):
            if np.isfinite(value):
                shade = float(image.norm(value))
                dark = abs(shade - 0.5) > 0.3 if center is not None else shade > 0.6
                ax.text(j, i, fmt.format(value), ha="center", va="center", fontsize=6.5, color="white" if dark else INK)
    if colorbar is not False:
        bar = ax.figure.colorbar(image, ax=ax, shrink=0.85, pad=0.02)
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=6.5)
        if isinstance(colorbar, str):
            bar.set_label(colorbar)
    return image


def confusion(ax, matrix, labels, normalize=True):
    """A confusion matrix: true classes in rows, predictions in columns; rows sum to 1 when normalized."""
    data = np.asarray(matrix, dtype=float)
    if normalize:
        data = data / np.maximum(data.sum(axis=1, keepdims=True), 1e-12)
    heatmap(ax, data, rows=labels, cols=labels, annotate=len(labels) <= 12, fmt="{:.2f}" if normalize else "{:.0f}",
            colorbar="Share of true class" if normalize else "Count", vmin=0, vmax=1 if normalize else None)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")


def embedding(ax, points, labels=None, max_classes=8):
    """High-dimensional points (embeddings, hidden states) projected to 2-D with PCA, coloured by
    label. Classes beyond max_classes fold into "Other"."""
    data = np.asarray(points, dtype=float)
    shares = None
    if data.shape[1] > 2:
        data, shares = pca(data, 2)
    if labels is None:
        ax.scatter(data[:, 0], data[:, 1], s=8, color=COLORS[0], alpha=0.7, linewidths=0)
    else:
        labels = np.asarray(labels).astype(str)
        names, counts = np.unique(labels, return_counts=True)
        order = list(names[np.argsort(-counts, kind="stable")])
        shown = order[:max_classes - 1] if len(order) > max_classes else order
        for i, name in enumerate(shown):
            mask = labels == name
            ax.scatter(data[mask, 0], data[mask, 1], s=8, color=COLORS[i], label=name, alpha=0.75, linewidths=0)
        rest = ~np.isin(labels, shown)
        if rest.any():
            ax.scatter(data[rest, 0], data[rest, 1], s=8, color=BASELINE, label="Other", alpha=0.6, linewidths=0)
        ax.legend(markerscale=1.6)
    if shares is not None:
        ax.set_xlabel(f"PC 1 ({shares[0]:.0%} of variance)")
        ax.set_ylabel(f"PC 2 ({shares[1]:.0%} of variance)")


def network(ax, layers, names=None, max_neurons=8, weights=None):
    """A feed-forward neural network: a column of neurons per layer, each connected to the next.
    layers: neurons per layer, e.g. [784, 256, 128, 10]; names: a caption per layer. Large layers
    show their first and last neurons around a gap. weights (optional): one n_in x n_out matrix
    per connection, drawn blue (positive) or red (negative) with width by magnitude."""
    layers = [int(n) for n in layers]
    if len(layers) < 2:
        raise ValueError("A network needs at least two layers")
    names = list(names or ["Input"] + ["Hidden"] * (len(layers) - 2) + ["Output"])
    columns = []
    for n in layers:
        if n <= max_neurons:
            index = list(range(n))
        else:
            top = max_neurons // 2
            index = list(range(top)) + [None] + list(range(n - (max_neurons - top - 1), n))
        ys = np.linspace((len(index) - 1) / 2, -(len(index) - 1) / 2, len(index)) if len(index) > 1 else np.zeros(1)
        columns.append(list(zip(index, ys)))
    xs, radius = np.arange(len(layers)) * 3.0, 0.32
    for k in range(len(layers) - 1):
        matrix = np.asarray(weights[k], dtype=float) if weights is not None else None
        scale = float(np.abs(matrix).max()) if matrix is not None and matrix.size else 1.0
        lines, colors, widths = [], [], []
        for i, y0 in columns[k]:
            for j, y1 in columns[k + 1]:
                if i is None or j is None:
                    continue
                lines.append([(xs[k] + radius, y0), (xs[k + 1] - radius, y1)])
                if matrix is None:
                    colors.append(MUTED)
                    widths.append(0.45)
                else:
                    w = matrix[i, j] / (scale or 1.0)
                    colors.append(COLORS[0] if w >= 0 else COLORS[7])
                    widths.append(0.25 + 1.6 * abs(w))
        ax.add_collection(LineCollection(lines, colors=colors, linewidths=widths, alpha=0.4 if matrix is None else 0.7, zorder=1))
    fills = ["#84b9f3"] + [COLORS[0]] * (len(layers) - 2) + [COLORS[1]]
    bottom = min(y for column in columns for _, y in column)
    top = max(y for column in columns for _, y in column)
    for k, column in enumerate(columns):
        for i, y in column:
            if i is None:
                for dy in (-0.22, 0, 0.22):
                    ax.add_patch(patches.Circle((xs[k], y + dy), 0.05, color=MUTED, zorder=3))
                continue
            ax.add_patch(patches.Circle((xs[k], y), radius, facecolor=fills[k], edgecolor="white", linewidth=1.2, zorder=3))
        ax.text(xs[k], bottom - 0.75, f"{names[k] if k < len(names) else ''}\n{layers[k]:,}", ha="center", va="top", fontsize=7, color=INK)
    ax.set_xlim(xs[0] - 1.0, xs[-1] + 1.0)
    ax.set_ylim(bottom - 2.1, top + 0.8)
    ax.set_aspect("equal")
    ax.axis("off")


def pipeline(ax, steps, edges=None, direction="right", highlight=()):
    """A method or system as boxes and arrows: the paper's overview figure. steps: names, or
    (name, detail) pairs; edges: (from, to) pairs of indices or names, chaining the steps in order
    by default; highlight: the steps that are this paper's contribution, drawn in colour.
    Pipelines read best a page wide: pf.figure("page", 1.4)."""
    items = [(s, "") if isinstance(s, str) else (str(s[0]), str(s[1]) if len(s) > 1 else "") for s in steps]
    index = {name: i for i, (name, _) in enumerate(items)}
    pick = lambda value: index[value] if isinstance(value, str) else int(value)
    marked = {pick(h) for h in highlight}
    across = direction == "right"
    width, height, gap = (2.6, 1.3, 1.0) if across else (3.4, 0.95, 0.7)
    places = [(i * (width + gap), 0.0) if across else (0.0, -i * (height + gap)) for i in range(len(items))]
    for i, ((name, detail), (x, y)) in enumerate(zip(items, places)):
        ax.add_patch(patches.FancyBboxPatch((x - width / 2, y - height / 2), width, height, boxstyle="round,pad=0.02,rounding_size=0.18",
                                            facecolor="#e8f2fd" if i in marked else "#f4f4f4", edgecolor=COLORS[0] if i in marked else MUTED, linewidth=1.1, zorder=2))
        ax.text(x, y + (0.2 if detail else 0), textwrap.fill(name, 15), ha="center", va="center", fontsize=7, fontweight="bold", zorder=3)
        if detail:
            ax.text(x, y - 0.3, textwrap.fill(detail, 22), ha="center", va="center", fontsize=5.8, color=MUTED, zorder=3)
    backward = False
    for a, b in edges if edges is not None else [(i, i + 1) for i in range(len(items) - 1)]:
        a, b = pick(a), pick(b)
        (x0, y0), (x1, y1) = places[a], places[b]
        forward = (x1 > x0) if across else (y1 < y0)
        backward = backward or not forward
        if across:
            start, end = ((x0 + width / 2, y0), (x1 - width / 2, y1)) if forward else ((x0, y0 - height / 2), (x1, y1 - height / 2))
        else:
            start, end = ((x0, y0 - height / 2), (x1, y1 + height / 2)) if forward else ((x0 + width / 2, y0), (x1 + width / 2, y1))
        ax.add_patch(patches.FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9, color=INK, linewidth=1, zorder=1,
                                             connectionstyle="arc3,rad=0" if forward else "arc3,rad=0.35"))
    xs, ys = [p[0] for p in places], [p[1] for p in places]
    # Arrows back to an earlier step curve around the boxes and need room.
    ax.set_xlim(min(xs) - width / 2 - 0.3, max(xs) + width / 2 + 0.3 + (1.2 if backward and not across else 0))
    ax.set_ylim(min(ys) - height / 2 - (1.3 if backward and across else 0.3), max(ys) + height / 2 + 0.3)
    ax.set_aspect("equal")
    ax.axis("off")


def graph(ax, edges, node_values=None, labels=False, directed=False, layout="spring", colorbar=None, seed=0):
    """A graph of nodes and edges (an interaction network, a knowledge graph, a social network).
    edges: (u, v) pairs or a networkx graph. Node size grows with degree; node_values (a dict, or
    a list in node order) colour nodes on a scale. labels=True names nodes (up to 40)."""
    try:
        import networkx as nx
    except ImportError:
        nx = None
    if nx is not None:
        g = edges if isinstance(edges, nx.Graph) else (nx.DiGraph() if directed else nx.Graph())
        if not isinstance(edges, nx.Graph):
            g.add_edges_from(edges)
        layouts = {"spring": lambda: nx.spring_layout(g, seed=seed), "circular": lambda: nx.circular_layout(g), "shell": lambda: nx.shell_layout(g)}
        position = layouts.get(layout, layouts["spring"])()
        nodes, links = list(g.nodes()), list(g.edges())
        directed = g.is_directed()
    else:
        links = [tuple(e) for e in edges]
        nodes = list(dict.fromkeys(n for e in links for n in e))
        angles = np.linspace(0, 2 * np.pi, len(nodes), endpoint=False)
        position = {n: (math.cos(a), math.sin(a)) for n, a in zip(nodes, angles)}
    degree = {n: 0 for n in nodes}
    for u, v in links:
        degree[u] += 1
        degree[v] += 1
    top = max(degree.values(), default=1) or 1
    if directed and len(links) <= 300:
        for u, v in links:
            ax.add_patch(patches.FancyArrowPatch(position[u], position[v], arrowstyle="-|>", mutation_scale=6, color=MUTED, alpha=0.6, linewidth=0.7, shrinkA=4, shrinkB=4, zorder=1))
    else:
        ax.add_collection(LineCollection([(position[u], position[v]) for u, v in links], colors=MUTED, linewidths=0.6, alpha=0.5, zorder=1))
    xy = np.array([position[n] for n in nodes])
    sizes = [14 + 70 * degree[n] / top for n in nodes]
    if node_values is not None:
        values = [node_values[n] for n in nodes] if isinstance(node_values, dict) else list(node_values)
        points = ax.scatter(xy[:, 0], xy[:, 1], s=sizes, c=values, cmap="viridis", edgecolors="white", linewidths=0.6, zorder=2)
        bar = ax.figure.colorbar(points, ax=ax, shrink=0.8, pad=0.02)
        bar.outline.set_visible(False)
        if isinstance(colorbar, str):
            bar.set_label(colorbar)
    else:
        ax.scatter(xy[:, 0], xy[:, 1], s=sizes, color=COLORS[0], edgecolors="white", linewidths=0.6, zorder=2)
    if labels and len(nodes) <= 40:
        for n, (x, y) in zip(nodes, xy):
            ax.annotate(str(n), (x, y), xytext=(3, 3), textcoords="offset points", fontsize=6, color=INK)
    ax.set_aspect("equal")
    ax.axis("off")


# Simulations: cellular automata, artificial life, dynamical systems

def state_scale(frames, cmap, vmin, vmax):
    values = np.concatenate([np.asarray(f, dtype=float).ravel() for f in frames])
    finite = values[np.isfinite(values)]
    binary = bool(len(finite)) and bool(np.isin(finite, (0, 1)).all())
    low = vmin if vmin is not None else (0 if binary else float(finite.min()))
    high = vmax if vmax is not None else (1 if binary else float(finite.max()))
    return cmap or (BINARY if binary else "viridis"), low, high if high > low else low + 1, binary


def snapshots(frames, titles=None, cmap=None, cols=None, width="page", colorbar=None, vmin=None, vmax=None):
    """Small multiples of 2-D states: a cellular automaton, lattice, or field at several times.
    frames: a list of 2-D arrays; titles: e.g. ["t = 0", "t = 50", "t = 200"]. Binary states draw
    ink on white; other values share one colour scale. Returns (fig, axes)."""
    frames = [np.asarray(f, dtype=float) for f in frames]
    cols = cols or min(len(frames), 5)
    rows = math.ceil(len(frames) / cols)
    inches = float(WIDTHS.get(width, width))
    fig, axes = plt.subplots(rows, cols, figsize=(inches, inches / cols * rows * 1.1 + 0.1), squeeze=False)
    cmap, low, high, binary = state_scale(frames, cmap, vmin, vmax)
    image = None
    for k, ax in enumerate(axes.flat):
        if k >= len(frames):
            ax.axis("off")
            continue
        image = ax.imshow(frames[k], cmap=cmap, vmin=low, vmax=high, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#bdbdbd")
        if titles:
            ax.set_title(str(titles[k]), fontsize=7.5, fontweight="normal")
    if colorbar and not binary and image is not None:
        bar = fig.colorbar(image, ax=axes, shrink=0.8, pad=0.02)
        bar.outline.set_visible(False)
        if isinstance(colorbar, str):
            bar.set_label(colorbar)
    return fig, axes


def spacetime(ax, history, cmap=None):
    """A 1-D cellular automaton or chain over time: one row per time step, one column per cell."""
    data = np.asarray(history, dtype=float)
    cmap, low, high, _ = state_scale([data], cmap, None, None)
    ax.imshow(data, cmap=cmap, vmin=low, vmax=high, aspect="auto", interpolation="nearest")
    ax.set_xlabel("Cell")
    ax.set_ylabel("Time step")
    ax.grid(False)


def cells(ax, positions, radius=1.0, values=None, kinds=None, bounds=None, nuclei=True, cmap="viridis", colorbar=None, seed=0):
    """Cells, organisms, or agents as membrane-bound bodies with nuclei: artificial life,
    agent-based models, colonies, tissues. positions: N x 2; radius: one value or one per cell.
    Colour by kinds (e.g. "prey"/"predator", with a legend) or by values (e.g. energy, with a
    colour bar). bounds: (xmin, xmax, ymin, ymax) of the world."""
    where = np.asarray(positions, dtype=float).reshape(-1, 2)
    radii = np.broadcast_to(np.asarray(radius, dtype=float), (len(where),))
    handles = []
    if kinds is not None:
        kinds = np.asarray(kinds).astype(str)
        palette = {name: COLORS[i % len(COLORS)] for i, name in enumerate(dict.fromkeys(kinds))}
        fills = [to_rgb(palette[k]) for k in kinds]
        handles = [patches.Patch(facecolor=color, edgecolor=np.array(to_rgb(color)) * 0.6, label=name) for name, color in palette.items()]
        scale = None
    elif values is not None:
        values = np.asarray(values, dtype=float)
        scale = Normalize(float(np.nanmin(values)), float(np.nanmax(values)) if np.nanmax(values) > np.nanmin(values) else float(np.nanmin(values)) + 1)
        colormap = matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap
        fills = [to_rgb(colormap(scale(v))) for v in values]
    else:
        fills, scale = [to_rgb(COLORS[2])] * len(where), None
    fills = np.array(fills)
    membranes = fills * 0.62
    ax.add_collection(PatchCollection([patches.Circle(p, r) for p, r in zip(where, radii)], facecolors=np.c_[fills, np.full(len(fills), 0.55)],
                                      edgecolors=membranes, linewidths=1.0, zorder=2))
    if nuclei:
        offsets = np.random.default_rng(seed).normal(0, 0.12, (len(where), 2)) * radii[:, None]
        ax.add_collection(PatchCollection([patches.Circle(p + o, r * 0.36) for p, o, r in zip(where, offsets, radii)],
                                          facecolors=np.c_[membranes, np.full(len(fills), 0.85)], edgecolors="none", zorder=3))
    if bounds is not None:
        ax.set_xlim(bounds[0], bounds[1])
        ax.set_ylim(bounds[2], bounds[3])
    elif len(where):
        margin = float(radii.max()) * 1.5
        ax.set_xlim(where[:, 0].min() - margin, where[:, 0].max() + margin)
        ax.set_ylim(where[:, 1].min() - margin, where[:, 1].max() + margin)
    ax.set_facecolor("#fbfcfe")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#bdbdbd")
    if handles:
        ax.legend(handles=handles, loc="upper right", frameon=True, framealpha=0.9, edgecolor="none")
    if scale is not None:
        mappable = matplotlib.cm.ScalarMappable(norm=scale, cmap=cmap)
        bar = ax.figure.colorbar(mappable, ax=ax, shrink=0.8, pad=0.02)
        bar.outline.set_visible(False)
        if isinstance(colorbar, str):
            bar.set_label(colorbar)


def trajectories(ax, paths, by_time=True, labels=None):
    """Movement of agents or particles: paths is a list of T x 2 arrays. by_time colours each path
    from its start (dark) to its end (yellow); otherwise each path gets its own colour and label."""
    last = None
    for k, path in enumerate(paths):
        points = np.asarray(path, dtype=float).reshape(-1, 2)
        if by_time and len(points) > 1:
            last = LineCollection(np.stack([points[:-1], points[1:]], axis=1), cmap="viridis", linewidths=1.2, zorder=2)
            last.set_array(np.linspace(0, 1, len(points) - 1))
            ax.add_collection(last)
        else:
            ax.plot(points[:, 0], points[:, 1], color=series_color(ax), linewidth=1.2, label=labels[k] if labels else None)
        ax.scatter(points[0, 0], points[0, 1], s=10, color=INK, zorder=3)
    ax.autoscale_view()
    ax.set_aspect("equal", adjustable="datalim")
    if last is not None:
        bar = ax.figure.colorbar(last, ax=ax, shrink=0.8, pad=0.02, ticks=[0, 1])
        bar.ax.set_yticklabels(["start", "end"])
        bar.outline.set_visible(False)
    elif labels:
        ax.legend()


def population(ax, t, series, stacked=False, logy=False):
    """Counts over time: species, cell types, or agents in a simulation. series maps each name to
    its values over t, or to a runs-by-t array (drawn as the mean with a 95% CI band)."""
    names = list(series)
    if stacked:
        ax.stackplot(t, *[np.asarray(series[n], dtype=float) for n in names], labels=names, colors=COLORS[:len(names)], alpha=0.85, edgecolor="white", linewidth=0.6)
    else:
        for name in names:
            data = np.asarray(series[name], dtype=float)
            if data.ndim == 2:
                curves(ax, t, data, label=name)
            else:
                ax.plot(t, data, label=name, color=series_color(ax))
    if logy:
        ax.set_yscale("log")
    if len(names) > 1:
        ax.legend()


def vector_field(ax, f, xlim, ylim, starts=(), steps=600, dt=0.02, density=1.1):
    """A phase portrait of a 2-D dynamical system. f(x, y) returns (dx/dt, dy/dt) and works on
    arrays. Streamlines are shaded by speed; each point in starts gets its trajectory (RK4)."""
    gx, gy = np.meshgrid(np.linspace(*xlim, 40), np.linspace(*ylim, 40))
    u, v = (np.asarray(c, dtype=float) * np.ones_like(gx) for c in f(gx, gy))
    shade = LinearSegmentedColormap.from_list("speed", ["#b6d5f8", "#0e3d7e"])
    ax.streamplot(gx, gy, u, v, color=np.hypot(u, v), cmap=shade, density=density, linewidth=0.7, arrowsize=0.7)
    step = lambda p: np.array(f(p[0], p[1]), dtype=float)
    for start in starts:
        path = [np.asarray(start, dtype=float)]
        for _ in range(steps):
            p = path[-1]
            k1 = step(p)
            k2 = step(p + dt / 2 * k1)
            k3 = step(p + dt / 2 * k2)
            k4 = step(p + dt * k3)
            path.append(p + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
        path = np.array(path)
        ax.plot(path[:, 0], path[:, 1], color=COLORS[1], linewidth=1.4, zorder=3)
        ax.scatter(*path[0], s=14, color=COLORS[1], edgecolors="white", linewidths=0.8, zorder=4)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.grid(False)


def pareto(ax, points, maximize=(False, True), annotate=True):
    """A trade-off between two objectives, e.g. memory against accuracy. points maps each method
    to (x, y). Pareto-optimal methods are coloured and joined; the rest are grey. maximize: whether
    a higher x and a higher y are better. Returns the optimal methods, by x."""
    names = list(points)
    values = np.array([points[n] for n in names], dtype=float)
    better = values * np.array([1 if m else -1 for m in maximize])
    optimal = [i for i in range(len(names)) if not any(np.all(better[j] >= better[i]) and np.any(better[j] > better[i]) for j in range(len(names)))]
    front = sorted(optimal, key=lambda i: values[i, 0])
    rest = [i for i in range(len(names)) if i not in optimal]
    if rest:
        ax.scatter(values[rest, 0], values[rest, 1], s=22, color=BASELINE, zorder=3)
    ax.plot(values[front, 0], values[front, 1], color=COLORS[0], linewidth=1.2, zorder=2)
    ax.scatter(values[front, 0], values[front, 1], s=28, color=COLORS[0], edgecolors="white", linewidths=0.8, zorder=4)
    if annotate:
        for i, name in enumerate(names):
            ax.annotate(name, values[i], xytext=(4, 4), textcoords="offset points", fontsize=6.5, color=INK if i in optimal else MUTED)
    return [names[i] for i in front]


def animate(frames, path, fps=8, titles=None, cmap=None, width=3.0):
    """An animated GIF of 2-D states, such as a simulation as it runs. For the repository: the
    paper shows chosen steps with snapshots()."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    frames = [np.asarray(f, dtype=float) for f in frames]
    cmap, low, high, _ = state_scale(frames, cmap, None, None)
    fig, ax = plt.subplots(figsize=(width, width))
    image = ax.imshow(frames[0], cmap=cmap, vmin=low, vmax=high, interpolation="nearest")
    ax.axis("off")
    title = ax.set_title(str(titles[0]) if titles else "", fontsize=8, fontweight="normal")

    def update(k):
        image.set_data(frames[k])
        if titles:
            title.set_text(str(titles[k]))
        return image, title
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, update, frames=len(frames)).save(path, writer=PillowWriter(fps=fps), dpi=100)
    plt.close(fig)
    return str(path)


# Finishing

def reference(ax, y=None, x=None, label=None):
    """A dashed reference line, such as a target or the baseline's value, labelled at its end."""
    if y is not None:
        ax.axhline(y, color=MUTED, linestyle="--", linewidth=1, zorder=1)
        if label:
            ax.annotate(label, (1, y), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points", ha="right", fontsize=6.5, color=MUTED)
    if x is not None:
        ax.axvline(x, color=MUTED, linestyle="--", linewidth=1, zorder=1)
        if label:
            ax.annotate(label, (x, 1), xycoords=("data", "axes fraction"), xytext=(3, -8), textcoords="offset points", fontsize=6.5, color=MUTED)


def finish(ax, x=None, y=None, title=None, logx=False, logy=False, legend=None, percent=False):
    """Axis labels (say the units), log scales (True, or a base such as 2), and a legend when two
    or more series are labelled. percent=True shows y values from 0 to 1 as percentages."""
    if x:
        ax.set_xlabel(x)
    if y:
        ax.set_ylabel(y)
    if title:
        ax.set_title(title)
    for flag, setter in ((logx, ax.set_xscale), (logy, ax.set_yscale)):
        if flag:
            setter("log", base=flag if isinstance(flag, (int, float)) and not isinstance(flag, bool) else 10)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    if legend or (legend is None and len(ax.get_legend_handles_labels()[1]) >= 2):
        ax.legend()


def save(fig, path, also=()):
    """Save a figure for the paper (PNG at 200 dpi, or the format the path names) and close it.
    also: further formats, e.g. ("pdf",). Returns the path; register it with add_figure."""
    path = Path(path)
    if not path.suffix:
        path = path.with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    for extension in also:
        fig.savefig(path.with_suffix("." + extension.lstrip(".")), dpi=200)
    plt.close(fig)
    return str(path)


def guide():
    print("paperfigs: choose the figure by what the data is.\n")
    for data, call in GUIDE:
        print(f"  {data}\n      pf.{call}")
    print("\nStart with fig, ax = pf.figure() (or pf.figure('page') for a full-width figure), end with "
          "pf.finish(ax, x=..., y=...) and pf.save(fig, 'figures/name.png'), then register it with add_figure.")


def gallery(folder="figures/gallery"):
    """Draw an example of every figure kind from synthetic data; returns the files written."""
    rng = np.random.default_rng(7)
    folder, written = Path(folder), []

    def keep(fig, name):
        written.append(save(fig, folder / name))

    lengths = [1024, 2048, 4096, 8192, 16384]
    fig, ax = figure()
    line_ci(ax, lengths, [0.92 - 0.03 * i + rng.normal(0, 0.015, 5) for i in range(5)], label="Ours")
    line_ci(ax, lengths, [0.9 - 0.11 * i + rng.normal(0, 0.02, 5) for i in range(5)], label="Baseline", baseline=True)
    reference(ax, y=0.8, label="target 0.8")
    finish(ax, x="Context length (tokens)", y="Accuracy", logx=2)
    keep(fig, "line_ci.png")

    fig, ax = figure()
    bars_ci(ax, ["Baseline", "Ours", "Ours, no cache"], [rng.normal(m, 0.03, 6) for m in (0.61, 0.78, 0.7)], baseline="Baseline")
    finish(ax, y="Accuracy")
    keep(fig, "bars_ci.png")

    fig, ax = figure()
    distribution(ax, {"Baseline": rng.normal(120, 18, 200), "Ours": rng.normal(85, 10, 200)}, kind="violin", baseline="Baseline")
    finish(ax, y="Latency (ms)")
    keep(fig, "distribution.png")

    steps = np.arange(0, 2000, 20)
    fig, ax = figure()
    curves(ax, steps, [2.5 * np.exp(-steps / 500) + 0.4 + rng.normal(0, 0.05, len(steps)) for _ in range(4)], label="Train", smooth=0.6)
    curves(ax, steps, [2.5 * np.exp(-steps / 600) + 0.55 + rng.normal(0, 0.05, len(steps)) for _ in range(4)], label="Validation", smooth=0.6)
    finish(ax, x="Step", y="Loss")
    keep(fig, "curves.png")

    fig, ax = figure(height=2.6)
    tokens = ["The", "cat", "sat", "on", "the", "mat"]
    scores = np.tril(rng.random((6, 6)) + np.eye(6) * 2)
    heatmap(ax, scores / scores.sum(axis=1, keepdims=True), rows=tokens, cols=tokens, colorbar="Attention weight")
    keep(fig, "heatmap.png")

    fig, ax = figure(height=2.6)
    confusion(ax, np.array([[50, 3, 2], [6, 40, 4], [1, 5, 44]]), ["cat", "dog", "bird"])
    keep(fig, "confusion.png")

    fig, ax = figure()
    centers = rng.normal(0, 4, (3, 16))
    embedding(ax, np.vstack([c + rng.normal(0, 1, (60, 16)) for c in centers]), np.repeat(["class A", "class B", "class C"], 60))
    keep(fig, "embedding.png")

    fig, ax = figure(height=2.2)
    network(ax, [784, 128, 64, 10], ["Input", "Hidden 1", "Hidden 2", "Output"])
    keep(fig, "network.png")

    fig, ax = figure("page", 1.4)
    pipeline(ax, [("Documents", "long inputs"), ("Chunker", "512-token blocks"), ("Retriever", "top-k blocks"),
                  ("Compressor", "our method"), ("LLM", "answers")], highlight=["Compressor"])
    keep(fig, "pipeline.png")

    fig, ax = figure()
    try:
        import networkx as nx
        g = nx.connected_watts_strogatz_graph(40, 4, 0.15, seed=1)
        graph(ax, g, node_values=nx.betweenness_centrality(g), colorbar="Betweenness")
    except ImportError:
        graph(ax, [(i, (i + 1) % 12) for i in range(12)] + [(0, 6), (3, 9)])
    keep(fig, "graph.png")

    grid = (rng.random((48, 48)) < 0.3).astype(int)
    frames, titles = [], []
    for t in range(61):
        if t in (0, 5, 20, 60):
            frames.append(grid.copy())
            titles.append(f"t = {t}")
        neighbours = sum(np.roll(np.roll(grid, i, 0), j, 1) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0))
        grid = ((neighbours == 3) | ((grid == 1) & (neighbours == 2))).astype(int)
    fig, _ = snapshots(frames, titles)
    keep(fig, "snapshots.png")

    row = np.zeros(101, dtype=int)
    row[50] = 1
    history = [row]
    for _ in range(50):
        left, right = np.roll(row, 1), np.roll(row, -1)
        row = (30 >> (4 * left + 2 * row + right)) & 1
        history.append(row)
    fig, ax = figure(height=2.0)
    spacetime(ax, history)
    keep(fig, "spacetime.png")

    fig, ax = figure(height=3.0)
    prey, predators = rng.uniform(0, 100, (70, 2)), rng.uniform(0, 100, (12, 2))
    cells(ax, np.vstack([prey, predators]), np.r_[rng.uniform(2, 3, 70), rng.uniform(3.5, 5, 12)],
          kinds=["prey"] * 70 + ["predator"] * 12, bounds=(0, 100, 0, 100))
    keep(fig, "cells.png")

    fig, ax = figure(height=3.0)
    colony = rng.normal(50, 14, (90, 2))
    cells(ax, colony, rng.uniform(2, 3.5, 90), values=np.hypot(*(colony - 50).T), colorbar="Distance from origin", bounds=(0, 100, 0, 100))
    keep(fig, "cells_values.png")

    fig, ax = figure()
    trajectories(ax, [np.cumsum(rng.normal(0, 1, (200, 2)), axis=0) for _ in range(5)])
    finish(ax, x="x", y="y")
    keep(fig, "trajectories.png")

    t = np.linspace(0, 30, 300)
    fig, ax = figure()
    population(ax, t, {"Prey": 40 + 15 * np.sin(t / 2), "Predators": 15 + 7 * np.sin(t / 2 - 1.2)})
    finish(ax, x="Time", y="Individuals")
    keep(fig, "population.png")

    fig, ax = figure()
    vector_field(ax, lambda x, y: (y, -np.sin(x) - 0.25 * y), (-6, 6), (-3, 3), starts=[(-5, 2.5), (0.5, 0)])
    finish(ax, x="Angle θ (rad)", y="Angular velocity ω (rad/s)")
    keep(fig, "vector_field.png")

    fig, ax = figure()
    pareto(ax, {"Full attention": (40, 0.91), "Sliding window": (8, 0.72), "Ours": (10, 0.88), "Sparse": (14, 0.80), "Compressed": (6, 0.65)})
    finish(ax, x="Memory (GB)", y="Accuracy")
    keep(fig, "pareto.png")

    written.append(animate(frames, folder / "animation.gif", titles=titles))
    return written


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for file in gallery(sys.argv[1]):
            print(file)
    else:
        guide()
