"""Figures drawn from measured data as static SVG, so papers get charts without a plotting library.

One series per chart (a benchmark's value across its runs), so the title names it and no legend
is needed. Light, print-friendly surface; text in text inks, never the series color."""
from html import escape
import math

SURFACE = "#ffffff"
GRID = "#e6e6e6"
TEXT = "#191919"
MUTED = "#666666"
SERIES = "#257de0"
FONT = "Helvetica, Arial, sans-serif"


def nice_ticks(low, high, count=5):
    """Round tick values that cover [low, high]."""
    if high <= low:
        pad = abs(low) * .1 or 1
        low, high = low - pad, high + pad
    raw = (high - low) / count
    power = 10 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 2.5, 5, 10) if raw <= m * power)
    start, ticks = math.floor(low / step) * step, []
    value = start
    while value <= high + step * 1e-9:
        ticks.append(round(value, 12))
        value += step
    if ticks[-1] < high:
        ticks.append(round(value, 12))
    return ticks


def tick_label(value):
    if abs(value) >= 10_000:
        for size, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
            if abs(value) >= size:
                return f"{value / size:g}{suffix}"
    return f"{value:,.4g}" if abs(value) >= 1 or value == 0 else f"{value:.3g}"


def line_chart(values, *, title, y_label, x_label="Benchmark run", target=None):
    """An SVG line chart of values (in order) with an optional labeled target line."""
    width, height = 640, 360
    left, right, top, bottom = 72, 88, 44, 56
    plot_w, plot_h = width - left - right, height - top - bottom
    span = [v for v in values] + ([target] if target is not None else [])
    ticks = nice_ticks(min(span), max(span))
    low, high = ticks[0], ticks[-1]
    count = len(values)

    def x(i):
        return left + (plot_w * i / (count - 1) if count > 1 else plot_w / 2)

    def y(v):
        return top + plot_h - (v - low) / (high - low) * plot_h

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
             f'font-family="{FONT}" role="img" aria-label="{escape(title)}">',
             f"<title>{escape(title)}</title>",
             f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
             f'<text x="{left}" y="24" font-size="15" font-weight="600" fill="{TEXT}">{escape(title)}</text>']
    for tick in ticks:
        ty = y(tick)
        parts.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{ty:.1f}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{left - 8}" y="{ty + 4:.1f}" font-size="12" text-anchor="end" fill="{MUTED}">{tick_label(tick)}</text>')
    # Run numbers along the bottom: all of them when few, otherwise about eight.
    step = max(1, math.ceil(count / 8))
    for i in range(0, count, step):
        parts.append(f'<text x="{x(i):.1f}" y="{top + plot_h + 20}" font-size="12" text-anchor="middle" fill="{MUTED}">{i + 1}</text>')
    if (count - 1) % step:
        parts.append(f'<text x="{x(count - 1):.1f}" y="{top + plot_h + 20}" font-size="12" text-anchor="middle" fill="{MUTED}">{count}</text>')
    parts.append(f'<text x="{left + plot_w / 2:.1f}" y="{height - 12}" font-size="12" text-anchor="middle" fill="{MUTED}">{escape(x_label)}</text>')
    parts.append(f'<text transform="translate(18 {top + plot_h / 2:.1f}) rotate(-90)" font-size="12" text-anchor="middle" fill="{MUTED}">{escape(y_label)}</text>')
    if target is not None:
        ty = y(target)
        parts.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{ty:.1f}" y2="{ty:.1f}" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="6 4"/>')
        parts.append(f'<text x="{left + plot_w + 8}" y="{ty + 4:.1f}" font-size="12" fill="{MUTED}">target {tick_label(target)}</text>')
    points = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(values))
    if count > 1:
        parts.append(f'<polyline points="{points}" fill="none" stroke="{SERIES}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
    # Markers when they stay readable; always one at the end, with its value labeled.
    shown = range(count) if count <= 40 else [count - 1]
    for i in shown:
        parts.append(f'<circle cx="{x(i):.1f}" cy="{y(values[i]):.1f}" r="4" fill="{SERIES}" stroke="{SURFACE}" stroke-width="2"/>')
    end_y = y(values[-1])
    if target is not None and abs(end_y - y(target)) < 14:
        end_y += 14 if end_y >= y(target) else -14
    parts.append(f'<text x="{x(count - 1) + 10:.1f}" y="{end_y + 4:.1f}" font-size="12" font-weight="600" fill="{TEXT}">{tick_label(values[-1])}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def bar_chart(labels, values, *, title, y_label):
    """A horizontal SVG bar chart: one labeled bar per row, longest first as given."""
    row, left, right, top = 30, 210, 84, 44
    width, height = 640, top + row * len(values) + 48
    ticks = nice_ticks(min(0, *values), max(0, *values))
    low, high = ticks[0], ticks[-1]
    plot_w = width - left - right

    def x(v):
        return left + plot_w * (v - low) / (high - low)
    bottom = top + row * len(values)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
             f'font-family="{FONT}" role="img" aria-label="{escape(title)}">',
             f"<title>{escape(title)}</title>",
             f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
             f'<text x="12" y="24" font-size="15" font-weight="600" fill="{TEXT}">{escape(title[:80])}</text>']
    for tick in ticks:
        parts.append(f'<line x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="{top}" y2="{bottom}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{x(tick):.1f}" y="{bottom + 18}" font-size="12" text-anchor="middle" fill="{MUTED}">{tick_label(tick)}</text>')
    for i, (label, value) in enumerate(zip(labels, values)):
        y, start, end = top + row * i, min(x(0), x(value)), max(x(0), x(value))
        parts.append(f'<text x="{left - 10}" y="{y + 19}" font-size="12" text-anchor="end" fill="{TEXT}">{escape(label[:30])}</text>')
        parts.append(f'<rect x="{start:.1f}" y="{y + 6}" width="{max(1, end - start):.1f}" height="{row - 12}" rx="2" fill="{SERIES}"/>')
        parts.append(f'<text x="{end + 6:.1f}" y="{y + 19}" font-size="12" font-weight="600" fill="{TEXT}">{tick_label(value)}</text>')
    parts.append(f'<text x="{left + plot_w / 2:.1f}" y="{height - 8}" font-size="12" text-anchor="middle" fill="{MUTED}">{escape(y_label)}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"
