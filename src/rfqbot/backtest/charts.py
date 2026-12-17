"""Small SVG charts with a hover value on every mark. Every chart also writes its data as CSV."""

import csv
from datetime import UTC, datetime
from html import escape
from itertools import pairwise
from pathlib import Path

W, H, LEFT, RIGHT, TOP, BOTTOM = 720, 240, 64, 130, 14, 28


def _ticks(lo: float, hi: float) -> list[float]:
    span = hi - lo or 1
    step = 10 ** len(str(int(span))) / 10 if span >= 1 else 0.1
    for factor in (0.1, 0.2, 0.25, 0.5, 1, 2):
        if span / (step * factor) <= 5:
            step *= factor
            break
    first = int(lo // step)
    return [i * step for i in range(first, first + 8) if lo - step * 0.01 <= i * step <= hi + step * 0.01]


def money(x: float | None) -> str:
    if x is None:
        return "n/a"
    return f"{'−' if x < 0 else ''}${abs(x):,.0f}"


def _write(out: Path, name: str, header: list[str], rows: list) -> str:
    with open(out / name, "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])
    return name


def line_chart(out: Path, name: str, title: str, times: list[int], series: dict[str, list[float]],
               limit: tuple[str, float] | None = None, zero: bool = True) -> str:
    """Up to three dollar series over time. Colors are fixed by position."""
    stamp = [datetime.fromtimestamp(t / 1000, UTC).strftime("%Y-%m-%d %H:%M") for t in times]
    _write(out, name, ["time_utc", *series], list(zip(stamp, *series.values(), strict=True)))
    values = [v for s in series.values() for v in s] + ([limit[1]] if limit else []) + ([0.0] if zero else [])
    lo, hi = min(values), max(values)
    if hi == lo:
        lo, hi = lo - 1, hi + 1
    pad = (hi - lo) * 0.05
    lo, hi = lo if zero and lo == 0 else lo - pad, hi + pad
    t0, t1 = times[0], max(times[-1], times[0] + 1)

    def x(t):
        return LEFT + (t - t0) / (t1 - t0) * (W - LEFT - RIGHT)

    def y(v):
        return TOP + (hi - v) / (hi - lo) * (H - TOP - BOTTOM)

    svg = [f'<line class="grid" x1="{LEFT}" x2="{W - RIGHT}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
           f'<text x="{LEFT - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{money(v)}</text>' for v in _ticks(lo, hi)]
    for k in range(4):
        t = t0 + (t1 - t0) * k / 3
        label = datetime.fromtimestamp(t / 1000, UTC).strftime("%d %b %H:%M")
        anchor = ("start", "middle", "middle", "end")[k]
        svg.append(f'<text x="{x(t):.1f}" y="{H - 8}" text-anchor="{anchor}">{label}</text>')
    ends = []
    for i, (label, data) in enumerate(series.items(), 1):
        points = [f"{x(t):.1f},{y(v):.1f}" for t, v in zip(times, data, strict=True)]
        svg.append(f'<polyline class="s{i}" points="{" ".join(points)}"/>')
        ends.append([y(data[-1]), i, label, data[-1]])
    if limit:
        svg.append(f'<line class="limit" x1="{LEFT}" x2="{W - RIGHT}" y1="{y(limit[1]):.1f}" y2="{y(limit[1]):.1f}"/>')
        ends.append([y(limit[1]), 0, limit[0], limit[1]])
    ends.sort()
    for a, b in pairwise(ends):
        b[0] = max(b[0], a[0] + 28)
    over = max(0, ends[-1][0] + 14 - (H - 4))
    for pos, i, label, value in ends:
        pos -= over
        if i:
            svg.append(f'<circle class="f{i}" cx="{W - RIGHT + 10}" cy="{pos - 1:.1f}" r="4"/>')
        svg.append(f'<text x="{W - RIGHT + 20}" y="{pos + 3:.1f}">{escape(label)}</text>'
                   f'<text class="ink" x="{W - RIGHT + 20}" y="{pos + 16:.1f}">{money(value)}</text>')
    step = max(1, len(times) // 240)
    for k in range(0, len(times), step):
        left = x(times[max(k - step, 0)])
        right = x(times[min(k + step, len(times) - 1)])
        tip = "\n".join([stamp[k], *(f"{label}: {money(s[k])}" for label, s in series.items())])
        svg.append(f'<rect class="hit" x="{(left + x(times[k])) / 2:.1f}" y="{TOP}" '
                   f'width="{max(right - left, 2) / 2:.1f}" height="{H - TOP - BOTTOM}"><title>{tip}</title></rect>')
    return _figure(title, name, f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{escape(title)}">{"".join(svg)}</svg>')


def bar_chart(out: Path, name: str, title: str, bars: list[tuple[str, float]], unit: str = "Dollars") -> str:
    """Horizontal bars from a zero line, for comparing named cases."""
    _write(out, name, ["case", unit], bars)
    lo, hi = min(0.0, *(v for _, v in bars)), max(0.0, *(v for _, v in bars))
    span, row, height = (hi - lo) or 1, 30, 30 * len(bars) + 8
    left, right = 190, 190 + 430

    def x(v):
        return left + (v - lo) / span * (right - left)

    svg = []
    for i, (label, v) in enumerate(bars):
        top, a, b = 4 + i * row, min(x(0), x(v)), max(x(0), x(v))
        svg.append(f'<text x="100" y="{top + 16}" text-anchor="end">{escape(label)}</text>'
                   f'<rect class="f1" x="{a:.1f}" y="{top + 3}" width="{max(b - a, 1):.1f}" height="18" rx="3">'
                   f"<title>{escape(label)}: {money(v)}</title></rect>")
        at, anchor = (b + 8, "start") if v >= 0 else (a - 8, "end")
        svg.append(f'<text class="ink" x="{at:.1f}" y="{top + 16}" text-anchor="{anchor}">{money(v)}</text>')
    svg.append(f'<line class="axis" x1="{x(0):.1f}" x2="{x(0):.1f}" y1="0" y2="{height}"/>')
    return _figure(title, name, f'<svg viewBox="0 0 {W} {height}" role="img" aria-label="{escape(title)}">'
                                f'{"".join(svg)}</svg>')


def _figure(title: str, name: str, svg: str) -> str:
    return (f'<figure data-csv="{name}"><h3>{escape(title)}</h3><div class="scroll">{svg}</div>'
            f'<figcaption>Data: <a href="{name}">{name}</a></figcaption></figure>')
