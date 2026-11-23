"""Self-contained HTML report.

The page is one file with inline CSS and inline SVG. It loads nothing from
the network and contains no scripts.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta
from html import escape

from token_audit import __version__, aggregate
from token_audit.aggregate import Totals
from token_audit.analysis import Analysis
from token_audit.render_text import money, number, parse_note, percent, pricing_note

# (label, Totals attribute, CSS class). Order is fixed so a token type always
# has the same color and stack position.
SERIES: tuple[tuple[str, str, str], ...] = (
    ("Cache read", "cache_read_tokens", "s1"),
    ("Cache write", "cache_creation_tokens", "s2"),
    ("Input", "input_tokens", "s3"),
    ("Output", "output_tokens", "s4"),
)

MAX_BAR_ROWS = 12

CSS = """
:root { color-scheme: light; --ink: #0b0b0b; --muted: #5c5b57; --rule: #0b0b0b;
  --grid: #d9d8d3; --surface: #ffffff; --bar: #2a78d6;
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--surface); color: var(--ink);
  font: 400 15px/1.5 "Inter Tight", Inter, system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1080px; margin: 0 auto; padding: 48px 24px 96px; }
h1 { font-size: 56px; line-height: 1; font-weight: 800; letter-spacing: -0.02em; margin: 0 0 16px; }
h2 { font-size: 24px; font-weight: 800; margin: 0 0 16px; }
header { margin-bottom: 32px; }
section { border-top: 1px solid var(--rule); padding: 24px 0 40px; }
p { margin: 0 0 12px; max-width: 76ch; }
.mono, th, .label, .legend, figcaption, .meta, code { font: 500 12px/1.5 "JetBrains Mono",
  ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
.meta { color: var(--muted); margin: 0; }
.warn { border: 1px solid var(--rule); padding: 12px 16px; margin: 16px 0 0; font-weight: 800; }
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  border-left: 1px solid var(--rule); border-top: 1px solid var(--rule); }
.stat { border-right: 1px solid var(--rule); border-bottom: 1px solid var(--rule);
  padding: 12px 16px; }
.stat .value { font-size: 24px; font-weight: 800; line-height: 1.2; }
.label { color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th { text-align: left; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted);
  border-bottom: 1px solid var(--rule); padding: 6px 12px 6px 0; white-space: nowrap; }
td { border-bottom: 1px solid var(--grid); padding: 6px 12px 6px 0; vertical-align: top; }
td.nw { white-space: nowrap; }
td.wide { min-width: 160px; }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
td.id { font: 500 12px/1.5 "JetBrains Mono", ui-monospace, Menlo, Consolas, monospace;
  overflow-wrap: anywhere; }
.scroll { overflow-x: auto; }
details { margin-top: 16px; }
summary { cursor: pointer; font: 500 12px/1.5 "JetBrains Mono", ui-monospace, Menlo, monospace;
  text-transform: uppercase; letter-spacing: 0.04em; }
svg { display: block; width: 100%; height: auto; }
svg text { font: 500 11px "JetBrains Mono", ui-monospace, Menlo, Consolas, monospace;
  fill: var(--muted); }
.s1 { fill: var(--s1); background: var(--s1); } .s2 { fill: var(--s2); background: var(--s2); }
.s3 { fill: var(--s3); background: var(--s3); } .s4 { fill: var(--s4); background: var(--s4); }
.legend { display: flex; flex-wrap: wrap; gap: 4px 24px; margin: 0 0 12px; padding: 0;
  list-style: none; }
.legend i { display: inline-block; width: 10px; height: 10px; margin-right: 6px; }
.mix { display: flex; height: 28px; gap: 2px; margin: 0 0 12px; }
.mix div { min-width: 1px; }
.bars { display: grid; grid-template-columns: minmax(120px, 34%) 1fr auto; gap: 6px 12px;
  align-items: center; }
.bars .name { overflow-wrap: anywhere; font-size: 13px; }
.bars .track { height: 14px; }
.bars .fill { height: 100%; background: var(--bar); min-width: 1px; }
.bars .n { text-align: right; font-variant-numeric: tabular-nums; font-size: 13px; }
.finding { border-bottom: 1px solid var(--grid); padding: 12px 0; }
.finding .where { overflow-wrap: anywhere; }
footer { border-top: 1px solid var(--rule); padding-top: 16px; color: var(--muted); }
"""


def render(analysis: Analysis, *, generated: datetime, sources: Sequence[str]) -> str:
    """Return the complete HTML document."""
    body = "\n".join(
        [
            _header(analysis, generated, sources),
            _overview(analysis),
            _daily(analysis),
            _breakdown("By model", "Model", analysis.by_model, analysis, label=str),
            _breakdown(
                "By project", "Project", analysis.by_project, analysis, label=analysis.project_label
            ),
            _sessions(analysis),
            _tools(analysis),
            _findings(analysis),
            _method(analysis),
        ]
    )
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>Claude Code token audit</title>\n"
        f"<style>{CSS}</style>\n</head>\n<body>\n<main>\n{body}\n</main>\n</body>\n</html>\n"
    )


def compact(value: float) -> str:
    """Short axis label: 1500 -> 1.5k, 2000000 -> 2M."""
    for size, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(value) >= size:
            return f"{value / size:.1f}".removesuffix(".0") + suffix
    return f"{value:.0f}"


def nice_ceiling(value: float) -> float:
    """Smallest of 1, 2, 4, 5, 8, 10 times a power of ten that is >= value.

    These steps keep the four axis ticks on round numbers.
    """
    if value <= 0:
        return 1.0
    magnitude = 10 ** math.floor(math.log10(value))
    for step in (1, 2, 4, 5, 8, 10):
        if step * magnitude >= value:
            return step * magnitude
    return 10 * magnitude


def fill_days(days: Sequence[tuple[date | None, Totals]]) -> list[tuple[date, Totals]]:
    """Dated rows with empty days inserted so the x axis is a true time axis."""
    dated = {day: totals for day, totals in days if day is not None}
    if not dated:
        return []
    first, last = min(dated), max(dated)
    span = (last - first).days
    return [
        (day, dated.get(day, Totals())) for day in (first + timedelta(n) for n in range(span + 1))
    ]


def _header(analysis: Analysis, generated: datetime, sources: Sequence[str]) -> str:
    filters = analysis.filters
    described = []
    if filters.since:
        described.append(f"since {filters.since.isoformat()}")
    if filters.until:
        described.append(f"until {filters.until.isoformat()}")
    if filters.project:
        described.append(f"project contains {filters.project!r}")
    if filters.model:
        described.append(f"model contains {filters.model!r}")
    lines = [
        f"Generated {generated.strftime('%Y-%m-%d %H:%M %Z').strip()} by token-audit {__version__}",
        "Source: " + (", ".join(sources) or "none"),
        "Filters: " + (", ".join(described) or "none"),
        "Days are in " + ("local time" if filters.tz is None else "UTC"),
    ]
    meta = "".join(f'<p class="meta">{escape(line)}</p>' for line in lines)
    note = pricing_note(analysis)
    warn = ""
    if note:
        css = "warn" if analysis.pricing and analysis.pricing.placeholder else "meta"
        warn = f'<p class="{css}">{escape(note)}</p>'
    return f"<header>\n<h1>Claude Code token audit</h1>\n{meta}\n{warn}\n</header>"


def _overview(analysis: Analysis) -> str:
    totals = analysis.totals
    tiles = [
        ("Total tokens", number(totals.total_tokens)),
        ("Requests", number(totals.requests)),
        ("Sessions", number(analysis.session_count)),
        ("Cache hit ratio", percent(totals.cache_hit_ratio)),
        ("Subagent share", percent(analysis.subagent_share)),
    ]
    if analysis.pricing:
        tiles.append(("Estimated cost", money(totals.cost, analysis.pricing.currency)))
    stats = "".join(
        f'<div class="stat"><div class="label">{escape(label)}</div>'
        f'<div class="value">{escape(value)}</div></div>'
        for label, value in tiles
    )

    total = totals.total_tokens
    segments = []
    legend = []
    for label, attribute, css in SERIES:
        value = getattr(totals, attribute)
        share = aggregate.ratio(value, total)
        text = f"{label}: {number(value)} ({percent(share)})"
        if value:
            segments.append(
                f'<div class="{css}" style="flex:{value} 0 0" title="{escape(text)}"></div>'
            )
        legend.append(f'<li><i class="{css}"></i>{escape(text)}</li>')
    mix = (
        f'<div class="mix" role="img" aria-label="Share of tokens by type">{"".join(segments)}'
        f'</div>\n<ul class="legend">{"".join(legend)}</ul>'
        if total
        else '<p class="meta">No usage in the selected range.</p>'
    )
    return (
        f'<section>\n<h2>Overview</h2>\n<div class="stats">{stats}</div>\n'
        f'<h2 style="margin-top:32px">Tokens by type</h2>\n{mix}\n</section>'
    )


def _daily(analysis: Analysis) -> str:
    days = fill_days(analysis.by_day)
    if not days:
        return '<section>\n<h2>By day</h2>\n<p class="meta">No dated usage.</p>\n</section>'
    legend = "".join(f'<li><i class="{css}"></i>{escape(label)}</li>' for label, _, css in SERIES)
    table = _totals_table(
        "Day",
        [(day.isoformat() if day else "no timestamp", t) for day, t in analysis.by_day],
        analysis,
    )
    return (
        "<section>\n<h2>By day</h2>\n"
        f'<ul class="legend">{legend}</ul>\n<figure style="margin:0">{_daily_svg(days)}</figure>\n'
        f"<details><summary>Daily table</summary>{table}</details>\n</section>"
    )


def _daily_svg(days: Sequence[tuple[date, Totals]]) -> str:
    width, height = 1032, 320
    left, right, top, bottom = 56, 8, 12, 28
    plot_w, plot_h = width - left - right, height - top - bottom
    peak = nice_ceiling(max(t.total_tokens for _, t in days))
    slot = plot_w / len(days)
    gap = 2 if slot >= 6 else 0
    bar_w = max(slot - gap, 1)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Stacked bar chart of tokens per day by token type">'
    ]
    for step in range(5):
        value = peak * step / 4
        y = top + plot_h - plot_h * step / 4
        parts.append(
            f'<line x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}" '
            f'stroke="var(--grid)" stroke-width="1"/>'
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{compact(value)}</text>'
        )
    label_every = max(1, math.ceil(len(days) / 8))
    for index, (day, totals) in enumerate(days):
        x = left + index * slot + gap / 2
        y = top + plot_h
        detail = ", ".join(f"{label} {number(getattr(totals, attr))}" for label, attr, _ in SERIES)
        tooltip = f"{day.isoformat()}: {number(totals.total_tokens)} tokens. {detail}"
        parts.append(f"<g><title>{escape(tooltip)}</title>")
        for _, attribute, css in SERIES:
            value = getattr(totals, attribute)
            if not value:
                continue
            segment = plot_h * value / peak
            y -= segment
            # Leave a 2px surface gap between segments when there is room for one.
            drawn = segment - 2 if segment > 4 else segment
            parts.append(
                f'<rect class="{css}" x="{x:.1f}" y="{y + (segment - drawn):.1f}" '
                f'width="{bar_w:.1f}" height="{max(drawn, 0.5):.1f}"/>'
            )
        # Transparent full-height target so thin bars are still easy to hover.
        parts.append(
            f'<rect x="{x:.1f}" y="{top}" width="{bar_w:.1f}" height="{plot_h}" '
            'fill="transparent"/></g>'
        )
        if index % label_every == 0:
            parts.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{height - 8}" text-anchor="middle">'
                f"{day.strftime('%b %d')}</text>"
            )
    parts.append(
        f'<line x1="{left}" x2="{width - right}" y1="{top + plot_h}" y2="{top + plot_h}" '
        'stroke="var(--rule)" stroke-width="1"/></svg>'
    )
    return "".join(parts)


def _breakdown(
    title: str,
    column: str,
    rows: Sequence[tuple[str, Totals]],
    analysis: Analysis,
    *,
    label: Callable[[str], str],
) -> str:
    named = [(label(key), totals) for key, totals in rows]
    if not named:
        return f'<section>\n<h2>{escape(title)}</h2>\n<p class="meta">No usage.</p>\n</section>'
    shown = named[:MAX_BAR_ROWS]
    rest = named[MAX_BAR_ROWS:]
    bars = [(name, totals.total_tokens) for name, totals in shown]
    if rest:
        bars.append((f"{len(rest)} more", sum(t.total_tokens for _, t in rest)))
    largest = max(value for _, value in bars) or 1
    cells = "".join(
        f'<div class="name">{escape(name)}</div>'
        f'<div class="track"><div class="fill" style="width:{100 * value / largest:.2f}%" '
        f'title="{escape(name)}: {number(value)} tokens"></div></div>'
        f'<div class="n">{number(value)}</div>'
        for name, value in bars
    )
    table = _totals_table(column, named, analysis)
    return (
        f"<section>\n<h2>{escape(title)}</h2>\n"
        f'<p class="meta">Total tokens</p>\n<div class="bars">{cells}</div>\n'
        f"<details><summary>{escape(title)} table</summary>{table}</details>\n</section>"
    )


def _sessions(analysis: Analysis) -> str:
    priced = analysis.pricing
    headers = [
        ("Session", ""),
        ("Project", ""),
        ("Started", ""),
        ("Requests", "n"),
        ("Total tokens", "n"),
        ("Cache hit", "n"),
        ("Subagent", "n"),
        ("Peak prompt", "n"),
        ("Compactions", "n"),
    ]
    if priced:
        headers.append(("Est. cost", "n"))
    rows = []
    for s in analysis.sessions:
        started = s.first.astimezone(analysis.filters.tz).strftime("%Y-%m-%d") if s.first else "-"
        cells = [
            (s.session, "id nw"),
            (analysis.project_label(s.project), "id wide"),
            (started, "nw"),
            (number(s.totals.requests), "n"),
            (number(s.totals.total_tokens), "n"),
            (percent(s.totals.cache_hit_ratio), "n"),
            (percent(s.subagent_share), "n"),
            (number(s.peak_prompt_tokens), "n"),
            (number(len(s.compactions)), "n"),
        ]
        if priced:
            cells.append((money(s.totals.cost, priced.currency), "n"))
        rows.append(cells)
    ranked_by = "estimated cost" if priced else "total tokens"
    intro = (
        f"Top {len(rows)} of {analysis.session_count} sessions by {ranked_by}. "
        "Peak prompt is the largest single main-thread request."
    )
    return (
        f'<section>\n<h2>Largest sessions</h2>\n<p class="meta">{escape(intro)}</p>\n'
        f"{_table(headers, rows)}\n</section>"
    )


def _tools(analysis: Analysis) -> str:
    if not analysis.tools:
        return '<section>\n<h2>Tool results</h2>\n<p class="meta">No tool calls.</p>\n</section>'
    headers = [
        ("Tool", ""),
        ("Calls", "n"),
        ("Results", "n"),
        ("Errors", "n"),
        ("Result chars", "n"),
        ("Largest result", "n"),
        ("Est. tokens", "n"),
    ]
    rows = [
        [
            (t.name, ""),
            (number(t.calls), "n"),
            (number(t.results), "n"),
            (number(t.errors), "n"),
            (number(t.chars), "n"),
            (number(t.max_chars), "n"),
            (number(t.estimated_tokens), "n"),
        ]
        for t in analysis.tools
    ]
    intro = (
        "Text returned by each tool and sent back to the model as input. Est. tokens is "
        f"characters divided by {aggregate.CHARS_PER_TOKEN}, an approximation. Each result is "
        "counted once, although it stays in context and is re-read on later requests."
    )
    return (
        f"<section>\n<h2>Tool results</h2>\n<p>{escape(intro)}</p>\n"
        f"{_table(headers, rows)}\n</section>"
    )


def _findings(analysis: Analysis) -> str:
    found = analysis.findings
    if not found.findings:
        body = '<p class="meta">No findings at the current thresholds.</p>'
    else:
        items = []
        for finding in found.findings:
            where = analysis.project_label(finding.project)
            if finding.session:
                where += f" / session {finding.session}"
            items.append(
                f'<div class="finding"><div class="label">{escape(finding.rule)}</div>'
                f'<div class="where mono">{escape(where)}</div>'
                f"<p>{escape(finding.message)}</p></div>"
            )
        for rule, count in found.omitted.items():
            items.append(
                f'<div class="finding"><div class="label">{escape(rule)}</div>'
                f"<p>{count:,} more not listed.</p></div>"
            )
        body = "".join(items)
    return f"<section>\n<h2>Findings</h2>\n{body}\n</section>"


def _method(analysis: Analysis) -> str:
    definitions = [
        ("Prompt tokens", "input + cache write + cache read"),
        ("Total tokens", "prompt tokens + output"),
        ("Cache hit ratio", "cache read / prompt tokens"),
        ("Subagent share", "total tokens of subagent requests / total tokens"),
        ("Peak prompt", "largest prompt tokens of one main-thread request in the session"),
    ]
    rows = [[(name, ""), (meaning, "")] for name, meaning in definitions]
    return (
        "<section>\n<h2>Definitions</h2>\n"
        f"{_table([('Metric', ''), ('Definition', '')], rows)}\n"
        f'<p class="meta" style="margin-top:16px">{escape(parse_note(analysis))}</p>\n'
        "</section>\n<footer>\n"
        '<p class="meta">This file contains project paths and session ids from your machine. '
        "It contains no prompt, response, or tool output text.</p>\n"
        '<p class="meta">Built from Claude Code transcript logs, an unofficial format. '
        "Not affiliated with Anthropic.</p>\n</footer>"
    )


def _totals_table(label: str, rows: Sequence[tuple[str, Totals]], analysis: Analysis) -> str:
    priced = analysis.pricing
    headers = [
        (label, ""),
        ("Requests", "n"),
        ("Input", "n"),
        ("Output", "n"),
        ("Cache write", "n"),
        ("Cache read", "n"),
        ("Total", "n"),
        ("Cache hit", "n"),
    ]
    if priced:
        headers.append(("Est. cost", "n"))
    body = []
    for name, totals in rows:
        cells = [
            (name, "id"),
            (number(totals.requests), "n"),
            (number(totals.input_tokens), "n"),
            (number(totals.output_tokens), "n"),
            (number(totals.cache_creation_tokens), "n"),
            (number(totals.cache_read_tokens), "n"),
            (number(totals.total_tokens), "n"),
            (percent(totals.cache_hit_ratio), "n"),
        ]
        if priced:
            cells.append((money(totals.cost, priced.currency), "n"))
        body.append(cells)
    return _table(headers, body)


def _table(headers: Sequence[tuple[str, str]], rows: Sequence[Sequence[tuple[str, str]]]) -> str:
    def cell(tag: str, text: str, css: str) -> str:
        attribute = f' class="{css}"' if css else ""
        return f"<{tag}{attribute}>{escape(text)}</{tag}>"

    head = "".join(cell("th", text, css) for text, css in headers)
    body = "".join(
        "<tr>" + "".join(cell("td", text, css) for text, css in row) + "</tr>" for row in rows
    )
    return (
        f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )
