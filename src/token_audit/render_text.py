"""Plain-text tables for the terminal."""

from __future__ import annotations

from collections.abc import Sequence

from token_audit import aggregate
from token_audit.aggregate import Totals
from token_audit.analysis import Analysis

MAX_LABEL = 44


def table(headers: Sequence[str], rows: Sequence[Sequence[str]], align: str) -> str:
    """Render rows as an aligned table. ``align`` has one of ``l``/``r`` per column."""
    widths = [len(h) for h in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def line(cells: Sequence[str]) -> str:
        parts = [
            cell.rjust(width) if side == "r" else cell.ljust(width)
            for cell, width, side in zip(cells, widths, align, strict=True)
        ]
        return "  ".join(parts).rstrip()

    rule = "  ".join("-" * width for width in widths)
    return "\n".join([line(headers), rule, *(line(row) for row in rows)])


def number(value: int) -> str:
    return f"{value:,}"


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def money(value: float, currency: str) -> str:
    digits = 2 if value == 0 or abs(value) >= 0.01 else 4
    text = f"{value:,.{digits}f}"
    return f"${text}" if currency == "USD" else f"{text} {currency}"


def plural(count: int, noun: str) -> str:
    """``3 files`` / ``1 file``. Only handles nouns that take a plain ``s``."""
    return f"{count:,} {noun}" if count == 1 else f"{count:,} {noun}s"


def shorten(text: str, limit: int = MAX_LABEL) -> str:
    """Trim long paths from the left so the distinguishing tail stays visible."""
    return text if len(text) <= limit else "..." + text[-(limit - 3) :]


def summary(analysis: Analysis) -> str:
    totals = analysis.totals
    rows = [
        ("Sessions", number(analysis.session_count)),
        ("Projects", number(len(analysis.by_project))),
        ("Requests", number(totals.requests)),
        ("Input tokens", number(totals.input_tokens)),
        ("Output tokens", number(totals.output_tokens)),
        ("Cache write tokens", number(totals.cache_creation_tokens)),
        ("Cache read tokens", number(totals.cache_read_tokens)),
        ("Total tokens", number(totals.total_tokens)),
        ("Cache hit ratio", percent(totals.cache_hit_ratio)),
        (
            "Subagent share",
            f"{percent(analysis.subagent_share)} "
            f"({number(analysis.subagent.total_tokens)} tokens, "
            f"{plural(analysis.subagent.requests, 'request')})",
        ),
    ]
    if analysis.pricing:
        rows.append(("Estimated cost", money(totals.cost, analysis.pricing.currency)))
        if totals.unpriced_tokens:
            rows.append(("Tokens with no rate", number(totals.unpriced_tokens)))
    width = max(len(label) for label, _ in rows)
    lines = [f"{label.ljust(width)}  {value}" for label, value in rows]
    parts = ["\n".join(lines), "By model\n" + models(analysis), parse_note(analysis)]
    return "\n\n".join(parts)


def daily(analysis: Analysis) -> str:
    rows = [(day.isoformat() if day else "no timestamp", t) for day, t in analysis.by_day]
    return _totals_table("Day", rows, analysis)


def projects(analysis: Analysis) -> str:
    rows = [(shorten(analysis.project_label(p)), t) for p, t in analysis.by_project]
    return _totals_table("Project", rows, analysis)


def models(analysis: Analysis) -> str:
    return _totals_table("Model", analysis.by_model, analysis)


def sessions(analysis: Analysis) -> str:
    priced = analysis.pricing is not None
    headers = [
        "Session",
        "Project",
        "Started",
        "Requests",
        "Total",
        "Cache hit",
        "Subagent",
        "Peak prompt",
    ]
    align = "lllrrrrr"
    if priced:
        headers.append("Est. cost")
        align += "r"
    rows = []
    for s in analysis.sessions:
        started = s.first.astimezone(analysis.filters.tz).strftime("%Y-%m-%d") if s.first else "-"
        row = [
            s.session,
            shorten(analysis.project_label(s.project), 32),
            started,
            number(s.totals.requests),
            number(s.totals.total_tokens),
            percent(s.totals.cache_hit_ratio),
            percent(s.subagent_share),
            number(s.peak_prompt_tokens),
        ]
        if analysis.pricing:
            row.append(money(s.totals.cost, analysis.pricing.currency))
        rows.append(row)
    ranked_by = "estimated cost" if priced else "total tokens"
    heading = (
        f"Top {len(rows)} of {analysis.session_count} sessions by {ranked_by}. "
        "Peak prompt is the largest single main-thread request."
    )
    return heading + "\n\n" + table(headers, rows, align)


def tools(analysis: Analysis) -> str:
    headers = ["Tool", "Calls", "Results", "Errors", "Result chars", "Largest", "Est. tokens"]
    rows = [
        [
            t.name,
            number(t.calls),
            number(t.results),
            number(t.errors),
            number(t.chars),
            number(t.max_chars),
            number(t.estimated_tokens),
        ]
        for t in analysis.tools
    ]
    note = (
        "Result chars is the text returned by each tool and sent back to the model. "
        f"Est. tokens divides it by {aggregate.CHARS_PER_TOKEN}; it is an approximation, "
        "and it counts each result once even though it is re-read on later requests."
    )
    return table(headers, rows, "lrrrrrr") + "\n\n" + note


def findings(analysis: Analysis) -> str:
    found = analysis.findings
    if not found.findings:
        return "No findings at the current thresholds."
    blocks = []
    for finding in found.findings:
        where = shorten(analysis.project_label(finding.project), 60)
        if finding.session:
            where += f"  session {finding.session}"
        blocks.append(f"[{finding.rule}] {where}\n  {finding.message}")
    for rule, count in found.omitted.items():
        blocks.append(f"[{rule}] {count:,} more not listed (raise max_per_rule to see them).")
    return "\n\n".join(blocks)


def parse_note(analysis: Analysis) -> str:
    stats = analysis.stats
    text = (
        f"Read {plural(stats.files, 'file')}, {plural(stats.lines, 'line')}. "
        f"Lines with usage: {stats.usage_lines:,}, of which "
        f"{stats.duplicate_usage_lines:,} repeated a response already counted."
    )
    skipped = []
    if stats.malformed_lines:
        skipped.append(plural(stats.malformed_lines, "malformed line"))
    if stats.non_object_lines:
        skipped.append(plural(stats.non_object_lines, "non-object line"))
    if stats.synthetic_lines:
        skipped.append(plural(stats.synthetic_lines, "synthetic message"))
    if stats.unreadable_files:
        skipped.append(plural(stats.unreadable_files, "unreadable file"))
    if skipped:
        text += " Skipped: " + ", ".join(skipped) + "."
    return text


def pricing_note(analysis: Analysis) -> str | None:
    info = analysis.pricing
    if info is None:
        return None
    if info.placeholder:
        return (
            f"COST FIGURES USE PLACEHOLDER RATES from {info.source}. They are not real prices. "
            "Fill in current rates and set placeholder = false."
        )
    return f"Cost is an estimate: token counts multiplied by the rates in {info.source}."


def _totals_table(label: str, rows: Sequence[tuple[str, Totals]], analysis: Analysis) -> str:
    priced = analysis.pricing is not None
    headers = [label, "Requests", "Input", "Output", "Cache write", "Cache read", "Total", "Hit"]
    align = "lrrrrrrr"
    if priced:
        headers.append("Est. cost")
        align += "r"
    body = []
    for name, totals in rows:
        row = [
            name,
            number(totals.requests),
            number(totals.input_tokens),
            number(totals.output_tokens),
            number(totals.cache_creation_tokens),
            number(totals.cache_read_tokens),
            number(totals.total_tokens),
            percent(totals.cache_hit_ratio),
        ]
        if analysis.pricing:
            row.append(money(totals.cost, analysis.pricing.currency))
        body.append(row)
    return table(headers, body, align)
