from __future__ import annotations

import re
from datetime import UTC, date, datetime
from html.parser import HTMLParser

import pytest

from conftest import Logs, assistant, tool_result, tool_use
from token_audit import analysis, pricing, report_html
from token_audit.aggregate import Totals
from token_audit.filters import Filters
from token_audit.findings import Thresholds

GENERATED = datetime(2026, 3, 20, 9, 30, tzinfo=UTC)
VOID = {"meta", "br", "line", "rect"}


class Checker(HTMLParser):
    """Collects tags and verifies every non-void element is closed in order."""

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, dict(attrs)))
        if tag not in VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag in VOID:
            return
        assert self.stack, f"closing </{tag}> with nothing open"
        assert self.stack.pop() == tag

    def handle_data(self, data: str) -> None:
        self.text.append(data)


def build(logs: Logs, **kwargs: object) -> str:
    logs.write(
        [
            assistant(
                "m1",
                "r1",
                timestamp="2026-03-01T12:00:00Z",
                cwd="/home/dev/<shop>&co",
                input_tokens=100,
                output_tokens=200,
                cache_write=300,
                cache_read=400,
                content=[tool_use("t1", "Read<script>")],
            ),
            tool_result("t1", "TOOLOUTPUTMARKER" * 50, timestamp="2026-03-01T12:00:30Z"),
            assistant(
                "m2",
                "r2",
                timestamp="2026-03-04T12:00:00Z",
                input_tokens=1,
                output_tokens=2,
                cache_write=3,
                cache_read=4,
            ),
        ],
        project="-home-dev-shop",
    )
    result = analysis.analyze(
        logs.load(),
        filters=Filters(tz=UTC),
        thresholds=Thresholds(large_result_chars=100),
        **kwargs,
    )
    return report_html.render(result, generated=GENERATED, sources=["/synthetic/projects"])


def test_report_is_well_formed_and_self_contained(logs: Logs) -> None:
    html = build(logs)
    checker = Checker()
    checker.feed(html)
    checker.close()

    assert checker.stack == []
    tags = {tag for tag, _ in checker.tags}
    # Nothing that could load or run external content.
    assert tags.isdisjoint({"script", "link", "img", "iframe", "object", "embed"})
    assert not re.search(r"https?://", html)
    assert "@import" not in html
    assert "url(" not in html


def test_report_escapes_values_from_the_logs(logs: Logs) -> None:
    html = build(logs)
    assert "/home/dev/&lt;shop&gt;&amp;co" in html
    assert "Read&lt;script&gt;" in html
    assert "<shop>" not in html
    assert "<script>" not in html


def test_report_contains_figures_but_no_tool_output(logs: Logs) -> None:
    html = build(logs)
    assert "TOOLOUTPUTMARKER" not in html
    assert "1,010" in html  # total tokens
    assert "50.0%" in html  # cache hit ratio: 404 / 808
    assert "large-tool-result" in html
    assert "A result from Read&lt;script&gt; was 800 characters" in html
    assert "Generated 2026-03-20 09:30 UTC" in html


def test_daily_chart_has_one_bar_group_per_calendar_day_including_empty_days(logs: Logs) -> None:
    html = build(logs)
    chart = html[html.index("<svg") : html.index("</svg>")]
    # Mar 1 through Mar 4 is four days even though only two have usage.
    assert chart.count("<g>") == 4
    assert "2026-03-02: 0 tokens" in chart
    assert "2026-03-01: 1,000 tokens" in chart


def test_report_marks_placeholder_pricing(logs: Logs) -> None:
    prices = pricing.Pricing(rates=(pricing.Rate("claude-*", 1, 1, 1, 1, 1),), placeholder=True)
    html = build(logs, pricing=prices, pricing_source="pricing.toml")
    assert "COST FIGURES USE PLACEHOLDER RATES" in html
    assert "Estimated cost" in html

    assert "Estimated cost" not in build_without_pricing(logs)


def build_without_pricing(logs: Logs) -> str:
    result = analysis.analyze(logs.load(), filters=Filters(tz=UTC))
    return report_html.render(result, generated=GENERATED, sources=[])


def test_report_renders_with_no_data(logs: Logs) -> None:
    html = build_without_pricing(logs)
    checker = Checker()
    checker.feed(html)
    assert checker.stack == []
    assert "No dated usage." in html
    assert "No findings at the current thresholds." in html


def test_fill_days() -> None:
    busy = Totals(requests=1, input_tokens=5)
    days = report_html.fill_days([(date(2026, 3, 1), busy), (date(2026, 3, 3), busy), (None, busy)])
    assert [d for d, _ in days] == [date(2026, 3, 1), date(2026, 3, 2), date(2026, 3, 3)]
    assert days[1][1].total_tokens == 0
    assert report_html.fill_days([(None, busy)]) == []


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0, 1), (1, 1), (7, 8), (11, 20), (21, 40), (4100, 5000), (99_000, 100_000), (6.5e6, 8e6)],
)
def test_nice_ceiling(value: float, expected: float) -> None:
    assert report_html.nice_ceiling(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0, "0"), (950, "950"), (1500, "1.5k"), (2_000_000, "2M"), (3_250_000_000, "3.2B")],
)
def test_compact(value: float, expected: str) -> None:
    assert report_html.compact(value) == expected
