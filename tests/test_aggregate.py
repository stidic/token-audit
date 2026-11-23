from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from conftest import Logs, assistant, compact_boundary, tool_result, tool_use
from token_audit import aggregate
from token_audit.aggregate import Totals
from token_audit.models import UsageRecord


def record(
    *,
    session: str = "s1",
    project: str = "p1",
    model: str = "m1",
    timestamp: datetime | None = datetime(2026, 3, 2, 12, 0, tzinfo=UTC),
    tokens: tuple[int, int, int, int] = (10, 20, 30, 40),
    subagent: bool = False,
    cost: float | None = None,
) -> UsageRecord:
    """Build a record. ``tokens`` is (input, output, cache write, cache read)."""
    return UsageRecord(
        session=session,
        project=project,
        model=model,
        timestamp=timestamp,
        input_tokens=tokens[0],
        output_tokens=tokens[1],
        cache_creation_tokens=tokens[2],
        cache_read_tokens=tokens[3],
        is_subagent=subagent,
        cost=cost,
    )


def test_totals_math() -> None:
    totals = aggregate.total([record(tokens=(10, 20, 30, 40)), record(tokens=(1, 2, 3, 4))])

    assert totals.requests == 2
    assert totals.input_tokens == 11
    assert totals.output_tokens == 22
    assert totals.cache_creation_tokens == 33
    assert totals.cache_read_tokens == 44
    assert totals.prompt_tokens == 11 + 33 + 44
    assert totals.total_tokens == 110
    assert totals.cache_hit_ratio == pytest.approx(44 / 88)


def test_cache_hit_ratio_is_none_without_prompt_tokens() -> None:
    assert Totals().cache_hit_ratio is None
    assert aggregate.total([record(tokens=(0, 50, 0, 0))]).cache_hit_ratio is None


def test_cost_and_unpriced_tokens_accumulate_separately() -> None:
    totals = aggregate.total(
        [record(cost=0.25), record(cost=0.5), record(tokens=(1, 1, 1, 1), cost=None)]
    )
    assert totals.cost == pytest.approx(0.75)
    assert totals.unpriced_tokens == 4


def test_by_day_orders_days_and_puts_undated_last() -> None:
    records = [
        record(timestamp=datetime(2026, 3, 3, 9, 0, tzinfo=UTC), tokens=(1, 0, 0, 0)),
        record(timestamp=None, tokens=(5, 0, 0, 0)),
        record(timestamp=datetime(2026, 3, 2, 9, 0, tzinfo=UTC), tokens=(2, 0, 0, 0)),
        record(timestamp=datetime(2026, 3, 2, 23, 0, tzinfo=UTC), tokens=(3, 0, 0, 0)),
    ]
    days = aggregate.by_day(records, UTC)

    assert [(day, t.input_tokens) for day, t in days] == [
        (date(2026, 3, 2), 5),
        (date(2026, 3, 3), 1),
        (None, 5),
    ]


def test_by_day_uses_the_requested_time_zone() -> None:
    late = record(timestamp=datetime(2026, 3, 2, 23, 30, tzinfo=UTC))
    plus_two = timezone(timedelta(hours=2))

    assert aggregate.by_day([late], UTC)[0][0] == date(2026, 3, 2)
    assert aggregate.by_day([late], plus_two)[0][0] == date(2026, 3, 3)


def test_by_project_and_by_model_sort_largest_first() -> None:
    records = [
        record(project="small", model="a", tokens=(1, 0, 0, 0)),
        record(project="big", model="b", tokens=(100, 0, 0, 0)),
        record(project="big", model="a", tokens=(10, 0, 0, 0)),
    ]

    assert [(p, t.total_tokens) for p, t in aggregate.by_project(records)] == [
        ("big", 110),
        ("small", 1),
    ]
    assert [(m, t.total_tokens) for m, t in aggregate.by_model(records)] == [("b", 100), ("a", 11)]


def test_subagent_totals() -> None:
    records = [record(tokens=(75, 0, 0, 0)), record(tokens=(25, 0, 0, 0), subagent=True)]
    subagent = aggregate.subagent_totals(records)

    assert subagent.requests == 1
    assert aggregate.ratio(subagent.total_tokens, aggregate.total(records).total_tokens) == 0.25


def test_session_stats(logs: Logs) -> None:
    logs.write(
        [
            assistant(
                "m1",
                "r1",
                input_tokens=100,
                cache_read=900,
                cache_write=0,
                output_tokens=0,
                timestamp="2026-03-02T12:00:00Z",
            ),
            assistant(
                "m2",
                "r2",
                input_tokens=100,
                cache_read=4900,
                cache_write=0,
                output_tokens=0,
                timestamp="2026-03-02T13:00:00Z",
                model="claude-opus-4-5",
            ),
            compact_boundary(5000),
        ],
        session="s1",
    )
    logs.write(
        [
            assistant(
                "m3",
                "r3",
                input_tokens=9000,
                cache_read=0,
                cache_write=0,
                output_tokens=0,
                timestamp="2026-03-02T12:30:00Z",
            )
        ],
        session="s1",
        agent="a",
    )
    logs.write(
        [assistant("m4", "r4", input_tokens=1, cache_read=0, cache_write=0, output_tokens=0)],
        session="s2",
    )
    first, second = aggregate.sessions(logs.load())

    assert (first.session, second.session) == ("s1", "s2")
    assert first.totals.total_tokens == 15_000
    assert first.subagent.total_tokens == 9000
    assert first.main_thread.total_tokens == 6000
    assert first.subagent_share == pytest.approx(0.6)
    # The subagent's 9,000 token prompt does not count toward the main-thread peak.
    assert first.peak_prompt_tokens == 5000
    assert first.models == {"claude-sonnet-4-5", "claude-opus-4-5"}
    assert first.first == datetime(2026, 3, 2, 12, 0, tzinfo=UTC)
    assert first.last == datetime(2026, 3, 2, 13, 0, tzinfo=UTC)
    assert len(first.compactions) == 1
    assert second.compactions == []


def test_sessions_with_the_same_id_in_different_projects_stay_separate() -> None:
    from token_audit.models import Dataset

    dataset = Dataset(records=[record(project="p1"), record(project="p2")])
    assert len(aggregate.sessions(dataset)) == 2


def test_top_sessions_by_tokens_and_by_cost() -> None:
    from token_audit.models import Dataset

    dataset = Dataset(
        records=[
            record(session="many-tokens", tokens=(1000, 0, 0, 0), cost=1.0),
            record(session="high-cost", tokens=(10, 0, 0, 0), cost=9.0),
            record(session="small", tokens=(1, 0, 0, 0), cost=0.1),
        ]
    )

    by_tokens = [s.session for s in aggregate.top_sessions(dataset, 2)]
    by_cost = [s.session for s in aggregate.top_sessions(dataset, 2, by_cost=True)]
    assert by_tokens == ["many-tokens", "high-cost"]
    assert by_cost == ["high-cost", "many-tokens"]
    assert aggregate.top_sessions(dataset, 0) == []


def test_tool_stats(logs: Logs) -> None:
    logs.write(
        [
            assistant("m1", "r1", content=[tool_use("t1", "Read"), tool_use("t2", "Read")]),
            assistant("m2", "r2", content=[tool_use("t3", "Bash"), tool_use("t4", "Grep")]),
            tool_result("t1", "x" * 400),
            tool_result("t2", "x" * 1000),
            tool_result("t3", "x" * 50, is_error=True),
        ]
    )
    stats = {t.name: t for t in aggregate.tools(logs.load())}

    assert [t.name for t in aggregate.tools(logs.load())] == ["Read", "Bash", "Grep"]
    read = stats["Read"]
    assert (read.calls, read.results, read.chars, read.max_chars) == (2, 2, 1400, 1000)
    assert read.estimated_tokens == 1400 // aggregate.CHARS_PER_TOKEN
    assert (stats["Bash"].errors, stats["Bash"].chars) == (1, 50)
    assert (stats["Grep"].calls, stats["Grep"].results) == (1, 0)
