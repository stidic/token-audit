from __future__ import annotations

from datetime import UTC, date, timedelta, timezone

from conftest import Logs, assistant, compact_boundary, tool_result, tool_use
from token_audit import filters
from token_audit.filters import Filters
from token_audit.models import Dataset


def build(logs: Logs) -> Dataset:
    logs.write(
        [
            assistant("m1", "r1", timestamp="2026-03-01T10:00:00Z", cwd="/home/dev/Shop"),
            assistant(
                "m2",
                "r2",
                timestamp="2026-03-02T10:00:00Z",
                model="claude-opus-4-5",
                content=[tool_use("t1", "Read")],
            ),
            tool_result("t1", "x" * 10, timestamp="2026-03-02T10:01:00Z"),
            compact_boundary(1000),
        ],
        project="-home-dev-shop",
        session="s1",
    )
    logs.write(
        [
            assistant("m3", "r3", timestamp="2026-03-03T23:30:00Z"),
            assistant("m4", "r4", timestamp=None),
        ],
        project="-home-dev-blog",
        session="s2",
    )
    return logs.load()


def ids(dataset: Dataset) -> list[str]:
    return sorted(r.message_id or "" for r in dataset.records)


def test_no_filters_returns_the_same_dataset(logs: Logs) -> None:
    dataset = build(logs)
    assert filters.apply(dataset, Filters()) is dataset


def test_date_bounds_are_inclusive(logs: Logs) -> None:
    dataset = build(logs)
    since = filters.apply(dataset, Filters(since=date(2026, 3, 2), tz=UTC))
    until = filters.apply(dataset, Filters(until=date(2026, 3, 2), tz=UTC))
    both = filters.apply(dataset, Filters(since=date(2026, 3, 2), until=date(2026, 3, 2), tz=UTC))

    assert ids(since) == ["m2", "m3"]
    assert ids(until) == ["m1", "m2"]
    assert ids(both) == ["m2"]


def test_date_filter_drops_undated_records(logs: Logs) -> None:
    dataset = build(logs)
    assert "m4" in ids(dataset)
    assert "m4" not in ids(filters.apply(dataset, Filters(since=date(2000, 1, 1), tz=UTC)))


def test_date_filter_respects_time_zone(logs: Logs) -> None:
    dataset = build(logs)
    # 23:30 UTC on the 3rd is already the 4th at UTC+2.
    plus_two = timezone(timedelta(hours=2))
    assert ids(filters.apply(dataset, Filters(since=date(2026, 3, 4), tz=UTC))) == []
    assert ids(filters.apply(dataset, Filters(since=date(2026, 3, 4), tz=plus_two))) == ["m3"]


def test_project_filter_matches_directory_name_or_path_ignoring_case(logs: Logs) -> None:
    dataset = build(logs)
    assert ids(filters.apply(dataset, Filters(project="BLOG"))) == ["m3", "m4"]
    # "/home/dev/Shop" only appears in the recorded working directory.
    assert ids(filters.apply(dataset, Filters(project="dev/shop"))) == ["m1", "m2"]
    assert ids(filters.apply(dataset, Filters(project="nothing"))) == []


def test_model_filter(logs: Logs) -> None:
    dataset = build(logs)
    assert ids(filters.apply(dataset, Filters(model="OPUS"))) == ["m2"]
    assert ids(filters.apply(dataset, Filters(model="sonnet"))) == ["m1", "m3", "m4"]


def test_filters_apply_to_tools_and_compactions(logs: Logs) -> None:
    dataset = build(logs)

    opus = filters.apply(dataset, Filters(model="opus"))
    assert len(opus.tool_calls) == 1
    assert len(opus.tool_results) == 1
    assert len(opus.compactions) == 1

    blog = filters.apply(dataset, Filters(project="blog"))
    assert (blog.tool_calls, blog.tool_results, blog.compactions) == ([], [], [])

    early = filters.apply(dataset, Filters(until=date(2026, 3, 1), tz=UTC))
    assert (early.tool_calls, early.tool_results, early.compactions) == ([], [], [])


def test_model_filter_drops_compactions_of_sessions_with_no_remaining_usage(logs: Logs) -> None:
    dataset = build(logs)
    assert filters.apply(dataset, Filters(model="haiku")).compactions == []


def test_filters_combine(logs: Logs) -> None:
    dataset = build(logs)
    selected = filters.apply(
        dataset, Filters(since=date(2026, 3, 2), project="shop", model="opus", tz=UTC)
    )
    assert ids(selected) == ["m2"]
