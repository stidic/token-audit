from __future__ import annotations

from dataclasses import replace

import pytest

from conftest import Logs, assistant, compact_boundary, tool_result, tool_use
from token_audit import findings
from token_audit.findings import (
    LARGE_TOOL_RESULT,
    LONG_CONTEXT,
    LOW_CACHE_READ,
    SUBAGENT_HEAVY,
    Finding,
    Thresholds,
)
from token_audit.models import Dataset

# Small thresholds so fixtures stay readable.
SMALL = Thresholds(
    low_cache_min_prompt_tokens=1000,
    low_cache_min_requests=2,
    low_cache_max_ratio=0.5,
    long_context_tokens=10_000,
    subagent_min_project_tokens=1000,
    subagent_min_share=0.5,
    large_result_chars=500,
    max_per_rule=10,
)


def turn(n: int, *, read: int, write: int, **kwargs: object) -> dict[str, object]:
    return assistant(
        f"m{n}",
        f"r{n}",
        input_tokens=0,
        output_tokens=0,
        cache_read=read,
        cache_write=write,
        **kwargs,
    )


def run(dataset: Dataset, rule: str, thresholds: Thresholds = SMALL) -> list[Finding]:
    return [f for f in findings.evaluate(dataset, thresholds).findings if f.rule == rule]


def test_low_cache_read_cites_its_figures(logs: Logs) -> None:
    logs.write([turn(1, read=100, write=900), turn(2, read=300, write=700)], session="cold")
    logs.write([turn(3, read=900, write=100), turn(4, read=900, write=100)], session="warm")
    (finding,) = run(logs.load(), LOW_CACHE_READ)

    assert finding.session == "cold"
    assert finding.figures == {
        "cache_hit_ratio": 0.2,
        "cache_read_tokens": 400,
        "cache_creation_tokens": 1600,
        "input_tokens": 0,
        "prompt_tokens": 2000,
        "requests": 2,
    }
    assert "20.0%" in finding.message
    assert "400 of 2,000" in finding.message


def test_low_cache_read_ignores_small_and_short_sessions(logs: Logs) -> None:
    logs.write([turn(1, read=0, write=400), turn(2, read=0, write=400)], session="too-small")
    logs.write([turn(3, read=0, write=5000)], session="one-request")
    assert run(logs.load(), LOW_CACHE_READ) == []


def test_low_cache_read_ratio_at_the_threshold_does_not_fire(logs: Logs) -> None:
    logs.write([turn(1, read=500, write=500), turn(2, read=500, write=500)])
    assert run(logs.load(), LOW_CACHE_READ) == []


def test_long_context_counts_requests_over_the_threshold(logs: Logs) -> None:
    logs.write(
        [
            turn(1, read=4000, write=1000),
            turn(2, read=9000, write=1000),
            turn(3, read=11_000, write=1000),
            compact_boundary(12_500),
            turn(4, read=0, write=3000),
        ],
        session="long",
    )
    logs.write([turn(5, read=5000, write=0)], session="short")
    (finding,) = run(logs.load(), LONG_CONTEXT)

    assert finding.session == "long"
    assert finding.figures == {
        "peak_prompt_tokens": 12_000,
        "requests_over_threshold": 2,
        "main_thread_requests": 4,
        "prompt_tokens_over_threshold": 22_000,
        "compactions": 1,
        "largest_pre_compaction_tokens": 12_500,
        "threshold_tokens": 10_000,
    }
    assert "12,000 tokens" in finding.message
    assert "2 of 4 main-thread requests" in finding.message
    assert "Compaction ran once" in finding.message


def test_long_context_reports_when_no_compaction_is_logged(logs: Logs) -> None:
    logs.write([turn(1, read=20_000, write=0)])
    (finding,) = run(logs.load(), LONG_CONTEXT)
    assert "No compaction is logged" in finding.message
    assert finding.figures["compactions"] == 0


def test_long_context_ignores_subagent_prompts(logs: Logs) -> None:
    logs.write([turn(1, read=100, write=0)], session="s1")
    logs.write([turn(2, read=50_000, write=0)], session="s1", agent="a")
    assert run(logs.load(), LONG_CONTEXT) == []


def test_long_context_fires_on_logged_pre_compaction_size_alone(logs: Logs) -> None:
    logs.write([turn(1, read=100, write=0), compact_boundary(15_000)])
    (finding,) = run(logs.load(), LONG_CONTEXT)
    assert finding.figures["largest_pre_compaction_tokens"] == 15_000
    assert finding.figures["requests_over_threshold"] == 0


def test_subagent_heavy_project(logs: Logs) -> None:
    logs.write([turn(1, read=250, write=0)], project="heavy", session="s1")
    logs.write([turn(2, read=750, write=0)], project="heavy", session="s1", agent="a")
    logs.write([turn(3, read=900, write=0)], project="light", session="s2")
    logs.write([turn(4, read=100, write=0)], project="light", session="s2", agent="b")
    (finding,) = run(logs.load(), SUBAGENT_HEAVY)

    assert finding.project == "heavy"
    assert finding.session is None
    assert finding.figures == {
        "subagent_share": 0.75,
        "subagent_tokens": 750,
        "total_tokens": 1000,
        "subagent_requests": 1,
        "requests": 2,
    }
    assert "75.0%" in finding.message


def test_subagent_heavy_ignores_small_projects(logs: Logs) -> None:
    logs.write([turn(1, read=10, write=0)], project="tiny", session="s1", agent="a")
    assert run(logs.load(), SUBAGENT_HEAVY) == []


def test_large_tool_results_are_listed_largest_first(logs: Logs) -> None:
    logs.write(
        [
            assistant("m1", "r1", content=[tool_use("t1", "Read"), tool_use("t2", "Bash")]),
            tool_result("t1", "x" * 600),
            tool_result("t2", "x" * 2000),
            tool_result("t3", "x" * 499),
        ]
    )
    first, second = run(logs.load(), LARGE_TOOL_RESULT)

    assert (first.figures["tool"], first.figures["chars"]) == ("Bash", 2000)
    assert first.figures["estimated_tokens"] == 500
    assert (second.figures["tool"], second.figures["chars"]) == ("Read", 600)
    assert "2,000 characters" in first.message


def test_findings_never_contain_tool_output_text(logs: Logs) -> None:
    logs.write(
        [
            assistant("m1", "r1", content=[tool_use("t1", "Read")]),
            tool_result("t1", "SECRETMARKER" * 100),
        ]
    )
    result = findings.evaluate(logs.load(), SMALL)
    assert result.findings
    assert all("SECRETMARKER" not in str(f.to_dict()) for f in result.findings)


def test_max_per_rule_caps_the_list_and_counts_the_rest(logs: Logs) -> None:
    logs.write([tool_result(f"t{n}", "x" * (600 + n)) for n in range(5)])
    result = findings.evaluate(logs.load(), replace(SMALL, max_per_rule=2))

    assert [f.figures["chars"] for f in result.findings] == [604, 603]
    assert result.omitted == {LARGE_TOOL_RESULT: 3}


def test_no_findings_on_empty_dataset() -> None:
    result = findings.evaluate(Dataset())
    assert result.findings == []
    assert result.omitted == {}


def test_threshold_overrides() -> None:
    changed = Thresholds().with_overrides(
        {"long_context_tokens": "5000", "low_cache_max_ratio": "0.25"}
    )
    assert changed.long_context_tokens == 5000
    assert changed.low_cache_max_ratio == 0.25
    assert changed.large_result_chars == Thresholds().large_result_chars


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"no_such_threshold": "1"}, "unknown threshold"),
        ({"long_context_tokens": "many"}, "needs a number"),
        ({"long_context_tokens": "1.5"}, "needs a number"),
        ({"low_cache_max_ratio": "-0.1"}, "cannot be negative"),
    ],
)
def test_bad_threshold_overrides_are_rejected(overrides: dict[str, str], fragment: str) -> None:
    with pytest.raises(ValueError, match=fragment):
        Thresholds().with_overrides(overrides)
