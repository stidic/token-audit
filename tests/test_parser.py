from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from conftest import Logs, assistant, compact_boundary, tool_result, tool_use
from token_audit import parser
from token_audit.models import UNKNOWN


def test_extracts_usage_fields(logs: Logs) -> None:
    logs.write(
        [assistant(input_tokens=11, output_tokens=22, cache_write=33, cache_read=44)],
        project="-home-dev-app",
        session="session-a",
    )
    (record,) = logs.load().records

    assert record.input_tokens == 11
    assert record.output_tokens == 22
    assert record.cache_creation_tokens == 33
    assert record.cache_read_tokens == 44
    assert record.prompt_tokens == 11 + 33 + 44
    assert record.total_tokens == 11 + 22 + 33 + 44
    assert record.model == "claude-sonnet-4-5"
    assert record.session == "session-a"
    assert record.project == "-home-dev-app"
    assert record.timestamp == datetime(2026, 3, 2, 12, 0, tzinfo=UTC)
    assert record.is_subagent is False


def test_lines_for_one_response_are_counted_once(logs: Logs) -> None:
    # One response written as three lines, one per content block.
    logs.write([assistant("msg_1", "req_1") for _ in range(3)])
    dataset = logs.load()

    assert len(dataset.records) == 1
    assert dataset.stats.usage_lines == 3
    assert dataset.stats.duplicate_usage_lines == 2


def test_duplicate_keeps_the_line_with_the_most_tokens(logs: Logs) -> None:
    # A line written mid-stream reports a partial output count.
    logs.write(
        [
            assistant("msg_1", "req_1", output_tokens=1),
            assistant("msg_1", "req_1", output_tokens=500),
            assistant("msg_1", "req_1", output_tokens=7),
        ]
    )
    (record,) = logs.load().records
    assert record.output_tokens == 500


def test_same_response_copied_into_another_session_file_is_counted_once(logs: Logs) -> None:
    # Resuming a session can copy earlier lines into a new file.
    logs.write([assistant("msg_1", "req_1")], session="session-a")
    logs.write([assistant("msg_1", "req_1"), assistant("msg_2", "req_2")], session="session-b")
    dataset = logs.load()

    assert len(dataset.records) == 2
    assert [r.session for r in dataset.records] == ["session-a", "session-b"]


def test_different_requests_are_not_merged(logs: Logs) -> None:
    logs.write([assistant("msg_1", "req_1"), assistant("msg_1", "req_2")])
    assert len(logs.load().records) == 2


def test_message_id_without_request_id_dedups_within_a_session_only(logs: Logs) -> None:
    logs.write([assistant("msg_1", None), assistant("msg_1", None)], session="session-a")
    logs.write([assistant("msg_1", None)], session="session-b")
    assert len(logs.load().records) == 2


def test_falls_back_to_line_uuid_when_ids_are_missing(logs: Logs) -> None:
    logs.write(
        [
            assistant(None, None, uuid="line-1"),
            assistant(None, None, uuid="line-1"),
            assistant(None, None, uuid="line-2"),
        ]
    )
    assert len(logs.load().records) == 2


def test_lines_with_no_ids_at_all_are_each_kept(logs: Logs) -> None:
    logs.write([assistant(None, None), assistant(None, None)])
    assert len(logs.load().records) == 2


def test_main_thread_copy_wins_over_subagent_copy(logs: Logs) -> None:
    logs.write([assistant("msg_1", "req_1")], session="session-a")
    logs.write([assistant("msg_1", "req_1", sidechain=True)], session="session-a", agent="x")
    (record,) = logs.load().records
    assert record.is_subagent is False


def test_malformed_and_non_object_lines_are_skipped_and_counted(logs: Logs) -> None:
    logs.write(
        [
            "not json at all",
            '{"type": "assistant", "message": {"usage": {"input_tokens": 5',
            "[1, 2, 3]",
            '"just a string"',
            "",
            assistant("msg_1", "req_1"),
        ]
    )
    dataset = logs.load()

    assert len(dataset.records) == 1
    assert dataset.stats.malformed_lines == 2
    assert dataset.stats.non_object_lines == 2
    assert dataset.stats.lines == 5


def test_invalid_utf8_is_a_malformed_line(logs: Logs) -> None:
    path = logs.write([assistant("msg_1", "req_1")])
    with path.open("ab") as handle:
        handle.write(b'{"type": "user", "text": "\xff\xfe"}\n')
    dataset = logs.load()

    assert len(dataset.records) == 1
    assert dataset.stats.malformed_lines == 1


def test_unknown_record_types_are_tolerated_and_counted(logs: Logs) -> None:
    logs.write(
        [
            {"type": "summary", "summary": "synthetic"},
            {"type": "file-history-snapshot", "snapshot": {}},
            {"type": "record-type-from-the-future", "message": "not a dict"},
            {"no_type_field": True},
            {"type": 42},
            assistant("msg_1", "req_1"),
        ]
    )
    dataset = logs.load()

    assert len(dataset.records) == 1
    assert dataset.stats.record_types["summary"] == 1
    assert dataset.stats.record_types["record-type-from-the-future"] == 1
    assert dataset.stats.record_types[UNKNOWN] == 2


def test_missing_and_mistyped_usage_fields_become_zero(logs: Logs) -> None:
    entry = assistant("msg_1", "req_1")
    entry["message"]["usage"] = {
        "input_tokens": "12",
        "output_tokens": None,
        "cache_creation_input_tokens": -5,
        "cache_read_input_tokens": True,
    }
    del entry["message"]["model"]
    del entry["timestamp"]
    logs.write([entry])
    (record,) = logs.load().records

    assert record.total_tokens == 0
    assert record.model == UNKNOWN
    assert record.timestamp is None


def test_usage_that_is_not_an_object_is_ignored(logs: Logs) -> None:
    entry = assistant("msg_1", "req_1")
    entry["message"]["usage"] = "none"
    logs.write([entry])
    assert logs.load().records == []


def test_synthetic_model_messages_are_not_counted(logs: Logs) -> None:
    logs.write([assistant("msg_1", "req_1", model="<synthetic>"), assistant("msg_2", "req_2")])
    dataset = logs.load()

    assert [r.message_id for r in dataset.records] == ["msg_2"]
    assert dataset.stats.synthetic_lines == 1
    assert dataset.stats.duplicate_usage_lines == 0


def test_cache_creation_split_is_read_and_can_stand_in_for_the_total(logs: Logs) -> None:
    entry = assistant("msg_1", "req_1", cache_write=0)
    entry["message"]["usage"]["cache_creation"] = {
        "ephemeral_5m_input_tokens": 100,
        "ephemeral_1h_input_tokens": 25,
    }
    logs.write([entry])
    (record,) = logs.load().records

    assert record.cache_creation_5m_tokens == 100
    assert record.cache_creation_1h_tokens == 25
    assert record.cache_creation_tokens == 125


def test_subagent_detected_from_flag_and_from_path(logs: Logs) -> None:
    logs.write(
        [assistant("msg_1", "req_1"), assistant("msg_2", "req_2", sidechain=True)],
        session="session-a",
    )
    logs.write([assistant("msg_3", "req_3")], session="session-a", agent="abc")
    records = {r.message_id: r for r in logs.load().records}

    assert records["msg_1"].is_subagent is False
    assert records["msg_2"].is_subagent is True
    assert records["msg_3"].is_subagent is True
    # The subagent file is attributed to its parent session.
    assert records["msg_3"].session == "session-a"


def test_flat_agent_file_uses_session_id_from_the_record(logs: Logs) -> None:
    path = logs.root / "-home-dev-app" / "agent-1234.jsonl"
    path.parent.mkdir(parents=True)
    line = assistant("msg_1", "req_1", sessionId="session-from-record")
    path.write_text(json.dumps(line) + "\n", encoding="utf-8")
    (record,) = logs.load().records

    assert record.is_subagent is True
    assert record.session == "session-from-record"


def test_tool_results_are_sized_and_named_from_their_tool_use(logs: Logs) -> None:
    logs.write(
        [
            assistant("msg_1", "req_1", content=[tool_use("toolu_1", "Read")]),
            assistant("msg_1", "req_1", content=[tool_use("toolu_2", "Bash")]),
            tool_result("toolu_1", "x" * 1000),
            tool_result(
                "toolu_2",
                [
                    {"type": "text", "text": "y" * 300},
                    {"type": "text", "text": "y" * 200},
                    {"type": "image", "source": {"data": "ignored"}},
                ],
                is_error=True,
            ),
            tool_result("toolu_missing", "z" * 10),
        ]
    )
    dataset = logs.load()
    results = {r.tool_use_id: r for r in dataset.tool_results}

    assert [c.name for c in dataset.tool_calls] == ["Read", "Bash"]
    assert (results["toolu_1"].tool_name, results["toolu_1"].chars) == ("Read", 1000)
    assert results["toolu_1"].model == "claude-sonnet-4-5"
    assert (results["toolu_2"].tool_name, results["toolu_2"].chars) == ("Bash", 500)
    assert results["toolu_2"].non_text_blocks == 1
    assert results["toolu_2"].is_error is True
    assert results["toolu_missing"].tool_name == UNKNOWN


def test_repeated_tool_lines_are_counted_once(logs: Logs) -> None:
    lines = [
        assistant("msg_1", "req_1", content=[tool_use("toolu_1", "Read")]),
        tool_result("toolu_1", "x" * 100),
    ]
    logs.write(lines, session="session-a")
    logs.write(lines, session="session-b")
    dataset = logs.load()

    assert len(dataset.tool_calls) == 1
    assert len(dataset.tool_results) == 1


def test_compaction_records(logs: Logs) -> None:
    logs.write(
        [
            compact_boundary(167_000, uuid="c1"),
            compact_boundary(167_000, uuid="c1"),
            compact_boundary(None, uuid="c2"),
        ]
    )
    first, second = logs.load().compactions

    assert (first.trigger, first.pre_tokens, first.session) == ("auto", 167_000, "session-a")
    assert second.pre_tokens is None


def test_project_path_comes_from_cwd(logs: Logs) -> None:
    logs.write([assistant("msg_1", "req_1", cwd="/home/dev/app")], project="-home-dev-app")
    logs.write([assistant("msg_2", "req_2")], project="-home-dev-other")
    assert logs.load().project_paths == {"-home-dev-app": "/home/dev/app"}


def test_large_file_is_streamed(logs: Logs) -> None:
    lines = [assistant(f"msg_{n}", f"req_{n}", input_tokens=1) for n in range(20_000)]
    logs.write(lines)
    dataset = logs.load()

    assert len(dataset.records) == 20_000
    assert sum(r.input_tokens for r in dataset.records) == 20_000


def test_missing_root_yields_empty_dataset(tmp_path) -> None:
    dataset = parser.load([tmp_path / "does-not-exist"])
    assert dataset.records == []
    assert dataset.stats.files == 0


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2026-03-02T12:00:00.000Z", datetime(2026, 3, 2, 12, 0, tzinfo=UTC)),
        ("2026-03-02T14:00:00+02:00", datetime(2026, 3, 2, 12, 0, tzinfo=UTC)),
        ("2026-03-02T12:00:00", datetime(2026, 3, 2, 12, 0, tzinfo=UTC)),
        (1772452800000, datetime(2026, 3, 2, 12, 0, tzinfo=UTC)),
        (1772452800, datetime(2026, 3, 2, 12, 0, tzinfo=UTC)),
        ("yesterday", None),
        ("", None),
        (None, None),
        (True, None),
        ({"nested": 1}, None),
    ],
)
def test_parse_timestamp(value: object, expected: datetime | None) -> None:
    assert parser.parse_timestamp(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [(5, 5), (0, 0), (-3, 0), (7.9, 7), (float("nan"), 0), (float("inf"), 0), ("5", 0), (None, 0)],
)
def test_token_count(value: object, expected: int) -> None:
    assert parser.token_count(value) == expected
