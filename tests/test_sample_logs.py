"""End-to-end checks against the synthetic logs in examples/sample-logs."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from conftest import SAMPLE_LOGS
from token_audit import cli

GENERATOR = SAMPLE_LOGS.parent / "make_sample_logs.py"


def cli_json(capsys: pytest.CaptureFixture[str], *argv: str) -> dict:
    assert cli.main([*argv, "--path", str(SAMPLE_LOGS), "--utc", "--json"]) == 0
    return json.loads(capsys.readouterr().out)


def independent_totals() -> dict[str, int]:
    """Recount the sample logs without using the package.

    Keeps one usage block per message id, which is how the generator
    writes them: every line of a response repeats identical usage.
    """
    usage_by_message: dict[str, dict[str, int]] = {}
    for path in SAMPLE_LOGS.rglob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            message = entry.get("message")
            if not isinstance(message, dict) or message.get("model") == "<synthetic>":
                continue
            if "usage" in message:
                usage_by_message[message["id"]] = message["usage"]
    totals = {"requests": len(usage_by_message)}
    for key in (
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    ):
        totals[key] = sum(usage[key] for usage in usage_by_message.values())
    return totals


def test_committed_sample_logs_match_the_generator(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("make_sample_logs", GENERATOR)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    generated = module.generate(tmp_path / "projects")
    committed = sorted((SAMPLE_LOGS / "projects").rglob("*.jsonl"))

    assert [p.relative_to(tmp_path) for p in generated] == [
        p.relative_to(SAMPLE_LOGS) for p in committed
    ]
    for new, old in zip(generated, committed, strict=True):
        assert new.read_bytes() == old.read_bytes(), old.name


def test_totals_match_an_independent_recount(capsys: pytest.CaptureFixture[str]) -> None:
    summary = cli_json(capsys, "summary")["summary"]
    expected = independent_totals()
    totals = summary["totals"]

    assert totals["requests"] == expected["requests"]
    assert totals["input_tokens"] == expected["input_tokens"]
    assert totals["output_tokens"] == expected["output_tokens"]
    assert totals["cache_creation_tokens"] == expected["cache_creation_input_tokens"]
    assert totals["cache_read_tokens"] == expected["cache_read_input_tokens"]
    assert summary["parse"]["malformed_lines"] == 2
    assert summary["parse"]["synthetic_lines"] == 1
    assert summary["parse"]["duplicate_usage_lines"] > 0
    assert summary["parse"]["record_types"]["future-record-type"] == 1


def test_every_breakdown_sums_to_the_total(capsys: pytest.CaptureFixture[str]) -> None:
    document = cli_json(capsys, "summary", "--top", "1000")
    total = document["summary"]["totals"]["total_tokens"]

    for section in ("days", "projects", "models", "top_sessions"):
        assert sum(row["total_tokens"] for row in document[section]) == total, section
    assert len(document["top_sessions"]) == document["summary"]["sessions"] == 10
    assert len(document["projects"]) == 3


def test_filters_partition_the_total(capsys: pytest.CaptureFixture[str]) -> None:
    def total(*argv: str) -> int:
        return cli_json(capsys, "summary", *argv)["summary"]["totals"]["total_tokens"]

    everything = total()
    assert total("--until", "2026-03-06") + total("--since", "2026-03-07") == everything
    assert (
        total("--model", "opus") + total("--model", "sonnet") + total("--model", "haiku")
        == everything
    )
    assert (
        total("--project", "webshop")
        + total("--project", "data-pipeline")
        + total("--project", "notes")
        == everything
    )


def test_each_rule_fires_on_the_session_built_for_it(capsys: pytest.CaptureFixture[str]) -> None:
    items = cli_json(capsys, "findings")["findings"]["items"]
    by_rule: dict[str, list[dict]] = {}
    for item in items:
        by_rule.setdefault(item["rule"], []).append(item)

    assert set(by_rule) == {
        "low-cache-read",
        "long-context",
        "subagent-heavy-project",
        "large-tool-result",
    }
    assert {f["project"] for f in by_rule["low-cache-read"]} == {"-home-dev-notes"}
    assert len(by_rule["low-cache-read"]) == 2
    (long_context,) = by_rule["long-context"]
    assert long_context["project"] == "-home-dev-code-webshop"
    assert long_context["figures"]["compactions"] >= 1
    (subagents,) = by_rule["subagent-heavy-project"]
    assert subagents["project"] == "-home-dev-code-data-pipeline"
    (large,) = by_rule["large-tool-result"]
    assert large["figures"]["chars"] == 60_000
