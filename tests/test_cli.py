from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import Logs, assistant, tool_result, tool_use
from token_audit import cli, pricing


@pytest.fixture
def root(logs: Logs) -> str:
    logs.write(
        [
            assistant(
                "m1",
                "r1",
                timestamp="2026-03-01T12:00:00Z",
                cwd="/home/dev/shop",
                input_tokens=100,
                output_tokens=200,
                cache_write=300,
                cache_read=400,
            ),
            assistant(
                "m1",
                "r1",
                timestamp="2026-03-01T12:00:00Z",
                input_tokens=100,
                output_tokens=200,
                cache_write=300,
                cache_read=400,
                content=[tool_use("t1", "Read")],
            ),
            tool_result("t1", "x" * 800, timestamp="2026-03-01T12:00:30Z"),
            assistant(
                "m2",
                "r2",
                timestamp="2026-03-02T12:00:00Z",
                model="claude-opus-4-5",
                input_tokens=1,
                output_tokens=2,
                cache_write=3,
                cache_read=4,
            ),
            "not json",
        ],
        project="-home-dev-shop",
        session="session-a",
    )
    logs.write(
        [
            assistant(
                "m3",
                "r3",
                timestamp="2026-03-02T12:00:00Z",
                input_tokens=10,
                output_tokens=20,
                cache_write=30,
                cache_read=40,
            )
        ],
        project="-home-dev-shop",
        session="session-a",
        agent="x",
    )
    return str(logs.root)


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = cli.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def value(out: str, label: str) -> str:
    """Value printed next to a label in the summary block."""
    for line in out.splitlines():
        if line.startswith(label):
            return line[len(label) :].strip()
    raise AssertionError(f"{label!r} not in output")


def run_json(capsys: pytest.CaptureFixture[str], *argv: str) -> dict:
    code, out, _ = run(capsys, *argv, "--json")
    assert code == 0
    return json.loads(out)


def test_summary_text(capsys: pytest.CaptureFixture[str], root: str) -> None:
    code, out, err = run(capsys, "summary", "--path", root, "--utc")

    assert code == 0
    assert err == ""
    assert value(out, "Total tokens") == "1,110"
    assert value(out, "Requests") == "3"
    assert value(out, "Subagent share") == "9.0% (100 tokens, 1 request)"
    assert "1 malformed line" in out
    assert "cost" not in out.lower()


def test_summary_json_has_every_section(capsys: pytest.CaptureFixture[str], root: str) -> None:
    document = run_json(capsys, "summary", "--path", root, "--utc")

    assert document["schema_version"] == 1
    assert document["pricing"] is None
    assert set(document) >= {
        "summary",
        "days",
        "projects",
        "models",
        "top_sessions",
        "tools",
        "findings",
    }
    totals = document["summary"]["totals"]
    assert totals["total_tokens"] == 1110
    assert totals["cache_hit_ratio"] == pytest.approx(444 / 888)
    assert "estimated_cost" not in totals
    assert document["summary"]["subagent"]["share_of_total_tokens"] == pytest.approx(100 / 1110)
    assert document["summary"]["parse"]["malformed_lines"] == 1
    assert document["summary"]["parse"]["duplicate_usage_lines"] == 1


def test_daily_json(capsys: pytest.CaptureFixture[str], root: str) -> None:
    document = run_json(capsys, "daily", "--path", root, "--utc")
    assert [(d["day"], d["total_tokens"]) for d in document["days"]] == [
        ("2026-03-01", 1000),
        ("2026-03-02", 110),
    ]


def test_projects_models_sessions_tools_json(capsys: pytest.CaptureFixture[str], root: str) -> None:
    (project,) = run_json(capsys, "projects", "--path", root)["projects"]
    assert (project["project"], project["path"]) == ("-home-dev-shop", "/home/dev/shop")

    models = run_json(capsys, "models", "--path", root)["models"]
    assert [m["model"] for m in models] == ["claude-sonnet-4-5", "claude-opus-4-5"]

    (session,) = run_json(capsys, "sessions", "--path", root)["top_sessions"]
    assert session["session"] == "session-a"
    assert session["peak_prompt_tokens"] == 800
    assert session["subagent_tokens"] == 100

    (tool,) = run_json(capsys, "tools", "--path", root)["tools"]
    assert (tool["tool"], tool["calls"], tool["result_chars"]) == ("Read", 1, 800)
    assert tool["estimated_result_tokens"] == 200


def test_filters_from_the_command_line(capsys: pytest.CaptureFixture[str], root: str) -> None:
    def total(*argv: str) -> int:
        document = run_json(capsys, "summary", "--path", root, "--utc", *argv)
        return document["summary"]["totals"]["total_tokens"]

    assert total("--since", "2026-03-02") == 110
    assert total("--until", "2026-03-01") == 1000
    assert total("--model", "opus") == 10
    assert total("--project", "shop") == 1110
    assert total("--project", "elsewhere") == 0
    assert total("--since", "2026-03-02", "--model", "sonnet") == 100


def test_findings_with_threshold_override(capsys: pytest.CaptureFixture[str], root: str) -> None:
    code, out, _ = run(capsys, "findings", "--path", root)
    assert code == 0
    assert out.strip() == "No findings at the current thresholds."

    code, out, _ = run(capsys, "findings", "--path", root, "--threshold", "large-result-chars=500")
    assert "[large-tool-result] /home/dev/shop  session session-a" in out
    assert "A result from Read was 800 characters" in out


def test_sessions_top_limits_rows(capsys: pytest.CaptureFixture[str], root: str) -> None:
    document = run_json(capsys, "sessions", "--path", root, "--top", "0")
    assert document["top_sessions"] == []


def test_pricing_adds_cost_and_placeholder_warning(
    capsys: pytest.CaptureFixture[str], root: str, tmp_path: Path
) -> None:
    template = tmp_path / "pricing.toml"
    code, out, _ = run(capsys, "pricing-template", str(template))
    assert code == 0
    assert "placeholders, not real prices" in out
    assert template.read_text(encoding="utf-8") == pricing.TEMPLATE

    code, out, err = run(capsys, "summary", "--path", root, "--pricing", str(template))
    assert code == 0
    assert "placeholder rates" in err
    assert "COST FIGURES USE PLACEHOLDER RATES" in out
    # Every placeholder rate is 1.00 per million, so cost is tokens / 1e6.
    assert value(out, "Estimated cost") == "$0.0011"

    document = run_json(capsys, "summary", "--path", root, "--pricing", str(template))
    assert document["pricing"]["placeholder_rates"] is True
    assert document["summary"]["totals"]["estimated_cost"] == pytest.approx(0.00111)


def test_pricing_with_real_flag_and_unpriced_model(
    capsys: pytest.CaptureFixture[str], root: str, tmp_path: Path
) -> None:
    prices = tmp_path / "pricing.toml"
    prices.write_text(
        "placeholder = false\n[[models]]\n"
        'match = "claude-sonnet-*"\ninput = 10\noutput = 10\ncache_write = 10\ncache_read = 10\n',
        encoding="utf-8",
    )
    code, out, err = run(capsys, "summary", "--path", root, "--pricing", str(prices))

    assert code == 0
    assert err == ""
    assert "PLACEHOLDER" not in out
    assert value(out, "Estimated cost") == "$0.01"
    assert value(out, "Tokens with no rate") == "10"
    assert "Cost is an estimate" in out


def test_pricing_template_does_not_overwrite(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    target = tmp_path / "pricing.toml"
    target.write_text("mine", encoding="utf-8")

    code, _, err = run(capsys, "pricing-template", str(target))
    assert code == 1
    assert "already exists" in err
    assert target.read_text(encoding="utf-8") == "mine"

    code, _, _ = run(capsys, "pricing-template", str(target), "--force")
    assert code == 0
    assert target.read_text(encoding="utf-8") == pricing.TEMPLATE


def test_report_writes_html(capsys: pytest.CaptureFixture[str], root: str, tmp_path: Path) -> None:
    output = tmp_path / "report.html"
    code, out, _ = run(capsys, "report", "--path", root, "--utc", "-o", str(output))

    assert code == 0
    assert f"Wrote {output}" in out
    assert output.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")


@pytest.mark.parametrize(
    ("argv", "fragment"),
    [
        (["summary", "--path", "/no/such/dir"], "not a directory"),
        (["summary", "--since", "2026-03-05", "--until", "2026-03-01"], "--since is after"),
        (["summary", "--pricing", "/no/such/pricing.toml"], "cannot read pricing file"),
        (["findings", "--threshold", "nope=1"], "unknown threshold"),
        (["findings", "--threshold", "no-equals-sign"], "NAME=VALUE"),
    ],
)
def test_errors_exit_1_with_a_message(
    capsys: pytest.CaptureFixture[str], root: str, argv: list[str], fragment: str
) -> None:
    if "--path" not in argv:
        argv = [*argv, "--path", root]
    code, out, err = run(capsys, *argv)

    assert code == 1
    assert out == ""
    assert fragment in err
    assert "Traceback" not in err


def test_no_log_directory_found(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "missing"))
    code, _, err = run(capsys, "summary")
    assert code == 1
    assert "no Claude Code log directory found" in err


def test_default_path_comes_from_claude_config_dir(
    capsys: pytest.CaptureFixture[str], root: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(Path(root).parent))
    document = run_json(capsys, "summary")
    assert document["summary"]["totals"]["requests"] == 3


def test_invalid_date_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["summary", "--since", "March 1"])
    assert exit_info.value.code == 2
    assert "expected a date like" in capsys.readouterr().err


def test_empty_directory_reports_zeros(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    for command in ("summary", "daily", "projects", "models", "sessions", "tools", "findings"):
        code, _, err = run(capsys, command, "--path", str(tmp_path))
        assert (code, err) == (0, ""), command
