"""Helpers for building synthetic transcript files.

Nothing here comes from a real conversation. Ids, paths, and text are invented.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

from token_audit import parser
from token_audit.models import Dataset

TEXT = "synthetic fixture text"


def assistant(
    message_id: str | None = "msg_1",
    request_id: str | None = "req_1",
    *,
    model: str = "claude-sonnet-4-5",
    input_tokens: int = 10,
    output_tokens: int = 20,
    cache_write: int = 30,
    cache_read: int = 40,
    timestamp: str | None = "2026-03-02T12:00:00.000Z",
    sidechain: bool = False,
    content: list[dict[str, Any]] | None = None,
    uuid: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """One assistant transcript line with usage."""
    message: dict[str, Any] = {
        "role": "assistant",
        "model": model,
        "content": content if content is not None else [{"type": "text", "text": TEXT}],
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_creation_input_tokens": cache_write,
            "cache_read_input_tokens": cache_read,
        },
    }
    if message_id is not None:
        message["id"] = message_id
    entry: dict[str, Any] = {"type": "assistant", "isSidechain": sidechain, "message": message}
    if request_id is not None:
        entry["requestId"] = request_id
    if timestamp is not None:
        entry["timestamp"] = timestamp
    if uuid is not None:
        entry["uuid"] = uuid
    entry.update(extra)
    return entry


def tool_use(tool_id: str, name: str) -> dict[str, Any]:
    return {"type": "tool_use", "id": tool_id, "name": name, "input": {}}


def tool_result(
    tool_id: str,
    content: Any,
    *,
    timestamp: str = "2026-03-02T12:01:00.000Z",
    is_error: bool = False,
) -> dict[str, Any]:
    """A user transcript line carrying one tool_result block."""
    block = {"type": "tool_result", "tool_use_id": tool_id, "content": content}
    if is_error:
        block["is_error"] = True
    return {
        "type": "user",
        "timestamp": timestamp,
        "message": {"role": "user", "content": [block]},
    }


def compact_boundary(pre_tokens: int | None, *, uuid: str = "compact-1") -> dict[str, Any]:
    metadata: dict[str, Any] = {"trigger": "auto"}
    if pre_tokens is not None:
        metadata["preTokens"] = pre_tokens
    return {
        "type": "system",
        "subtype": "compact_boundary",
        "uuid": uuid,
        "timestamp": "2026-03-02T12:30:00.000Z",
        "compactMetadata": metadata,
    }


class Logs:
    """Writes transcript files under a temporary ``projects`` directory."""

    def __init__(self, root: Path) -> None:
        self.root = root / "projects"
        self.root.mkdir()

    def write(
        self,
        lines: Iterable[dict[str, Any] | str],
        *,
        project: str = "-home-dev-app",
        session: str = "session-a",
        agent: str | None = None,
    ) -> Path:
        """Write a main transcript, or a subagent transcript when ``agent`` is given."""
        if agent is None:
            path = self.root / project / f"{session}.jsonl"
        else:
            path = self.root / project / session / "subagents" / f"agent-{agent}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        text = "\n".join(line if isinstance(line, str) else json.dumps(line) for line in lines)
        path.write_text(text + "\n", encoding="utf-8")
        return path

    def load(self) -> Dataset:
        return parser.load([self.root])


@pytest.fixture
def logs(tmp_path: Path) -> Logs:
    return Logs(tmp_path)


SAMPLE_LOGS = Path(__file__).parent.parent / "examples" / "sample-logs"
