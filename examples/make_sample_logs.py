"""Generate the synthetic transcript logs in examples/sample-logs.

Everything written here is made up: ids, paths, token counts, and text. The
output imitates the shape of Claude Code transcript files closely enough to
exercise token-audit, including the awkward parts (repeated usage lines,
malformed lines, unknown record types). Output is deterministic.

    python examples/make_sample_logs.py
"""

from __future__ import annotations

import json
import random
import shutil
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

DEFAULT_ROOT = Path(__file__).parent / "sample-logs" / "projects"
TEXT = "synthetic fixture text"
TOOLS = ("Read", "Bash", "Grep", "Edit")

OPUS = "claude-opus-4-5"
SONNET = "claude-sonnet-4-5"
HAIKU = "claude-haiku-4-5"


class Writer:
    """Builds one transcript file line by line."""

    def __init__(self, rng: random.Random, session: str, cwd: str, *, sidechain: bool = False):
        self.rng = rng
        self.session = session
        self.cwd = cwd
        self.sidechain = sidechain
        self.lines: list[str] = []
        self.parent: str | None = None

    def _id(self, prefix: str = "") -> str:
        value = uuid.UUID(int=self.rng.getrandbits(128), version=4)
        return f"{prefix}{value.hex[:24]}" if prefix else str(value)

    def _base(self, kind: str, when: datetime) -> dict[str, object]:
        entry: dict[str, object] = {
            "type": kind,
            "uuid": self._id(),
            "parentUuid": self.parent,
            "sessionId": self.session,
            "timestamp": when.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "cwd": self.cwd,
            "isSidechain": self.sidechain,
            "version": "0.0.0-synthetic",
        }
        self.parent = str(entry["uuid"])
        return entry

    def raw(self, text: str) -> None:
        self.lines.append(text)

    def add(self, entry: dict[str, object]) -> None:
        self.lines.append(json.dumps(entry, separators=(",", ":")))

    def user(self, when: datetime, content: object) -> None:
        entry = self._base("user", when)
        entry["message"] = {"role": "user", "content": content}
        self.add(entry)

    def assistant(
        self, when: datetime, model: str, usage: dict[str, int], tool: str | None
    ) -> str | None:
        """Write one response the way Claude Code does: one line per content block.

        Every line repeats the same message id, request id, and usage.
        Returns the tool_use id when the response calls a tool.
        """
        message_id = self._id("msg_synthetic")
        request_id = self._id("req_synthetic")
        blocks: list[dict[str, object]] = [{"type": "text", "text": TEXT}]
        tool_id = None
        if tool:
            tool_id = self._id("toolu_synthetic")
            blocks.append({"type": "tool_use", "id": tool_id, "name": tool, "input": {}})
        for block in blocks:
            entry = self._base("assistant", when)
            entry["requestId"] = request_id
            entry["message"] = {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [block],
                "usage": {
                    "input_tokens": usage["input"],
                    "output_tokens": usage["output"],
                    "cache_creation_input_tokens": usage["write"],
                    "cache_read_input_tokens": usage["read"],
                    "cache_creation": {
                        "ephemeral_5m_input_tokens": usage["write"],
                        "ephemeral_1h_input_tokens": 0,
                    },
                    "service_tier": "standard",
                },
            }
            self.add(entry)
        return tool_id

    def tool_result(self, when: datetime, tool_id: str, chars: int) -> None:
        text = ("synthetic " * (chars // 10 + 1))[:chars]
        self.user(when, [{"type": "tool_result", "tool_use_id": tool_id, "content": text}])

    def compact(self, when: datetime, pre_tokens: int) -> None:
        entry = self._base("system", when)
        entry["subtype"] = "compact_boundary"
        entry["content"] = "Conversation compacted"
        entry["compactMetadata"] = {"trigger": "auto", "preTokens": pre_tokens}
        self.add(entry)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def conversation(
    writer: Writer,
    rng: random.Random,
    start: datetime,
    *,
    model: str,
    turns: int,
    system_tokens: int = 14_000,
    growth: tuple[int, int] = (800, 4_000),
    cached: bool = True,
    compact_at: int | None = None,
    big_result_after: int | None = None,
) -> None:
    """Write a conversation whose context grows turn by turn."""
    when = start
    context = system_tokens
    cached_prefix = 0
    pending_tool: str | None = None
    for turn in range(turns):
        when += timedelta(seconds=rng.randint(20, 240))
        if pending_tool:
            if big_result_after is not None and turn >= big_result_after:
                chars, big_result_after = 60_000, None
            else:
                chars = rng.randint(100, 1_200)
            writer.tool_result(when, pending_tool, chars)
            context += chars // 4 + rng.randint(0, 2_000)
        else:
            writer.user(when, TEXT)
            context += rng.randint(50, 400)

        if compact_at and context >= compact_at:
            writer.compact(when, context)
            context = system_tokens + 6_000
            cached_prefix = 0

        read = cached_prefix if cached else min(cached_prefix, system_tokens // 4)
        fresh = context - read
        uncached = rng.randint(3, 40)
        output = rng.randint(80, 1_800)
        usage = {"input": uncached, "write": fresh - uncached, "read": read, "output": output}
        wants_tool = turn < turns - 1 and rng.random() < 0.7
        when += timedelta(seconds=rng.randint(2, 30))
        tool = rng.choice(TOOLS) if wants_tool else None
        pending_tool = writer.assistant(when, model, usage, tool)
        cached_prefix = context
        context += output + rng.randint(*growth)


def generate(root: Path = DEFAULT_ROOT) -> list[Path]:
    """Write the sample logs under ``root`` and return the files written."""
    rng = random.Random(20260302)
    if root.exists():
        shutil.rmtree(root)

    def session_id() -> str:
        return str(uuid.UUID(int=rng.getrandbits(128), version=4))

    def at(day: int, hour: int = 12) -> datetime:
        return datetime(2026, 3, day, hour, 0, tzinfo=UTC)

    # Project 1: ordinary sessions, one of which runs long and gets compacted.
    webshop = root / "-home-dev-code-webshop"
    cwd = "/home/dev/code/webshop"
    for day, model, turns in ((2, SONNET, 18), (3, SONNET, 26), (5, OPUS, 14), (9, SONNET, 22)):
        sid = session_id()
        writer = Writer(rng, sid, cwd)
        conversation(writer, rng, at(day), model=model, turns=turns)
        writer.save(webshop / f"{sid}.jsonl")

    sid = session_id()
    writer = Writer(rng, sid, cwd)
    writer.add({"type": "summary", "summary": TEXT, "leafUuid": str(uuid.UUID(int=1))})
    writer.add({"type": "file-history-snapshot", "messageId": str(uuid.UUID(int=2))})
    conversation(
        writer,
        rng,
        at(6, 10),
        model=OPUS,
        turns=70,
        growth=(2_500, 6_000),
        compact_at=190_000,
        big_result_after=12,
    )
    # Lines a parser has to survive: a record type that does not exist, a
    # locally generated message with the synthetic model, and broken JSON.
    writer.add({"type": "future-record-type", "payload": {"nested": [1, 2, 3]}})
    synthetic = writer._base("assistant", at(6, 15))
    synthetic["message"] = {
        "id": "msg_synthetic_local",
        "model": "<synthetic>",
        "role": "assistant",
        "content": [{"type": "text", "text": TEXT}],
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }
    writer.add(synthetic)
    writer.raw("this line is not json")
    writer.raw('{"type":"assistant","message":{"usage":{"input_tokens":12')
    writer.save(webshop / f"{sid}.jsonl")

    # Project 2: most of the work happens in subagents.
    pipeline = root / "-home-dev-code-data-pipeline"
    cwd = "/home/dev/code/data-pipeline"
    for day, agents in ((4, 3), (10, 4), (12, 2)):
        sid = session_id()
        writer = Writer(rng, sid, cwd)
        conversation(writer, rng, at(day), model=SONNET, turns=8)
        writer.save(pipeline / f"{sid}.jsonl")
        for number in range(agents):
            agent = Writer(rng, sid, cwd, sidechain=True)
            conversation(
                agent,
                rng,
                at(day, 13) + timedelta(minutes=7 * number),
                model=HAIKU,
                turns=rng.randint(14, 24),
                system_tokens=9_000,
            )
            agent.save(pipeline / sid / "subagents" / f"agent-{number:02d}synthetic.jsonl")

    # Project 3: sessions where little of the prompt is served from cache.
    notes = root / "-home-dev-notes"
    cwd = "/home/dev/notes"
    for day, turns in ((7, 16), (13, 24)):
        sid = session_id()
        writer = Writer(rng, sid, cwd)
        conversation(writer, rng, at(day), model=SONNET, turns=turns, cached=False)
        writer.save(notes / f"{sid}.jsonl")

    return sorted(root.rglob("*.jsonl"))


def main() -> None:
    files = generate()
    size = sum(f.stat().st_size for f in files)
    print(f"Wrote {len(files)} files, {size:,} bytes, under {DEFAULT_ROOT}")


if __name__ == "__main__":
    main()
