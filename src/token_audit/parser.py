"""Stream Claude Code transcript JSONL files into a :class:`Dataset`.

The transcript format is not a published, versioned schema, so every field is
treated as optional and every value as possibly the wrong type. A line that
cannot be used is counted in :class:`ParseStats` and skipped; it never stops
the run.

Fields read from each line (everything else is ignored):

    type                                   record type, counted for diagnostics
    timestamp                              ISO 8601 string
    sessionId                              fallback when the path does not name the session
    cwd                                    working directory, used as the project label
    isSidechain                            true for subagent traffic
    uuid                                   fallback dedup key
    requestId                              API request id, part of the dedup key
    message.id                             API message id, part of the dedup key
    message.model                          model name
    message.usage.input_tokens
    message.usage.output_tokens
    message.usage.cache_creation_input_tokens
    message.usage.cache_read_input_tokens
    message.usage.cache_creation.ephemeral_5m_input_tokens   optional
    message.usage.cache_creation.ephemeral_1h_input_tokens   optional
    message.content[].type == "tool_use"      id, name
    message.content[].type == "tool_result"   tool_use_id, content, is_error
    subtype == "compact_boundary"             compactMetadata.trigger, compactMetadata.preTokens
"""

from __future__ import annotations

import json
import math
from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from token_audit.discovery import TranscriptFile, find_transcripts
from token_audit.models import (
    UNKNOWN,
    Compaction,
    Dataset,
    ParseStats,
    ToolCall,
    ToolResult,
    UsageRecord,
)

# Claude Code writes this model name on messages it generates locally (for
# example API error notices). They carry no real usage.
SYNTHETIC_MODEL = "<synthetic>"

# Epoch values above this are taken to be milliseconds rather than seconds.
_EPOCH_MS_THRESHOLD = 100_000_000_000


def load(roots: Iterable[Path]) -> Dataset:
    """Parse every transcript under ``roots``."""
    collector = _Collector()
    for transcript in find_transcripts(roots):
        collector.read_file(transcript)
    return collector.finish()


def load_files(transcripts: Iterable[TranscriptFile]) -> Dataset:
    """Parse an explicit list of transcript files."""
    collector = _Collector()
    for transcript in transcripts:
        collector.read_file(transcript)
    return collector.finish()


def parse_timestamp(value: object) -> datetime | None:
    """Parse a transcript timestamp into an aware datetime, or None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        seconds = value / 1000 if abs(value) > _EPOCH_MS_THRESHOLD else value
        try:
            return datetime.fromtimestamp(seconds, tz=UTC)
        except (OverflowError, OSError, ValueError):
            return None
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def token_count(value: object) -> int:
    """Coerce a usage value to a non-negative int. Anything odd becomes 0."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(value, 0)
    if isinstance(value, float) and math.isfinite(value):
        return max(int(value), 0)
    return 0


def tool_result_size(content: object) -> tuple[int, int]:
    """Return (text characters, non-text block count) for a tool_result's content."""
    if isinstance(content, str):
        return len(content), 0
    if not isinstance(content, list):
        return 0, 0
    chars = 0
    non_text = 0
    for block in content:
        if isinstance(block, str):
            chars += len(block)
        elif isinstance(block, dict) and isinstance(block.get("text"), str):
            chars += len(block["text"])
        else:
            non_text += 1
    return chars, non_text


@dataclass(slots=True)
class _Collector:
    """Accumulates parsed lines across files and removes duplicates."""

    stats: ParseStats = field(default_factory=ParseStats)
    records: dict[Hashable, UsageRecord] = field(default_factory=dict)
    tool_calls: dict[Hashable, ToolCall] = field(default_factory=dict)
    tool_results: dict[Hashable, ToolResult] = field(default_factory=dict)
    compactions: dict[Hashable, Compaction] = field(default_factory=dict)
    project_paths: dict[str, str] = field(default_factory=dict)
    _anonymous: int = 0

    def read_file(self, transcript: TranscriptFile) -> None:
        try:
            handle = transcript.path.open("rb")
        except OSError:
            self.stats.unreadable_files += 1
            return
        self.stats.files += 1
        with handle:
            # Iterating a binary handle reads one line at a time, so memory use
            # is bounded by the longest line, not the file size.
            try:
                for raw in handle:
                    line = raw.strip()
                    if line:
                        self._read_line(line, transcript)
            except OSError:
                self.stats.unreadable_files += 1

    def finish(self) -> Dataset:
        calls = self.tool_calls
        results = []
        for result in self.tool_results.values():
            call = calls.get(result.tool_use_id)
            if call is not None:
                result = replace(result, tool_name=call.name, model=call.model)
            results.append(result)
        self.stats.duplicate_usage_lines = (
            self.stats.usage_lines - self.stats.synthetic_lines - len(self.records)
        )
        return Dataset(
            records=list(self.records.values()),
            tool_calls=list(calls.values()),
            tool_results=results,
            compactions=list(self.compactions.values()),
            project_paths=self.project_paths,
            stats=self.stats,
        )

    def _next_anonymous_key(self) -> Hashable:
        self._anonymous += 1
        return ("anonymous", self._anonymous)

    def _read_line(self, line: bytes, transcript: TranscriptFile) -> None:
        self.stats.lines += 1
        try:
            entry = json.loads(line)
        except (ValueError, RecursionError):
            # Covers invalid JSON and invalid UTF-8 (UnicodeDecodeError is a ValueError).
            self.stats.malformed_lines += 1
            return
        if not isinstance(entry, dict):
            self.stats.non_object_lines += 1
            return

        record_type = entry.get("type")
        self.stats.record_types[record_type if isinstance(record_type, str) else UNKNOWN] += 1

        cwd = entry.get("cwd")
        if isinstance(cwd, str) and cwd and not transcript.is_subagent:
            self.project_paths.setdefault(transcript.project, cwd)

        context = _LineContext(
            session=_session_for(entry, transcript),
            project=transcript.project,
            timestamp=parse_timestamp(entry.get("timestamp")),
            is_subagent=transcript.is_subagent or entry.get("isSidechain") is True,
            uuid=entry["uuid"] if isinstance(entry.get("uuid"), str) else None,
        )

        if entry.get("subtype") == "compact_boundary":
            self._read_compaction(entry, context)

        message = entry.get("message")
        if not isinstance(message, dict):
            return
        model = message.get("model")
        model = model if isinstance(model, str) and model else UNKNOWN

        if isinstance(message.get("usage"), dict):
            self._read_usage(entry, message, model, context)

        content = message.get("content")
        if isinstance(content, list):
            for index, block in enumerate(content):
                if isinstance(block, dict):
                    self._read_block(block, index, model, context)

    def _read_usage(
        self, entry: dict[str, Any], message: dict[str, Any], model: str, context: _LineContext
    ) -> None:
        self.stats.usage_lines += 1
        if model == SYNTHETIC_MODEL:
            self.stats.synthetic_lines += 1
            return
        usage = message["usage"]
        message_id = message["id"] if isinstance(message.get("id"), str) else None
        request_id = entry["requestId"] if isinstance(entry.get("requestId"), str) else None

        split = usage.get("cache_creation")
        five_minute = one_hour = None
        if isinstance(split, dict):
            five_minute = token_count(split.get("ephemeral_5m_input_tokens"))
            one_hour = token_count(split.get("ephemeral_1h_input_tokens"))
        # Some versions report only the split, so fall back to its sum.
        cache_creation = token_count(usage.get("cache_creation_input_tokens"))
        if cache_creation == 0 and five_minute is not None and one_hour is not None:
            cache_creation = five_minute + one_hour

        record = UsageRecord(
            session=context.session,
            project=context.project,
            model=model,
            timestamp=context.timestamp,
            input_tokens=token_count(usage.get("input_tokens")),
            output_tokens=token_count(usage.get("output_tokens")),
            cache_creation_tokens=cache_creation,
            cache_read_tokens=token_count(usage.get("cache_read_input_tokens")),
            is_subagent=context.is_subagent,
            message_id=message_id,
            request_id=request_id,
            cache_creation_5m_tokens=five_minute,
            cache_creation_1h_tokens=one_hour,
        )

        key = self._usage_key(record, context)
        existing = self.records.get(key)
        if existing is None or _prefer(record, existing):
            self.records[key] = record

    def _usage_key(self, record: UsageRecord, context: _LineContext) -> Hashable:
        """Identify the API response a usage line belongs to.

        Claude Code writes one line per content block of a response, and each
        line repeats the response's usage. Resumed and forked sessions also
        copy earlier lines into new files. Counting every line would multiply
        the totals, so lines are grouped by the ids the API assigned.
        """
        if record.message_id and record.request_id:
            return ("message+request", record.message_id, record.request_id)
        if record.message_id:
            # Without a request id, a gateway could reuse message ids across
            # sessions, so the session is part of the key.
            return ("message", record.session, record.message_id)
        if context.uuid:
            return ("uuid", context.uuid)
        return self._next_anonymous_key()

    def _read_block(
        self, block: dict[str, Any], index: int, model: str, context: _LineContext
    ) -> None:
        block_type = block.get("type")
        if block_type == "tool_use":
            tool_id = block.get("id")
            if not isinstance(tool_id, str) or not tool_id:
                return
            name = block.get("name")
            self.tool_calls.setdefault(
                tool_id,
                ToolCall(
                    tool_use_id=tool_id,
                    name=name if isinstance(name, str) and name else UNKNOWN,
                    session=context.session,
                    project=context.project,
                    model=model,
                    timestamp=context.timestamp,
                    is_subagent=context.is_subagent,
                ),
            )
        elif block_type == "tool_result":
            tool_id = block.get("tool_use_id")
            tool_id = tool_id if isinstance(tool_id, str) else ""
            if tool_id:
                key: Hashable = tool_id
            elif context.uuid:
                key = ("uuid", context.uuid, index)
            else:
                key = self._next_anonymous_key()
            chars, non_text = tool_result_size(block.get("content"))
            self.tool_results.setdefault(
                key,
                ToolResult(
                    tool_use_id=tool_id,
                    tool_name=UNKNOWN,
                    session=context.session,
                    project=context.project,
                    model=UNKNOWN,
                    timestamp=context.timestamp,
                    chars=chars,
                    non_text_blocks=non_text,
                    is_error=block.get("is_error") is True,
                    is_subagent=context.is_subagent,
                ),
            )

    def _read_compaction(self, entry: dict[str, Any], context: _LineContext) -> None:
        metadata = entry.get("compactMetadata")
        metadata = metadata if isinstance(metadata, dict) else {}
        trigger = metadata.get("trigger")
        pre_tokens = metadata.get("preTokens")
        key = ("uuid", context.uuid) if context.uuid else self._next_anonymous_key()
        self.compactions.setdefault(
            key,
            Compaction(
                session=context.session,
                project=context.project,
                timestamp=context.timestamp,
                trigger=trigger if isinstance(trigger, str) and trigger else UNKNOWN,
                pre_tokens=token_count(pre_tokens) if pre_tokens is not None else None,
            ),
        )


@dataclass(frozen=True, slots=True)
class _LineContext:
    session: str
    project: str
    timestamp: datetime | None
    is_subagent: bool
    uuid: str | None


def _session_for(entry: dict[str, Any], transcript: TranscriptFile) -> str:
    if transcript.session:
        return transcript.session
    session_id = entry.get("sessionId")
    if isinstance(session_id, str) and session_id:
        return session_id
    return transcript.path.stem


def _prefer(candidate: UsageRecord, existing: UsageRecord) -> bool:
    """Decide whether a duplicate line should replace the one already kept.

    A subagent transcript can contain copies of its parent's messages, so when
    two copies disagree on the subagent flag the main-thread copy is kept.
    Otherwise the line with the larger total wins, because lines written while
    a response was still streaming report a partial output count.
    """
    if candidate.is_subagent != existing.is_subagent:
        return existing.is_subagent
    return candidate.total_tokens > existing.total_tokens
