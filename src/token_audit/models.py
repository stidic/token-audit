"""Plain data types shared by the parser, aggregations, and renderers."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime

UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class UsageRecord:
    """Token usage for one API response, after deduplication."""

    session: str
    project: str
    model: str
    timestamp: datetime | None
    input_tokens: int
    output_tokens: int
    cache_creation_tokens: int
    cache_read_tokens: int
    is_subagent: bool
    message_id: str | None = None
    request_id: str | None = None
    # Split of cache_creation_tokens by cache lifetime, when the log reports it.
    cache_creation_5m_tokens: int | None = None
    cache_creation_1h_tokens: int | None = None
    # Filled in by pricing.apply(); None means no rate matched the model.
    cost: float | None = None

    @property
    def prompt_tokens(self) -> int:
        """Everything sent to the model for this request, cached or not."""
        return self.input_tokens + self.cache_creation_tokens + self.cache_read_tokens

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens


@dataclass(frozen=True, slots=True)
class ToolCall:
    """One tool_use block emitted by the model."""

    tool_use_id: str
    name: str
    session: str
    project: str
    model: str
    timestamp: datetime | None
    is_subagent: bool


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Size of one tool_result block that was sent back to the model as input.

    Only the size is kept. The result text itself is never stored.
    """

    tool_use_id: str
    tool_name: str
    session: str
    project: str
    model: str
    timestamp: datetime | None
    chars: int
    non_text_blocks: int
    is_error: bool
    is_subagent: bool


@dataclass(frozen=True, slots=True)
class Compaction:
    """A compact_boundary record: the conversation was summarized at this point."""

    session: str
    project: str
    timestamp: datetime | None
    trigger: str
    pre_tokens: int | None


@dataclass(slots=True)
class ParseStats:
    """Counters describing what the parser saw, including what it skipped."""

    files: int = 0
    unreadable_files: int = 0
    lines: int = 0
    malformed_lines: int = 0
    non_object_lines: int = 0
    usage_lines: int = 0
    duplicate_usage_lines: int = 0
    synthetic_lines: int = 0
    record_types: Counter[str] = field(default_factory=Counter)

    def to_dict(self) -> dict[str, object]:
        return {
            "files": self.files,
            "unreadable_files": self.unreadable_files,
            "lines": self.lines,
            "malformed_lines": self.malformed_lines,
            "non_object_lines": self.non_object_lines,
            "usage_lines": self.usage_lines,
            "duplicate_usage_lines": self.duplicate_usage_lines,
            "synthetic_lines": self.synthetic_lines,
            "record_types": dict(sorted(self.record_types.items())),
        }


@dataclass(slots=True)
class Dataset:
    """Everything extracted from a set of transcript files."""

    records: list[UsageRecord] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    compactions: list[Compaction] = field(default_factory=list)
    # Project directory name -> working directory recorded in its transcripts.
    project_paths: dict[str, str] = field(default_factory=dict)
    stats: ParseStats = field(default_factory=ParseStats)
