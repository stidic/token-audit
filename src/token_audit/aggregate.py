"""Aggregations over parsed usage records.

Definitions used throughout:

    prompt tokens   = input + cache creation + cache read
    total tokens    = prompt tokens + output
    cache hit ratio = cache read / prompt tokens
    subagent share  = total tokens of subagent requests / total tokens
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, tzinfo
from typing import TypeVar

from token_audit.filters import day_of
from token_audit.models import Compaction, Dataset, UsageRecord

# Tool results are logged as text, not token counts. This divisor turns their
# character count into a rough token estimate; it is not a tokenizer.
CHARS_PER_TOKEN = 4

K = TypeVar("K", bound=Hashable)


@dataclass(slots=True)
class Totals:
    """Running sums for a group of usage records."""

    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    cost: float = 0.0
    # Total tokens of requests whose model had no rate in the pricing file.
    unpriced_tokens: int = 0

    def add(self, record: UsageRecord) -> None:
        self.requests += 1
        self.input_tokens += record.input_tokens
        self.output_tokens += record.output_tokens
        self.cache_creation_tokens += record.cache_creation_tokens
        self.cache_read_tokens += record.cache_read_tokens
        if record.cost is None:
            self.unpriced_tokens += record.total_tokens
        else:
            self.cost += record.cost

    @property
    def prompt_tokens(self) -> int:
        return self.input_tokens + self.cache_creation_tokens + self.cache_read_tokens

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens

    @property
    def cache_hit_ratio(self) -> float | None:
        """Share of prompt tokens served from cache, or None with no prompt tokens."""
        return ratio(self.cache_read_tokens, self.prompt_tokens)

    def to_dict(self, *, with_cost: bool = False) -> dict[str, object]:
        data: dict[str, object] = {
            "requests": self.requests,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "prompt_tokens": self.prompt_tokens,
            "total_tokens": self.total_tokens,
            "cache_hit_ratio": self.cache_hit_ratio,
        }
        if with_cost:
            data["estimated_cost"] = round(self.cost, 6)
            data["unpriced_tokens"] = self.unpriced_tokens
        return data


@dataclass(slots=True)
class SessionStats:
    session: str
    project: str
    totals: Totals = field(default_factory=Totals)
    subagent: Totals = field(default_factory=Totals)
    first: datetime | None = None
    last: datetime | None = None
    # Largest prompt sent by a single main-thread request. Subagents run in
    # their own context windows, so they are tracked separately.
    peak_prompt_tokens: int = 0
    models: set[str] = field(default_factory=set)
    compactions: list[Compaction] = field(default_factory=list)

    @property
    def main_thread(self) -> Totals:
        return _subtract(self.totals, self.subagent)

    @property
    def subagent_share(self) -> float | None:
        return ratio(self.subagent.total_tokens, self.totals.total_tokens)


@dataclass(slots=True)
class ToolStats:
    name: str
    calls: int = 0
    results: int = 0
    errors: int = 0
    chars: int = 0
    max_chars: int = 0
    non_text_blocks: int = 0

    @property
    def estimated_tokens(self) -> int:
        return estimate_tokens(self.chars)


def ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def estimate_tokens(chars: int) -> int:
    return chars // CHARS_PER_TOKEN


def total(records: Iterable[UsageRecord]) -> Totals:
    totals = Totals()
    for record in records:
        totals.add(record)
    return totals


def group(records: Iterable[UsageRecord], key: Callable[[UsageRecord], K]) -> dict[K, Totals]:
    groups: dict[K, Totals] = {}
    for record in records:
        bucket = groups.get(k := key(record))
        if bucket is None:
            bucket = groups[k] = Totals()
        bucket.add(record)
    return groups


def by_day(records: Iterable[UsageRecord], tz: tzinfo | None) -> list[tuple[date | None, Totals]]:
    """Totals per calendar day, oldest first. Undated records sort last under None."""
    groups = group(records, lambda r: day_of(r.timestamp, tz))
    dated = sorted((day, t) for day, t in groups.items() if day is not None)
    undated = [(None, groups[None])] if None in groups else []
    return [*dated, *undated]


def by_project(records: Iterable[UsageRecord]) -> list[tuple[str, Totals]]:
    return _largest_first(group(records, lambda r: r.project))


def by_model(records: Iterable[UsageRecord]) -> list[tuple[str, Totals]]:
    return _largest_first(group(records, lambda r: r.model))


def subagent_totals(records: Iterable[UsageRecord]) -> Totals:
    return total(r for r in records if r.is_subagent)


def sessions(dataset: Dataset) -> list[SessionStats]:
    """Per-session statistics, largest total first."""
    stats: dict[tuple[str, str], SessionStats] = {}

    def get(project: str, session: str) -> SessionStats:
        key = (project, session)
        if key not in stats:
            stats[key] = SessionStats(session=session, project=project)
        return stats[key]

    for record in dataset.records:
        entry = get(record.project, record.session)
        entry.totals.add(record)
        entry.models.add(record.model)
        if record.is_subagent:
            entry.subagent.add(record)
        else:
            entry.peak_prompt_tokens = max(entry.peak_prompt_tokens, record.prompt_tokens)
        if record.timestamp is not None:
            if entry.first is None or record.timestamp < entry.first:
                entry.first = record.timestamp
            if entry.last is None or record.timestamp > entry.last:
                entry.last = record.timestamp

    for compaction in dataset.compactions:
        key = (compaction.project, compaction.session)
        if key in stats:
            stats[key].compactions.append(compaction)

    return sorted(stats.values(), key=lambda s: (-s.totals.total_tokens, s.project, s.session))


def top_sessions(dataset: Dataset, limit: int, *, by_cost: bool = False) -> list[SessionStats]:
    """The ``limit`` largest sessions by total tokens, or by estimated cost."""
    ranked = sessions(dataset)
    if by_cost:
        ranked.sort(key=lambda s: (-s.totals.cost, -s.totals.total_tokens, s.project, s.session))
    return ranked[: max(limit, 0)]


def tools(dataset: Dataset) -> list[ToolStats]:
    """Per-tool call counts and result sizes, largest result volume first."""
    stats: dict[str, ToolStats] = {}

    def get(name: str) -> ToolStats:
        if name not in stats:
            stats[name] = ToolStats(name=name)
        return stats[name]

    for call in dataset.tool_calls:
        get(call.name).calls += 1
    for result in dataset.tool_results:
        entry = get(result.tool_name)
        entry.results += 1
        entry.errors += result.is_error
        entry.chars += result.chars
        entry.max_chars = max(entry.max_chars, result.chars)
        entry.non_text_blocks += result.non_text_blocks
    return sorted(stats.values(), key=lambda t: (-t.chars, -t.calls, t.name))


def _largest_first(groups: dict[str, Totals]) -> list[tuple[str, Totals]]:
    return sorted(groups.items(), key=lambda item: (-item[1].total_tokens, item[0]))


def _subtract(whole: Totals, part: Totals) -> Totals:
    return Totals(
        requests=whole.requests - part.requests,
        input_tokens=whole.input_tokens - part.input_tokens,
        output_tokens=whole.output_tokens - part.output_tokens,
        cache_creation_tokens=whole.cache_creation_tokens - part.cache_creation_tokens,
        cache_read_tokens=whole.cache_read_tokens - part.cache_read_tokens,
        cost=whole.cost - part.cost,
        unpriced_tokens=whole.unpriced_tokens - part.unpriced_tokens,
    )
