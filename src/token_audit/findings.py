"""Rule-based findings. Each one states the numbers that triggered it.

Rules do not guess at causes or recommend fixes. They report a condition
that is true of the logs, with the figures and the threshold that was applied.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, fields, replace

from token_audit import aggregate
from token_audit.models import UNKNOWN, Dataset

LOW_CACHE_READ = "low-cache-read"
LONG_CONTEXT = "long-context"
SUBAGENT_HEAVY = "subagent-heavy-project"
LARGE_TOOL_RESULT = "large-tool-result"


@dataclass(frozen=True, slots=True)
class Thresholds:
    """Cutoffs for the rules. Override on the command line with --threshold."""

    # low-cache-read: sessions at least this large ...
    low_cache_min_prompt_tokens: int = 200_000
    low_cache_min_requests: int = 5
    # ... whose cache hit ratio is below this.
    low_cache_max_ratio: float = 0.5
    # long-context: a single main-thread request with a prompt this large.
    long_context_tokens: int = 150_000
    # subagent-heavy-project: projects at least this large ...
    subagent_min_project_tokens: int = 200_000
    # ... where subagents account for at least this share of total tokens.
    subagent_min_share: float = 0.5
    # large-tool-result: a single tool result with at least this much text.
    large_result_chars: int = 40_000
    # Most findings reported per rule; the rest are counted as omitted.
    max_per_rule: int = 10

    def with_overrides(self, overrides: dict[str, str]) -> Thresholds:
        """Return a copy with ``name -> text value`` overrides applied."""
        types = {f.name: f.type for f in fields(self)}
        changes: dict[str, int | float] = {}
        for name, text in overrides.items():
            if name not in types:
                known = ", ".join(sorted(types))
                raise ValueError(f"unknown threshold {name!r}; known thresholds: {known}")
            try:
                value = float(text) if types[name] == "float" else int(text)
            except ValueError:
                raise ValueError(f"threshold {name} needs a number, got {text!r}") from None
            if value < 0:
                raise ValueError(f"threshold {name} cannot be negative")
            changes[name] = value
        return replace(self, **changes)


@dataclass(frozen=True, slots=True)
class Finding:
    rule: str
    project: str
    # Session id for session-level rules, None for project-level ones.
    session: str | None
    message: str
    figures: dict[str, int | float | str | None]

    def to_dict(self) -> dict[str, object]:
        return {
            "rule": self.rule,
            "project": self.project,
            "session": self.session,
            "message": self.message,
            "figures": self.figures,
        }


@dataclass(slots=True)
class FindingSet:
    findings: list[Finding] = field(default_factory=list)
    # Rule name -> number of matches beyond max_per_rule that were not listed.
    omitted: dict[str, int] = field(default_factory=dict)


def evaluate(dataset: Dataset, thresholds: Thresholds | None = None) -> FindingSet:
    """Run every rule and return the findings, largest first within each rule."""
    thresholds = thresholds or Thresholds()
    session_stats = aggregate.sessions(dataset)
    result = FindingSet()
    for rule, matches in (
        (LOW_CACHE_READ, _low_cache_read(session_stats, thresholds)),
        (LONG_CONTEXT, _long_context(dataset, session_stats, thresholds)),
        (SUBAGENT_HEAVY, _subagent_heavy(dataset, thresholds)),
        (LARGE_TOOL_RESULT, _large_tool_results(dataset, thresholds)),
    ):
        limit = thresholds.max_per_rule
        result.findings.extend(matches[:limit])
        if len(matches) > limit:
            result.omitted[rule] = len(matches) - limit
    return result


def _low_cache_read(
    session_stats: list[aggregate.SessionStats], thresholds: Thresholds
) -> list[Finding]:
    matches = []
    for stats in session_stats:
        totals = stats.totals
        hit_ratio = totals.cache_hit_ratio
        if (
            hit_ratio is None
            or totals.prompt_tokens < thresholds.low_cache_min_prompt_tokens
            or totals.requests < thresholds.low_cache_min_requests
            or hit_ratio >= thresholds.low_cache_max_ratio
        ):
            continue
        message = (
            f"Cache reads were {_pct(hit_ratio)} of prompt tokens "
            f"({totals.cache_read_tokens:,} of {totals.prompt_tokens:,}) "
            f"across {totals.requests:,} requests; "
            f"{totals.cache_creation_tokens:,} tokens were written to cache and "
            f"{totals.input_tokens:,} were sent uncached. "
            f"Rule: ratio below {_pct(thresholds.low_cache_max_ratio)}."
        )
        figures = {
            "cache_hit_ratio": round(hit_ratio, 4),
            "cache_read_tokens": totals.cache_read_tokens,
            "cache_creation_tokens": totals.cache_creation_tokens,
            "input_tokens": totals.input_tokens,
            "prompt_tokens": totals.prompt_tokens,
            "requests": totals.requests,
        }
        matches.append(Finding(LOW_CACHE_READ, stats.project, stats.session, message, figures))
    # Largest amount of uncached prompt first.
    matches.sort(key=lambda f: -(_int(f, "prompt_tokens") - _int(f, "cache_read_tokens")))
    return matches


def _long_context(
    dataset: Dataset, session_stats: list[aggregate.SessionStats], thresholds: Thresholds
) -> list[Finding]:
    limit = thresholds.long_context_tokens
    over_count: dict[tuple[str, str], int] = defaultdict(int)
    over_tokens: dict[tuple[str, str], int] = defaultdict(int)
    main_requests: dict[tuple[str, str], int] = defaultdict(int)
    for record in dataset.records:
        if record.is_subagent:
            continue
        key = (record.project, record.session)
        main_requests[key] += 1
        if record.prompt_tokens >= limit:
            over_count[key] += 1
            over_tokens[key] += record.prompt_tokens

    matches = []
    for stats in session_stats:
        key = (stats.project, stats.session)
        logged_sizes = [c.pre_tokens for c in stats.compactions if c.pre_tokens is not None]
        largest_logged = max(logged_sizes, default=None)
        if stats.peak_prompt_tokens < limit and (largest_logged or 0) < limit:
            continue
        compactions = len(stats.compactions)
        if compactions == 0:
            compaction_text = "No compaction is logged for the session."
        else:
            times = "once" if compactions == 1 else f"{compactions:,} times"
            compaction_text = f"Compaction ran {times}"
            if largest_logged is not None:
                compaction_text += f"; the largest logged size before one was {largest_logged:,}"
            compaction_text += "."
        message = (
            f"The largest single main-thread prompt was {stats.peak_prompt_tokens:,} tokens. "
            f"{over_count[key]:,} of {main_requests[key]:,} main-thread requests had a prompt of "
            f"{limit:,} tokens or more, {over_tokens[key]:,} prompt tokens in total. "
            f"{compaction_text}"
        )
        figures = {
            "peak_prompt_tokens": stats.peak_prompt_tokens,
            "requests_over_threshold": over_count[key],
            "main_thread_requests": main_requests[key],
            "prompt_tokens_over_threshold": over_tokens[key],
            "compactions": compactions,
            "largest_pre_compaction_tokens": largest_logged,
            "threshold_tokens": limit,
        }
        matches.append(Finding(LONG_CONTEXT, stats.project, stats.session, message, figures))
    matches.sort(key=lambda f: -_int(f, "prompt_tokens_over_threshold"))
    return matches


def _subagent_heavy(dataset: Dataset, thresholds: Thresholds) -> list[Finding]:
    matches = []
    subagent_by_project = aggregate.group(
        (r for r in dataset.records if r.is_subagent), lambda r: r.project
    )
    for project, totals in aggregate.by_project(dataset.records):
        subagent = subagent_by_project.get(project)
        if subagent is None or totals.total_tokens < thresholds.subagent_min_project_tokens:
            continue
        share = subagent.total_tokens / totals.total_tokens
        if share < thresholds.subagent_min_share:
            continue
        message = (
            f"Subagents account for {_pct(share)} of the project's tokens "
            f"({subagent.total_tokens:,} of {totals.total_tokens:,}) "
            f"and {subagent.requests:,} of its {totals.requests:,} requests. "
            f"Rule: share of {_pct(thresholds.subagent_min_share)} or more."
        )
        figures = {
            "subagent_share": round(share, 4),
            "subagent_tokens": subagent.total_tokens,
            "total_tokens": totals.total_tokens,
            "subagent_requests": subagent.requests,
            "requests": totals.requests,
        }
        matches.append(Finding(SUBAGENT_HEAVY, project, None, message, figures))
    matches.sort(key=lambda f: -_int(f, "subagent_tokens"))
    return matches


def _large_tool_results(dataset: Dataset, thresholds: Thresholds) -> list[Finding]:
    large = [r for r in dataset.tool_results if r.chars >= thresholds.large_result_chars]
    large.sort(key=lambda r: (-r.chars, r.project, r.session, r.tool_use_id))
    matches = []
    for result in large:
        tool = result.tool_name if result.tool_name != UNKNOWN else "an unidentified tool"
        estimate = aggregate.estimate_tokens(result.chars)
        message = (
            f"A result from {tool} was {result.chars:,} characters, "
            f"roughly {estimate:,} tokens at {aggregate.CHARS_PER_TOKEN} characters per token. "
            f"Rule: {thresholds.large_result_chars:,} characters or more."
        )
        figures = {
            "tool": result.tool_name,
            "chars": result.chars,
            "estimated_tokens": estimate,
            "timestamp": result.timestamp.isoformat() if result.timestamp else None,
        }
        matches.append(Finding(LARGE_TOOL_RESULT, result.project, result.session, message, figures))
    return matches


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _int(finding: Finding, key: str) -> int:
    value = finding.figures.get(key)
    return value if isinstance(value, int) else 0
