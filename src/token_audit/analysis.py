"""Run every aggregation once and hold the results for the renderers."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime

from token_audit import aggregate, findings
from token_audit.aggregate import SessionStats, ToolStats, Totals
from token_audit.filters import Filters
from token_audit.findings import FindingSet, Thresholds
from token_audit.models import Dataset, ParseStats
from token_audit.pricing import Pricing

SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class PricingInfo:
    source: str
    currency: str
    placeholder: bool


@dataclass(slots=True)
class Analysis:
    totals: Totals
    subagent: Totals
    by_day: list[tuple[date | None, Totals]]
    by_project: list[tuple[str, Totals]]
    by_model: list[tuple[str, Totals]]
    sessions: list[SessionStats]
    session_count: int
    tools: list[ToolStats]
    findings: FindingSet
    thresholds: Thresholds
    filters: Filters
    project_paths: dict[str, str]
    stats: ParseStats
    pricing: PricingInfo | None

    @property
    def subagent_share(self) -> float | None:
        return aggregate.ratio(self.subagent.total_tokens, self.totals.total_tokens)

    def project_label(self, project: str) -> str:
        """Working directory recorded for a project, or its directory name."""
        return self.project_paths.get(project, project)


def analyze(
    dataset: Dataset,
    *,
    filters: Filters | None = None,
    pricing: Pricing | None = None,
    pricing_source: str = "",
    thresholds: Thresholds | None = None,
    top: int = 10,
) -> Analysis:
    """Aggregate an already-filtered dataset.

    ``filters`` is recorded for display and supplies the time zone used to
    bucket days; filtering itself is done by :func:`token_audit.filters.apply`.
    """
    filters = filters or Filters()
    thresholds = thresholds or Thresholds()
    if pricing is not None:
        dataset = replace(dataset, records=pricing.apply(dataset.records))
    all_sessions = aggregate.sessions(dataset)
    return Analysis(
        totals=aggregate.total(dataset.records),
        subagent=aggregate.subagent_totals(dataset.records),
        by_day=aggregate.by_day(dataset.records, filters.tz),
        by_project=aggregate.by_project(dataset.records),
        by_model=aggregate.by_model(dataset.records),
        sessions=aggregate.top_sessions(dataset, top, by_cost=pricing is not None),
        session_count=len(all_sessions),
        tools=aggregate.tools(dataset),
        findings=findings.evaluate(dataset, thresholds),
        thresholds=thresholds,
        filters=filters,
        project_paths=dataset.project_paths,
        stats=dataset.stats,
        pricing=(
            PricingInfo(pricing_source, pricing.currency, pricing.placeholder)
            if pricing is not None
            else None
        ),
    )


# JSON output. Each function returns one section so commands can emit just
# the part they are about.


def envelope(analysis: Analysis, **sections: object) -> dict[str, object]:
    """Wrap sections with the metadata every JSON document carries."""
    filters = analysis.filters
    document: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "filters": {
            "since": filters.since.isoformat() if filters.since else None,
            "until": filters.until.isoformat() if filters.until else None,
            "project": filters.project,
            "model": filters.model,
            "days_in": "local time" if filters.tz is None else "UTC",
        },
        "pricing": (
            {
                "source": analysis.pricing.source,
                "currency": analysis.pricing.currency,
                "placeholder_rates": analysis.pricing.placeholder,
            }
            if analysis.pricing
            else None
        ),
    }
    document.update(sections)
    return document


def summary_json(analysis: Analysis) -> dict[str, object]:
    priced = analysis.pricing is not None
    return {
        "totals": analysis.totals.to_dict(with_cost=priced),
        "sessions": analysis.session_count,
        "projects": len(analysis.by_project),
        "subagent": {
            **analysis.subagent.to_dict(with_cost=priced),
            "share_of_total_tokens": analysis.subagent_share,
        },
        "parse": analysis.stats.to_dict(),
    }


def days_json(analysis: Analysis) -> list[dict[str, object]]:
    priced = analysis.pricing is not None
    return [
        {"day": day.isoformat() if day else None, **totals.to_dict(with_cost=priced)}
        for day, totals in analysis.by_day
    ]


def projects_json(analysis: Analysis) -> list[dict[str, object]]:
    priced = analysis.pricing is not None
    return [
        {
            "project": project,
            "path": analysis.project_paths.get(project),
            **totals.to_dict(with_cost=priced),
        }
        for project, totals in analysis.by_project
    ]


def models_json(analysis: Analysis) -> list[dict[str, object]]:
    priced = analysis.pricing is not None
    return [
        {"model": model, **totals.to_dict(with_cost=priced)} for model, totals in analysis.by_model
    ]


def sessions_json(analysis: Analysis) -> list[dict[str, object]]:
    priced = analysis.pricing is not None
    return [
        {
            "session": s.session,
            "project": s.project,
            "path": analysis.project_paths.get(s.project),
            "first": _iso(s.first),
            "last": _iso(s.last),
            "models": sorted(s.models),
            "peak_prompt_tokens": s.peak_prompt_tokens,
            "compactions": len(s.compactions),
            "subagent_share": s.subagent_share,
            "subagent_tokens": s.subagent.total_tokens,
            **s.totals.to_dict(with_cost=priced),
        }
        for s in analysis.sessions
    ]


def tools_json(analysis: Analysis) -> list[dict[str, object]]:
    return [
        {
            "tool": t.name,
            "calls": t.calls,
            "results": t.results,
            "error_results": t.errors,
            "result_chars": t.chars,
            "largest_result_chars": t.max_chars,
            "estimated_result_tokens": t.estimated_tokens,
            "non_text_blocks": t.non_text_blocks,
        }
        for t in analysis.tools
    ]


def findings_json(analysis: Analysis) -> dict[str, object]:
    return {
        "items": [f.to_dict() for f in analysis.findings.findings],
        "omitted": analysis.findings.omitted,
    }


def full_json(analysis: Analysis) -> dict[str, object]:
    return envelope(
        analysis,
        summary=summary_json(analysis),
        days=days_json(analysis),
        projects=projects_json(analysis),
        models=models_json(analysis),
        top_sessions=sessions_json(analysis),
        tools=tools_json(analysis),
        findings=findings_json(analysis),
    )


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None
