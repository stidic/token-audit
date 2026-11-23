"""Date, project, and model filters applied to a parsed :class:`Dataset`."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, tzinfo

from token_audit.models import Dataset


@dataclass(frozen=True, slots=True)
class Filters:
    """Selection criteria. ``None`` means "do not filter on this".

    ``since`` and ``until`` are inclusive calendar days in ``tz``. A ``tz`` of
    None means the machine's local time zone.
    """

    since: date | None = None
    until: date | None = None
    project: str | None = None
    model: str | None = None
    tz: tzinfo | None = None

    @property
    def active(self) -> bool:
        return any(v is not None for v in (self.since, self.until, self.project, self.model))


def day_of(timestamp: datetime | None, tz: tzinfo | None) -> date | None:
    """Calendar day of a timestamp in ``tz`` (local time when ``tz`` is None)."""
    if timestamp is None:
        return None
    return timestamp.astimezone(tz).date()


def apply(dataset: Dataset, filters: Filters) -> Dataset:
    """Return a new dataset containing only what the filters select.

    Entries without a timestamp are dropped when a date bound is set, since
    there is no way to tell which side of the bound they fall on.
    """
    if not filters.active:
        return dataset

    def in_dates(timestamp: datetime | None) -> bool:
        if filters.since is None and filters.until is None:
            return True
        day = day_of(timestamp, filters.tz)
        if day is None:
            return False
        if filters.since is not None and day < filters.since:
            return False
        return filters.until is None or day <= filters.until

    project_needle = filters.project.casefold() if filters.project else None

    def in_project(project: str) -> bool:
        if project_needle is None:
            return True
        label = dataset.project_paths.get(project, "")
        return project_needle in project.casefold() or project_needle in label.casefold()

    model_needle = filters.model.casefold() if filters.model else None

    def in_model(model: str) -> bool:
        return model_needle is None or model_needle in model.casefold()

    records = [
        r
        for r in dataset.records
        if in_dates(r.timestamp) and in_project(r.project) and in_model(r.model)
    ]
    tool_calls = [
        c
        for c in dataset.tool_calls
        if in_dates(c.timestamp) and in_project(c.project) and in_model(c.model)
    ]
    tool_results = [
        t
        for t in dataset.tool_results
        if in_dates(t.timestamp) and in_project(t.project) and in_model(t.model)
    ]
    compactions = [
        c for c in dataset.compactions if in_dates(c.timestamp) and in_project(c.project)
    ]
    if model_needle is not None:
        # A compaction has no model of its own. Keep it only if its session
        # still has usage after the model filter.
        kept_sessions = {(r.project, r.session) for r in records}
        compactions = [c for c in compactions if (c.project, c.session) in kept_sessions]

    return replace(
        dataset,
        records=records,
        tool_calls=tool_calls,
        tool_results=tool_results,
        compactions=compactions,
    )
