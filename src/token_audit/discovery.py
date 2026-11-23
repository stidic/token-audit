"""Locate Claude Code transcript files and read project/session names from paths.

Layout this module understands (all under a ``projects`` directory):

    <project>/<session>.jsonl                          main transcript
    <project>/<session>/subagents/agent-<id>.jsonl     subagent transcript
    <project>/agent-<id>.jsonl                         subagent transcript (older layout)
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from token_audit.models import UNKNOWN

CONFIG_DIR_ENV = "CLAUDE_CONFIG_DIR"


@dataclass(frozen=True, slots=True)
class TranscriptFile:
    path: Path
    project: str
    # Session named by the path. None when only the records can tell (older
    # flat agent-*.jsonl files), in which case the parser uses ``sessionId``.
    session: str | None
    is_subagent: bool


def default_roots(env: dict[str, str] | None = None, home: Path | None = None) -> list[Path]:
    """Return the ``projects`` directories to scan when no path is given.

    ``CLAUDE_CONFIG_DIR`` (comma-separated) wins when set. Otherwise both
    locations Claude Code has used are checked: ``~/.config/claude`` and
    ``~/.claude``. Only directories that exist are returned.
    """
    env = dict(os.environ) if env is None else env
    home = Path.home() if home is None else home
    configured = env.get(CONFIG_DIR_ENV, "").strip()
    if configured:
        candidates = [Path(part.strip()).expanduser() for part in configured.split(",") if part]
    else:
        candidates = [home / ".config" / "claude", home / ".claude"]
    roots = []
    for candidate in candidates:
        # Unlike an explicit --path, a default location only counts if it
        # really holds a projects directory. ~/.claude can exist without one.
        if (candidate / "projects").is_dir():
            roots.append(candidate / "projects")
        elif candidate.name == "projects" and candidate.is_dir():
            roots.append(candidate)
    return roots


def resolve_root(path: Path) -> Path:
    """Accept either a Claude config directory or its ``projects`` directory."""
    nested = path / "projects"
    return nested if nested.is_dir() else path


def find_transcripts(roots: Iterable[Path]) -> Iterator[TranscriptFile]:
    """Yield every ``.jsonl`` file under the given roots in a stable order."""
    seen: set[Path] = set()
    for root in roots:
        root = resolve_root(root)
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.jsonl"), key=Path.as_posix):
            if not path.is_file():
                continue
            real = path.resolve()
            if real in seen:
                continue
            seen.add(real)
            yield classify(path, root)


def classify(path: Path, root: Path) -> TranscriptFile:
    """Work out project, session, and subagent status from a file's location."""
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        parts = (path.name,)
    project = parts[0] if len(parts) > 1 else UNKNOWN
    stem = path.stem

    if "subagents" in parts[1:-1]:
        index = parts.index("subagents", 1)
        session = parts[index - 1] if index >= 2 else None
        return TranscriptFile(path, project, session, is_subagent=True)
    if stem.startswith("agent-"):
        return TranscriptFile(path, project, None, is_subagent=True)
    return TranscriptFile(path, project, stem, is_subagent=False)
