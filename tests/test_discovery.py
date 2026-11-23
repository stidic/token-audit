from __future__ import annotations

from pathlib import Path

from token_audit.discovery import classify, default_roots, find_transcripts, resolve_root


def touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")
    return path


def test_classify_main_transcript(tmp_path: Path) -> None:
    found = classify(tmp_path / "proj" / "session-a.jsonl", tmp_path)
    assert (found.project, found.session, found.is_subagent) == ("proj", "session-a", False)


def test_classify_subagent_transcript(tmp_path: Path) -> None:
    path = tmp_path / "proj" / "session-a" / "subagents" / "agent-1.jsonl"
    found = classify(path, tmp_path)
    assert (found.project, found.session, found.is_subagent) == ("proj", "session-a", True)


def test_classify_nested_subagent_transcript(tmp_path: Path) -> None:
    path = tmp_path / "proj" / "session-a" / "subagents" / "workflows" / "w1" / "agent-1.jsonl"
    found = classify(path, tmp_path)
    assert (found.session, found.is_subagent) == ("session-a", True)


def test_classify_flat_agent_file(tmp_path: Path) -> None:
    found = classify(tmp_path / "proj" / "agent-99.jsonl", tmp_path)
    assert (found.project, found.session, found.is_subagent) == ("proj", None, True)


def test_find_transcripts_is_sorted_and_ignores_other_files(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    touch(root / "b" / "s2.jsonl")
    touch(root / "a" / "s1.jsonl")
    touch(root / "a" / "s1" / "subagents" / "agent-1.jsonl")
    touch(root / "a" / "notes.txt")
    names = [t.path.relative_to(root).as_posix() for t in find_transcripts([root])]
    assert names == ["a/s1.jsonl", "a/s1/subagents/agent-1.jsonl", "b/s2.jsonl"]


def test_find_transcripts_accepts_config_dir_and_dedups_overlapping_roots(tmp_path: Path) -> None:
    touch(tmp_path / "projects" / "a" / "s1.jsonl")
    found = list(find_transcripts([tmp_path, tmp_path / "projects"]))
    assert len(found) == 1
    assert found[0].project == "a"


def test_resolve_root(tmp_path: Path) -> None:
    (tmp_path / "projects").mkdir()
    assert resolve_root(tmp_path) == tmp_path / "projects"
    assert resolve_root(tmp_path / "projects") == tmp_path / "projects"


def test_default_roots_prefers_env(tmp_path: Path) -> None:
    (tmp_path / "one" / "projects").mkdir(parents=True)
    (tmp_path / "two" / "projects").mkdir(parents=True)
    (tmp_path / "home" / ".claude" / "projects").mkdir(parents=True)
    env = {"CLAUDE_CONFIG_DIR": f"{tmp_path / 'one'},{tmp_path / 'two'},{tmp_path / 'gone'}"}

    roots = default_roots(env=env, home=tmp_path / "home")
    assert roots == [tmp_path / "one" / "projects", tmp_path / "two" / "projects"]


def test_default_roots_checks_both_standard_locations(tmp_path: Path) -> None:
    (tmp_path / ".claude" / "projects").mkdir(parents=True)
    (tmp_path / ".config" / "claude" / "projects").mkdir(parents=True)
    roots = default_roots(env={}, home=tmp_path)
    assert roots == [
        tmp_path / ".config" / "claude" / "projects",
        tmp_path / ".claude" / "projects",
    ]


def test_default_roots_empty_when_nothing_exists(tmp_path: Path) -> None:
    assert default_roots(env={}, home=tmp_path) == []


def test_default_roots_skips_config_dirs_without_projects(tmp_path: Path) -> None:
    (tmp_path / ".claude" / "sessions").mkdir(parents=True)
    assert default_roots(env={}, home=tmp_path) == []


def test_default_roots_env_may_point_at_the_projects_directory(tmp_path: Path) -> None:
    projects = tmp_path / "custom" / "projects"
    projects.mkdir(parents=True)
    assert default_roots(env={"CLAUDE_CONFIG_DIR": str(projects)}, home=tmp_path) == [projects]
