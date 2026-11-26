from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from groundediq.config import Settings
from groundediq.errors import (
    ConfigurationError,
    SourceScanError,
    UnsafeGitURLError,
    UnsafePathError,
)
from groundediq.ingestion.git import (
    checkout_repository,
    token_env_var,
    validate_git_url,
    validate_ref,
)
from groundediq.ingestion.paths import resolve_allowed_root, safe_join, scan_markdown
from groundediq.ingestion.sources import parse_source_configs


def _write(path: Path, content: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content)


# --- path safety ------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad", ["../etc/passwd", "a/../../b", "/etc/passwd", "..", "", "a\x00b", "..\\..\\win"]
)
def test_safe_join_rejects_traversal(tmp_path: Path, bad: str) -> None:
    with pytest.raises(UnsafePathError):
        safe_join(tmp_path, bad)


def test_safe_join_accepts_nested_relative_path(tmp_path: Path) -> None:
    assert safe_join(tmp_path, "docs/a.md") == (tmp_path / "docs" / "a.md").resolve()


def test_safe_join_rejects_symlink_escape(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "root"
    root.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(UnsafePathError):
        safe_join(root, "link/secret.md")


def test_resolve_allowed_root(tmp_path: Path, settings_factory: Callable[..., Settings]) -> None:
    allowed = tmp_path / "allowed"
    (allowed / "sub").mkdir(parents=True)
    s = settings_factory(allowed_source_roots=[str(allowed)])
    assert resolve_allowed_root(str(allowed / "sub"), s) == (allowed / "sub").resolve()
    with pytest.raises(UnsafePathError):
        resolve_allowed_root(str(tmp_path), s)
    with pytest.raises(UnsafePathError):
        resolve_allowed_root(str(allowed / ".." / "elsewhere"), s)


def test_scan_reads_markdown_and_applies_exclusions(
    tmp_path: Path, settings_factory: Callable[..., Settings]
) -> None:
    _write(tmp_path / "a.md", "# A\n")
    _write(tmp_path / "sub" / "b.markdown", "# B\n")
    _write(tmp_path / "notes.txt", "ignored")
    _write(tmp_path / "node_modules" / "pkg" / "readme.md", "# excluded\n")
    _write(tmp_path / ".git" / "x.md", "# excluded\n")
    result = scan_markdown(tmp_path, settings_factory())
    assert sorted(f.relative_path for f in result.files) == ["a.md", "sub/b.markdown"]
    assert not result.failed


def test_scan_rejects_symlinks_escaping_root(
    tmp_path: Path, settings_factory: Callable[..., Settings]
) -> None:
    root = tmp_path / "root"
    secret = tmp_path / "secret.md"
    _write(secret, "TOP SECRET")
    _write(root / "ok.md", "# ok")
    _write(root / "inner.md", "# inner")
    (root / "escape.md").symlink_to(secret)
    (root / "internal-link.md").symlink_to(root / "inner.md")
    outside_dir = tmp_path / "outside_dir"
    _write(outside_dir / "x.md", "# outside")
    (root / "dirlink").symlink_to(outside_dir, target_is_directory=True)

    result = scan_markdown(root, settings_factory())
    paths = {f.relative_path for f in result.files}
    assert paths == {"ok.md", "inner.md", "internal-link.md"}
    assert result.rejected["escape.md"] == "symlink escapes source root"
    assert "dirlink" in result.rejected
    assert all("TOP SECRET" not in f.text for f in result.files)


def test_scan_marks_binary_invalid_utf8_and_oversize_as_failed(
    tmp_path: Path, settings_factory: Callable[..., Settings]
) -> None:
    _write(tmp_path / "bin.md", b"abc\x00def")
    _write(tmp_path / "latin1.md", "caf\xe9".encode("latin-1"))
    _write(tmp_path / "big.md", "x" * 5000)
    _write(tmp_path / "bom.md", b"\xef\xbb\xbf# BOM ok")
    result = scan_markdown(tmp_path, settings_factory(max_file_bytes=2000))
    assert set(result.failed) == {"bin.md", "latin1.md", "big.md"}
    assert "UTF-8" in result.failed["latin1.md"]
    assert [f.text for f in result.files] == ["# BOM ok"]
    assert result.seen_paths == {"bin.md", "latin1.md", "big.md", "bom.md"}


def test_scan_fails_whole_source_when_limits_exceeded(
    tmp_path: Path, settings_factory: Callable[..., Settings]
) -> None:
    for i in range(5):
        _write(tmp_path / f"{i}.md", "# x\n" + "y" * 300)
    with pytest.raises(SourceScanError, match="MAX_FILES_PER_SOURCE"):
        scan_markdown(tmp_path, settings_factory(max_files_per_source=3))
    with pytest.raises(SourceScanError, match="MAX_SOURCE_BYTES"):
        scan_markdown(tmp_path, settings_factory(max_source_bytes=1000, max_file_bytes=1000))


def test_scan_missing_root_is_a_failure_not_an_empty_source(
    tmp_path: Path, settings_factory: Callable[..., Settings]
) -> None:
    with pytest.raises(SourceScanError):
        scan_markdown(tmp_path / "missing", settings_factory())
    empty = tmp_path / "empty"
    empty.mkdir()
    assert scan_markdown(empty, settings_factory()).files == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_scan_unreadable_subdirectory_fails(
    tmp_path: Path, settings_factory: Callable[..., Settings]
) -> None:
    locked = tmp_path / "locked"
    _write(locked / "a.md", "# a")
    locked.chmod(0)
    try:
        with pytest.raises(SourceScanError, match="listing failed"):
            scan_markdown(tmp_path, settings_factory())
    finally:
        locked.chmod(0o755)


# --- sources.toml validation ------------------------------------------------------------
def test_source_config_rejects_paths_outside_roots_and_absolute(
    tmp_path: Path, settings_factory: Callable[..., Settings]
) -> None:
    s = settings_factory(allowed_source_roots=["./seed_docs"])
    with pytest.raises(UnsafePathError):
        parse_source_configs({"sources": [{"name": "x", "type": "local", "path": "../"}]}, s)
    with pytest.raises(ConfigurationError, match="relative"):
        parse_source_configs({"sources": [{"name": "x", "type": "local", "path": "/etc"}]}, s)
    with pytest.raises(ConfigurationError, match="invalid source name"):
        parse_source_configs({"sources": [{"name": "Bad Name", "type": "local", "path": "x"}]}, s)
    with pytest.raises(ConfigurationError, match="type"):
        parse_source_configs({"sources": [{"name": "x", "type": "ftp"}]}, s)


# --- git URL validation -----------------------------------------------------------------
ALLOWED = "https://github.com/example/docs"


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("ssh://git@github.com/example/docs", "protocol"),
        ("git@github.com:example/docs.git", "protocol"),
        ("git://github.com/example/docs", "protocol"),
        ("ext::sh -c touch% /tmp/pwned", "malformed"),
        ("http://github.com/example/docs", "protocol"),
        ("https://user:token@github.com/example/docs", "credentials"),
        ("https://github.com/example/other", "ALLOWED_GIT_REPOSITORIES"),
        ("file:///tmp/repo", "disabled"),
        ("-uhttps://github.com/example/docs", "start with"),
        ("https://github.com/example/docs?x=1", "query"),
    ],
)
def test_git_url_validation_rejects_unsafe_urls(
    url: str, message: str, settings_factory: Callable[..., Settings]
) -> None:
    s = settings_factory(allowed_git_repositories=[ALLOWED])
    with pytest.raises(UnsafeGitURLError, match=message):
        validate_git_url(url, s)


def test_git_url_validation_accepts_allowlisted(settings_factory: Callable[..., Settings]) -> None:
    s = settings_factory(allowed_git_repositories=[ALLOWED])
    assert validate_git_url(ALLOWED + "/", s) == ALLOWED


@pytest.mark.parametrize("ref", ["main", "v1.2.3", "release/2026-10"])
def test_valid_refs(ref: str) -> None:
    assert validate_ref(ref) == ref


@pytest.mark.parametrize("ref", ["-x", "../main", "a..b", "a b", "--upload-pack=evil", "x.lock"])
def test_invalid_refs(ref: str) -> None:
    with pytest.raises(UnsafeGitURLError):
        validate_ref(ref)


def test_token_env_var_name() -> None:
    assert token_env_var("upstream-docs") == "GKB_GIT_TOKEN_UPSTREAM_DOCS"


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "origin"
    repo.mkdir()
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, env=env)

    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    _write(repo / "docs" / "guide.md", "# Guide\n\nHello from git.\n")
    _write(repo / "README.md", "# Readme\n")
    (repo / "docs" / "escape.md").symlink_to("/etc/hostname")
    hook = repo / ".githooks" / "post-checkout"
    _write(hook, "#!/bin/sh\ntouch HOOK_RAN\n")
    hook.chmod(0o755)
    git("add", "-A")
    git("commit", "-q", "-m", "init")
    return repo


def test_checkout_file_repository_safely(
    tmp_path: Path, settings_factory: Callable[..., Settings]
) -> None:
    repo = _make_repo(tmp_path)
    url = f"file://{repo}"
    s = settings_factory(allowed_git_repositories=[url], git_allow_file_urls=True)
    with checkout_repository(
        url=url, ref="main", subdirectory="docs", source_name="t", settings=s
    ) as co:
        assert len(co.revision) == 40
        result = scan_markdown(co.root, s)
        texts = {f.relative_path: f.text for f in result.files}
        assert texts["guide.md"].startswith("# Guide")
        # core.symlinks=false: the symlink is checked out as a plain file containing
        # the link target path, never followed.
        assert texts.get("escape.md", "/etc/hostname") == "/etc/hostname"
        assert not (co.root.parent / "HOOK_RAN").exists()
        checkout_dir = co.root.parent
    assert not checkout_dir.exists()  # temp checkout cleaned up


def test_checkout_rejects_unsafe_subdirectory_and_bad_ref(
    tmp_path: Path, settings_factory: Callable[..., Settings]
) -> None:
    repo = _make_repo(tmp_path)
    url = f"file://{repo}"
    s = settings_factory(allowed_git_repositories=[url], git_allow_file_urls=True)
    with (
        pytest.raises(SourceScanError, match="unsafe"),
        checkout_repository(url=url, ref=None, subdirectory="../..", source_name="t", settings=s),
    ):
        pass
    with (
        pytest.raises(SourceScanError, match="git clone failed"),
        checkout_repository(
            url=url, ref="no-such-branch", subdirectory=None, source_name="t", settings=s
        ),
    ):
        pass


def test_disabled_git_source_needs_shape_only_enabled_needs_allowlist(
    settings_factory: Callable[..., Settings],
) -> None:
    s = settings_factory(allowed_git_repositories=[])
    src = {"name": "up", "type": "git", "url": "https://github.com/example/docs"}
    cfgs = parse_source_configs({"sources": [{**src, "enabled": False}]}, s)
    assert cfgs[0].enabled is False
    with pytest.raises(UnsafeGitURLError, match="ALLOWED_GIT_REPOSITORIES"):
        parse_source_configs({"sources": [src]}, s)
    with pytest.raises(UnsafeGitURLError, match="protocol"):
        parse_source_configs({"sources": [{**src, "url": "ssh://x/y", "enabled": False}]}, s)


def test_repository_sources_toml_loads_with_default_settings(
    settings_factory: Callable[..., Settings], monkeypatch: pytest.MonkeyPatch
) -> None:
    from groundediq.ingestion.sources import load_source_configs
    from tests.conftest import REPO_ROOT

    monkeypatch.chdir(REPO_ROOT)
    s = settings_factory(allowed_source_roots=["./seed_docs", "./data/sources"])
    names = [c.name for c in load_source_configs(s)]
    assert names == ["seed-docs", "upstream-docs"]
