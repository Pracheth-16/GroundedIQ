"""GitHub URL/ref/subdirectory validation, repository policy and network guards."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from groundediq.config import Settings
from groundediq.errors import (
    ConfigurationError,
    GitFetchBlockedError,
    GitHubAccessError,
    GitHubPolicyError,
    GitHubValidationError,
    StorageError,
)
from groundediq.ingestion import github_fetch
from groundediq.ingestion.github import (
    evaluate_policy,
    operator_token,
    parse_github_url,
    token_env_var,
    validate_requested_ref,
    validate_subdirectory,
)
from groundediq.ingestion.github_fetch import (
    FetchGuard,
    _classify_network_failure,
    is_public_ip,
    safe_tree_path,
)


# --- URL validation ---------------------------------------------------------------------
@pytest.mark.parametrize(
    ("url", "owner", "repo"),
    [
        ("https://github.com/octocat/Hello-World", "octocat", "Hello-World"),
        ("https://github.com/octocat/Hello-World.git", "octocat", "Hello-World"),
        ("https://github.com/octocat/Hello-World/", "octocat", "Hello-World"),
        ("  https://GitHub.com/a-b/c.d_e  ", "a-b", "c.d_e"),
    ],
)
def test_accepts_canonical_github_urls(url: str, owner: str, repo: str) -> None:
    parsed = parse_github_url(url)
    assert (parsed.owner, parsed.repo) == (owner, repo)
    assert parsed.url == f"https://github.com/{owner}/{repo}"
    assert parsed.identity == f"github.com/{owner.lower()}/{repo.lower()}"


@pytest.mark.parametrize(
    "url",
    [
        "git@github.com:octocat/repo.git",
        "ssh://git@github.com/octocat/repo",
        "git://github.com/octocat/repo",
        "http://github.com/octocat/repo",
        "file:///tmp/repo",
        "https://github.com.evil.com/octocat/repo",
        "https://www.github.com/octocat/repo",
        "https://xn--github-9za.com/octocat/repo",
        "https://github.com:443/octocat/repo",
        "https://github.com./octocat/repo",
        "https://user:pass@github.com/octocat/repo",
        "https://token@github.com/octocat/repo",
        "https://github.com/octocat/repo?tab=readme",
        "https://github.com/octocat/repo#readme",
        "https://github.com/octocat/repo/tree/main",
        "https://github.com/octocat",
        "https://github.com//repo",
        "https://github.com/-bad/repo",
        "https://github.com/bad-/repo",
        "https://github.com/a--b/repo",
        "https://github.com/octocat/..",
        "https://github.com/octocat/re po",
        "https://127.0.0.1/octocat/repo",
        "https://localhost/octocat/repo",
        "https://github.com/octo\ncat/repo",
        "https://github.com/octocat/re\x00po",
        "https://github.com/oct%6Fcat/repo",  # percent-encoding
        "https://github.com/octocat/repo%2F..",
        "https://g\u0456thub.com/octocat/repo",  # Cyrillic lookalike
        "https://[::1]/octocat/repo",
        "",
    ],
)
def test_rejects_unsafe_or_non_github_urls(url: str) -> None:
    with pytest.raises(GitHubValidationError):
        parse_github_url(url)


@pytest.mark.parametrize("ref", [None, "", "main", "v1.2.3", "release/2026", "a" * 40])
def test_valid_refs(ref: str | None) -> None:
    out = validate_requested_ref(ref)
    assert out == (ref or None)


@pytest.mark.parametrize(
    "ref", ["-x", "../main", "a..b", "refs/heads/main", "HEAD", "a b", "x.lock", "--upload-pack=x"]
)
def test_invalid_refs(ref: str) -> None:
    with pytest.raises(GitHubValidationError) as exc:
        validate_requested_ref(ref)
    assert exc.value.code == "invalid_ref"


@pytest.mark.parametrize(
    ("value", "expected"), [(None, None), ("", None), ("docs", "docs"), ("/docs/api/", "docs/api")]
)
def test_valid_subdirectories(value: str | None, expected: str | None) -> None:
    assert validate_subdirectory(value) == expected


@pytest.mark.parametrize(
    "value", ["../x", "a/../b", "a//b", ".git", "a/.git/b", "a\\b", "a\x00b", "./a"]
)
def test_unsafe_subdirectories(value: str) -> None:
    with pytest.raises(GitHubValidationError) as exc:
        validate_subdirectory(value)
    assert exc.value.code == "unsafe_subdirectory"


# --- policy -----------------------------------------------------------------------------
REPO = parse_github_url("https://github.com/Acme/Docs")


def test_empty_allowlist_and_no_public_flag_disables_feature(
    settings_factory: Callable[..., Settings],
) -> None:
    s = settings_factory(allowed_github_repositories=[], allow_public_github_sources=False)
    assert s.github_ingestion_enabled is False
    with pytest.raises(GitHubPolicyError) as exc:
        evaluate_policy(REPO, s)
    assert exc.value.code == "github_sources_disabled"


def test_allowlist_takes_precedence_and_is_case_insensitive(
    settings_factory: Callable[..., Settings],
) -> None:
    s = settings_factory(
        allowed_github_repositories=["https://github.com/acme/docs.git"],
        allow_public_github_sources=True,
    )
    assert evaluate_policy(REPO, s) == "allowlist"


def test_public_flag_allows_unlisted_repos_only_as_public(
    settings_factory: Callable[..., Settings],
) -> None:
    s = settings_factory(allowed_github_repositories=[], allow_public_github_sources=True)
    assert evaluate_policy(REPO, s) == "public"


def test_unlisted_repo_denied_without_public_flag(
    settings_factory: Callable[..., Settings],
) -> None:
    s = settings_factory(allowed_github_repositories=["https://github.com/other/repo"])
    with pytest.raises(GitHubPolicyError) as exc:
        evaluate_policy(REPO, s)
    assert exc.value.code == "github_repository_not_allowed"
    assert exc.value.status_code == 403


def test_invalid_allowlist_entry_is_configuration_error(
    settings_factory: Callable[..., Settings],
) -> None:
    s = settings_factory(allowed_github_repositories=["git@github.com:a/b.git"])
    with pytest.raises(ConfigurationError):
        evaluate_policy(REPO, s)


def test_operator_token_only_for_allowlisted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(token_env_var(REPO), "secret-token")
    assert token_env_var(REPO) == "GKB_GITHUB_TOKEN_ACME__DOCS"
    assert operator_token(REPO, "allowlist") == "secret-token"
    assert operator_token(REPO, "public") is None  # public access never carries credentials


# --- network guard ------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("ip", "public"),
    [
        ("140.82.112.3", True),
        ("2606:50c0:8000::153", True),
        ("127.0.0.1", False),
        ("10.1.2.3", False),
        ("172.16.0.1", False),
        ("192.168.1.1", False),
        ("169.254.169.254", False),
        ("100.64.0.1", False),
        ("0.0.0.0", False),  # noqa: S104 - an address under test, not a bind
        ("224.0.0.1", False),
        ("255.255.255.255", False),
        ("::1", False),
        ("::", False),
        ("fe80::1", False),
        ("fc00::1", False),
        ("::ffff:127.0.0.1", False),
        ("::ffff:10.0.0.1", False),
        ("2002:7f00:0001::1", False),
        ("not-an-ip", False),
    ],
)
def test_is_public_ip(ip: str, public: bool) -> None:
    assert is_public_ip(ip) is public


def _guard(settings: Settings, addresses: list[str]) -> FetchGuard:
    return FetchGuard(settings, resolver=lambda _h, _p: addresses)


def test_pinning_formats_addresses_and_rejects_any_private_answer(
    settings_factory: Callable[..., Settings],
) -> None:
    s = settings_factory()
    pin = _guard(s, ["140.82.112.3", "2606:50c0:8000::153"]).pinned_resolve()
    assert pin == "github.com:443:140.82.112.3,[2606:50c0:8000::153]"
    with pytest.raises(GitFetchBlockedError) as exc:
        _guard(s, ["140.82.112.3", "10.0.0.5"]).pinned_resolve()  # mixed answer = rebinding risk
    assert exc.value.details == {"reason": "disallowed_address"}
    with pytest.raises(GitHubAccessError):
        _guard(s, []).pinned_resolve()


def test_proxy_refused_unless_explicitly_allowed(
    settings_factory: Callable[..., Settings], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:8080")
    with pytest.raises(GitFetchBlockedError) as exc:
        FetchGuard(settings_factory()).proxy_mode()
    assert exc.value.details == {"reason": "proxy_configured"}
    assert FetchGuard(settings_factory(github_fetch_allow_proxy=True)).proxy_mode() is True


def test_old_git_fails_closed(
    settings_factory: Callable[..., Settings], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(github_fetch, "git_version", lambda git="git": (2, 34, 1))
    with pytest.raises(GitFetchBlockedError) as exc:
        FetchGuard(settings_factory()).check_git()
    assert exc.value.details == {"reason": "git_version_unsupported"}
    monkeypatch.setattr(github_fetch, "git_version", lambda git="git": (2, 37, 0))
    FetchGuard(settings_factory()).check_git()


@pytest.mark.parametrize(
    ("path", "ok"),
    [
        ("docs/a.md", True),
        ("a.md", True),
        ("../a.md", False),
        ("a/../../b.md", False),
        ("/abs.md", False),
        ("a\\b.md", False),
        (".git/config", False),
        ("x/.git/y.md", False),
        ("bad\x01name.md", False),
        ("", False),
        ("a" * 2000, False),
    ],
)
def test_safe_tree_path(path: str, ok: bool) -> None:
    assert safe_tree_path(path) is ok


@pytest.mark.parametrize(
    ("stderr", "authenticated", "error_type", "code"),
    [
        (
            "fatal: unable to access: The requested URL returned error: 301",
            False,
            GitFetchBlockedError,
            "github_fetch_blocked",
        ),
        (
            "fatal: could not read Username for 'https://github.com': terminal prompts disabled",
            False,
            GitHubAccessError,
            "repository_not_found_or_private",
        ),
        ("remote: Repository not found.", True, GitHubAccessError, "repository_access_denied"),
        ("error: No space left on device", False, StorageError, "storage_insufficient"),
        (
            "fatal: couldn't find remote ref refs/heads/x",
            False,
            GitHubAccessError,
            "git_ref_not_found",
        ),
        (
            "fatal: unable to access: Could not resolve host",
            False,
            GitHubAccessError,
            "repository_unreachable",
        ),
    ],
)
def test_classify_git_failures(
    stderr: str, authenticated: bool, error_type: type, code: str
) -> None:
    err = _classify_network_failure(stderr, authenticated=authenticated)
    assert isinstance(err, error_type)
    assert err.code == code
    assert "terminal" not in err.public_message  # never echo git stderr to clients
