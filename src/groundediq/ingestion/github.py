"""GitHub repository identity, input validation and access policy (pure functions).

Accepted URL form (after trimming and an optional trailing slash / ``.git``)::

    https://github.com/<owner>/<repo>

Everything else is rejected: other schemes (ssh, git@, file, http), other hosts or
lookalikes (``github.com.evil.com``, ``www.github.com``, punycode/IDN), ports, userinfo,
query strings, fragments and extra path segments (``/tree/main``).

Policy precedence (evaluated by the API *and* again by the worker before every fetch):

1. Neither ALLOWED_GITHUB_REPOSITORIES nor ALLOW_PUBLIC_GITHUB_SOURCES -> feature disabled.
   An empty allowlist never means "allow everything".
2. Repository in ALLOWED_GITHUB_REPOSITORIES -> allowed ("allowlist"). An operator token
   (GKB_GITHUB_TOKEN_<OWNER>__<REPO>) is used only for these repositories.
3. Else ALLOW_PUBLIC_GITHUB_SOURCES=true -> allowed only if an *anonymous* ls-remote
   succeeds ("public"). Credentials are never attached to such a source.
4. Otherwise denied.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Literal
from urllib.parse import urlsplit

from groundediq.config import Settings
from groundediq.errors import (
    ConfigurationError,
    GitHubPolicyError,
    GitHubValidationError,
    UnsafeGitURLError,
)
from groundediq.ingestion.git import validate_ref

GITHUB_HOST = "github.com"
# GitHub usernames/orgs: alphanumerics and single hyphens, no leading/trailing hyphen.
_OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$")
_REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")

AccessPolicy = Literal["allowlist", "public"]


@dataclass(frozen=True)
class GitHubRepo:
    owner: str
    repo: str

    @property
    def identity(self) -> str:
        """Case-insensitive identity used for uniqueness and the cache key."""
        return f"{GITHUB_HOST}/{self.owner.lower()}/{self.repo.lower()}"

    @property
    def url(self) -> str:
        """Normalised display/fetch URL (original casing, no .git)."""
        return f"https://{GITHUB_HOST}/{self.owner}/{self.repo}"

    @property
    def fetch_url(self) -> str:
        return f"{self.url}.git"


def parse_github_url(raw: str) -> GitHubRepo:
    if not isinstance(raw, str):
        raise GitHubValidationError("not a string")
    url = raw.strip()
    if not url or len(url) > 300 or _CONTROL_RE.search(url) or " " in url:
        raise GitHubValidationError(
            "malformed URL", public_message="The repository URL is malformed."
        )
    try:
        parts = urlsplit(url)
    except ValueError as exc:
        raise GitHubValidationError("unparseable URL") from exc
    if parts.scheme != "https":
        raise GitHubValidationError(
            f"scheme {parts.scheme!r}",
            public_message="Only https://github.com/<owner>/<repo> URLs are accepted.",
        )
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise GitHubValidationError(
            "userinfo present",
            public_message="Repository URLs must not contain credentials.",
        )
    if parts.netloc.lower() != GITHUB_HOST:  # exact host: no port, trailing dot, IDN, www.
        raise GitHubValidationError(
            f"host {parts.netloc!r}",
            public_message="Only repositories hosted on github.com are accepted.",
        )
    if parts.query or parts.fragment or url.endswith(("?", "#")):
        raise GitHubValidationError(
            "query/fragment", public_message="Query strings and fragments are not allowed."
        )
    path = parts.path
    if path.endswith("/"):
        path = path[:-1]
    segments = path.split("/")
    if len(segments) != 3 or segments[0] != "":
        raise GitHubValidationError(
            "path shape",
            public_message="Use the repository root URL: https://github.com/<owner>/<repo>",
        )
    owner, repo = segments[1], segments[2]
    if repo.endswith(".git"):
        repo = repo[: -len(".git")]
    if not _OWNER_RE.match(owner):
        raise GitHubValidationError("owner", public_message="The repository owner is invalid.")
    if not _REPO_RE.match(repo) or repo in (".", "..") or repo.endswith(".git"):
        raise GitHubValidationError("repo", public_message="The repository name is invalid.")
    return GitHubRepo(owner=owner, repo=repo)


def validate_requested_ref(ref: str | None) -> str | None:
    """Branch/tag name (validated) or a full 40-hex commit SHA; None = default branch."""
    if ref is None:
        return None
    ref = ref.strip()
    if not ref:
        return None
    if _SHA_RE.match(ref):
        return ref
    if ref.startswith(("refs/", "-")) or ref.upper() == "HEAD":
        raise GitHubValidationError(
            "ref form", code="invalid_ref", public_message="Give a branch, tag or commit SHA."
        )
    try:
        return validate_ref(ref)
    except UnsafeGitURLError as exc:
        raise GitHubValidationError(
            "invalid ref",
            code="invalid_ref",
            public_message="The ref is not a valid branch, tag or commit SHA.",
        ) from exc


def validate_subdirectory(subdirectory: str | None) -> str | None:
    if subdirectory is None:
        return None
    value = subdirectory.strip().strip("/")
    if not value:
        return None
    bad = GitHubValidationError(
        "unsafe subdirectory",
        code="unsafe_subdirectory",
        public_message="The subdirectory must be a relative path inside the repository.",
    )
    if len(value) > 512 or "\\" in value or _CONTROL_RE.search(value):
        raise bad
    pure = PurePosixPath(value)
    if pure.is_absolute() or any(p in ("", ".", "..", ".git") for p in value.split("/")):
        raise bad
    return pure.as_posix()


def _allowlist(settings: Settings) -> set[str]:
    identities: set[str] = set()
    for entry in settings.allowed_github_repositories:
        try:
            identities.add(parse_github_url(entry).identity)
        except GitHubValidationError as exc:
            raise ConfigurationError(
                f"invalid ALLOWED_GITHUB_REPOSITORIES entry {entry!r}",
                public_message="ALLOWED_GITHUB_REPOSITORIES contains an invalid entry.",
            ) from exc
    return identities


def evaluate_policy(repo: GitHubRepo, settings: Settings) -> AccessPolicy:
    """Return the policy branch that would allow ``repo``; raise if denied.

    "public" still requires the caller to prove the repository is public with an
    anonymous ls-remote before using it.
    """
    if not settings.github_ingestion_enabled:
        raise GitHubPolicyError(
            "github ingestion disabled",
            code="github_sources_disabled",
            public_message=(
                "GitHub sources are disabled. Set ALLOWED_GITHUB_REPOSITORIES or "
                "ALLOW_PUBLIC_GITHUB_SOURCES=true on the server."
            ),
        )
    if repo.identity in _allowlist(settings):
        return "allowlist"
    if settings.allow_public_github_sources:
        return "public"
    raise GitHubPolicyError("repository not in allowlist")


def token_env_var(repo: GitHubRepo) -> str:
    def clean(part: str) -> str:
        return re.sub(r"[^A-Za-z0-9]", "_", part).upper()

    return f"GKB_GITHUB_TOKEN_{clean(repo.owner)}__{clean(repo.repo)}"


def operator_token(repo: GitHubRepo, policy: AccessPolicy) -> str | None:
    """Operator-configured token, only ever for allowlisted repositories."""
    if policy != "allowlist":
        return None
    value = os.environ.get(token_env_var(repo), "").strip()
    return value or None
