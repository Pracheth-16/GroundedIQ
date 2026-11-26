"""Controlled Git checkout for approved repositories.

Trust model: repository *URLs* must be explicitly allow-listed by the operator
(``ALLOWED_GIT_REPOSITORIES``). Repository *contents* are treated as untrusted data: we
only read Markdown files from the checkout, never execute anything from it, never
initialise submodules, disable hooks, and check symlinks out as plain files.

Strategy: a fresh shallow (``--depth 1``) single-branch clone into a temporary
directory per indexing run. This costs some bandwidth on each run but avoids keeping a
long-lived, mutable working tree around and guarantees no state leaks between runs.
"""

from __future__ import annotations

import base64
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from groundediq.config import Settings
from groundediq.errors import SourceScanError, UnsafeGitURLError, UnsafePathError
from groundediq.ingestion.paths import safe_join
from groundediq.logging_setup import get_logger, redact_text

log = get_logger(__name__)

_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,199}$")
_HOST_RE = re.compile(r"^[A-Za-z0-9.-]+(:\d{1,5})?$")


def normalize_repo_url(url: str) -> str:
    return url.strip().rstrip("/")


def validate_git_url_shape(url: str, settings: Settings) -> str:
    """Protocol and syntax checks only (no allow-list). Returns the normalised URL."""
    url = normalize_repo_url(url)
    if not url or any(ch.isspace() for ch in url) or "\x00" in url:
        raise UnsafeGitURLError("malformed repository URL")
    if url.startswith("-"):
        raise UnsafeGitURLError("repository URL may not start with '-'")
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme == "https":
        if parts.username or parts.password or "@" in parts.netloc:
            raise UnsafeGitURLError("credentials must not be embedded in repository URLs")
        if not parts.hostname or not _HOST_RE.match(parts.netloc):
            raise UnsafeGitURLError("invalid repository host")
        if parts.query or parts.fragment:
            raise UnsafeGitURLError("query strings and fragments are not allowed")
    elif scheme == "file":
        if not settings.git_allow_file_urls:
            raise UnsafeGitURLError("file:// repositories are disabled (GIT_ALLOW_FILE_URLS)")
    else:
        # Rejects ssh://, git://, ext::, fd::, http:// and scp-style user@host:path.
        raise UnsafeGitURLError(f"unsupported repository protocol: {scheme or 'none'}")
    return url


def validate_git_url(url: str, settings: Settings) -> str:
    """Full validation: protocol/syntax rules plus the operator allow-list."""
    url = validate_git_url_shape(url, settings)
    allowed = {normalize_repo_url(u) for u in settings.allowed_git_repositories}
    if url not in allowed:
        raise UnsafeGitURLError("repository URL is not in ALLOWED_GIT_REPOSITORIES")
    return url


def validate_ref(ref: str) -> str:
    if not _REF_RE.match(ref) or ".." in ref or ref.endswith((".lock", "/")) or "//" in ref:
        raise UnsafeGitURLError(f"invalid git ref: {ref!r}")
    return ref


def _git_env(token: str | None) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": tempfile.gettempdir(),
        "LANG": "C",
        "GIT_TERMINAL_PROMPT": "0",  # never block on an interactive credential prompt
        "GIT_CONFIG_NOSYSTEM": "1",  # ignore system-wide config
        "GIT_CONFIG_GLOBAL": os.devnull,  # ignore the user's ~/.gitconfig
        "GIT_ASKPASS": "",
        "SSH_ASKPASS": "",
        "GIT_LFS_SKIP_SMUDGE": "1",
    }
    # Honour the system CA bundle / proxy settings if present (never disable TLS checks).
    for key in ("SSL_CERT_FILE", "GIT_SSL_CAINFO", "HTTPS_PROXY", "https_proxy", "NO_PROXY"):
        if key in os.environ:
            env[key] = os.environ[key]
    if token:
        # Pass the credential through config *environment* (not argv, which is visible
        # in process listings, and not the URL, which ends up in logs).
        basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        env["GIT_CONFIG_COUNT"] = "1"
        env["GIT_CONFIG_KEY_0"] = "http.extraHeader"
        env["GIT_CONFIG_VALUE_0"] = f"Authorization: Basic {basic}"
    return env


_SAFE_CONFIG = (
    "-c",
    "protocol.allow=never",
    "-c",
    "protocol.https.allow=always",
    "-c",
    "core.symlinks=false",
    "-c",
    f"core.hooksPath={os.devnull}",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "submodule.recurse=false",
    "-c",
    "http.followRedirects=false",
)


def _run_git(
    args: list[str], *, cwd: Path | None, settings: Settings, token: str | None, allow_file: bool
) -> str:
    config = list(_SAFE_CONFIG)
    if allow_file:
        config += ["-c", "protocol.file.allow=always"]
    cmd = ["git", *config, *args]
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=_git_env(token),
            capture_output=True,
            text=True,
            timeout=settings.git_timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise SourceScanError("git operation timed out") from exc
    except FileNotFoundError as exc:
        raise SourceScanError("git executable not found") from exc
    if proc.returncode != 0:
        detail = redact_text(proc.stderr.strip())[-500:]
        log.warning("git_failed", args=args[:1], detail=detail)
        raise SourceScanError(f"git {args[0]} failed")
    return proc.stdout.strip()


def _directory_size(path: Path, limit: int) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(dirpath) / name).lstat().st_size
            except OSError:
                continue
            if total > limit:
                return total
    return total


@dataclass(frozen=True)
class Checkout:
    root: Path  # directory to scan (repo root or validated subdirectory)
    revision: str  # full commit SHA


def token_env_var(source_name: str) -> str:
    """Name of the env var holding a private-repo token for a source, e.g. GKB_GIT_TOKEN_DOCS."""
    return "GKB_GIT_TOKEN_" + re.sub(r"[^A-Za-z0-9]", "_", source_name).upper()


@contextmanager
def checkout_repository(
    *,
    url: str,
    ref: str | None,
    subdirectory: str | None,
    source_name: str,
    settings: Settings,
) -> Iterator[Checkout]:
    """Shallow-clone an approved repository into a temp dir; always cleaned up."""
    safe_url = validate_git_url(url, settings)
    allow_file = safe_url.lower().startswith("file://")
    token = os.environ.get(token_env_var(source_name)) or None
    tmp = Path(tempfile.mkdtemp(prefix="gkb-git-"))
    try:
        target = tmp / "repo"
        args = [
            "clone",
            "--depth",
            "1",
            "--single-branch",
            "--no-tags",
            "--no-recurse-submodules",
        ]
        if ref:
            args += ["--branch", validate_ref(ref)]
        args += ["--", safe_url, str(target)]
        _run_git(args, cwd=None, settings=settings, token=token, allow_file=allow_file)

        size = _directory_size(target, settings.max_repo_bytes)
        if size > settings.max_repo_bytes:
            raise SourceScanError(f"repository exceeds MAX_REPO_BYTES={settings.max_repo_bytes}")

        revision = _run_git(
            ["rev-parse", "HEAD"], cwd=target, settings=settings, token=None, allow_file=False
        )
        if not re.fullmatch(r"[0-9a-f]{40}([0-9a-f]{24})?", revision):
            raise SourceScanError("unexpected git revision format")

        scan_root = target
        if subdirectory:
            try:
                scan_root = safe_join(target, subdirectory)
            except UnsafePathError as exc:
                raise SourceScanError("configured subdirectory is unsafe") from exc
            if not scan_root.is_dir():
                raise SourceScanError("configured subdirectory does not exist in repository")
        yield Checkout(root=scan_root, revision=revision)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
