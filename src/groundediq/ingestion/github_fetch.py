"""Hardened fetching and reading of GitHub repositories.

Network phase (``ls-remote`` / ``fetch``), every invocation:
* git >= 2.37 is required. Older git silently ignores ``http.curloptResolve``, so IP
  pinning would quietly not happen; we refuse instead (fail closed).
* ``github.com`` is resolved by us; if *any* address is private, loopback, link-local,
  multicast, reserved, unspecified or embeds such an address (IPv4-mapped, 6to4, Teredo)
  the operation is refused. The checked addresses are pinned with
  ``-c http.curloptResolve=github.com:443:<ips>`` so curl cannot re-resolve to something
  else (closes the DNS-rebinding time-of-check/time-of-use gap). TLS still verifies the
  certificate for github.com.
* ``http.followRedirects=false``; only the https protocol is allowed; hooks disabled;
  system/global git config ignored; no terminal prompts; no proxy unless
  GITHUB_FETCH_ALLOW_PROXY=true (a configured proxy is otherwise a refusal, because the
  proxy would resolve the name and pinning cannot apply).
* Credentials (operator tokens for allowlisted repos only) travel as an http.extraHeader
  through GIT_CONFIG_* environment variables: never argv, URLs, remotes or files.

Cache: one *bare* repository per normalised repository identity under
``<GKB_DATA_DIR>/git-mirrors/<sha256(identity)[:32]>.git``. Commits are fetched by SHA
from the URL given on the command line into ``refs/gkb/rev/<sha>`` with ``--depth=1``.
No remote is ever written to the cache config. Partial clone (``--filter``) is *not*
used: it records a promisor remote and enables lazy network fetches that would bypass
the pinning above (observed during the M0 audit).

Read phase (``ls-tree`` / ``cat-file``): ``protocol.allow=never`` and
``GIT_NO_LAZY_FETCH=1`` - any attempt to touch the network fails closed. Nothing from the
repository is ever checked out or written to disk; symlinks (mode 120000) and submodules
(160000) are rejected from the tree listing.
"""

from __future__ import annotations

import hashlib
import ipaddress
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO, Any

from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from groundediq.config import Settings
from groundediq.db.models import Source
from groundediq.errors import (
    GitFetchBlockedError,
    GitHubAccessError,
    GitHubPolicyError,
    GroundedIQError,
    IndexingInProgressError,
    ResourceLimitError,
    StorageError,
)
from groundediq.ingestion.github import (
    AccessPolicy,
    GitHubRepo,
    evaluate_policy,
    operator_token,
    parse_github_url,
    validate_requested_ref,
    validate_subdirectory,
)
from groundediq.ingestion.snapshot import Snapshot, SnapshotEntry, SnapshotReadError
from groundediq.logging_setup import get_logger, redact_text
from groundediq.storage import StorageLayout, require_free_space

log = get_logger(__name__)

MIN_GIT_VERSION = (2, 37)
PROXY_VARS = ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy")
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")

Resolver = Callable[[str, int], list[str]]
IPPolicy = Callable[[str], bool]
ProgressFn = Callable[[str, dict[str, Any]], None]


# ---------------------------------------------------------------- network checks
def system_resolver(host: str, port: int) -> list[str]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise GitHubAccessError(
            f"DNS resolution failed: {exc}",
            code="repository_unreachable",
            public_message="github.com could not be resolved.",
        ) from exc
    seen: list[str] = []
    for info in infos:
        address = str(info[4][0])
        if address not in seen:
            seen.append(address)
    return seen


def is_public_ip(address: str) -> bool:
    """True only for globally routable unicast addresses (no embedded private ranges)."""
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    candidates: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [ip]
    if isinstance(ip, ipaddress.IPv6Address):
        for embedded in (ip.ipv4_mapped, ip.sixtofour, ip.teredo[1] if ip.teredo else None):
            if embedded is not None:
                candidates.append(embedded)
    for c in candidates:
        if (
            not c.is_global
            or c.is_private
            or c.is_loopback
            or c.is_link_local
            or c.is_multicast
            or c.is_reserved
            or c.is_unspecified
        ):
            return False
    return True


_GIT_VERSION_CACHE: dict[str, tuple[int, ...]] = {}


def git_version(git: str = "git") -> tuple[int, ...]:
    if git in _GIT_VERSION_CACHE:
        return _GIT_VERSION_CACHE[git]
    try:
        out = subprocess.run(  # noqa: S603 - fixed argv
            [git, "--version"], capture_output=True, text=True, timeout=10, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise GitFetchBlockedError("git not available", details={"reason": "git_missing"}) from exc
    match = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", out)
    version = tuple(int(x) for x in match.groups() if x is not None) if match else (0,)
    _GIT_VERSION_CACHE[git] = version
    return version


@dataclass
class FetchGuard:
    """Network-security preconditions. Tests may inject a resolver/IP policy/port; the
    production factory never does."""

    settings: Settings
    resolver: Resolver = system_resolver
    ip_allowed: IPPolicy = is_public_ip
    host: str = "github.com"
    port: int = 443
    extra_env: dict[str, str] | None = None

    def check_git(self) -> None:
        version = git_version()
        if version[:2] < MIN_GIT_VERSION:
            raise GitFetchBlockedError(
                f"git {version} < 2.37",
                public_message="git 2.37 or newer is required for safe repository fetching.",
                details={"reason": "git_version_unsupported"},
            )

    def proxy_mode(self) -> bool:
        configured = any(os.environ.get(v) for v in PROXY_VARS)
        if configured and not self.settings.github_fetch_allow_proxy:
            raise GitFetchBlockedError(
                "proxy configured",
                public_message=(
                    "A proxy is configured for this process. GitHub fetching through a proxy is "
                    "disabled (set GITHUB_FETCH_ALLOW_PROXY=true to permit it)."
                ),
                details={"reason": "proxy_configured"},
            )
        return configured

    def pinned_resolve(self) -> str:
        addresses = self.resolver(self.host, self.port)
        if not addresses:
            raise GitHubAccessError("no addresses", code="repository_unreachable")
        bad = [a for a in addresses if not self.ip_allowed(a)]
        if bad:
            raise GitFetchBlockedError(
                f"github.com resolved to disallowed addresses {bad}",
                public_message="github.com resolved to a prohibited network address.",
                details={"reason": "disallowed_address"},
            )
        formatted = ",".join(f"[{a}]" if ":" in a else a for a in addresses)
        return f"{self.host}:{self.port}:{formatted}"

    def url_for(self, repo: GitHubRepo) -> str:
        if self.port == 443:
            return repo.fetch_url
        return f"https://{self.host}:{self.port}/{repo.owner}/{repo.repo}.git"


# ---------------------------------------------------------------- git execution
_SAFE = (
    "-c", "core.hooksPath=" + os.devnull,
    "-c", "core.fsmonitor=false",
    "-c", "core.symlinks=false",
    "-c", "submodule.recurse=false",
    "-c", "fetch.recurseSubmodules=false",
    "-c", "transfer.fsckObjects=true",
    "-c", "http.proxy=",
)  # fmt: skip


def _base_env(extra: dict[str, str] | None) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": tempfile.gettempdir(),
        "LANG": "C",
        "LC_ALL": "C",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_ASKPASS": "",
        "SSH_ASKPASS": "",
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_LFS_SKIP_SMUDGE": "1",
        "GIT_NO_REPLACE_OBJECTS": "1",
    }
    for key in ("SSL_CERT_FILE", "SSL_CERT_DIR", "GIT_SSL_CAINFO"):
        if key in os.environ:
            env[key] = os.environ[key]
    env.update(extra or {})
    return env


def _token_env(token: str) -> dict[str, str]:
    import base64

    basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    return {
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "http.extraHeader",
        "GIT_CONFIG_VALUE_0": f"Authorization: Basic {basic}",
    }


def _classify_network_failure(stderr: str, *, authenticated: bool) -> GroundedIQError:
    s = stderr.lower()
    if "returned error: 30" in s or "redirect" in s:
        return GitFetchBlockedError(
            "redirect refused",
            public_message="GitHub answered with a redirect; redirects are not followed.",
            details={"reason": "redirect"},
        )
    if "no space left" in s or "disk quota" in s:
        return StorageError("disk full during git operation")
    if any(
        k in s
        for k in (
            "terminal prompts disabled",
            "could not read username",
            "authentication failed",
            "repository not found",
            "returned error: 401",
            "returned error: 403",
            "returned error: 404",
        )
    ):
        if authenticated:
            return GitHubAccessError(
                "access denied with operator token",
                code="repository_access_denied",
                public_message="The repository could not be accessed with the configured token.",
            )
        return GitHubAccessError(
            "not found or private",
            code="repository_not_found_or_private",
            public_message=(
                "The repository does not exist or is private (anonymous access was refused)."
            ),
        )
    if "not our ref" in s or "couldn't find remote ref" in s or "no such remote ref" in s:
        return GitHubAccessError(
            "ref not found",
            code="git_ref_not_found",
            public_message="The requested ref was not found.",
        )
    return GitHubAccessError("git network operation failed", code="repository_unreachable")


class GitRunner:
    def __init__(self, guard: FetchGuard, timeout: int) -> None:
        self.guard = guard
        self.timeout = timeout

    def _net_args(self) -> list[str]:
        args = [
            *_SAFE,
            "-c", "protocol.allow=never",
            "-c", "protocol.https.allow=always",
            "-c", "http.followRedirects=false",
        ]  # fmt: skip
        if not self.guard.proxy_mode():
            args += ["-c", f"http.curloptResolve={self.guard.pinned_resolve()}"]
        return args

    def _net_env(self, token: str | None) -> dict[str, str]:
        env = _base_env(self.guard.extra_env)
        if self.guard.settings.github_fetch_allow_proxy:
            for key in PROXY_VARS:
                if key in os.environ:
                    env[key] = os.environ[key]
        if token:
            env.update(_token_env(token))
        return env

    def network(self, args: list[str], *, cwd: Path | None, token: str | None) -> str:
        self.guard.check_git()
        cmd = ["git", *self._net_args(), *args]
        try:
            proc = subprocess.run(  # noqa: S603 - fixed executable, validated args
                cmd,
                cwd=cwd,
                env=self._net_env(token),
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise GitHubAccessError(
                "git timed out",
                code="repository_unreachable",
                public_message="Contacting GitHub timed out.",
            ) from exc
        if proc.returncode != 0:
            log.warning("git_network_failed", op=args[0], detail=redact_text(proc.stderr)[-400:])
            raise _classify_network_failure(proc.stderr, authenticated=bool(token))
        return proc.stdout

    def popen_network(
        self, args: list[str], *, cwd: Path, token: str | None
    ) -> subprocess.Popen[str]:
        self.guard.check_git()
        cmd = ["git", *self._net_args(), *args]
        return subprocess.Popen(  # noqa: S603 - fixed executable, validated args
            cmd, cwd=cwd, env=self._net_env(token), stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True,
        )  # fmt: skip

    @staticmethod
    def read_args() -> list[str]:
        return [*_SAFE, "-c", "protocol.allow=never"]

    def local(self, args: list[str], *, cwd: Path, timeout: int = 120) -> str:
        cmd = ["git", *self.read_args(), *args]
        proc = subprocess.run(  # noqa: S603 - fixed executable, validated args
            cmd, cwd=cwd, env=_base_env(self.guard.extra_env), capture_output=True,
            text=True, timeout=timeout, check=False,
        )  # fmt: skip
        if proc.returncode != 0:
            log.warning("git_local_failed", op=args[0], detail=redact_text(proc.stderr)[-400:])
            if "no space left" in proc.stderr.lower():
                raise StorageError("disk full during git operation")
            raise GitHubAccessError(f"git {args[0]} failed", code="git_command_failed")
        return proc.stdout


# ---------------------------------------------------------------- cache + locking
def cache_key(identity: str) -> str:
    return hashlib.sha256(identity.encode()).hexdigest()[:32]


def _repo_lock_key(key: str) -> int:
    return int.from_bytes(hashlib.sha256(b"repo:" + key.encode()).digest()[:8], "big", signed=True)


@contextmanager
def repo_lock(
    factory: sessionmaker[Session], key: str, *, wait_seconds: float = 60.0
) -> Iterator[None]:
    """Cross-process lock serialising all operations on one repository cache.

    ``key`` is the cache key (``cache_key(identity)``), so the sweeper can lock caches
    whose identity it only knows by directory name.
    """
    session = factory()
    lock_id = _repo_lock_key(key)
    try:
        deadline = time.monotonic() + wait_seconds
        while True:
            got = session.execute(
                text("SELECT pg_try_advisory_lock(:k)"), {"k": lock_id}
            ).scalar_one()
            session.commit()
            if got:
                break
            if time.monotonic() >= deadline:
                raise IndexingInProgressError("repository cache is busy")
            time.sleep(0.25)
        try:
            yield
        finally:
            session.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": lock_id})
            session.commit()
    finally:
        session.close()


def dir_size(path: Path, limit: int | None = None) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(dirpath) / name).lstat().st_size
            except OSError:
                continue
            if limit is not None and total > limit:
                return total
    return total


@dataclass(frozen=True)
class TreeEntry:
    mode: str
    kind: str
    oid: str
    size: int | None
    path: str


class RepoCache:
    def __init__(self, layout: StorageLayout, runner: GitRunner, settings: Settings) -> None:
        self.layout = layout
        self.runner = runner
        self.settings = settings

    def path_for(self, identity: str) -> Path:
        return self.layout.git_mirrors / f"{cache_key(identity)}.git"

    def ensure(self, identity: str) -> Path:
        path = self.path_for(identity)
        self.layout.ensure()
        if path.exists():
            config = (
                (path / "config").read_text(errors="replace") if (path / "config").exists() else ""
            )
            if "[remote" in config or "promisor" in config:
                # Never trust a cache that could trigger network access on read.
                log.warning("git_cache_reset_unsafe_config", cache=path.name)
                shutil.rmtree(path)
        if not path.exists():
            path.mkdir(mode=0o700, parents=True)
            self.runner.local(["init", "--bare", "-q", "."], cwd=path)
        os.utime(path)  # LRU timestamp for eviction
        return path

    def has_commit(self, path: Path, sha: str) -> bool:
        """Network-disabled probe; a missing object is the normal "not cached yet" case."""
        proc = subprocess.run(  # noqa: S603 - fixed executable, validated sha
            ["git", *self.runner.read_args(), "cat-file", "-t", sha],  # noqa: S607
            cwd=path, env=_base_env(self.runner.guard.extra_env),
            capture_output=True, text=True, timeout=60, check=False,
        )  # fmt: skip
        return proc.returncode == 0 and proc.stdout.strip() == "commit"

    def fetch(self, path: Path, repo: GitHubRepo, sha: str, token: str | None) -> bool:
        """Fetch one commit by SHA. Returns False if it was already cached (no network)."""
        if self.has_commit(path, sha):
            return False
        require_free_space(path, self.settings.gkb_min_free_bytes)
        before = dir_size(path)
        limit = self.settings.max_repo_bytes
        proc = self.runner.popen_network(
            [
                "fetch", "--no-tags", "--depth=1", "--no-write-fetch-head", "--quiet",
                "--", self.runner.guard.url_for(repo), f"{sha}:refs/gkb/rev/{sha}",
            ],
            cwd=path,
            token=token,
        )  # fmt: skip
        deadline = time.monotonic() + self.settings.github_fetch_timeout_seconds
        killed: GroundedIQError | None = None
        while proc.poll() is None:
            time.sleep(0.25)
            if time.monotonic() > deadline:
                killed = GitHubAccessError(
                    "fetch timeout", code="repository_unreachable",
                    public_message="Fetching the repository timed out.",
                )  # fmt: skip
            elif dir_size(path, before + limit) - before > limit:
                killed = ResourceLimitError(
                    "repository too large", code="repository_too_large",
                    public_message=f"The repository exceeds MAX_REPO_BYTES ({limit} bytes).",
                )  # fmt: skip
            if killed:
                proc.kill()
                proc.wait(timeout=10)
                self._drop_incomplete(path)
                raise killed
        _out, err = proc.communicate()
        if proc.returncode != 0:
            log.warning("git_fetch_failed", detail=redact_text(err)[-400:])
            raise _classify_network_failure(err, authenticated=bool(token))
        if not self.has_commit(path, sha):
            raise GitHubAccessError("fetched object is not a commit", code="git_ref_not_found")
        return True

    def _drop_incomplete(self, path: Path) -> None:
        for leftover in (path / "objects" / "pack").glob("tmp_*"):
            leftover.unlink(missing_ok=True)

    def list_tree(self, path: Path, sha: str, subdirectory: str | None) -> list[TreeEntry]:
        args = ["ls-tree", "-r", "-l", "-z", "--full-tree", sha]
        if subdirectory:
            args += ["--", subdirectory]
        out = self.runner.local(args, cwd=path)
        entries: list[TreeEntry] = []
        for record in out.split("\0"):
            if not record:
                continue
            meta, _, name = record.partition("\t")
            parts = meta.split()
            if len(parts) != 4:
                continue
            mode, kind, oid, size = parts
            entries.append(
                TreeEntry(
                    mode=mode,
                    kind=kind,
                    oid=oid,
                    size=None if size == "-" else int(size),
                    path=name,
                )
            )
        return entries

    def ensure_subdirectory_exists(self, path: Path, sha: str, subdirectory: str) -> None:
        out = self.runner.local(["ls-tree", "-d", "--full-tree", sha, "--", subdirectory], cwd=path)
        if not out.strip():
            raise GitHubAccessError(
                "subdirectory missing", code="subdirectory_not_found",
                public_message="The subdirectory does not exist at the resolved commit.",
            )  # fmt: skip


class BlobReader:
    """Streams blobs through one ``git cat-file --batch`` process (network disabled)."""

    def __init__(self, runner: GitRunner, path: Path) -> None:
        self._lock = threading.Lock()
        self._proc = subprocess.Popen(  # noqa: S603 - fixed executable
            ["git", *runner.read_args(), "cat-file", "--batch"],  # noqa: S607
            cwd=path, env=_base_env(runner.guard.extra_env),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )  # fmt: skip

    def read(self, oid: str, limit: int) -> bytes:
        with self._lock:
            stdin: IO[bytes] = self._proc.stdin  # type: ignore[assignment]
            stdout: IO[bytes] = self._proc.stdout  # type: ignore[assignment]
            stdin.write(oid.encode() + b"\n")
            stdin.flush()
            header = stdout.readline().decode(errors="replace").strip()
            parts = header.split()
            if len(parts) != 3 or parts[1] != "blob":
                raise SnapshotReadError("blob missing from cache")
            size = int(parts[2])
            if size > limit:
                stdout.read(size + 1)  # keep the stream in sync
                raise SnapshotReadError(f"file exceeds MAX_FILE_BYTES ({size} bytes)")
            data = stdout.read(size)
            stdout.read(1)  # trailing newline
            return data

    def close(self) -> None:
        if self._proc.stdin:
            self._proc.stdin.close()
        try:
            self._proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._proc.kill()


def _decode(data: bytes) -> str:
    if b"\x00" in data:
        raise SnapshotReadError("binary content (NUL byte) detected")
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SnapshotReadError(f"not valid UTF-8 (byte offset {exc.start})") from exc


def safe_tree_path(path: str) -> bool:
    if not path or len(path) > 1024 or "\\" in path or _CONTROL_RE.search(path):
        return False
    pure = PurePosixPath(path)
    if pure.is_absolute():
        return False
    return all(part not in ("", ".", "..", ".git") for part in path.split("/"))


# ---------------------------------------------------------------- snapshotter
@dataclass
class ResolvedRef:
    sha: str
    ref_name: str | None


class GitHubService:
    """Validation-time checks (used by the API) and snapshots (used by the indexer)."""

    def __init__(
        self,
        settings: Settings,
        session_factory: sessionmaker[Session],
        *,
        guard: FetchGuard | None = None,
        layout: StorageLayout | None = None,
    ) -> None:
        self.settings = settings
        self.factory = session_factory
        self.guard = guard or FetchGuard(settings)
        self.layout = layout or StorageLayout(settings)
        self.cache = RepoCache(
            self.layout, GitRunner(self.guard, settings.github_validation_timeout_seconds), settings
        )

    def _runner(self, timeout: int) -> GitRunner:
        return GitRunner(self.guard, timeout)

    # -- ref resolution / access check ------------------------------------------------
    def resolve(self, repo: GitHubRepo, ref: str | None, token: str | None) -> ResolvedRef:
        runner = self._runner(self.settings.github_validation_timeout_seconds)
        url = self.guard.url_for(repo)
        if ref is None:
            out = runner.network(
                ["ls-remote", "--symref", "--", url, "HEAD"], cwd=None, token=token
            )
            sha = None
            name = None
            for line in out.splitlines():
                if line.startswith("ref: ") and line.endswith("\tHEAD"):
                    name = line[5:].split("\t", 1)[0]
                elif line.endswith("\tHEAD"):
                    sha = line.split("\t", 1)[0]
            if not sha or not _SHA_RE.match(sha):
                raise GitHubAccessError(
                    "empty repository",
                    code="git_ref_not_found",
                    public_message="The repository has no default branch.",
                )
            return ResolvedRef(sha=sha, ref_name=name)
        if _SHA_RE.match(ref):
            # Proves the repository is reachable with these credentials; the commit itself
            # is verified when it is fetched.
            runner.network(["ls-remote", "--", url, "HEAD"], cwd=None, token=token)
            return ResolvedRef(sha=ref, ref_name=None)
        out = runner.network(
            [
                "ls-remote",
                "--",
                url,
                f"refs/heads/{ref}",
                f"refs/tags/{ref}",
                f"refs/tags/{ref}^{{}}",
            ],
            cwd=None,
            token=token,
        )
        found: dict[str, str] = {}
        for line in out.splitlines():
            sha, _, name = line.partition("\t")
            if _SHA_RE.match(sha):
                found[name] = sha
        for name in (f"refs/heads/{ref}", f"refs/tags/{ref}^{{}}", f"refs/tags/{ref}"):
            if name in found:
                return ResolvedRef(sha=found[name], ref_name=name.removesuffix("^{}"))
        raise GitHubAccessError(
            "ref not found",
            code="git_ref_not_found",
            public_message="The requested branch or tag was not found.",
        )

    def check_access(self, repo: GitHubRepo, ref: str | None) -> tuple[AccessPolicy, ResolvedRef]:
        """Policy + network-security + reachability check. Returns (policy, resolved)."""
        policy = evaluate_policy(repo, self.settings)
        self.guard.check_git()
        self.guard.proxy_mode()
        if policy == "public":
            # Anonymous success is the only accepted proof that a repository is public.
            try:
                resolved = self.resolve(repo, ref, token=None)
            except GitHubAccessError as exc:
                if exc.code == "repository_not_found_or_private":
                    raise GitHubPolicyError(
                        "public check failed",
                        code="repository_not_found_or_private",
                        public_message=(
                            "The repository is not publicly accessible (it does not exist or is "
                            "private) and is not in ALLOWED_GITHUB_REPOSITORIES."
                        ),
                    ) from exc
                raise
            return policy, resolved
        return policy, self.resolve(repo, ref, operator_token(repo, policy))

    # -- snapshot for the indexer ----------------------------------------------------
    @contextmanager
    def snapshot(self, source: Source, progress: ProgressFn) -> Iterator[Snapshot]:
        if not source.repo_url:
            raise GitHubAccessError("source has no repository URL", code="git_command_failed")
        repo = parse_github_url(source.repo_url)
        ref = validate_requested_ref(source.git_ref)
        subdirectory = validate_subdirectory(source.subdirectory)
        policy, resolved = self.check_access(repo, ref)
        token = operator_token(repo, policy)
        progress("fetching", {"commit": resolved.sha})
        with repo_lock(self.factory, cache_key(repo.identity)):
            path = self.cache.ensure(repo.identity)
            fetch_runner = self._runner(self.settings.github_fetch_timeout_seconds)
            cache = RepoCache(self.layout, fetch_runner, self.settings)
            cache.fetch(path, repo, resolved.sha, token)
            if subdirectory:
                cache.ensure_subdirectory_exists(path, resolved.sha, subdirectory)
            progress("listing", {"commit": resolved.sha})
            snap = self._build_snapshot(cache, path, resolved.sha, subdirectory)
            reader = BlobReader(fetch_runner, path)
            try:
                max_file = self.settings.max_file_bytes

                def make_loader(oid: str) -> Callable[[], str]:
                    return lambda: _decode(reader.read(oid, max_file))

                entries = [
                    SnapshotEntry(
                        relative_path=e.relative_path,
                        size_bytes=e.size_bytes,
                        blob_sha=e.blob_sha or "",
                        loader=make_loader(e.blob_sha or ""),
                    )
                    for e in snap.entries
                ]
                snap.entries = entries
                yield snap
            finally:
                reader.close()

    def _build_snapshot(
        self, cache: RepoCache, path: Path, sha: str, subdirectory: str | None
    ) -> Snapshot:
        settings = self.settings
        excluded = set(settings.excluded_dirs)
        extensions = {e.lower() for e in settings.markdown_extensions}
        snap = Snapshot(revision=sha)
        total = 0
        count = 0
        prefix = f"{subdirectory}/" if subdirectory else ""
        for entry in cache.list_tree(path, sha, subdirectory):
            full = entry.path
            if prefix and not full.startswith(prefix):
                continue
            rel = full[len(prefix) :]
            if not safe_tree_path(rel):
                snap.rejected[rel[:200] or "<empty>"] = "unsafe path"
                continue
            if entry.mode == "120000":
                snap.rejected[rel] = "symlink not followed"
                continue
            if entry.mode == "160000" or entry.kind == "commit":
                snap.rejected[rel] = "submodule not fetched"
                continue
            if entry.kind != "blob":
                continue
            parts = rel.split("/")
            if any(p in excluded for p in parts[:-1]):
                continue
            if PurePosixPath(rel).suffix.lower() not in extensions:
                continue
            count += 1
            if count > settings.max_files_per_source:
                raise ResourceLimitError(
                    "too many files", code="too_many_files",
                    public_message=(
                        "The source exceeds MAX_FILES_PER_SOURCE "
                        f"({settings.max_files_per_source})."
                    ),
                )  # fmt: skip
            size = entry.size or 0
            if size > settings.max_file_bytes:
                snap.failed[rel] = f"file exceeds MAX_FILE_BYTES ({size} bytes)"
                continue
            total += size
            if total > settings.max_source_bytes:
                raise ResourceLimitError(
                    "source too large", code="source_too_large",
                    public_message=(
                        f"The source exceeds MAX_SOURCE_BYTES ({settings.max_source_bytes})."
                    ),
                )  # fmt: skip
            snap.entries.append(
                SnapshotEntry(relative_path=rel, size_bytes=size, blob_sha=entry.oid)
            )
        return snap

    # -- cache maintenance (used by the storage sweeper) --------------------------------
    def prune_refs(self, identity: str, keep: set[str]) -> int:
        path = self.cache.path_for(identity)
        if not path.exists():
            return 0
        out = self.cache.runner.local(
            ["for-each-ref", "--format=%(refname)", "refs/gkb/rev/"], cwd=path
        )
        removed = 0
        for ref in out.split():
            if ref.rsplit("/", 1)[-1] not in keep:
                self.cache.runner.local(["update-ref", "-d", ref], cwd=path)
                removed += 1
        if removed:
            self.cache.runner.local(
                ["-c", "gc.auto=0", "gc", "--prune=now", "--quiet"], cwd=path, timeout=600
            )
        return removed


__all__ = [
    "BlobReader",
    "FetchGuard",
    "GitHubPolicyError",
    "GitHubService",
    "RepoCache",
    "cache_key",
    "is_public_ip",
    "repo_lock",
    "safe_tree_path",
]
