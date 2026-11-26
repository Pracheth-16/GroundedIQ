"""Safe filesystem discovery for Markdown sources.

Security properties:
* Only directories inside configured ``ALLOWED_SOURCE_ROOTS`` can be sources.
* Every discovered file is resolved (following symlinks) and must remain inside the
  source root; anything escaping it is rejected and never read.
* Symlinked directories are not traversed.
* File-count and total-size limits abort the scan *as a failure* rather than silently
  truncating it, because a truncated scan would look like deleted files and cause
  valid index data to be removed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from groundediq.config import Settings
from groundediq.errors import SourceScanError, UnsafePathError


@dataclass(frozen=True)
class ScannedFile:
    relative_path: str  # POSIX-style, relative to the source root
    text: str
    size_bytes: int


@dataclass
class ScanResult:
    files: list[ScannedFile] = field(default_factory=list)
    # Files that exist but could not be read; their existing index data is preserved.
    failed: dict[str, str] = field(default_factory=dict)
    # Entries deliberately ignored (escaping symlinks, symlinked dirs). Not indexed.
    rejected: dict[str, str] = field(default_factory=dict)

    @property
    def seen_paths(self) -> set[str]:
        return {f.relative_path for f in self.files} | set(self.failed)


def resolve_allowed_root(configured_path: str, settings: Settings) -> Path:
    """Resolve a configured source path and require it to sit inside an approved root."""
    if "\x00" in configured_path:
        raise UnsafePathError("NUL byte in path")
    candidate = Path(configured_path).expanduser().resolve()
    for root in settings.allowed_root_paths:
        if candidate == root or candidate.is_relative_to(root):
            return candidate
    raise UnsafePathError(f"{configured_path!r} is not inside ALLOWED_SOURCE_ROOTS")


def safe_join(root: Path, relative: str) -> Path:
    """Join a relative path to a root, rejecting traversal, absolute paths and escapes."""
    if not relative or "\x00" in relative:
        raise UnsafePathError("empty or NUL-containing path")
    pure = PurePosixPath(relative.replace("\\", "/"))
    if pure.is_absolute() or any(part == ".." for part in pure.parts):
        raise UnsafePathError(f"path traversal rejected: {relative!r}")
    resolved_root = root.resolve()
    target = (resolved_root / Path(*pure.parts)).resolve()
    if not target.is_relative_to(resolved_root):
        raise UnsafePathError(f"path escapes source root: {relative!r}")
    return target


def _decode(data: bytes) -> str:
    if b"\x00" in data:
        raise ValueError("binary content (NUL byte) detected")
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    return data.decode("utf-8")


def scan_markdown(root: Path, settings: Settings) -> ScanResult:
    """Walk ``root`` and read every Markdown file safely.

    Raises SourceScanError if the root is missing/unreadable, any directory cannot be
    listed, or limits are exceeded: callers must then leave the index untouched.
    """
    try:
        resolved_root = root.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise SourceScanError(f"source root not accessible: {root.name}") from exc
    if not resolved_root.is_dir():
        raise SourceScanError(f"source root is not a directory: {root.name}")

    excluded = set(settings.excluded_dirs)
    extensions = {ext.lower() for ext in settings.markdown_extensions}
    walk_errors: list[str] = []
    result = ScanResult()
    total_bytes = 0
    file_count = 0

    def _on_error(err: OSError) -> None:
        walk_errors.append(type(err).__name__)

    for dirpath, dirnames, filenames in os.walk(resolved_root, onerror=_on_error):
        current = Path(dirpath)
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d in excluded:
                continue
            if (current / d).is_symlink():
                rel = (current / d).relative_to(resolved_root).as_posix()
                result.rejected[rel] = "symlinked directory not traversed"
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs  # prune in-place so os.walk respects exclusions

        for name in sorted(filenames):
            path = current / name
            rel = path.relative_to(resolved_root).as_posix()
            if path.suffix.lower() not in extensions:
                continue
            try:
                real = path.resolve(strict=True)
            except (OSError, RuntimeError):
                result.rejected[rel] = "broken or looping symlink"
                continue
            if not real.is_relative_to(resolved_root):
                result.rejected[rel] = "symlink escapes source root"
                continue
            if not real.is_file():
                result.rejected[rel] = "not a regular file"
                continue

            file_count += 1
            if file_count > settings.max_files_per_source:
                raise SourceScanError(
                    f"source exceeds MAX_FILES_PER_SOURCE={settings.max_files_per_source}"
                )
            try:
                size = real.stat().st_size
            except OSError as exc:
                result.failed[rel] = f"stat failed: {type(exc).__name__}"
                continue
            if size > settings.max_file_bytes:
                result.failed[rel] = f"file exceeds MAX_FILE_BYTES ({size} bytes)"
                continue
            total_bytes += size
            if total_bytes > settings.max_source_bytes:
                raise SourceScanError(
                    f"source exceeds MAX_SOURCE_BYTES={settings.max_source_bytes}"
                )
            try:
                with open(real, "rb") as fh:
                    data = fh.read(settings.max_file_bytes + 1)
                text = _decode(data)
            except UnicodeDecodeError as exc:
                result.failed[rel] = f"not valid UTF-8 (byte offset {exc.start})"
                continue
            except (OSError, ValueError) as exc:
                result.failed[rel] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                continue
            result.files.append(ScannedFile(relative_path=rel, text=text, size_bytes=len(data)))

    if walk_errors:
        raise SourceScanError(f"directory listing failed ({', '.join(sorted(set(walk_errors)))})")
    return result
