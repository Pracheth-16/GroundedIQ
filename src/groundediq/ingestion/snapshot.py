"""A uniform, read-only view of one source at one point in time.

Local directories and configured Git checkouts are scanned eagerly (text already read).
GitHub sources are listed from the Git tree without reading blobs; content is loaded on
demand so unchanged files (same blob SHA) are never read at all.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from groundediq.ingestion.paths import ScanResult


class SnapshotReadError(Exception):
    """A single file could not be read/decoded; it is reported as failed, not fatal."""


@dataclass(frozen=True)
class SnapshotEntry:
    relative_path: str
    size_bytes: int
    blob_sha: str | None = None
    text: str | None = None
    loader: Callable[[], str] | None = None

    def read(self) -> str:
        if self.text is not None:
            return self.text
        if self.loader is None:  # pragma: no cover - constructed incorrectly
            raise SnapshotReadError("no content available")
        return self.loader()


@dataclass
class Snapshot:
    entries: list[SnapshotEntry] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    rejected: dict[str, str] = field(default_factory=dict)
    revision: str | None = None  # commit SHA for Git sources

    @property
    def seen_paths(self) -> set[str]:
        return {e.relative_path for e in self.entries} | set(self.failed)

    @classmethod
    def from_scan(cls, scan: ScanResult, revision: str | None = None) -> Snapshot:
        return cls(
            entries=[
                SnapshotEntry(relative_path=f.relative_path, size_bytes=f.size_bytes, text=f.text)
                for f in scan.files
            ],
            failed=dict(scan.failed),
            rejected=dict(scan.rejected),
            revision=revision,
        )
