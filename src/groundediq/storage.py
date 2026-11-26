"""Local storage layout and disk-space guards.

Layout under GKB_DATA_DIR (each directory individually overridable):

    git-mirrors/  persistent bare Git caches, one per repository identity
    objects/      reserved for content-addressed artifacts (unused: the pipeline works
                  from the Git cache and stores extracted chunk text in PostgreSQL)
    tmp/          per-job scratch space, removed on completion and by the sweeper
    logs/         reserved (application logs go to stderr)

Nothing here is created until it is needed, and existing paths (database, embedding
model cache, ./data/sources) are untouched.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from groundediq.config import Settings
from groundediq.errors import StorageError


@dataclass(frozen=True)
class StorageLayout:
    root: Path
    git_mirrors: Path
    objects: Path
    tmp: Path
    logs: Path

    def __init__(self, settings: Settings) -> None:
        object.__setattr__(self, "root", Path(settings.gkb_data_dir).expanduser().resolve())
        object.__setattr__(self, "git_mirrors", settings.git_mirrors_path)
        object.__setattr__(self, "objects", settings.objects_path)
        object.__setattr__(self, "tmp", settings.tmp_path)
        object.__setattr__(self, "logs", settings.logs_path)

    def ensure(self) -> None:
        for directory in (self.git_mirrors, self.objects, self.tmp, self.logs):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    def job_tmp(self, job_id: str) -> Path:
        path = self.tmp / job_id
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        return path


def free_bytes(path: Path) -> int:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def require_free_space(path: Path, minimum: int) -> None:
    """Refuse to start disk-heavy work when free space is below GKB_MIN_FREE_BYTES."""
    if minimum <= 0:
        return
    available = free_bytes(path)
    if available < minimum:
        raise StorageError(
            f"only {available} bytes free (< {minimum})",
            public_message=(
                f"Insufficient free disk space for repository data (GKB_MIN_FREE_BYTES={minimum})."
            ),
            details={"free_bytes": available, "required_bytes": minimum},
        )


def remove_tree(path: Path) -> int:
    """Delete a directory tree, returning the bytes freed (best effort count)."""
    if not path.exists():
        return 0
    freed = 0
    for dirpath, _dirs, files in os.walk(path):
        for name in files:
            try:
                freed += (Path(dirpath) / name).lstat().st_size
            except OSError:
                continue
    shutil.rmtree(path)
    return freed
