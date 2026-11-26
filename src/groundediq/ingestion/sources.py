"""Source configuration (sources.toml) and synchronisation into the database.

Sources are defined by the operator in a TOML file, never by API or MCP clients:

    [[sources]]
    name = "seed-docs"
    type = "local"
    path = "./seed_docs"

    [[sources]]
    name = "upstream-docs"
    type = "git"
    url = "https://github.com/example/project"
    ref = "main"
    subdirectory = "docs"
    enabled = false

Local paths must resolve inside ALLOWED_SOURCE_ROOTS and Git URLs must appear verbatim
in ALLOWED_GIT_REPOSITORIES; anything else is rejected at load time.
"""

from __future__ import annotations

import re
import tomllib
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from groundediq.config import Settings
from groundediq.db.models import Source
from groundediq.errors import ConfigurationError
from groundediq.ids import source_id_for
from groundediq.ingestion.git import validate_git_url, validate_git_url_shape, validate_ref
from groundediq.ingestion.paths import resolve_allowed_root

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


@dataclass(frozen=True)
class SourceConfig:
    name: str
    type: Literal["local", "git"]
    location: str  # local path (as configured) or repository URL
    ref: str | None = None
    subdirectory: str | None = None
    enabled: bool = True

    @property
    def id(self) -> uuid.UUID:
        return source_id_for(self.name)


def parse_source_configs(data: dict[str, object], settings: Settings) -> list[SourceConfig]:
    raw_sources = data.get("sources", [])
    if not isinstance(raw_sources, list):
        raise ConfigurationError("'sources' must be an array of tables")
    configs: list[SourceConfig] = []
    seen: set[str] = set()
    for raw in raw_sources:
        if not isinstance(raw, dict):
            raise ConfigurationError("each source must be a table")
        name = str(raw.get("name", ""))
        if not _NAME_RE.match(name):
            raise ConfigurationError(f"invalid source name {name!r} (use a-z, 0-9, '-', '_')")
        if name in seen:
            raise ConfigurationError(f"duplicate source name {name!r}")
        seen.add(name)
        enabled = bool(raw.get("enabled", True))
        kind = raw.get("type")
        if kind == "local":
            path = str(raw.get("path", ""))
            if not path or Path(path).is_absolute() or path.startswith("~"):
                # Keeps machine-specific absolute paths out of the database and API.
                raise ConfigurationError(
                    f"source {name!r}: 'path' must be relative to the working directory"
                )
            resolve_allowed_root(path, settings)  # raises UnsafePathError if not approved
            configs.append(SourceConfig(name=name, type="local", location=path, enabled=enabled))
        elif kind == "git":
            raw_url = str(raw.get("url", ""))
            # Disabled sources only need well-formed URLs; the allow-list is enforced
            # once a source is enabled (and again by the indexer before cloning).
            url = (
                validate_git_url(raw_url, settings)
                if enabled
                else validate_git_url_shape(raw_url, settings)
            )
            ref = raw.get("ref")
            sub = raw.get("subdirectory")
            configs.append(
                SourceConfig(
                    name=name,
                    type="git",
                    location=url,
                    ref=validate_ref(str(ref)) if ref else None,
                    subdirectory=str(sub) if sub else None,
                    enabled=enabled,
                )
            )
        else:
            raise ConfigurationError(f"source {name!r}: type must be 'local' or 'git'")
    return configs


def load_source_configs(settings: Settings) -> list[SourceConfig]:
    path = Path(settings.sources_file)
    if not path.is_file():
        raise ConfigurationError(f"sources file not found: {settings.sources_file}")
    with open(path, "rb") as fh:
        try:
            data = tomllib.load(fh)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigurationError(f"invalid TOML in {settings.sources_file}: {exc}") from exc
    return parse_source_configs(data, settings)


def sync_sources(session: Session, configs: list[SourceConfig]) -> list[Source]:
    """Upsert configured sources. Config sources missing from the file are disabled, not
    deleted; API-registered sources are left untouched.

    Purging a source and its indexed data is an explicit operator action
    (``groundediq purge-source``).
    """
    # Only operator-defined sources are synchronised. API-registered sources (GitHub)
    # are never disabled, renamed or removed by sources.toml.
    existing = {s.name: s for s in session.scalars(select(Source).where(Source.origin == "config"))}
    api_names = set(session.scalars(select(Source.name).where(Source.origin == "api")))
    result: list[Source] = []
    for cfg in configs:
        if cfg.name in api_names:
            raise ConfigurationError(
                f"source name {cfg.name!r} is already used by an API-registered source"
            )
        row = existing.pop(cfg.name, None)
        if row is None:
            row = Source(id=source_id_for(cfg.name), name=cfg.name, origin="config")
            session.add(row)
        row.source_type = cfg.type
        row.location = cfg.location
        row.git_ref = cfg.ref
        row.subdirectory = cfg.subdirectory
        row.enabled = cfg.enabled
        result.append(row)
    for orphan in existing.values():
        orphan.enabled = False
    session.flush()
    return result
