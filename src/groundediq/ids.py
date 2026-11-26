"""Deterministic identifiers and content hashes.

IDs are UUIDv5 values derived from stable natural keys, so a clean installation that
indexes the same corpus produces the same source/document IDs. This keeps the
evaluation dataset reproducible without a fragile ID-mapping step.
"""

from __future__ import annotations

import hashlib
import uuid

# Fixed project namespace (randomly generated once; never change it).
NAMESPACE = uuid.UUID("6f0c7f43-5a4e-4d0e-9a54-2f3f0d6f1b7e")


def source_id_for(name: str) -> uuid.UUID:
    return uuid.uuid5(NAMESPACE, f"source:{name}")


def document_id_for(source_id: uuid.UUID, relative_path: str) -> uuid.UUID:
    return uuid.uuid5(NAMESPACE, f"document:{source_id}:{relative_path}")


def chunk_id_for(document_id: uuid.UUID, chunk_index: int, content_hash: str) -> uuid.UUID:
    return uuid.uuid5(NAMESPACE, f"chunk:{document_id}:{chunk_index}:{content_hash}")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
