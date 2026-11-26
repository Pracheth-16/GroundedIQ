"""Application exception hierarchy.

Every exception carries a stable machine-readable ``code``, an HTTP ``status_code`` and a
``public_message`` that is safe to return to API/MCP clients. Optional ``details`` hold
small, non-sensitive structured context (e.g. which provider failed). Internal details
stay in logs.
"""

from __future__ import annotations

from typing import Any


class GroundedIQError(Exception):
    """Base class for all expected application errors."""

    code = "internal_error"
    status_code = 500
    public_message = "An internal error occurred."

    def __init__(
        self,
        message: str | None = None,
        *,
        public_message: str | None = None,
        details: dict[str, Any] | None = None,
        code: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message or public_message or self.public_message)
        if public_message is not None:
            self.public_message = public_message
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        self.details: dict[str, Any] | None = details


class ConfigurationError(GroundedIQError):
    code = "configuration_error"
    status_code = 500
    public_message = "The server is misconfigured."


class InvalidRequestError(GroundedIQError):
    code = "validation_error"
    status_code = 422
    public_message = "The request was invalid."


class NotFoundError(GroundedIQError):
    code = "not_found"
    status_code = 404
    public_message = "The requested resource was not found."


class SourceNotFoundError(NotFoundError):
    code = "source_not_found"
    public_message = "Source not found."


class SourceNotReadyError(GroundedIQError):
    """The source exists but cannot be queried (pending, never indexed, disabled...)."""

    code = "source_not_ready"
    status_code = 409
    public_message = "The source is not ready to be queried."


class SourceBusyError(GroundedIQError):
    code = "source_busy"
    status_code = 409
    public_message = "The source is being indexed; try again when the job has finished."


class ForbiddenOperationError(GroundedIQError):
    code = "forbidden"
    status_code = 403
    public_message = "This operation is not allowed."


class JobNotFoundError(NotFoundError):
    code = "job_not_found"
    public_message = "Job not found."


class JobNotCancellableError(GroundedIQError):
    code = "job_not_cancellable"
    status_code = 409
    public_message = "The job has already finished."


class JobCancelledError(GroundedIQError):
    code = "job_cancelled"
    status_code = 409
    public_message = "The job was cancelled."


class UnsafePathError(GroundedIQError):
    code = "unsafe_path"
    status_code = 400
    public_message = "The path is outside the approved source roots."


class UnsafeGitURLError(GroundedIQError):
    code = "unsafe_git_url"
    status_code = 400
    public_message = "The repository URL is not approved."


class GitHubValidationError(GroundedIQError):
    """Invalid repository URL, ref or subdirectory (client-correctable)."""

    code = "invalid_repository_url"
    status_code = 422
    public_message = "The repository URL is invalid."


class GitHubPolicyError(GroundedIQError):
    """The configured repository policy denies this repository."""

    code = "github_repository_not_allowed"
    status_code = 403
    public_message = "This repository is not allowed by the server's repository policy."


class GitHubAccessError(GroundedIQError):
    """The repository or ref could not be accessed (not found, private, network)."""

    code = "repository_unreachable"
    status_code = 502
    public_message = "The repository could not be reached."

    _STATUS = {
        "git_ref_not_found": 422,
        "subdirectory_not_found": 422,
        "repository_not_found_or_private": 404,
        "repository_access_denied": 403,
        "repository_unreachable": 502,
        "git_command_failed": 502,
    }

    def __init__(self, message: str | None = None, **kwargs: object) -> None:
        super().__init__(message, **kwargs)  # type: ignore[arg-type]
        if "status_code" not in kwargs:
            self.status_code = self._STATUS.get(self.code, 502)


class GitFetchBlockedError(GroundedIQError):
    """A network-security precondition for fetching failed; we fail closed."""

    code = "github_fetch_blocked"
    status_code = 503
    public_message = "Repository fetching is blocked by the server's network-security policy."


class ResourceLimitError(GroundedIQError):
    code = "resource_limit_exceeded"
    status_code = 422
    public_message = "A configured resource limit was exceeded."


class StorageError(GroundedIQError):
    code = "storage_insufficient"
    status_code = 507
    public_message = "Insufficient local storage to complete the operation."


class SourceScanError(GroundedIQError):
    """A source could not be scanned completely. Existing index data must be preserved."""

    code = "source_scan_failed"
    status_code = 502
    public_message = "The source could not be scanned."


class IndexingInProgressError(GroundedIQError):
    code = "indexing_in_progress"
    status_code = 409
    public_message = "Indexing is already running for this source."


class EmbeddingError(GroundedIQError):
    code = "embedding_error"
    status_code = 503
    public_message = "The embedding provider failed."


class EmbeddingModelMismatchError(GroundedIQError):
    code = "embedding_model_mismatch"
    status_code = 409
    public_message = (
        "The index was built with a different embedding model. Re-index before querying."
    )


class PgvectorVersionError(GroundedIQError):
    code = "pgvector_version_unsupported"
    status_code = 503
    public_message = "The database's pgvector extension is too old (0.8.0 or newer is required)."


class ProviderUnavailableError(GroundedIQError):
    code = "llm_provider_unavailable"
    status_code = 503
    public_message = "The configured LLM provider is unavailable."


class ProviderNotConfiguredError(ProviderUnavailableError):
    code = "llm_provider_not_configured"
    status_code = 503
    public_message = "The requested LLM provider is not configured on this server."


class ProviderTimeoutError(ProviderUnavailableError):
    code = "llm_provider_timeout"
    status_code = 504
    public_message = "The configured LLM provider timed out."


class ProviderResponseError(GroundedIQError):
    code = "llm_provider_bad_response"
    status_code = 502
    public_message = "The LLM provider returned an unusable response."


class DatabaseUnavailableError(GroundedIQError):
    code = "database_unavailable"
    status_code = 503
    public_message = "The database is unavailable."
