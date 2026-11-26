# Tessera HTTP API

All endpoints are served by the Gateway under the `/v2` prefix. Requests and responses
use JSON. Every request must include an `Authorization: Bearer <token>` header.

## Submitting a job

`POST /v2/jobs` creates a job. Required fields:

| Field | Type | Description |
|---|---|---|
| `name` | string | Unique per tenant, 3-63 characters, lowercase letters, digits and dashes |
| `image` | string | Container image reference |
| `command` | array of strings | Command to execute |

Optional fields: `schedule` (cron expression, UTC), `priority` (0-9, default 5),
`max_attempts` (1-10, default 3), and `timeout_seconds` (default 3600, maximum 86400).

A successful submission returns `201 Created` with the job ID in the `id` field.

## Listing runs

`GET /v2/jobs/{job_id}/runs` returns runs newest first. Results are paginated with an
opaque `cursor`; the default page size is 50 and the maximum is 200 (`limit` query
parameter).

## Cancelling a run

`POST /v2/runs/{run_id}/cancel` requests cancellation. The call is idempotent and
returns `202 Accepted`. The worker sends `SIGTERM`, waits 30 seconds, then sends
`SIGKILL`.

## Rate limits

The Gateway enforces 600 requests per minute per token. Job submission has a separate
limit of 60 submissions per minute per tenant. Exceeding a limit returns `429 Too Many
Requests` with a `Retry-After` header in seconds.

## Error format

Errors use this shape:

```json
{"error": {"code": "JOB_NOT_FOUND", "message": "No job with that ID", "request_id": "..."}}
```

Common error codes:

- `INVALID_SCHEDULE` (400): the cron expression could not be parsed.
- `JOB_NOT_FOUND` (404): the job does not exist or belongs to another tenant.
- `QUOTA_EXCEEDED` (409): the tenant already has its maximum of 500 active jobs.
- `COORDINATOR_UNAVAILABLE` (503): no coordinator holds the leader lease.

## Request timeouts

The Gateway times out upstream requests to the coordinator after 10 seconds and
returns `504 Gateway Timeout`. This is unrelated to a job's own `timeout_seconds`.
