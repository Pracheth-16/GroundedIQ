# Ledger Database Schema

The Ledger stores Tessera's durable state in PostgreSQL. All timestamps are stored as
`timestamptz` in UTC.

## Tables

### tenants

| Column | Type | Notes |
|---|---|---|
| `id` | uuid | Primary key |
| `name` | text | Unique |
| `weight` | integer | Fair-share weight, default 1 |
| `max_active_jobs` | integer | Default 500 |

### jobs

| Column | Type | Notes |
|---|---|---|
| `id` | uuid | Primary key |
| `tenant_id` | uuid | References `tenants.id` |
| `name` | text | Unique together with `tenant_id` |
| `schedule` | text | Cron expression or NULL for one-off jobs |
| `priority` | smallint | 0-9 |
| `max_attempts` | smallint | 1-10 |

### runs

| Column | Type | Notes |
|---|---|---|
| `id` | uuid | Primary key |
| `job_id` | uuid | References `jobs.id` with `ON DELETE CASCADE` |
| `attempt` | smallint | Starts at 1 |
| `state` | text | One of the lifecycle states |
| `worker_id` | uuid | NULL until assigned |
| `exit_code` | integer | NULL until terminal |

### run_events

`run_events` is append-only. Every state transition inserts one row with the run ID,
the old state, the new state and the timestamp. Rows are never updated or deleted
before the retention period ends.

### leases

The `leases` table has a single row per lease name. The coordinator leader lease uses
the name `coordinator-leader`.

## Retention

Run events older than 400 days are deleted by a nightly job that runs at 03:00 UTC.
Completed runs are kept for the same period.

## Indexes

`runs` has an index on `(job_id, id DESC)` to serve newest-first run listings, and a
partial index on `state` for non-terminal runs.
