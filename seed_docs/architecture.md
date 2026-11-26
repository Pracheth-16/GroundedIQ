# Tessera Architecture

Tessera is a fictional distributed job scheduler used as the sample corpus for
GroundedIQ. It runs recurring and one-off jobs across a pool of worker nodes.

## Components

Tessera consists of four long-running services:

- **Coordinator**: accepts job submissions, owns the schedule, and assigns runs to
  workers. Exactly one coordinator is active at a time; standby coordinators wait for
  the leader lease to expire.
- **Worker**: executes job runs inside isolated sandboxes and reports heartbeats.
- **Gateway**: the public HTTP entry point. It authenticates clients and forwards
  requests to the coordinator over gRPC.
- **Ledger**: an append-only PostgreSQL-backed store that records every state
  transition of every run.

## Leader election

Coordinators elect a leader using a lease row in the Ledger database. The lease is
valid for 15 seconds and the active coordinator renews it every 5 seconds. If the
leader fails to renew, a standby coordinator acquires the lease after it expires.
During a failover, new submissions are rejected with HTTP 503 for at most one lease
period.

## Job lifecycle

Every run moves through the states `PENDING`, `ASSIGNED`, `RUNNING`, and then exactly
one terminal state: `SUCCEEDED`, `FAILED`, or `CANCELLED`.

1. A client submits a job through the Gateway.
2. The Coordinator writes a `PENDING` run to the Ledger.
3. The Coordinator assigns the run to a worker with free capacity (`ASSIGNED`).
4. The worker starts the sandbox and reports `RUNNING`.
5. The worker reports the terminal state and exit code.

## Heartbeats and worker loss

Workers send a heartbeat to the coordinator every 10 seconds. A worker that misses
three consecutive heartbeats (30 seconds) is marked `LOST`, and its `RUNNING` runs
are re-queued as `PENDING` unless the job sets `max_attempts` to 1.

## Scheduling policy

The scheduler uses weighted fair queuing across tenants. Each tenant has a weight
(default 1). Within a tenant, runs are ordered by priority (0-9, higher first) and
then by submission time. Cron schedules are evaluated in UTC.

## Data flow

Clients never talk to workers directly. Job payloads are stored in the Ledger and
streamed to the assigned worker by the coordinator. Job logs are written by workers to
object storage, and the Gateway returns pre-signed URLs to read them.
