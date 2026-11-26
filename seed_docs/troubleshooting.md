# Troubleshooting Tessera

## Submissions fail with 503 COORDINATOR_UNAVAILABLE

No coordinator currently holds the leader lease. This is expected for up to one lease
period (15 seconds) during failover. If it persists:

1. Check that at least one coordinator process is running.
2. Check that coordinators can reach the Ledger database.
3. Look for `lease renewal failed` in coordinator logs; this usually means the Ledger
   connection pool is exhausted.

## Runs stay in PENDING

A run stays `PENDING` when no worker has a free slot or the tenant is over its fair
share. Check the number of free slots with `tessera workers list`. Increase
`TESSERA_WORKER_SLOTS` or add workers. Runs with priority 0 may wait behind
higher-priority runs indefinitely during sustained load.

## Workers are marked LOST

A worker is marked `LOST` after missing three heartbeats (30 seconds). Common causes
are network partitions between the worker and the coordinator, or the worker host
running out of memory. Check the worker's system log for OOM-killer messages.

## Job exits with code 137

Exit code 137 means the process received `SIGKILL`. This happens when a job exceeds
its memory limit or when it ignores `SIGTERM` during cancellation and is killed after
the 30-second grace period.

## Gateway returns 504

The coordinator did not answer within the Gateway's upstream timeout (10 seconds by
default, `TESSERA_UPSTREAM_TIMEOUT`). This usually indicates coordinator overload. A
504 does not mean the job failed: check the run state before resubmitting.

## Exit code 78 at startup

Exit code 78 indicates a configuration error. The service logs the name of the
invalid variable before exiting.
