# Known Limitations

## Scheduling

- Cron schedules have one-minute resolution. Sub-minute schedules are not supported.
- Missed schedules during a coordinator outage are not backfilled; only the next
  scheduled occurrence runs.
- Job dependencies (run job B after job A succeeds) are not supported.

## Scale

- A single coordinator leader handles all scheduling. Tested deployments run up to
  200 workers and 20,000 runs per hour.
- The Ledger is a single PostgreSQL primary. Read replicas are not used.

## Platform

- Workers run only on Linux x86_64 hosts. ARM workers are not supported.
- Windows container images cannot be executed.
- GPU scheduling is not supported; jobs cannot request GPUs.

## API

- There is no webhook or push notification for run completion; clients must poll
  `GET /v2/jobs/{job_id}/runs`.
- Bulk cancellation is not available; each run must be cancelled individually.
