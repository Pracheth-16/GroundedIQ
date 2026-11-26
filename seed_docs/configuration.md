# Tessera Configuration

Tessera services read configuration from environment variables. Unknown variables are
ignored; invalid values stop the service at startup with exit code 78.

## Coordinator settings

| Variable | Default | Description |
|---|---|---|
| `TESSERA_LEDGER_URL` | none (required) | PostgreSQL connection string for the Ledger |
| `TESSERA_GRPC_PORT` | `7400` | Port the coordinator listens on for Gateway and worker traffic |
| `TESSERA_LEASE_SECONDS` | `15` | Leader lease duration |
| `TESSERA_MAX_ACTIVE_JOBS` | `500` | Maximum active jobs per tenant |

## Worker settings

| Variable | Default | Description |
|---|---|---|
| `TESSERA_COORDINATOR_ADDR` | none (required) | Host and port of the coordinator |
| `TESSERA_WORKER_SLOTS` | `4` | Number of concurrent runs per worker |
| `TESSERA_SANDBOX` | `gvisor` | Sandbox runtime: `gvisor` or `firecracker` |
| `TESSERA_WORKER_TIMEOUT_GRACE` | `30` | Seconds between SIGTERM and SIGKILL on cancellation |

## Gateway settings

| Variable | Default | Description |
|---|---|---|
| `TESSERA_HTTP_PORT` | `8443` | HTTPS port for the public API |
| `TESSERA_TLS_CERT` / `TESSERA_TLS_KEY` | none (required) | TLS certificate and key paths |
| `TESSERA_UPSTREAM_TIMEOUT` | `10` | Seconds before an upstream coordinator call times out |
| `TESSERA_RATE_LIMIT_PER_MINUTE` | `600` | Requests per minute per token |

## Ledger database

The Ledger requires PostgreSQL 15 or newer. The default port is 5432. The coordinator
opens at most 20 database connections (`TESSERA_LEDGER_POOL_SIZE`).

## Logging

All services log JSON to standard error. Set `TESSERA_LOG_LEVEL` to `debug`, `info`
(default), `warn`, or `error`. Job payloads are never logged.

## Example worker configuration

```bash
export TESSERA_COORDINATOR_ADDR=coordinator.internal:7400
export TESSERA_WORKER_SLOTS=8
export TESSERA_SANDBOX=firecracker
```
