# Tessera Security Policy

## Authentication

Clients authenticate to the Gateway with bearer tokens. Tokens are opaque 32-byte
random values, shown once at creation, and stored only as SHA-256 hashes. Tokens
expire after 90 days. Administrators can revoke a token immediately; revocation takes
effect within 60 seconds on every Gateway instance.

## Authorization

Every token belongs to exactly one tenant. A token can only read and modify jobs of its
own tenant. Requests for another tenant's job return `404 JOB_NOT_FOUND` rather than
`403`, so job IDs cannot be probed.

Tessera defines three roles:

- `viewer`: read jobs, runs and logs.
- `operator`: everything a viewer can do, plus submit and cancel runs.
- `admin`: everything an operator can do, plus manage tokens and tenant quotas.

## Transport security

The Gateway only serves HTTPS with TLS 1.2 or newer. Coordinator and worker traffic
uses mutual TLS with certificates issued by an internal certificate authority.
Certificates are rotated every 30 days.

## Sandbox isolation

Job runs execute inside gVisor sandboxes by default. Sandboxes have no network access
unless the job sets `network: egress`, and they never receive coordinator credentials.
Each run gets a fresh filesystem that is destroyed when the run finishes.

## Secrets

Job secrets are stored encrypted with AES-256-GCM in the Ledger. They are injected as
environment variables at run start and are redacted from logs and from the API.

## Reporting vulnerabilities

Report vulnerabilities privately to the security team. The team acknowledges reports
within 2 business days and aims to ship fixes for critical issues within 14 days.
