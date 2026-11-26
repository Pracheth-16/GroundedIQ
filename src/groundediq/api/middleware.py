"""Pure-ASGI middleware: request IDs, access logs, body-size limit, request timeout."""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from typing import Any

import structlog
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from groundediq.logging_setup import get_logger

log = get_logger("groundediq.access")
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class _BodyTooLargeError(Exception):
    pass


async def _send_json(send: Send, status: int, body: dict[str, Any], request_id: str) -> None:
    payload = json.dumps(body).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode()),
                (b"x-request-id", request_id.encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": payload})


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp, *, max_body_bytes: int, timeout_seconds: float) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.timeout_seconds = timeout_seconds

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        incoming = headers.get("x-request-id", "")
        request_id = incoming if _REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        started = time.perf_counter()
        status_holder = {"status": 500, "started": False}

        declared = headers.get("content-length")
        if declared is not None and declared.isdigit() and int(declared) > self.max_body_bytes:
            await self._too_large(send, request_id)
            self._log(scope, 413, started)
            return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    raise _BodyTooLargeError
            return message

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                status_holder["status"] = message["status"]
                status_holder["started"] = True
                message.setdefault("headers", [])
                message["headers"] = [
                    *message["headers"],
                    (b"x-request-id", request_id.encode()),
                ]
            await send(message)

        try:
            await asyncio.wait_for(
                self.app(scope, limited_receive, send_with_id), timeout=self.timeout_seconds
            )
        except _BodyTooLargeError:
            if not status_holder["started"]:
                await self._too_large(send, request_id)
                status_holder["status"] = 413
        except TimeoutError:
            log.warning("request_timeout", timeout_seconds=self.timeout_seconds)
            if not status_holder["started"]:
                await _send_json(
                    send,
                    504,
                    {
                        "error": {
                            "code": "request_timeout",
                            "message": "The request took too long to complete.",
                            "request_id": request_id,
                        }
                    },
                    request_id,
                )
                status_holder["status"] = 504
        finally:
            self._log(scope, int(status_holder["status"]), started)
            structlog.contextvars.clear_contextvars()

    async def _too_large(self, send: Send, request_id: str) -> None:
        await _send_json(
            send,
            413,
            {
                "error": {
                    "code": "request_too_large",
                    "message": f"Request body exceeds {self.max_body_bytes} bytes.",
                    "request_id": request_id,
                }
            },
            request_id,
        )

    @staticmethod
    def _log(scope: Scope, status: int, started: float) -> None:
        # Only the path is logged: query strings and bodies may contain sensitive text.
        log.info(
            "http_request",
            method=scope.get("method"),
            path=scope.get("path"),
            status=status,
            duration_ms=round((time.perf_counter() - started) * 1000, 1),
        )
