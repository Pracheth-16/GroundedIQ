"""Local HTTPS smart-HTTP git server for offline GitHub-ingestion tests.

It serves bare repositories under ``root`` as ``https://github.com:<port>/<owner>/<repo>.git``
when the fetch guard is injected with a resolver that returns 127.0.0.1 and an IP policy
that allows loopback. Production code never takes this path: the injection is only
possible through ``build_services(fetch_guard=...)``.
"""

from __future__ import annotations

import http.server
import os
import shutil
import ssl
import subprocess
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

GIT_ENV = {
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
}


def git(cwd: Path, *args: str) -> str:
    env = {**os.environ, **GIT_ENV}
    for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        env.pop(key, None)
    return subprocess.run(
        ["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True
    ).stdout.strip()


@dataclass
class ServedRepo:
    work: Path  # non-bare working copy used to author commits
    bare: Path

    def commit(self, files: dict[str, str | bytes | None], message: str = "c") -> str:
        for rel, content in files.items():
            path = self.work / rel
            if content is None:
                path.unlink()
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                path.write_bytes(content)
            else:
                path.write_text(content)
        git(self.work, "add", "-A")
        git(self.work, "commit", "-q", "--allow-empty", "-m", message)
        git(self.work, "push", "-q", "origin", "HEAD:main", "--force")
        return git(self.work, "rev-parse", "HEAD")


class _Handler(http.server.BaseHTTPRequestHandler):
    root: Path
    requests: list[str]
    redirect_all = False

    def log_message(self, *_a: object) -> None:
        pass

    def _serve(self, body: bytes = b"") -> None:
        type(self).requests.append(f"{self.command} {self.path}")
        if self.redirect_all:
            self.send_response(301)
            self.send_header("Location", "https://evil.example/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        auth = self.headers.get("Authorization")
        path, _, query = self.path.partition("?")
        private = (
            (self.root / path.lstrip("/").split("/")[0] / ".private").exists()
            if path.count("/") >= 2
            else False
        )
        if (
            private and auth != "Basic eC1hY2Nlc3MtdG9rZW46c2VjcmV0LXRva2Vu"
        ):  # x-access-token:secret-token
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="t"')
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        env = {
            "GIT_PROJECT_ROOT": str(self.root),
            "GIT_HTTP_EXPORT_ALL": "1",
            "PATH_INFO": path,
            "QUERY_STRING": query,
            "REQUEST_METHOD": self.command,
            "CONTENT_TYPE": self.headers.get("Content-Type", ""),
            "CONTENT_LENGTH": str(len(body)),
            "GIT_PROTOCOL": self.headers.get("Git-Protocol", ""),
            "PATH": os.environ["PATH"],
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
        }
        out = subprocess.run(
            ["git", "http-backend"], input=body, env=env, capture_output=True
        ).stdout
        head, _, payload = out.partition(b"\r\n\r\n")
        status, headers = 200, []
        for line in head.split(b"\r\n"):
            key, _, value = line.decode().partition(":")
            if key.lower() == "status":
                status = int(value.strip().split()[0])
            elif key:
                headers.append((key, value.strip()))
        self.send_response(status)
        for key, value in headers:
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        self._serve()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        self._serve(self.rfile.read(length))


@dataclass
class GitServer:
    root: Path
    port: int
    ca_file: Path
    handler: type[_Handler]

    @property
    def requests(self) -> list[str]:
        return self.handler.requests

    def create_repo(
        self, owner: str, name: str, files: dict[str, str | bytes | None], *, private: bool = False
    ) -> ServedRepo:
        bare = self.root / owner / f"{name}.git"
        bare.parent.mkdir(parents=True, exist_ok=True)
        git(self.root, "init", "-q", "--bare", "-b", "main", str(bare))
        git(bare, "config", "uploadpack.allowAnySHA1InWant", "true")
        git(bare, "config", "http.receivepack", "false")
        if private:
            (self.root / owner / ".private").write_text("1")
        work = self.root.parent / "work" / owner / name
        work.mkdir(parents=True)
        git(work, "init", "-q", "-b", "main")
        git(work, "remote", "add", "origin", str(bare))
        repo = ServedRepo(work=work, bare=bare)
        repo.commit(files, "initial")
        return repo


def openssl_available() -> bool:
    return shutil.which("openssl") is not None


@contextmanager
def git_server(tmp: Path) -> Iterator[GitServer]:
    root = tmp / "srv"
    root.mkdir(parents=True)
    cert, key = tmp / "cert.pem", tmp / "key.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key),
         "-out", str(cert), "-days", "1", "-subj", "/CN=github.com",
         "-addext", "subjectAltName=DNS:github.com"],
        check=True, capture_output=True,
    )  # fmt: skip
    handler = type("H", (_Handler,), {"root": root, "requests": []})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(str(cert), str(key))
    server.socket = ctx.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield GitServer(root=root, port=server.server_address[1], ca_file=cert, handler=handler)
    finally:
        server.shutdown()
        server.server_close()
