from __future__ import annotations

import logging

import pytest

from groundediq.logging_setup import configure_logging, get_logger, redact_text, redact_value


@pytest.mark.parametrize(
    ("raw", "secret"),
    [
        ("cloning https://user:ghp_abcdef123456@github.com/x/y", "ghp_abcdef123456"),
        ("postgresql+psycopg://gkb:supersecret@db:5432/gkb", "supersecret"),
        ("Authorization: Bearer xai-ABCDEFGHIJKLMNOP", "ABCDEFGHIJKLMNOP"),
        ("header Basic dXNlcjpwYXNzd29yZA==", "dXNlcjpwYXNzd29yZA"),
        ("key xai-0123456789abcdef in text", "0123456789abcdef"),
        ("url?api_key=s3cr3t&x=1", "s3cr3t"),
    ],
)
def test_redact_text_removes_credentials(raw: str, secret: str) -> None:
    assert secret not in redact_text(raw)


def test_redact_value_masks_sensitive_keys_recursively() -> None:
    data = {"XAI_API_KEY": "xai-123", "nested": {"password": "p", "ok": "fine"}, "token": ["a"]}
    out = redact_value("root", data)
    assert out == {
        "XAI_API_KEY": "***",
        "nested": {"password": "***", "ok": "fine"},
        "token": "***",
    }


def test_structured_logs_are_redacted(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", "json")
    get_logger("t").info(
        "connecting https://bob:hunter2pass@example.com", api_key="xai-zzz", detail="ok"
    )
    logging.getLogger("stdlib").warning("dsn=postgresql://u:topsecret@h/db")
    err = capsys.readouterr().err
    assert "hunter2pass" not in err and "xai-zzz" not in err and "topsecret" not in err
    assert '"detail": "ok"' in err


def test_logs_never_go_to_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", "json")
    get_logger("t").info("hello")
    captured = capsys.readouterr()
    assert captured.out == "" and "hello" in captured.err
