"""Unit tests for the Streamlit dashboard helper and static safety checks."""

import re
from pathlib import Path

import httpx

from dashboard import app as dashboard_app

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_call_api_returns_none_on_connection_error(monkeypatch) -> None:
    monkeypatch.setattr(dashboard_app, "API_URL", "http://127.0.0.1:59999")
    status, body = dashboard_app.call_api("/health")
    assert status is None
    assert isinstance(body, str)
    assert len(body) > 0


def test_call_api_does_not_raise_on_422(monkeypatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=422,
            json={"detail": [{"type": "extra_forbidden", "loc": ["body", "extra"]}]},
        )

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(dashboard_app, "API_URL", "http://mock-api.local")
    status, body = dashboard_app.call_api(
        "/reorder-recommendation",
        {"on_hand_stock": 10, "extra": 1},
        transport=transport,
    )
    assert status == 422
    assert isinstance(body, dict)
    assert body["detail"][0]["type"] == "extra_forbidden"


def test_no_forbidden_reads() -> None:
    source = (REPO_ROOT / "dashboard" / "app.py").read_text(encoding="utf-8")
    sanitized = source
    for allowed_const in dashboard_app.MODEL_CARD_README_CONSTANTS:
        sanitized = sanitized.replace(allowed_const, "")

    forbidden_patterns = [
        r"data/processed",
        r"panel",
        r"mlruns",
        r"models/(?!api_manifest\.json)",
        r"data/raw",
        r"test",
    ]
    for pattern in forbidden_patterns:
        matches = re.findall(pattern, sanitized, flags=re.IGNORECASE)
        assert not matches, f"Forbidden pattern {pattern!r} matched: {matches}"


def test_no_fraud_wording() -> None:
    lines = (REPO_ROOT / "dashboard" / "app.py").read_text(encoding="utf-8").splitlines()
    for line_no, line in enumerate(lines, start=1):
        if re.search(r"\bfraud\b", line, flags=re.IGNORECASE):
            stripped = line.lstrip()
            assert stripped.startswith("#") and "forbidden" in stripped.lower(), (
                f"Disallowed 'fraud' wording at line {line_no}: {line}"
            )
