import pytest
from fastapi.testclient import TestClient

from llm_gateway.api import health
from llm_gateway.main import app


def test_live_returns_ok_with_request_id() -> None:
    with TestClient(app) as client:
        response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert len(response.headers["x-request-id"]) == 32


def test_ready_returns_503_when_dependencies_are_down() -> None:
    with TestClient(app) as client:
        response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "unavailable",
        "checks": {"postgres": "down", "redis": "down"},
    }


def test_ready_stays_up_without_redis(monkeypatch: pytest.MonkeyPatch) -> None:
    """The rate limits fail open, so a Redis outage must not take every replica out of the
    load balancer."""

    async def postgres_ok(engine: object) -> bool:
        return True

    monkeypatch.setattr(health, "_check_postgres", postgres_ok)
    with TestClient(app) as client:
        response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "degraded", "checks": {"postgres": "ok", "redis": "down"}}
