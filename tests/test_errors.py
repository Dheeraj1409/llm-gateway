import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_gateway.errors import (
    BudgetExceededError,
    RateLimitError,
    from_upstream,
    install_error_handlers,
)
from llm_gateway.main import app as gateway_app
from llm_gateway.observability.middleware import ObservabilityMiddleware
from llm_gateway.providers.base import UpstreamError, UpstreamErrorKind
from llm_gateway.schemas.chat import ChatCompletionRequest


def make_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(ObservabilityMiddleware)
    install_error_handlers(app)

    @app.post("/chat")
    async def chat(body: ChatCompletionRequest) -> dict[str, str]:
        return {"model": body.model}

    @app.get("/rate-limited")
    async def rate_limited() -> None:
        raise RateLimitError("too many requests", retry_after_ms=6200)

    @app.get("/over-budget")
    async def over_budget() -> None:
        raise BudgetExceededError("daily budget used up")

    @app.get("/bug")
    async def bug() -> None:
        raise RuntimeError("connection string with a password")

    return app


client = TestClient(make_app(), raise_server_exceptions=False)
CHAT = {
    "model": "lite",
    "messages": [{"role": "user", "content": "hi"}],
    "gateway": {"user_id": "u1"},
}


def test_validation_error_is_400_in_openai_shape() -> None:
    response = client.post("/chat", json=CHAT | {"temperature": 3})

    assert response.status_code == 400
    assert response.json() == {
        "error": {
            "message": "temperature: Input should be less than or equal to 2",
            "type": "invalid_request_error",
            "param": "temperature",
            "code": None,
        }
    }


def test_unknown_field_is_named_in_param() -> None:
    response = client.post("/chat", json=CHAT | {"logit_bias": {}})

    assert response.status_code == 400
    assert response.json()["error"]["param"] == "logit_bias"


def test_malformed_json_is_400() -> None:
    response = client.post(
        "/chat", content=b'{"model": ', headers={"content-type": "application/json"}
    )

    assert response.status_code == 400
    assert response.json()["error"]["message"] == "request body is not valid JSON"


def test_rate_limit_says_when_to_retry() -> None:
    response = client.get("/rate-limited")

    assert response.status_code == 429
    assert response.headers["retry-after"] == "7"
    assert response.headers["retry-after-ms"] == "6200"
    assert response.json()["error"]["code"] == "rate_limit_exceeded"


def test_budget_error_tells_the_sdk_not_to_retry() -> None:
    response = client.get("/over-budget")

    assert response.status_code == 429
    assert response.headers["x-should-retry"] == "false"
    assert response.json()["error"]["code"] == "budget_exceeded"


def test_unhandled_error_hides_details() -> None:
    response = client.get("/bug")

    assert response.status_code == 500
    assert response.json()["error"] == {
        "message": "internal server error",
        "type": "server_error",
        "param": None,
        "code": None,
    }
    assert "password" not in response.text
    assert len(response.headers["x-request-id"]) == 32


def test_gateway_app_returns_unknown_paths_in_openai_shape() -> None:
    with TestClient(gateway_app) as gateway:
        response = gateway.get("/v1/nope")

    assert response.status_code == 404
    assert response.json()["error"]["message"] == "Not Found"


@pytest.mark.parametrize(
    ("kind", "status", "code"),
    [
        ("timeout", 504, "provider_timeout"),
        ("rate_limited", 503, "provider_unavailable"),
        ("bad_request", 400, "provider_rejected_request"),
        ("auth", 502, "provider_error"),
        ("not_found", 502, "provider_error"),
        ("server", 502, "provider_error"),
        ("connection", 502, "provider_error"),
        ("bad_response", 502, "provider_error"),
    ],
)
def test_upstream_errors_map_to_client_errors(
    kind: UpstreamErrorKind, status: int, code: str
) -> None:
    error = from_upstream(UpstreamError("ollama", kind, "provider's own text"))
    assert (error.status_code, error.code) == (status, code)
    assert "provider's own text" not in error.message
