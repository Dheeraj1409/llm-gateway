"""App-key authentication for the /v1 routes. /health stays open for load balancers."""

from typing import Annotated

import structlog
from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from llm_gateway.auth import keys
from llm_gateway.auth.keys import AppKey
from llm_gateway.errors import AuthenticationError

# auto_error=False: FastAPI's own error isn't in our envelope. Also adds the key to /docs.
_bearer = HTTPBearer(auto_error=False, description=f"A gateway app key ({keys.PREFIX}...)")


async def authenticate(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> AppKey:
    if credentials is None:
        raise AuthenticationError(
            "missing API key: send it as 'Authorization: Bearer <key>'", code="missing_api_key"
        )
    if not keys.is_well_formed(credentials.credentials):
        raise AuthenticationError(f"invalid API key: gateway keys start with {keys.PREFIX!r}")
    key = await request.app.state.keys.find(credentials.credentials)
    if key is None:
        raise AuthenticationError("invalid or revoked API key")
    # Every later log line of this request, including the middleware's, names the caller.
    structlog.contextvars.bind_contextvars(app_id=key.app_id, key_id=str(key.key_id))
    return key


Caller = Annotated[AppKey, Depends(authenticate)]
