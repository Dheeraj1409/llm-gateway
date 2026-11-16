"""Admin-key authentication for the admin API. Every route under /api needs one."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Annotated

import structlog
from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from llm_gateway.admin.queries import AdminKey
from llm_gateway.auth import keys
from llm_gateway.errors import AuthenticationError
from llm_gateway.observability.timeline import Timeline

FindAdmin = Callable[[bytes], Awaitable[AdminKey | None]]

# Every admin request starts with this lookup, so a Postgres that hangs (accepts connections and
# never answers) gets a 503 within this long rather than a request that never ends.
LOOKUP_TIMEOUT_S = 5.0

_bearer = HTTPBearer(auto_error=False, description=f"An admin key ({keys.ADMIN_PREFIX}...)")


async def authenticate(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> AdminKey:
    if credentials is None:
        raise AuthenticationError(
            "missing admin key: send it as 'Authorization: Bearer <key>'", code="missing_api_key"
        )
    secret = credentials.credentials
    if not keys.is_well_formed(secret, keys.ADMIN_PREFIX):
        # An app key is never an admin key, even a valid one.
        raise AuthenticationError(f"invalid admin key: admin keys start with {keys.ADMIN_PREFIX!r}")
    find: FindAdmin = request.app.state.find_admin
    timeline: Timeline = request.state.timeline
    with timeline.step("auth"):
        async with asyncio.timeout(LOOKUP_TIMEOUT_S):  # TimeoutError: a 503 (admin/app.py)
            admin = await find(keys.digest(secret))
    if admin is None:
        raise AuthenticationError("invalid or revoked admin key")
    # Every later log line of the request names the admin: the audit trail of admin.change.
    structlog.contextvars.bind_contextvars(admin=admin.name, admin_key_id=str(admin.id))
    return admin


Admin = Annotated[AdminKey, Depends(authenticate)]
