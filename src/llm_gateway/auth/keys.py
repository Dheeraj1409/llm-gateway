"""App key format: "gwk_" + 43 url-safe characters (32 random bytes).

The prefix lets secret scanners spot a leaked key, and lets the gateway reject a key that
isn't one of ours (an OpenAI key sent by mistake) without a database lookup.

Keys are stored as SHA-256, not bcrypt/argon2. Slow hashes protect low-entropy passwords
from guessing; 256 random bits can't be guessed, and a slow hash would cost tens of
milliseconds on every cache miss. A fast hash also lets the lookup be a plain index match
on the hash: comparison timing then depends on the hash of the attacker's input, which
tells them nothing about any stored key.
"""

import hashlib
import secrets
from collections.abc import Mapping
from dataclasses import dataclass, field
from uuid import UUID

from llm_gateway.cache.policy import CachePolicy
from llm_gateway.guardrails.policy import GuardrailPolicy
from llm_gateway.limits.budget import Budgets
from llm_gateway.limits.rate import RateLimits
from llm_gateway.routing.rules import RoutingRule

PREFIX = "gwk_"
_RANDOM_BYTES = 32
_LENGTH = len(PREFIX) + 43  # base64 of 32 bytes, without padding
_DISPLAY_LENGTH = len(PREFIX) + 8


@dataclass(frozen=True, slots=True)
class AppKey:
    """The authenticated caller: which key, the app it belongs to, and that app's limits,
    budgets, routing rules, cache rules and guardrail rules."""

    key_id: UUID
    app_id: str
    limits: RateLimits = RateLimits()
    budgets: Budgets = Budgets()
    routing: Mapping[str, RoutingRule] = field(default_factory=dict[str, RoutingRule])  # by feature
    caching: Mapping[str, CachePolicy] = field(default_factory=dict[str, CachePolicy])  # by feature
    guardrails: Mapping[str, GuardrailPolicy] = field(
        default_factory=dict[str, GuardrailPolicy]
    )  # by feature


@dataclass(frozen=True, slots=True)
class NewKey:
    secret: str  # shown once, to whoever created the key
    digest: bytes
    prefix: str


def generate() -> NewKey:
    secret = PREFIX + secrets.token_urlsafe(_RANDOM_BYTES)
    return NewKey(secret=secret, digest=digest(secret), prefix=secret[:_DISPLAY_LENGTH])


def digest(secret: str) -> bytes:
    return hashlib.sha256(secret.encode()).digest()


def is_well_formed(secret: str) -> bool:
    return len(secret) == _LENGTH and secret.startswith(PREFIX)
