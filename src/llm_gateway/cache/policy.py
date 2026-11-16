"""How each feature of an app is cached: the admin's cache rule, or the default.

Rules live in cache_rules and are loaded with the app's key, like routing rules, so a change
reaches every gateway process within AUTH_CACHE_TTL_S.

    mode        off, exact (the same request), or semantic (also a close enough question)
    scope       user: only the user who asked gets the answer back. app: every user of the app
    similarity  semantic only: the least cosine similarity between two questions that counts
                as the same question. Depends on the embedding model, so calibrate it per
                feature on real pairs; there is no default
    ttl_s       how long an entry is served

The default is exact matching per user. Sharing answers between users, and matching on
meaning, are each a decision about one feature's data, so the admin opts in per feature: a
question that carries one user's data (a resume, an order) must never be answered from
another user's entry.
"""

from dataclasses import dataclass
from typing import Literal

Mode = Literal["off", "exact", "semantic"]
Scope = Literal["user", "app"]
# The request's gateway.cache: auto (the feature's rule), refresh (don't read the cache, but
# store the new answer: a "regenerate" button), off (neither: a one-off with private data).
Option = Literal["auto", "refresh", "off"]

# What the cache step did with a request.
#   exact_hit, semantic_hit   served from the cache
#   miss                      looked up, nothing usable
#   unavailable               Redis failed: treated as a miss
#   refresh, bypass           the request's gateway.cache was refresh or off
#   off                       the feature's rule turns the cache off
#   tools                     the request sends tools: not cached
#   temperature               the request didn't ask for a reproducible answer (see below)
Result = Literal[
    "exact_hit",
    "semantic_hit",
    "miss",
    "unavailable",
    "refresh",
    "bypass",
    "off",
    "tools",
    "temperature",
]
HITS: frozenset[Result] = frozenset({"exact_hit", "semantic_hit"})

# For a semantic feature, whether the vector search ran, or why not (the request was still
# matched exactly). not_user: the last message isn't the user's text. too_long: longer than
# the embedder takes. no_embedder: none loaded. shed: the embedder was busy. failed: it raised.
Semantic = Literal["searched", "not_user", "too_long", "no_embedder", "shed", "failed"]

# A request is cached only if it asked for a reproducible answer: a temperature at most this,
# or a fixed seed. Unset means the provider's default, 0.8-1.0: the client asked for a
# sample, and two calls are meant to differ.
MAX_TEMPERATURE = 0.5
DEFAULT_TTL_S = 3600
MAX_TTL_S = 30 * 24 * 3600


@dataclass(frozen=True, slots=True)
class CachePolicy:
    mode: Mode = "exact"
    scope: Scope = "user"
    similarity: float | None = None  # required for semantic
    ttl_s: int = DEFAULT_TTL_S

    def __post_init__(self) -> None:
        if self.mode == "semantic" and self.similarity is None:
            raise ValueError("semantic caching needs a similarity threshold")
        if self.similarity is not None and not 0 < self.similarity <= 1:
            raise ValueError("similarity must be above 0 and at most 1")
        if not 0 < self.ttl_s <= MAX_TTL_S:
            raise ValueError(f"ttl_s must be from 1 to {MAX_TTL_S}")


DEFAULT_POLICY = CachePolicy()
