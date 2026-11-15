"""Routing rules: the admin's routing for one feature of one app.

They are stored in routing_rules and loaded with the app's key, so a change reaches every
gateway process within AUTH_CACHE_TTL_S, like a change to the rate limits.

A rule's `model` replaces whatever the client sent, tier or model id. Moving a feature to a
cheaper model then needs no change to the app. An experiment sends a share of the feature's
users to a second model, to compare cost and quality before switching.
"""

import hashlib
from dataclasses import dataclass
from typing import Literal

RouteSource = Literal["request", "rule"]  # which one named the model
Arm = Literal["control", "treatment"]


@dataclass(frozen=True, slots=True)
class Experiment:
    model: str  # a tier alias or a model id
    percent: int  # share of the feature's users, 1-99


@dataclass(frozen=True, slots=True)
class RoutingRule:
    model: str | None = None  # None: the model the request names
    experiment: Experiment | None = None


def in_treatment(experiment: Experiment, app_id: str, feature: str, user_id: str) -> bool:
    """Whether this user gets the experiment's model.

    A user always lands in the same arm, so a conversation doesn't change models half-way
    and the two arms are different people. Raising the percentage keeps the users already in.
    A new experiment model draws a new sample, so the same users don't get every experiment.
    The unit is user_id: an app that sends one id for all its traffic puts it all in one arm.
    """
    key = f"{app_id}\0{feature}\0{experiment.model}\0{user_id}".encode()
    bucket = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest()) % 100
    return bucket < experiment.percent
