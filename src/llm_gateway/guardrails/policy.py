"""What each feature of an app checks in a chat request before anything else sees it.

    pii        mask: personal data (guardrails/pii.py) is swapped for placeholders before the
               router, the cache, the provider, the logs or the traces see the request.
               off: the request goes as it came, e.g. for a feature that must read the values
    restore    on: placeholders in the answer are swapped back, so the app gets the answer it
               would have got without masking. off: the app gets the placeholders, e.g. for
               text that gets published, which must never carry anyone's phone number
    injection  flag: a likely prompt injection is logged and counted, and the response says so
               in x-gateway-flagged; the request goes through. block: refused with a 400.
               off: not looked for
    deny       phrases the feature refuses to take from a user (400 disallowed_request)

The default masks and restores, and flags. Restoring by default shows the app nothing new: it
sent those values. Masking is about who else sees them: the provider, our telemetry, the cache.
Injections are flagged rather than blocked because the detector is a list of phrases (see
guardrails/scan.py): its false positives on a feature's real traffic are unknown until the
flags have been looked at, and a block is a failed request for a user who did nothing wrong.

Rules live in guardrail_rules and are loaded with the app's key, like cache rules, so a change
reaches every gateway process within AUTH_CACHE_TTL_S.
"""

from dataclasses import dataclass
from typing import Literal

from llm_gateway.guardrails.scan import normalize_phrase

PiiMode = Literal["mask", "off"]
Action = Literal["off", "flag", "block"]

MAX_DENY_PHRASES = 100
MAX_PHRASE_CHARS = 200


@dataclass(frozen=True, slots=True)
class GuardrailPolicy:
    pii: PiiMode = "mask"
    restore: bool = True
    injection: Action = "flag"
    deny: tuple[str, ...] = ()  # normalized (scan.normalize_phrase)

    def __post_init__(self) -> None:
        if len(self.deny) > MAX_DENY_PHRASES:
            raise ValueError(f"at most {MAX_DENY_PHRASES} deny phrases")
        for phrase in self.deny:
            if not phrase or len(phrase) > MAX_PHRASE_CHARS or phrase != normalize_phrase(phrase):
                raise ValueError(f"deny phrases are normalized and 1-{MAX_PHRASE_CHARS} chars")


DEFAULT_GUARDRAILS = GuardrailPolicy()
