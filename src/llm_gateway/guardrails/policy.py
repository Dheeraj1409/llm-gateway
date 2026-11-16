"""What each feature of an app checks in a chat request before anything else sees it, and in the
answer before the app gets it.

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
    leaks      personal data in the answer that the request didn't hold (guardrails/leaks.py):
               the model made it up or remembered it. flag: logged, counted and named in
               x-gateway-flagged; the answer goes as it is. redact: each value is replaced by
               [PHONE_REDACTED] and the like. block: the answer is withheld (a stream stops before
               the value) and ends with finish_reason "content_filter". off: not looked for
    format     for requests with a response_format: whether the answer is the JSON it asked for
               (guardrails/formats.py). reprompt: if not, the model is asked once more, and the
               second answer goes out (flagged, if it's no better). flag: no second call. off:
               not checked. Streams are checked at the end and only flagged: by then the answer
               has gone out

The default masks and restores, and flags. Restoring by default shows the app nothing new: it
sent those values. Masking is about who else sees them: the provider, our telemetry, the cache.
Injections and leaks are flagged rather than blocked because their detectors are lists of
phrases and patterns: their false positives on a feature's real traffic are unknown until the
flags have been looked at, and a block is a failed request for a user who did nothing wrong. A
model's answer holds more numbers and addresses than users' questions do (order numbers, a
shop's contact email), so a feature whose text gets published should redact.

Rules live in guardrail_rules and are loaded with the app's key, like cache rules, so a change
reaches every gateway process within AUTH_CACHE_TTL_S.
"""

from dataclasses import dataclass
from typing import Literal

from llm_gateway.guardrails.scan import normalize_phrase

PiiMode = Literal["mask", "off"]
Action = Literal["off", "flag", "block"]
LeakAction = Literal["off", "flag", "redact", "block"]
FormatAction = Literal["off", "flag", "reprompt"]

MAX_DENY_PHRASES = 100
MAX_PHRASE_CHARS = 200


@dataclass(frozen=True, slots=True)
class GuardrailPolicy:
    pii: PiiMode = "mask"
    restore: bool = True
    injection: Action = "flag"
    deny: tuple[str, ...] = ()  # normalized (scan.normalize_phrase)
    leaks: LeakAction = "flag"
    format: FormatAction = "reprompt"

    def __post_init__(self) -> None:
        if len(self.deny) > MAX_DENY_PHRASES:
            raise ValueError(f"at most {MAX_DENY_PHRASES} deny phrases")
        for phrase in self.deny:
            if not phrase or len(phrase) > MAX_PHRASE_CHARS or phrase != normalize_phrase(phrase):
                raise ValueError(f"deny phrases are normalized and 1-{MAX_PHRASE_CHARS} chars")


DEFAULT_GUARDRAILS = GuardrailPolicy()
