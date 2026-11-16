"""What a cached answer is filed under.

Everything that changes the answer must match exactly: the app, the feature, the user (for
user-scoped features), the concrete model, the sampling parameters and the whole conversation
before the last message. That is the context. The last message is the question: the exact key
adds it to the context, and semantic matching compares it by meaning, but only against entries
with the same context. So "yes, do that" never matches across conversations, and a different
system prompt never shares answers.

Fields that don't change the answer are left out: stream, stream_options, the gateway options
other than feature and user. max_tokens and max_completion_tokens are one output cap.
"""

import hashlib
from dataclasses import dataclass

from pydantic_core import to_json

from llm_gateway.cache.policy import CachePolicy
from llm_gateway.limits import tokens
from llm_gateway.schemas.chat import ChatCompletionRequest

# Request fields that change the answer, besides the model and the messages.
_PARAMS = {
    "temperature",
    "top_p",
    "stop",
    "seed",
    "response_format",
    "tool_choice",
    "parallel_tool_calls",
}


@dataclass(frozen=True, slots=True)
class Fingerprint:
    context: str  # hex: everything but the last message
    exact: str  # hex: the context and the last message


def fingerprint(
    app_id: str,
    feature: str,
    user_id: str,
    policy: CachePolicy,
    req: ChatCompletionRequest,
    model: str,
) -> Fingerprint:
    params = req.model_dump(include=_PARAMS, exclude_none=True, by_alias=True)
    user = user_id if policy.scope == "user" else ""
    head = to_json(
        [app_id, feature, user, model, tokens.output_cap(req), params, req.messages[:-1]],
        exclude_none=True,
        by_alias=True,
    )
    last = to_json(req.messages[-1], exclude_none=True)
    context = hashlib.blake2b(head, digest_size=16)
    exact = context.copy()
    exact.update(b"\0" + last)
    return Fingerprint(context.hexdigest(), exact.hexdigest())
