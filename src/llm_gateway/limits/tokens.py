"""Token counts known before the provider answers, for the tokens-per-minute limits.

No tokenizer on the hot path: each model family has its own, and a limit only needs a number
that the provider's real count corrects once the call ends (see limits/rate.py). About 4
characters per token holds for English with the common tokenizers. Scripts such as Devanagari
take more tokens per character, so those requests are under-counted until the correction.
"""

from pydantic_core import to_json

from llm_gateway.schemas.chat import AssistantMessage, ChatCompletionRequest, Content
from llm_gateway.schemas.embeddings import EmbeddingRequest

CHARS_PER_TOKEN = 4
TOKENS_PER_MESSAGE = 4  # what a chat template adds around each message: role, separators


def from_chars(chars: int) -> int:
    return -(-chars // CHARS_PER_TOKEN)


def chat_prompt(req: ChatCompletionRequest) -> int:
    chars = 0
    for message in req.messages:
        chars += _chars(message.content)
        if isinstance(message, AssistantMessage):
            for call in message.tool_calls or ():
                chars += len(call.function.name) + len(call.function.arguments)
    if req.tools:
        chars += len(to_json(req.tools, exclude_none=True))  # the model sees the schemas too
    return from_chars(chars) + TOKENS_PER_MESSAGE * len(req.messages)


def output_cap(req: ChatCompletionRequest) -> int:
    """The most output the client allowed, or 0 if it set no cap: then the output is charged
    only once the provider has counted it."""
    return req.max_completion_tokens or req.max_tokens or 0


def embedding_input(req: EmbeddingRequest) -> int:
    inputs = [req.input] if isinstance(req.input, str) else req.input
    return sum(from_chars(len(text)) for text in inputs)


def _chars(content: Content | None) -> int:
    if content is None:
        return 0
    if isinstance(content, str):
        return len(content)
    return sum(len(part.text) for part in content)
