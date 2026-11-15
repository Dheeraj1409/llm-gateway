"""POST /v1/embeddings, in OpenAI's shape."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from llm_gateway.schemas.common import GatewayOptions, StrictModel

EmbeddingInput = Annotated[str, Field(min_length=1)]


class EmbeddingRequest(StrictModel):
    model: str = Field(min_length=1)
    # Token-id arrays are not accepted: token ids only mean something to one tokenizer.
    input: EmbeddingInput | Annotated[list[EmbeddingInput], Field(min_length=1, max_length=2048)]
    gateway: GatewayOptions
    # The OpenAI Python SDK sends "base64" unless the caller picks a format, so both are needed.
    encoding_format: Literal["float", "base64"] = "float"
    dimensions: int | None = Field(default=None, ge=1)


class Embedding(BaseModel):
    object: Literal["embedding"] = "embedding"
    index: int
    # A str is base64 of little-endian float32 values, used when encoding_format="base64".
    embedding: list[float] | str


class EmbeddingUsage(BaseModel):
    prompt_tokens: int
    total_tokens: int


class EmbeddingResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[Embedding]
    model: str
    usage: EmbeddingUsage
