from pydantic import BaseModel


class Entry(BaseModel):
    """A stored answer: enough to replay it, as JSON or as a stream, and to account for it."""

    content: str
    provider: str
    model: str  # the concrete model that wrote it
    prompt_tokens: int
    completion_tokens: int
    cost: int  # nano-dollars the original call cost: what each hit saves
    source: str  # the request id that produced it, to trace a wrong answer back
    created: int  # unix seconds
