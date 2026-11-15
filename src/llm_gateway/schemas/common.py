from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    """Base for every request model: a field we don't support is a 400, never silently dropped."""

    model_config = ConfigDict(extra="forbid")


class GatewayOptions(StrictModel):
    """Gateway-only request fields. Kept under one `gateway` key so a future OpenAI field
    with the same name can never collide with them."""

    # Opaque id chosen by the app. Ask apps to send a hash, not an email: it ends up in
    # logs, traces and Redis keys.
    user_id: str = Field(min_length=1, max_length=128)
    # Becomes a metrics label, so it is restricted to a short slug.
    feature: str = Field(default="default", pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
