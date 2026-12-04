from pydantic import BaseModel, Field


class ModelInfo(BaseModel):
    """Metadata describing an available language model."""

    name: str
    provider: str

    digest: str | None = None
    size_bytes: int | None = Field(default=None, ge=0)

    family: str | None = None
    parameter_size: str | None = None
    quantization_level: str | None = None
    format: str | None = None

    context_length: int | None = Field(default=None, gt=0)

    capabilities: list[str] = Field(default_factory=list)


class ProviderHealth(BaseModel):
    """Current availability status of a model provider."""

    provider: str
    available: bool
    version: str | None = None

    latency_ms: float | None = Field(default=None, ge=0)

    error: str | None = None