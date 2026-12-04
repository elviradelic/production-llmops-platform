from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """A message submitted to a language model."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class InferenceRequest(BaseModel):
    """Provider-independent inference request."""

    model: str = Field(min_length=1)

    messages: list[ChatMessage] = Field(min_length=1)

    temperature: float = Field(default=0.2, ge=0, le=2)

    max_tokens: int = Field(default=512, gt=0)

    context_window: int = Field(default=4096, gt=0)


class TokenUsage(BaseModel):
    """Token consumption reported by a model provider."""

    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class InferenceMetrics(BaseModel):
    """Performance metrics collected during inference."""

    latency_ms: float = Field(ge=0)

    load_duration_ms: float | None = Field(default=None, ge=0)

    prompt_eval_duration_ms: float | None = Field(
        default=None, ge=0
    )

    generation_duration_ms: float | None = Field(
        default=None, ge=0
    )

    tokens_per_second: float | None = Field(
        default=None, ge=0
    )

class InferenceResponse(BaseModel):
    """Normalized response returned by a model provider."""

    model: str
    provider: str
    content: str

    finish_reason: str | None = None

    reasoning_removed: bool = False
    incomplete_reasoning: bool = False
    truncated: bool = False

    usage: TokenUsage
    metrics: InferenceMetrics
