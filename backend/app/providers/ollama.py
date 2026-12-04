from time import perf_counter
from typing import Any

import httpx
from pydantic import ValidationError

from app.core.config import get_settings
from app.providers.base import ModelProvider
from app.providers.exceptions import (
    ProviderError,
    ProviderUnavailableError,
    ProviderTimeoutError,
    ModelNotFoundError,
    InferenceError,
    InvalidProviderResponseError,
)
from app.schemas.model import ModelInfo, ProviderHealth
from app.schemas.inference import (
    InferenceRequest,
    InferenceResponse,
    InferenceMetrics,
    TokenUsage,
)
from app.services.response_normalizer import normalize_response


class OllamaProvider(ModelProvider):
    """Asynchronous provider for local Ollama models."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float | None = None,
    ) -> None:
        settings = get_settings()

        self.base_url = (
            base_url or settings.ollama_base_url
        ).rstrip("/")

        self.timeout = (
            timeout
            if timeout is not None
            else settings.inference_timeout
        )

    @property
    def name(self) -> str:
        return "ollama"

    async def _request(
        self,
        method: str,
        endpoint: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute an HTTP request against Ollama."""

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout,
                trust_env=False,
            ) as client:

                response = await client.request(
                    method=method,
                    url=f"{self.base_url}{endpoint}",
                    json=payload,
                )

                if response.status_code == 404:
                    if endpoint == "/api/chat":
                        raise ModelNotFoundError(
                            "Requested model was not found."
                        )

                response.raise_for_status()

                data = response.json()

                if not isinstance(data, dict):
                    raise InvalidProviderResponseError(
                        "Expected a JSON object from Ollama."
                    )

                return data

        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                "Ollama request timed out."
            ) from exc

        except httpx.RequestError as exc:
            raise ProviderUnavailableError(
                "Unable to communicate with Ollama."
            ) from exc

        except httpx.HTTPStatusError as exc:
            raise InferenceError(
                f"Ollama returned HTTP "
                f"{exc.response.status_code}."
            ) from exc

        except ValueError as exc:
            raise InvalidProviderResponseError(
                "Ollama returned invalid JSON."
            ) from exc

    async def health_check(self) -> ProviderHealth:
        """Check Ollama service availability."""

        started_at = perf_counter()

        try:
            data = await self._request(
                "GET",
                "/api/version",
            )

            version = data.get("version")

            if not isinstance(version, str) or not version:
                raise InvalidProviderResponseError(
                    "Ollama version is missing or invalid."
                )

            return ProviderHealth(
                provider=self.name,
                available=True,
                version=version,
                latency_ms=(
                    perf_counter() - started_at
                ) * 1000,
            )

        except ProviderError as exc:
            return ProviderHealth(
                provider=self.name,
                available=False,
                latency_ms=(
                    perf_counter() - started_at
                ) * 1000,
                error=str(exc),
            )

    async def list_models(self) -> list[ModelInfo]:
        """Discover locally installed Ollama models."""

        data = await self._request(
            "GET",
            "/api/tags",
        )

        raw_models = data.get("models")

        if not isinstance(raw_models, list):
            raise InvalidProviderResponseError(
                "Ollama model list is missing or invalid."
            )

        models: list[ModelInfo] = []

        try:
            for item in raw_models:
                details = item.get("details") or {}

                models.append(
                    ModelInfo(
                        name=item["name"],
                        provider=self.name,
                        digest=item.get("digest"),
                        size_bytes=item.get("size"),
                        family=details.get("family"),
                        parameter_size=details.get(
                            "parameter_size"
                        ),
                        quantization_level=details.get(
                            "quantization_level"
                        ),
                        format=details.get("format"),
                        context_length=details.get(
                            "context_length"
                        ),
                        capabilities=item.get(
                            "capabilities"
                        ) or [],
                    )
                )

        except (
            KeyError,
            TypeError,
            AttributeError,
            ValidationError,
        ) as exc:
            raise InvalidProviderResponseError(
                "Invalid model metadata returned by Ollama."
            ) from exc

        return models

    @staticmethod
    def _ns_to_ms(
        duration: int | None,
    ) -> float | None:
        """Convert nanoseconds to milliseconds."""

        if duration is None:
            return None

        return duration / 1_000_000

    async def generate(
        self,
        request: InferenceRequest,
    ) -> InferenceResponse:
        """Execute a non-streaming chat inference request."""

        payload = {
            "model": request.model,
            "messages": [
                message.model_dump()
                for message in request.messages
            ],
            "stream": False,
            "think": False,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
                "num_ctx": request.context_window,
            },
        }

        started_at = perf_counter()

        data = await self._request(
            "POST",
            "/api/chat",
            payload,
        )

        latency_ms = (
            perf_counter() - started_at
        ) * 1000

        try:
            message = data["message"]

            if not isinstance(message, dict):
                raise InvalidProviderResponseError(
                    "Model response message must be an object."
                )

            raw_content = message["content"]

            if not isinstance(raw_content, str):
                raise InvalidProviderResponseError(
                    "Model response content must be a string."
                )

            normalized = normalize_response(raw_content)

            finish_reason = data.get("done_reason")

            if (
                not normalized.content
                and not normalized.incomplete_reasoning
            ):
                raise InvalidProviderResponseError(
                    "Model returned an empty response."
                )

            prompt_tokens = data.get(
                "prompt_eval_count"
            )

            completion_tokens = data.get(
                "eval_count"
            )

            generation_duration = data.get(
                "eval_duration"
            )

            total_tokens = None

            if (
                prompt_tokens is not None
                and completion_tokens is not None
            ):
                total_tokens = (
                    prompt_tokens + completion_tokens
                )

            tokens_per_second = None

            if (
                completion_tokens is not None
                and generation_duration is not None
                and generation_duration > 0
            ):
                tokens_per_second = (
                    completion_tokens
                    / (generation_duration / 1_000_000_000)
                )

            return InferenceResponse(
                model=data.get("model", request.model),
                provider=self.name,
                content=normalized.content,
                finish_reason=finish_reason,
                reasoning_removed=(
                    normalized.reasoning_removed
                ),
                incomplete_reasoning=(
                    normalized.incomplete_reasoning
                ),
                truncated=finish_reason == "length",
                usage=TokenUsage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                ),
                metrics=InferenceMetrics(
                    latency_ms=latency_ms,
                    load_duration_ms=self._ns_to_ms(
                        data.get("load_duration")
                    ),
                    prompt_eval_duration_ms=self._ns_to_ms(
                        data.get("prompt_eval_duration")
                    ),
                    generation_duration_ms=self._ns_to_ms(
                        generation_duration
                    ),
                    tokens_per_second=tokens_per_second,
                ),
            )

        except (
            KeyError,
            TypeError,
            ValidationError,
        ) as exc:
            raise InvalidProviderResponseError(
                "Invalid inference response from Ollama."
            ) from exc