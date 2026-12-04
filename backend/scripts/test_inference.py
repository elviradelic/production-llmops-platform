import asyncio

from app.core.config import get_settings
from app.providers.exceptions import ProviderError
from app.providers.ollama import OllamaProvider
from app.schemas.inference import (
    ChatMessage,
    InferenceRequest,
)


async def main() -> None:
    """Execute a live inference smoke test."""

    settings = get_settings()
    provider = OllamaProvider()

    request = InferenceRequest(
        model=settings.default_model,
        messages=[
            ChatMessage(
                role="system",
                content=(
                    "You are a technical assistant. "
                    "Provide concise and accurate answers."
                ),
            ),
            ChatMessage(
                role="user",
                content=(
                    "Explain the difference between "
                    "Kubernetes liveness and readiness "
                    "probes in three short sentences."
                ),
            ),
        ],
        temperature=0.1,
        max_tokens=256,
        context_window=settings.model_context_window,
    )

    print("Starting inference request...")
    print(f"Provider: {provider.name}")
    print(f"Model: {request.model}")
    print(f"Context window: {request.context_window}")
    print(f"Maximum output tokens: {request.max_tokens}")

    try:
        response = await provider.generate(request)

    except ProviderError as exc:
        raise SystemExit(
            f"Inference failed: {exc}"
        ) from exc

    print("\n=== MODEL RESPONSE ===")
    print(response.content)

    print("\n=== TOKEN USAGE ===")
    print(response.usage.model_dump_json(indent=2))

    print("\n=== PERFORMANCE METRICS ===")
    print(response.metrics.model_dump_json(indent=2))

    print("\n=== FULL RESPONSE ===")
    print(response.model_dump_json(indent=2))

    if not response.content.strip():
        raise SystemExit("Inference returned an empty response.")

    print("\nInference completed successfully.")


if __name__ == "__main__":
    asyncio.run(main())