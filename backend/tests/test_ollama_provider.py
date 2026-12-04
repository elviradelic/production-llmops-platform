import json

import httpx
import pytest

from app.providers.exceptions import (
    InferenceError,
    InvalidProviderResponseError,
    ModelNotFoundError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from app.providers.ollama import OllamaProvider
from app.schemas.inference import (
    ChatMessage,
    InferenceRequest,
)


@pytest.fixture
def provider():
    return OllamaProvider(
        base_url="http://ollama.test",
        timeout=5.0,
    )


@pytest.fixture
def inference_request():
    return InferenceRequest(
        model="qwen3:4b",
        messages=[
            ChatMessage(
                role="user",
                content="Explain Kubernetes.",
            )
        ],
        temperature=0.1,
        max_tokens=128,
        context_window=4096,
    )


@pytest.fixture
def mock_http(monkeypatch):
    """Replace real HTTP communication with MockTransport."""

    original_client = httpx.AsyncClient

    def install(handler):
        transport = httpx.MockTransport(handler)

        def create_client(*args, **kwargs):
            kwargs["transport"] = transport

            return original_client(*args, **kwargs)

        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            create_client,
        )

    return install


def make_inference_response(
    content="Kubernetes is a container orchestration platform.",
    finish_reason="stop",
):
    return {
        "model": "qwen3:4b",
        "message": {
            "role": "assistant",
            "content": content,
        },
        "done": True,
        "done_reason": finish_reason,
        "prompt_eval_count": 20,
        "eval_count": 40,
        "load_duration": 100_000_000,
        "prompt_eval_duration": 200_000_000,
        "eval_duration": 2_000_000_000,
    }


def test_provider_name(provider):
    assert provider.name == "ollama"


@pytest.mark.asyncio
async def test_health_check_success(provider, mock_http):
    def handler(request):
        assert request.url.path == "/api/version"

        return httpx.Response(
            200,
            json={"version": "test-version"},
        )

    mock_http(handler)

    result = await provider.health_check()

    assert result.available is True
    assert result.provider == "ollama"
    assert result.version == "test-version"
    assert result.latency_ms >= 0
    assert result.error is None


@pytest.mark.asyncio
async def test_health_check_unavailable(provider, mock_http):
    def handler(request):
        raise httpx.ConnectError(
            "Connection refused",
            request=request,
        )

    mock_http(handler)

    result = await provider.health_check()

    assert result.available is False
    assert result.error is not None


@pytest.mark.asyncio
async def test_health_check_invalid_response(provider, mock_http):
    mock_http(
        lambda request: httpx.Response(
            200,
            json={"unexpected": "value"},
        )
    )

    result = await provider.health_check()

    assert result.available is False


@pytest.mark.asyncio
async def test_list_models(provider, mock_http):
    mock_http(
        lambda request: httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "qwen3:4b",
                        "digest": "test-digest",
                        "size": 2_500_000_000,
                        "details": {
                            "family": "qwen3",
                            "format": "gguf",
                            "parameter_size": "4.0B",
                            "quantization_level": "Q4_K_M",
                            "context_length": 262144,
                        },
                        "capabilities": ["completion"],
                    }
                ]
            },
        )
    )

    models = await provider.list_models()

    assert len(models) == 1
    assert models[0].name == "qwen3:4b"
    assert models[0].provider == "ollama"
    assert models[0].digest == "test-digest"
    assert models[0].context_length == 262144


@pytest.mark.asyncio
async def test_empty_model_list(provider, mock_http):
    mock_http(
        lambda request: httpx.Response(
            200,
            json={"models": []},
        )
    )

    result = await provider.list_models()

    assert result == []


@pytest.mark.asyncio
async def test_invalid_model_list(provider, mock_http):
    mock_http(
        lambda request: httpx.Response(
            200,
            json={"models": "invalid"},
        )
    )

    with pytest.raises(InvalidProviderResponseError):
        await provider.list_models()


@pytest.mark.asyncio
async def test_generate_success(
    provider,
    inference_request,
    mock_http,
):
    def handler(request):
        assert request.method == "POST"
        assert request.url.path == "/api/chat"

        payload = json.loads(request.content)

        assert payload["model"] == "qwen3:4b"
        assert payload["stream"] is False
        assert payload["think"] is False
        assert payload["options"]["num_ctx"] == 4096
        assert payload["options"]["num_predict"] == 128

        return httpx.Response(
            200,
            json=make_inference_response(),
        )

    mock_http(handler)

    result = await provider.generate(inference_request)

    assert result.provider == "ollama"
    assert result.model == "qwen3:4b"
    assert result.content
    assert result.finish_reason == "stop"
    assert result.truncated is False


@pytest.mark.asyncio
async def test_token_usage(
    provider,
    inference_request,
    mock_http,
):
    mock_http(
        lambda request: httpx.Response(
            200,
            json=make_inference_response(),
        )
    )

    result = await provider.generate(inference_request)

    assert result.usage.prompt_tokens == 20
    assert result.usage.completion_tokens == 40
    assert result.usage.total_tokens == 60


@pytest.mark.asyncio
async def test_performance_metrics(
    provider,
    inference_request,
    mock_http,
):
    mock_http(
        lambda request: httpx.Response(
            200,
            json=make_inference_response(),
        )
    )

    result = await provider.generate(inference_request)

    assert result.metrics.latency_ms >= 0
    assert result.metrics.load_duration_ms == 100.0
    assert result.metrics.prompt_eval_duration_ms == 200.0
    assert result.metrics.generation_duration_ms == 2000.0
    assert result.metrics.tokens_per_second == 20.0


@pytest.mark.asyncio
async def test_reasoning_normalization(
    provider,
    inference_request,
    mock_http,
):
    mock_http(
        lambda request: httpx.Response(
            200,
            json=make_inference_response(
                "<think>Reasoning</think>Final answer."
            ),
        )
    )

    result = await provider.generate(inference_request)

    assert result.content == "Final answer."
    assert result.reasoning_removed is True


@pytest.mark.asyncio
async def test_incomplete_reasoning(
    provider,
    inference_request,
    mock_http,
):
    mock_http(
        lambda request: httpx.Response(
            200,
            json=make_inference_response(
                "<think>Unfinished reasoning",
                finish_reason="length",
            ),
        )
    )

    result = await provider.generate(inference_request)

    assert result.content == ""
    assert result.incomplete_reasoning is True
    assert result.truncated is True


@pytest.mark.asyncio
async def test_truncated_response(
    provider,
    inference_request,
    mock_http,
):
    mock_http(
        lambda request: httpx.Response(
            200,
            json=make_inference_response(
                "An incomplete answer",
                finish_reason="length",
            ),
        )
    )

    result = await provider.generate(inference_request)

    assert result.truncated is True
    assert result.finish_reason == "length"


@pytest.mark.asyncio
async def test_missing_metrics(
    provider,
    inference_request,
    mock_http,
):
    mock_http(
        lambda request: httpx.Response(
            200,
            json={
                "model": "qwen3:4b",
                "message": {
                    "content": "Valid response."
                },
                "done_reason": "stop",
            },
        )
    )

    result = await provider.generate(inference_request)

    assert result.usage.prompt_tokens is None
    assert result.usage.completion_tokens is None
    assert result.usage.total_tokens is None
    assert result.metrics.tokens_per_second is None


@pytest.mark.asyncio
async def test_empty_response(
    provider,
    inference_request,
    mock_http,
):
    mock_http(
        lambda request: httpx.Response(
            200,
            json=make_inference_response(""),
        )
    )

    with pytest.raises(InvalidProviderResponseError):
        await provider.generate(inference_request)


@pytest.mark.asyncio
async def test_invalid_json(
    provider,
    inference_request,
    mock_http,
):
    mock_http(
        lambda request: httpx.Response(
            200,
            text="Not valid JSON",
        )
    )

    with pytest.raises(InvalidProviderResponseError):
        await provider.generate(inference_request)


@pytest.mark.asyncio
async def test_model_not_found(
    provider,
    inference_request,
    mock_http,
):
    mock_http(
        lambda request: httpx.Response(
            404,
            json={"error": "Model not found"},
        )
    )

    with pytest.raises(ModelNotFoundError):
        await provider.generate(inference_request)


@pytest.mark.asyncio
async def test_inference_server_error(
    provider,
    inference_request,
    mock_http,
):
    mock_http(
        lambda request: httpx.Response(
            500,
            json={"error": "Internal server error"},
        )
    )

    with pytest.raises(InferenceError):
        await provider.generate(inference_request)


@pytest.mark.asyncio
async def test_provider_timeout(
    provider,
    inference_request,
    mock_http,
):
    def handler(request):
        raise httpx.ReadTimeout(
            "Inference timed out",
            request=request,
        )

    mock_http(handler)

    with pytest.raises(ProviderTimeoutError):
        await provider.generate(inference_request)


@pytest.mark.asyncio
async def test_provider_connection_error(
    provider,
    inference_request,
    mock_http,
):
    def handler(request):
        raise httpx.ConnectError(
            "Connection refused",
            request=request,
        )

    mock_http(handler)

    with pytest.raises(ProviderUnavailableError):
        await provider.generate(inference_request)