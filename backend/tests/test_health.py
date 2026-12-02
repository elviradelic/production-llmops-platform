import pytest
import pytest_asyncio

from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.main import create_app


@pytest_asyncio.fixture
async def client():
    """Provide an asynchronous API test client."""

    application = create_app()

    transport = ASGITransport(app=application)

    async with AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as test_client:
        yield test_client


@pytest.mark.asyncio
async def test_health_endpoint_status_code(client):
    response = await client.get("/health")

    assert response.status_code == 200


@pytest.mark.asyncio
async def test_health_endpoint_response(client):
    settings = get_settings()
    response = await client.get("/health")

    assert response.json() == {
        "status": "healthy",
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
    }


@pytest.mark.asyncio
async def test_health_endpoint_content_type(client):
    response = await client.get("/health")

    assert response.headers["content-type"] == "application/json"


@pytest.mark.asyncio
async def test_unknown_endpoint_returns_404(client):
    response = await client.get("/nonexistent")

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_openapi_schema(client):
    response = await client.get("/openapi.json")

    assert response.status_code == 200
    assert "/health" in response.json()["paths"]


def test_invalid_api_port():
    with pytest.raises(ValidationError):
        Settings(api_port=70000)


def test_invalid_inference_timeout():
    with pytest.raises(ValidationError):
        Settings(inference_timeout=-1)


def test_invalid_concurrency_limit():
    with pytest.raises(ValidationError):
        Settings(max_concurrent_requests=0)


def test_settings_cache():
    assert get_settings() is get_settings()