from abc import ABC, abstractmethod

from app.schemas.inference import (
    InferenceRequest,
    InferenceResponse,
)
from app.schemas.model import ModelInfo, ProviderHealth


class ModelProvider(ABC):
    """Abstract contract for language model providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the provider identifier."""
        raise NotImplementedError

    @abstractmethod
    async def health_check(self) -> ProviderHealth:
        """Check provider availability."""
        raise NotImplementedError

    @abstractmethod
    async def list_models(self) -> list[ModelInfo]:
        """Discover available models."""
        raise NotImplementedError

    @abstractmethod
    async def generate(
        self,
        request: InferenceRequest,
    ) -> InferenceResponse:
        """Execute an inference request."""
        raise NotImplementedError