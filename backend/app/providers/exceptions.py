class ProviderError(Exception):
    """Base exception for model provider failures."""


class ProviderUnavailableError(ProviderError):
    """Raised when a model provider is unavailable."""


class ProviderTimeoutError(ProviderError):
    """Raised when a provider request exceeds its timeout."""


class ModelNotFoundError(ProviderError):
    """Raised when a requested model is not available."""


class InferenceError(ProviderError):
    """Raised when inference execution fails."""


class InvalidProviderResponseError(ProviderError):
    """Raised when a provider returns an invalid response."""