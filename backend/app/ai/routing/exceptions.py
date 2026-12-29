class ModelRoutingError(Exception):
    """Base exception for model-routing failures."""


class NoEligibleModelError(ModelRoutingError):
    """Raised when no model satisfies routing requirements."""


class ModelRegistrationError(ModelRoutingError):
    """Raised when model registration is invalid or duplicated."""


class ModelNotRegisteredError(ModelRoutingError):
    """Raised when a requested provider/model is not registered."""