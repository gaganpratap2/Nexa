class AIOrchestrationError(Exception):
    """Base exception for AI orchestration failures."""


class AIOrchestrationConfigurationError(AIOrchestrationError):
    """Raised when required workflow dependencies are unavailable."""