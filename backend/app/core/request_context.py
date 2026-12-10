from contextvars import ContextVar


correlation_id_var: ContextVar[str | None] = ContextVar(
    "nexa_correlation_id",
    default=None,
)