
from uuid import UUID, uuid4

from opentelemetry import trace

from app.core.request_context import correlation_id_var


class RequestCorrelationMiddleware:
    """
    Assign a correlation ID to each HTTP request.

    A valid UUID supplied through X-Request-ID is reused.
    Invalid or missing values are replaced with a generated UUID.
    The ID is returned in the response header and attached to
    the active OpenTelemetry span.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_headers = dict(scope.get("headers", []))
        incoming_id = request_headers.get(b"x-request-id")

        correlation_id = None

        if incoming_id:
            try:
                correlation_id = str(
                    UUID(incoming_id.decode("ascii"))
                )
            except (ValueError, UnicodeDecodeError):
                correlation_id = None

        if correlation_id is None:
            correlation_id = uuid4().hex

        token = correlation_id_var.set(correlation_id)

        # The FastAPI OpenTelemetry middleware should have
        # created the server span before this middleware runs.
        current_span = trace.get_current_span()

        if current_span.is_recording():
            current_span.set_attribute(
                "nexa.correlation_id",
                correlation_id,
            )

        async def send_with_correlation_id(message):
            if message["type"] == "http.response.start":
                response_headers = [
                    (key, value)
                    for key, value in message.get("headers", [])
                    if key.lower() != b"x-request-id"
                ]

                response_headers.append(
                    (
                        b"x-request-id",
                        correlation_id.encode("ascii"),
                    )
                )

                message = {
                    **message,
                    "headers": response_headers,
                }

            await send(message)

        try:
            await self.app(
                scope,
                receive,
                send_with_correlation_id,
            )
        finally:
            correlation_id_var.reset(token)
