import time

from app.core.metrics import (
    HTTP_REQUESTS,
    HTTP_REQUEST_DURATION,
)


class PrometheusMetricsMiddleware:
    """Collect low-cardinality HTTP request metrics."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")

        # Do not count Prometheus scraping as application traffic.
        if path == "/metrics":
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "UNKNOWN")
        start_time = time.perf_counter()
        status_code = 500
        response_started = False

        async def send_with_metrics(message):
            nonlocal status_code, response_started

            if message["type"] == "http.response.start":
                response_started = True
                status_code = message["status"]

            await send(message)

        try:
            await self.app(
                scope,
                receive,
                send_with_metrics,
            )
        finally:
            elapsed = time.perf_counter() - start_time

            route_object = scope.get("route")
            route = getattr(route_object, "path", "unmatched")

            # Avoid exposing arbitrary URLs or identifiers as labels.
            if not isinstance(route, str) or not route.startswith("/"):
                route = "unmatched"

            status_label = (
                str(status_code) if response_started else "500"
            )

            HTTP_REQUESTS.labels(
                method=method,
                route=route,
                status_code=status_label,
            ).inc()

            HTTP_REQUEST_DURATION.labels(
                method=method,
                route=route,
            ).observe(elapsed)