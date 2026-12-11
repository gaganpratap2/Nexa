from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import generate_latest

from app.core.metrics import (
    HTTP_REQUESTS,
    HTTP_REQUEST_DURATION,
)
from app.core.metrics_middleware import PrometheusMetricsMiddleware


def create_test_app():
    test_app = FastAPI()
    test_app.add_middleware(PrometheusMetricsMiddleware)

    @test_app.get("/metrics-test")
    def metrics_test():
        return {"status": "ok"}

    @test_app.get("/metrics-test-error")
    def metrics_test_error():
        from fastapi import HTTPException

        raise HTTPException(
            status_code=400,
            detail="Test error",
        )

    return test_app


def test_http_request_metrics_are_recorded():
    client = TestClient(create_test_app())

    before = HTTP_REQUESTS.labels(
        method="GET",
        route="/metrics-test",
        status_code="200",
    )._value.get()

    response = client.get("/metrics-test")

    assert response.status_code == 200

    after = HTTP_REQUESTS.labels(
        method="GET",
        route="/metrics-test",
        status_code="200",
    )._value.get()

    assert after == before + 1


def test_http_error_metrics_are_recorded():
    client = TestClient(create_test_app())

    before = HTTP_REQUESTS.labels(
        method="GET",
        route="/metrics-test-error",
        status_code="400",
    )._value.get()

    response = client.get("/metrics-test-error")

    assert response.status_code == 400

    after = HTTP_REQUESTS.labels(
        method="GET",
        route="/metrics-test-error",
        status_code="400",
    )._value.get()

    assert after == before + 1


def test_http_request_duration_is_recorded():
    client = TestClient(create_test_app())

    before = HTTP_REQUEST_DURATION.labels(
        method="GET",
        route="/metrics-test",
    )._sum.get()

    response = client.get("/metrics-test")

    assert response.status_code == 200

    after = HTTP_REQUEST_DURATION.labels(
        method="GET",
        route="/metrics-test",
    )._sum.get()

    assert after > before


def test_metrics_are_exported_in_prometheus_format():
    client = TestClient(create_test_app())

    client.get("/metrics-test")

    metrics_output = generate_latest().decode("utf-8")

    assert "nexa_http_requests_total" in metrics_output
    assert "nexa_http_request_duration_seconds" in metrics_output