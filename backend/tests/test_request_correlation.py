from uuid import UUID

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.request_context import correlation_id_var
from app.core.request_middleware import RequestCorrelationMiddleware


def create_test_app():
    test_app = FastAPI()
    test_app.add_middleware(RequestCorrelationMiddleware)

    @test_app.get("/test")
    def test_endpoint():
        return {
            "correlation_id": correlation_id_var.get()
        }

    return test_app


def test_generates_correlation_id_when_header_missing():
    client = TestClient(create_test_app())

    response = client.get("/test")

    assert response.status_code == 200

    correlation_id = response.headers["x-request-id"]

    # Must be a valid UUID.
    UUID(correlation_id)

    assert response.json()["correlation_id"] == correlation_id


def test_reuses_valid_incoming_correlation_id():
    client = TestClient(create_test_app())
    supplied_id = "12345678-1234-5678-1234-567812345678"

    response = client.get(
        "/test",
        headers={"X-Request-ID": supplied_id},
    )

    assert response.status_code == 200
    assert response.headers["x-request-id"] == supplied_id
    assert response.json()["correlation_id"] == supplied_id


def test_replaces_invalid_incoming_correlation_id():
    client = TestClient(create_test_app())

    response = client.get(
        "/test",
        headers={"X-Request-ID": "invalid-id"},
    )

    assert response.status_code == 200

    generated_id = response.headers["x-request-id"]

    UUID(generated_id)

    assert generated_id != "invalid-id"
    assert response.json()["correlation_id"] == generated_id