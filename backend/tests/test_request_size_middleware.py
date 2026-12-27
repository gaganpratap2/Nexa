
import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.request_size_middleware import (
    RequestBodySizeLimitMiddleware,
)


@pytest.fixture
def client():
    app = FastAPI()

    app.add_middleware(
        RequestBodySizeLimitMiddleware,
        max_body_size_bytes=32,
    )

    @app.post("/echo")
    async def echo(payload: dict):
        return payload

    return TestClient(app)


def test_valid_request_body_is_accepted(client):
    response = client.post(
        "/echo",
        json={"value": "ok"},
    )

    assert response.status_code == 200
    assert response.json() == {"value": "ok"}


def test_oversized_content_length_is_rejected(client):
    response = client.post(
        "/echo",
        content=b'{"value":"' + b"a" * 40 + b'"}',
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 413


def test_negative_content_length_is_rejected():
    app = FastAPI()

    app.add_middleware(
        RequestBodySizeLimitMiddleware,
        max_body_size_bytes=32,
    )

    @app.post("/echo")
    async def echo(payload: dict):
        return payload

    response = TestClient(app).post(
        "/echo",
        content=b'{"a":1}',
        headers={
            "Content-Type": "application/json",
            "Content-Length": "-1",
        },
    )

    assert response.status_code == 400


def test_oversized_streamed_body_is_rejected():
    async def run_test():
        received = [
            {
                "type": "http.request",
                "body": b"a" * 20,
                "more_body": True,
            },
            {
                "type": "http.request",
                "body": b"b" * 20,
                "more_body": False,
            },
        ]

        async def receive():
            return received.pop(0)

        sent = []

        async def send(message):
            sent.append(message)

        async def downstream_app(scope, receive, send):
            raise AssertionError(
                "Downstream app must not receive oversized bodies."
            )

        middleware = RequestBodySizeLimitMiddleware(
            downstream_app,
            max_body_size_bytes=32,
        )

        await middleware(
            {
                "type": "http",
                "method": "POST",
                "path": "/echo",
                "headers": [],
            },
            receive,
            send,
        )

        assert sent[0]["status"] == 413
        assert sent[1]["type"] == "http.response.body"

    asyncio.run(run_test())





def test_upload_timeout_returns_408():
    async def run_test():
        async def receive():
            await asyncio.sleep(0.1)
            return {
                "type": "http.request",
                "body": b"",
                "more_body": False,
            }

        sent = []

        async def send(message):
            sent.append(message)

        async def downstream_app(scope, receive, send):
            raise AssertionError("Downstream app must not run.")

        middleware = RequestBodySizeLimitMiddleware(
            downstream_app,
            max_body_size_bytes=32,
            body_timeout_seconds=0.01,
        )

        await middleware(
            {
                "type": "http",
                "method": "POST",
                "path": "/echo",
                "headers": [],
            },
            receive,
            send,
        )

        assert sent[0]["status"] == 408

    asyncio.run(run_test())


def test_malformed_content_length_returns_400():
    async def run_test():
        async def receive():
            raise AssertionError("Body must not be read.")

        sent = []

        async def send(message):
            sent.append(message)

        async def downstream_app(scope, receive, send):
            raise AssertionError("Downstream app must not run.")

        middleware = RequestBodySizeLimitMiddleware(
            downstream_app,
            max_body_size_bytes=32,
        )

        await middleware(
            {
                "type": "http",
                "method": "POST",
                "path": "/echo",
                "headers": [
                    (b"content-length", b"invalid"),
                ],
            },
            receive,
            send,
        )

        assert sent[0]["status"] == 400

    asyncio.run(run_test())


def test_duplicate_content_length_returns_400():
    async def run_test():
        async def receive():
            raise AssertionError("Body must not be read.")

        sent = []

        async def send(message):
            sent.append(message)

        async def downstream_app(scope, receive, send):
            raise AssertionError("Downstream app must not run.")

        middleware = RequestBodySizeLimitMiddleware(
            downstream_app,
            max_body_size_bytes=32,
        )

        await middleware(
            {
                "type": "http",
                "method": "POST",
                "path": "/echo",
                "headers": [
                    (b"content-length", b"5"),
                    (b"content-length", b"10"),
                ],
            },
            receive,
            send,
        )

        assert sent[0]["status"] == 400

    asyncio.run(run_test())


def test_client_disconnect_does_not_call_downstream():
    async def run_test():
        async def receive():
            return {"type": "http.disconnect"}

        sent = []

        async def send(message):
            sent.append(message)

        async def downstream_app(scope, receive, send):
            raise AssertionError("Downstream app must not run.")

        middleware = RequestBodySizeLimitMiddleware(
            downstream_app,
            max_body_size_bytes=32,
        )

        await middleware(
            {
                "type": "http",
                "method": "POST",
                "path": "/echo",
                "headers": [],
            },
            receive,
            send,
        )

        assert sent == []

    asyncio.run(run_test())
