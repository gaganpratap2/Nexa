
import asyncio


class RequestBodySizeLimitMiddleware:
    """
    Enforce HTTP request-body size and total upload-time limits.

    Rejects oversized bodies, malformed Content-Length headers,
    interrupted uploads, and uploads exceeding the time limit.
    """

    def __init__(
        self,
        app,
        max_body_size_bytes: int,
        body_timeout_seconds: float = 120.0,
    ):
        if max_body_size_bytes <= 0:
            raise ValueError("max_body_size_bytes must be positive.")

        if body_timeout_seconds <= 0:
            raise ValueError("body_timeout_seconds must be positive.")

        self.app = app
        self.max_body_size_bytes = max_body_size_bytes
        self.body_timeout_seconds = body_timeout_seconds

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = scope.get("headers", [])

        content_lengths = [
            value
            for key, value in headers
            if key.lower() == b"content-length"
        ]

        if len(content_lengths) > 1:
            await self._reject(send, 400, "Invalid Content-Length.")
            return

        if content_lengths:
            try:
                raw_length = content_lengths[0].decode("ascii")

                if not raw_length.isdigit():
                    raise ValueError

                declared_size = int(raw_length)

            except (ValueError, UnicodeDecodeError):
                await self._reject(send, 400, "Invalid Content-Length.")
                return

            if declared_size > self.max_body_size_bytes:
                await self._reject(
                    send,
                    413,
                    "Request body exceeds the maximum allowed size.",
                )
                return

        body = bytearray()
        deadline = (
            asyncio.get_running_loop().time()
            + self.body_timeout_seconds
        )

        while True:
            remaining = (
                deadline - asyncio.get_running_loop().time()
            )

            if remaining <= 0:
                await self._reject(
                    send,
                    408,
                    "Request body upload timed out.",
                )
                return

            try:
                message = await asyncio.wait_for(
                    receive(),
                    timeout=remaining,
                )

            except asyncio.TimeoutError:
                await self._reject(
                    send,
                    408,
                    "Request body upload timed out.",
                )
                return

            if message["type"] == "http.disconnect":
                return

            if message["type"] != "http.request":
                continue

            chunk = message.get("body", b"")

            if len(body) + len(chunk) > self.max_body_size_bytes:
                await self._reject(
                    send,
                    413,
                    "Request body exceeds the maximum allowed size.",
                )
                return

            body.extend(chunk)

            if not message.get("more_body", False):
                break

        body_bytes = bytes(body)
        replayed = False

        async def replay_receive():
            nonlocal replayed

            if not replayed:
                replayed = True
                return {
                    "type": "http.request",
                    "body": body_bytes,
                    "more_body": False,
                }

            return await receive()

        await self.app(scope, replay_receive, send)

    @staticmethod
    async def _reject(send, status_code: int, detail: str):
        body = (
            '{"detail":"' + detail + '"}'
        ).encode("utf-8")

        await send({
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        })

        await send({
            "type": "http.response.body",
            "body": body,
            "more_body": False,
        })
