"""ASGI middleware that caps the size of request bodies before they are parsed.

Starlette spools uploaded files to temporary storage before the endpoint runs,
so a size check inside the endpoint alone cannot stop an oversized upload from
being received. This middleware rejects such requests early:

* a declared ``Content-Length`` above the limit is rejected without reading the body;
* the body is counted while it streams in, so a missing or untruthful
  ``Content-Length`` cannot bypass the limit.
"""

import json

from starlette.types import ASGIApp, Message, Receive, Scope, Send


class RequestBodyLimitMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        *,
        max_body_bytes: int,
        path_prefix: str,
        detail: str,
    ) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.path_prefix = path_prefix
        self.detail = detail

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith(self.path_prefix):
            await self.app(scope, receive, send)
            return

        declared_length = _declared_content_length(scope)
        if declared_length is not None and declared_length > self.max_body_bytes:
            await self._send_too_large(send)
            return

        received_bytes = 0
        limit_exceeded = False
        response_started = False

        async def limited_receive() -> Message:
            nonlocal received_bytes, limit_exceeded
            if limit_exceeded:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                received_bytes += len(message.get("body", b""))
                if received_bytes > self.max_body_bytes:
                    # Stop feeding the app; it sees a disconnect and abandons parsing.
                    limit_exceeded = True
                    return {"type": "http.disconnect"}
            return message

        async def guarded_send(message: Message) -> None:
            nonlocal response_started
            if limit_exceeded and not response_started:
                # The app's reaction to the simulated disconnect is replaced by our 413.
                return
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except Exception:
            # Errors caused by the simulated disconnect are expected; anything else is real.
            if not limit_exceeded:
                raise

        if limit_exceeded and not response_started:
            await self._send_too_large(send)

    async def _send_too_large(self, send: Send) -> None:
        body = json.dumps({"detail": self.detail}, ensure_ascii=False).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    # The rest of the body is not read, so the connection must not be reused.
                    (b"connection", b"close"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def _declared_content_length(scope: Scope) -> int | None:
    """Return the declared body length, or None when absent or malformed.

    A malformed value is not trusted either way; the streaming count still applies.
    """
    values = [value for name, value in scope["headers"] if name == b"content-length"]
    if len(values) != 1:
        return None
    raw = values[0].strip()
    if not raw.isdigit():
        return None
    return int(raw)
