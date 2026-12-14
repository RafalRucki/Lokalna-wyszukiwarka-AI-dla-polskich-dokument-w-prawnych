"""Local-only protection of the HTTP interface (MVP, no authentication).

The server listens on 127.0.0.1 only. Any web page the user opens in the same browser can still send requests to
it, so two browser-based attacks remain and are blocked here:

* **DNS rebinding:** a page on ``evil.example`` re-resolves its own name to 127.0.0.1 and then reads our responses
  as "same origin". The ``Host`` header then carries the attacker's name, so requests whose host is not on the
  allow-list (127.0.0.1, localhost, ::1 by default) get 400 ``host_forbidden``.
* **CSRF:** a cross-site page can send a "simple" request (for example a multipart form POST to ``/documents``)
  without a CORS preflight. Browsers attach ``Origin`` (and ``Sec-Fetch-Site``) to every POST / PUT / PATCH /
  DELETE, so a state-changing request whose ``Origin`` is not this server's own origin, or whose
  ``Sec-Fetch-Site`` is ``cross-site`` / ``same-site``, gets 403 ``origin_forbidden``. Requests without those
  headers (curl, scripts, tests) are not browser requests and pass.

A custom header such as ``X-Requested-With`` is not required: it would be a protection only if checked, and the
``Origin`` check covers the same case without breaking Swagger "Try it out".

Response headers: ``X-Content-Type-Options``, ``Referrer-Policy``, ``X-Frame-Options`` on every response; a strict
``Content-Security-Policy`` on the web interface (``/`` and ``/static/``) and a deny-all policy on API responses.
Swagger (``/docs``, ``/redoc``) keeps FastAPI's defaults: it loads its assets from a CDN, so it is a developer tool
that needs internet access, not part of the offline interface.
"""

import json
import os
from collections.abc import Iterable
from urllib.parse import urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

ALLOWED_HOSTS_ENV = "ALLOWED_HOSTS"
DEFAULT_ALLOWED_HOSTS = ("127.0.0.1", "localhost", "::1")
STATE_CHANGING_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
FRONTEND_CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
                "connect-src 'self'; font-src 'self'; manifest-src 'self'; base-uri 'none'; form-action 'none'; "
                "frame-ancestors 'none'")
API_CSP = "default-src 'none'; frame-ancestors 'none'"
DEVELOPER_PATHS = ("/docs", "/redoc", "/openapi.json")


def allowed_hosts_from_env() -> tuple[str, ...]:
    raw = os.environ.get(ALLOWED_HOSTS_ENV, "")
    hosts = tuple(h.strip().lower() for h in raw.split(",") if h.strip())
    return hosts or DEFAULT_ALLOWED_HOSTS


def host_name(host_header: str) -> str:
    """``127.0.0.1:8000`` -> ``127.0.0.1``; ``[::1]:8000`` -> ``::1``."""
    host = host_header.strip().lower()
    if host.startswith("["):
        return host[1:host.find("]")] if "]" in host else host
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


class LocalOriginGuard:
    def __init__(self, app: ASGIApp, *, allowed_hosts: Iterable[str] | None = None) -> None:
        self.app = app
        self.allowed_hosts = {h.lower() for h in (allowed_hosts or allowed_hosts_from_env())}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        host_header = headers.get("host", "")
        # Browsers always send Host, so a request without it is not a DNS-rebinding page (raw ASGI, HTTP/1.0 tools).
        if host_header and host_name(host_header) not in self.allowed_hosts:
            await _reject(send, 400, "host_forbidden", "Nieprawidłowy nagłówek Host. Aplikacja działa tylko lokalnie.")
            return
        if scope["method"] in STATE_CHANGING_METHODS and not _same_origin(headers, scope, host_header):
            await _reject(send, 403, "origin_forbidden",
                          "Żądanie z innej witryny zostało odrzucone. Użyj interfejsu aplikacji.")
            return
        path = scope["path"]

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                response_headers = MutableHeaders(scope=message)
                response_headers.setdefault("X-Content-Type-Options", "nosniff")
                response_headers.setdefault("Referrer-Policy", "no-referrer")
                response_headers.setdefault("X-Frame-Options", "DENY")
                if path == "/" or path.startswith("/static/"):
                    response_headers["Content-Security-Policy"] = FRONTEND_CSP
                    response_headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
                    response_headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
                elif not path.startswith(DEVELOPER_PATHS):
                    response_headers.setdefault("Content-Security-Policy", API_CSP)
            await send(message)

        await self.app(scope, receive, send_with_headers)


def _same_origin(headers: Headers, scope: Scope, host_header: str) -> bool:
    fetch_site = headers.get("sec-fetch-site")
    if fetch_site in ("cross-site", "same-site"):
        return False
    own = f"{scope.get('scheme', 'http')}://{host_header.strip().lower()}"
    origin = headers.get("origin")
    if origin is not None:
        return origin.strip().lower() == own
    referer = headers.get("referer")
    if referer:
        parts = urlsplit(referer)
        return f"{parts.scheme}://{parts.netloc}".lower() == own
    return True  # no browser origin information: curl, scripts, server-side clients


async def _reject(send: Send, status: int, reason: str, detail: str) -> None:
    body = json.dumps({"detail": detail, "reason": reason}, ensure_ascii=False).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                            (b"x-content-type-options", b"nosniff"), (b"content-security-policy", API_CSP.encode())]})
    await send({"type": "http.response.body", "body": body})
