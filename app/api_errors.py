"""Errors with a machine-readable reason, and access to the services started in ``lifespan``."""

from fastapi import Request, status
from fastapi.responses import JSONResponse


class ApiError(Exception):
    """Rendered as ``{"detail": ..., "reason": ...}`` with the given status and headers."""

    def __init__(self, status_code: int, reason: str, detail: str, headers: dict[str, str] | None = None) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.reason = reason
        self.detail = detail
        self.headers = headers


async def api_error_handler(_: Request, error: ApiError) -> JSONResponse:
    return JSONResponse({"detail": error.detail, "reason": error.reason}, status_code=error.status_code,
                        headers=error.headers)


def _service(request: Request, name: str):
    service = getattr(request.app.state, name, None)
    if service is None:
        raise ApiError(status.HTTP_503_SERVICE_UNAVAILABLE, "indexing_disabled",
                       "Usługa indeksowania nie działa (INDEXING_ENABLED=0 albo serwer się uruchamia lub zamyka).")
    return service


def indexing_service(request: Request):
    return _service(request, "indexing")


def search_service(request: Request):
    return _service(request, "search")
