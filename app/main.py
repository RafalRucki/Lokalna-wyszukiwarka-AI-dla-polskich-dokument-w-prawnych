"""FastAPI application entry point for AI Document Assistant."""

import logging
import os
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api_errors import ApiError, api_error_handler
from app.config import StorageSettings
from app.document_validation import FILE_TOO_LARGE_MESSAGE, MAX_REQUEST_BODY_BYTES
from app.documents import router as documents_router
from app.index_spec import IndexSpec
from app.indexing.service import IndexingService
from app.indexing.worker import WorkerSettings
from app.law_text import LAW_LIBRARY_ENV, import_library
from app.request_limits import RequestBodyLimitMiddleware
from app.search_api import router as search_router
from app.security import LocalOriginGuard

INDEXING_ENABLED_ENV = "INDEXING_ENABLED"
STATIC_DIR = Path(__file__).parent / "static"  # web interface (MVP Source Search): HTML, CSS, ES modules
logger = logging.getLogger(__name__)


def create_app(
    *,
    storage: StorageSettings | None = None,
    spec: IndexSpec | None = None,
    embedder_factory: Callable | None = None,
    reranker_factory: Callable | None = None,
    worker_settings: WorkerSettings | None = None,
    allowed_hosts: Iterable[str] | None = None,
) -> FastAPI:
    """Build the application. The arguments exist for tests; the server uses the defaults."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        """Start indexing and search with the server and stop them cleanly on shutdown.

        Start-up takes the data-directory lock, recovers interrupted jobs and queues a
        reconciliation of SQLite and ChromaDB (or a rebuild if ChromaDB is missing).
        Models load only when work needs them.
        """
        service = None
        if os.environ.get(INDEXING_ENABLED_ENV, "1") != "0":
            options = {"worker_settings": worker_settings, "spec": spec}
            if embedder_factory is not None:
                options["embedder_factory"] = embedder_factory
            service = IndexingService(storage or StorageSettings.from_env(), **options)
            service.start()
            if os.environ.get(LAW_LIBRARY_ENV):
                import_library(service, Path(os.environ[LAW_LIBRARY_ENV]))
        application.state.indexing = service
        search = service.create_search_service(reranker_factory=reranker_factory) if service else None
        if search is not None and search.readiness() == "ready":
            try:
                search.load_snapshot()  # restore the in-memory vector matrix from ChromaDB, validated
            except Exception:  # noqa: BLE001 - logged; the first search retries, reconciliation repairs
                logger.exception("Vector snapshot could not be loaded at start-up")
        application.state.search = search
        try:
            yield
        finally:
            application.state.indexing = None  # requests after shutdown get 503, not a closed catalog
            application.state.search = None
            if service is not None:
                service.stop()

    application = FastAPI(title="AI Document Assistant", lifespan=lifespan)
    application.add_middleware(
        RequestBodyLimitMiddleware,
        max_body_bytes=MAX_REQUEST_BODY_BYTES,
        path_prefix="/documents",
        detail=FILE_TOO_LARGE_MESSAGE,
    )
    # Outermost: rejects foreign Host / Origin before any other processing (app/security.py).
    application.add_middleware(LocalOriginGuard, allowed_hosts=allowed_hosts)
    application.add_exception_handler(ApiError, api_error_handler)
    application.include_router(documents_router)
    application.include_router(search_router)
    application.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @application.get("/", include_in_schema=False)
    def web_interface() -> FileResponse:
        """The local web interface (Source Search). Swagger stays at /docs."""
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @application.get("/health")
    def health() -> dict[str, str]:
        """Return a simple liveness status."""
        return {"status": "ok"}

    return application


app = create_app()
