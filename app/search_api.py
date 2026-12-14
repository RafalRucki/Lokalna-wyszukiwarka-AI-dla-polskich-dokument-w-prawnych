"""HTTP routes for hybrid search and the index: POST /search, GET /index/status, POST /index/rebuild."""

from uuid import UUID

from fastapi import APIRouter, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from app.api_errors import ApiError, indexing_service, search_service
from app.concurrency_limits import ConcurrencyLimit, ConcurrencyLimitReached
from app.retrieval.search import InvalidQueryError, ScopeError, SearchUnavailableError
from app.schemas import (
    IndexStatusResponse,
    RebuildJob,
    RebuildResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
    SearchScope,
    ServiceErrorResponse,
    SourceLocation,
    VectorSearchStatus,
)
from app.storage.vector_index import VectorIndexError

router = APIRouter(tags=["search"])

# The reranker needs about 0.6 s of CPU per query on an M1; beyond two at once,
# requests get 503 instead of queueing (latency and RAM stay bounded).
MAX_CONCURRENT_SEARCHES = 2
SEARCH_RETRY_AFTER_SECONDS = 2
search_slots = ConcurrencyLimit(MAX_CONCURRENT_SEARCHES)

# 409: the index must be (re)built or is being rebuilt; 503: a resource is unavailable.
_STATUS_BY_REASON = {
    "incompatible": status.HTTP_409_CONFLICT,
    "rebuilding": status.HTTP_409_CONFLICT,
    "rebuild_failed": status.HTTP_409_CONFLICT,
    "vector_index_missing": status.HTTP_409_CONFLICT,
    "index_changed": status.HTTP_409_CONFLICT,
    "vector_index_inconsistent": status.HTTP_409_CONFLICT,
    "no_active_index": status.HTTP_503_SERVICE_UNAVAILABLE,
    "model_missing": status.HTTP_503_SERVICE_UNAVAILABLE,
    "vector_index_unavailable": status.HTTP_503_SERVICE_UNAVAILABLE,
}

_MESSAGES = {
    "incompatible": "Indeks jest niezgodny z konfiguracją. Wymagana przebudowa (POST /index/rebuild).",
    "rebuilding": "Trwa przebudowa indeksu. Spróbuj ponownie po jej zakończeniu.",
    "rebuild_failed": "Ostatnia przebudowa indeksu nie powiodła się. Zleć ją ponownie (POST /index/rebuild).",
    "vector_index_missing": "Brak indeksu wektorowego. Wymagana przebudowa (POST /index/rebuild).",
    "index_changed": "Indeks zmienił się w trakcie wyszukiwania. Spróbuj ponownie.",
    "vector_index_inconsistent": "Magazyn wektorów jest niezgodny z katalogiem. Zlecono naprawę; spróbuj ponownie za chwilę.",
    "no_active_index": "Brak aktywnego indeksu.",
    "model_missing": "Brak pliku modelu albo niezgodna suma SHA-256. Pobierz modele (README).",
    "vector_index_unavailable": "Indeks wektorowy jest chwilowo niedostępny.",
}

_SEARCH_ERRORS = {code: {"model": ServiceErrorResponse} for code in (409, 422, 503)}


@router.post("/search", response_model=SearchResponse, responses=_SEARCH_ERRORS,
             summary="Wyszukiwanie hybrydowe (K2; z zakresem dokumentów K6): E5-small + BM25 + RRF, "
                     "20 kandydatów, reranking, do 5 wyników")
async def search(body: SearchRequest, request: Request) -> SearchResponse:
    service = search_service(request)
    document_ids = None if body.scope is None else [str(d) for d in body.scope.document_ids]
    try:
        with search_slots.slot():
            response = await run_in_threadpool(service.search, body.query, body.top_k, document_ids)
    except ConcurrencyLimitReached:
        raise ApiError(status.HTTP_503_SERVICE_UNAVAILABLE, "too_many_searches",
                       "Serwer wykonuje obecnie maksymalną liczbę wyszukiwań. Spróbuj ponownie za chwilę.",
                       headers={"Retry-After": str(SEARCH_RETRY_AFTER_SECONDS)}) from None
    except InvalidQueryError as error:
        detail = ("Zapytanie jest za długie dla modeli (limit 512 tokenów, także w parze z fragmentem). Skróć je."
                  if error.reason == "too_long" else "Zapytanie jest puste.")
        raise ApiError(status.HTTP_422_UNPROCESSABLE_CONTENT, f"query_{error.reason}", detail) from None
    except ScopeError as error:
        detail = {"scope_empty": "Zakres dokumentów jest pusty. Pomiń pole scope, aby przeszukać wszystkie dokumenty.",
                  "scope_too_large": "Zakres może obejmować najwyżej 50 dokumentów.",
                  "scope_unknown_documents": "Wybrane dokumenty nie istnieją (mogły zostać usunięte): "
                                             + ", ".join(error.document_ids)}[error.reason]
        raise ApiError(status.HTTP_422_UNPROCESSABLE_CONTENT, error.reason, detail) from None
    except SearchUnavailableError as error:
        raise ApiError(_STATUS_BY_REASON.get(error.reason, status.HTTP_503_SERVICE_UNAVAILABLE), error.reason,
                       _MESSAGES.get(error.reason, str(error))) from None
    return SearchResponse(
        query=response.query,
        results=[
            SearchResult(
                rank=hit.rank, chunk_id=hit.chunk_sha256, text=hit.text, rerank_score=hit.rerank_score,
                locations=[SourceLocation(document_id=UUID(s.document_id), filename=s.filename,
                                          page_number=s.page_number, chunk_index=s.chunk_index,
                                          start_char=s.start_char, end_char=s.end_char) for s in hit.locations],
            )
            for hit in response.results
        ],
        index_id=response.index_id, retrieval_config_id=response.retrieval_config_id,
        searched_chunks=response.searched_chunks, pending_documents=response.pending_documents,
        timings_ms=response.timings_ms,
        scope=None if response.scope_document_ids is None
        else SearchScope(document_ids=[UUID(d) for d in response.scope_document_ids]),
    )


def _rebuild_job(job) -> RebuildJob | None:
    if job is None:
        return None
    return RebuildJob(job_id=job.job_id, state=job.state, attempts=job.attempts, error=job.last_error)


@router.get("/index/status", response_model=IndexStatusResponse,
            responses={503: {"model": ServiceErrorResponse}}, summary="Stan i zgodność indeksu")
async def index_status(request: Request) -> IndexStatusResponse:
    service = indexing_service(request)
    search = search_service(request)

    def collect() -> IndexStatusResponse:
        catalog, spec = service.catalog, service.spec
        active = catalog.active_index()
        report = catalog.consistency_report()
        try:
            vectors = service.store.open(spec, create=False).count()
        except VectorIndexError:
            vectors = None
        compatible = active is not None and active.index_id == spec.index_id
        indexed = report.active_index_entries if compatible else 0
        return IndexStatusResponse(
            state=(state := search.readiness()), search_available=state == "ready",
            configured_index_id=spec.index_id, active_index_id=active.index_id if active else None,
            compatible=compatible, differences=active.differences(spec)["vector"] if active else [],
            retrieval_config_id=spec.retrieval_config_id, documents=report.documents,
            pending_documents=catalog.documents_not_searchable(spec.index_id),
            required_chunks=report.required_unique_chunks, indexed_chunks=indexed, vectors=vectors,
            consistent=compatible and report.is_consistent and vectors == report.required_unique_chunks,
            jobs=catalog.job_counts(), last_rebuild=_rebuild_job(catalog.latest_job("rebuild", spec.index_id)),
            vector_search=VectorSearchStatus(**search.vector_search_status()),
            **service.cleanup_status(),
        )

    return await run_in_threadpool(collect)


@router.post("/index/rebuild", response_model=RebuildResponse, status_code=status.HTTP_202_ACCEPTED,
             responses={200: {"model": RebuildResponse, "description": "Przebudowa już trwa; nowe zadanie nie powstało"},
                        503: {"model": ServiceErrorResponse}},
             summary="Zleć przebudowę indeksu z katalogu SQLite (najwyżej jedna naraz)")
async def rebuild(request: Request):
    service = indexing_service(request)
    job, created = await run_in_threadpool(service.request_rebuild)
    body = RebuildResponse(created=created, job=_rebuild_job(job))
    if created:
        return body
    return JSONResponse(body.model_dump(), status_code=status.HTTP_200_OK)  # idempotent: the open job
