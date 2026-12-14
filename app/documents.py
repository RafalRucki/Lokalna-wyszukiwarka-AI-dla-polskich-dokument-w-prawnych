"""HTTP routes for documents: upload, list, details, deletion.

After a successful extraction the text is stored in the SQLite catalog and indexing is
queued in the background; the response does not wait for embeddings. Without a running
indexing service (``INDEXING_ENABLED=0``) uploads behave as in stage B: nothing is
stored and ``indexing.status`` is ``disabled``.
"""

from uuid import UUID, uuid4

from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app.api_errors import ApiError, indexing_service
from app.chunking import sha256_hex
from app.concurrency_limits import ConcurrencyLimit, ConcurrencyLimitReached
from app.document_validation import (
    DocumentTooLargeError,
    DocumentType,
    DocumentValidationError,
    InvalidDocumentError,
    UnprocessableDocumentError,
    UnsupportedDocumentTypeError,
    check_size,
    detect_declared_type,
    sanitize_filename,
    validate_document,
)
from app.schemas import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentSummary,
    DocumentUploadResponse,
    ErrorResponse,
    ExtractionResult,
    ExtractionStatus,
    IndexingInfo,
    ServiceErrorResponse,
)
from app.storage.catalog import DocumentDetails, DocumentNotFoundError, PageText
from app.text_extraction import ExtractedText, extract_text

router = APIRouter(prefix="/documents", tags=["documents"])

_READ_CHUNK_BYTES = 1024 * 1024

# Extraction is CPU-bound (up to ~30 s for a hostile PDF); beyond this many at once,
# requests get 503 instead of queueing without bound.
MAX_CONCURRENT_EXTRACTIONS = 2
EXTRACTION_RETRY_AFTER_SECONDS = 5
extraction_slots = ConcurrencyLimit(MAX_CONCURRENT_EXTRACTIONS)

_STATUS_BY_ERROR: dict[type[DocumentValidationError], int] = {
    InvalidDocumentError: status.HTTP_400_BAD_REQUEST,
    DocumentTooLargeError: status.HTTP_413_CONTENT_TOO_LARGE,
    UnsupportedDocumentTypeError: status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    UnprocessableDocumentError: status.HTTP_422_UNPROCESSABLE_CONTENT,
}


def _http_error(error: DocumentValidationError) -> HTTPException:
    # isinstance-based lookup, so a future subclass maps to its parent's status instead of a 500.
    for error_type, status_code in _STATUS_BY_ERROR.items():
        if isinstance(error, error_type):
            return HTTPException(status_code, detail=error.message)
    raise TypeError(f"No HTTP status mapped for {type(error).__name__}") from error


async def _read_with_limit(upload: UploadFile) -> bytes:
    """Read the upload, stopping as soon as it exceeds the size limit."""
    buffer = bytearray()
    while chunk := await upload.read(_READ_CHUNK_BYTES):
        buffer.extend(chunk)
        check_size(len(buffer))
    return bytes(buffer)


async def _extract_with_limit(document_type: DocumentType, content: bytes) -> ExtractedText:
    """Run extraction in a worker thread, holding one of the limited extraction slots.

    On cancellation, run_in_threadpool waits for the thread to finish before raising,
    so the slot is released only when the CPU work has actually stopped.
    """
    try:
        with extraction_slots.slot():
            # A worker thread keeps the event loop free for other requests.
            return await run_in_threadpool(extract_text, document_type, content)
    except ConcurrencyLimitReached:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Serwer przetwarza obecnie maksymalną liczbę dokumentów. "
                "Spróbuj ponownie za kilka sekund."
            ),
            headers={"Retry-After": str(EXTRACTION_RETRY_AFTER_SECONDS)},
        ) from None


async def _ensure_single_file_part(request: Request) -> None:
    """Accept exactly one multipart part: the ``file`` field.

    Extra files or fields are rejected instead of being silently ignored, so the
    request carries only what the endpoint actually processes.
    """
    form = await request.form()  # already parsed by FastAPI; returns the cached form
    if len(form.multi_items()) != 1:
        raise InvalidDocumentError(
            "Żądanie musi zawierać dokładnie jedno pole 'file' z jednym plikiem."
        )


@router.post(
    "",
    response_model=DocumentUploadResponse,
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
        status.HTTP_413_CONTENT_TOO_LARGE: {"model": ErrorResponse},
        status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {"model": ErrorResponse},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
    summary="Prześlij dokument (PDF lub TXT, maks. 10 MB), wyodrębnij tekst i zleć indeksowanie",
)
async def upload_document(
    request: Request,
    file: UploadFile = File(..., description="Dokument PDF lub TXT (UTF-8)."),
) -> DocumentUploadResponse:
    # The client-declared Content-Type is not trusted; the type comes from extension + content.
    try:
        await _ensure_single_file_part(request)
        filename = sanitize_filename(file.filename)
        # Reject unsupported formats before reading the body.
        detect_declared_type(filename)
        content = await _read_with_limit(file)
        document_type = validate_document(filename, content)
    except DocumentValidationError as error:
        raise _http_error(error) from error
    finally:
        await file.close()

    try:
        extracted = await _extract_with_limit(document_type, content)
    except DocumentValidationError as error:
        raise _http_error(error) from error

    document_id = uuid4()
    indexing = await _store_and_queue(request, document_id, filename, document_type, content, extracted)
    return DocumentUploadResponse(
        document_id=document_id,
        filename=filename,
        document_type=document_type,
        media_type=document_type.media_type,
        size_bytes=len(content),
        extraction=ExtractionResult(
            status=ExtractionStatus.COMPLETED,
            text=extracted.text,
            character_count=len(extracted.text),
            page_count=extracted.page_count,
            empty_pages=list(extracted.empty_pages),
        ),
        indexing=indexing,
    )


async def _store_and_queue(request: Request, document_id: UUID, filename: str, document_type: DocumentType,
                           content: bytes, extracted: ExtractedText) -> IndexingInfo:
    service = getattr(request.app.state, "indexing", None)
    if service is None:
        return IndexingInfo(status="disabled", job_id=None)
    if document_type is DocumentType.PDF:
        pages = [PageText(page.page_number, page.text) for page in extracted.pages]
    else:
        pages = [PageText(None, extracted.text)]
    _, state = await run_in_threadpool(
        service.add_document, document_id=str(document_id), filename=filename, file_sha256=sha256_hex(content),
        document_type=document_type.value, size_bytes=len(content), pages=pages)
    return IndexingInfo(status=state.state, job_id=state.job_id, error=state.error)


def _summary(service, details: DocumentDetails) -> DocumentSummary:
    state = service.content_status(details.file_sha256)
    return DocumentSummary(
        document_id=UUID(details.document_id), filename=details.filename, document_type=details.document_type,
        size_bytes=details.size_bytes, page_count=details.page_count, uploaded_at=details.uploaded_at,
        file_sha256=details.file_sha256, chunk_count=details.chunk_count,
        indexing=IndexingInfo(status=state.state, job_id=state.job_id, error=state.error),
    )


def _not_found(document_id: UUID) -> ApiError:
    return ApiError(status.HTTP_404_NOT_FOUND, "document_not_found", f"Nie znaleziono dokumentu {document_id}.")


_SERVICE_ERRORS = {status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ServiceErrorResponse}}


@router.get("", response_model=DocumentListResponse, responses=_SERVICE_ERRORS,
            summary="Lista dokumentów ze stanem indeksowania")
async def list_documents(request: Request) -> DocumentListResponse:
    service = indexing_service(request)

    def collect() -> list[DocumentSummary]:
        return [_summary(service, details) for details in service.catalog.document_details()]

    documents = await run_in_threadpool(collect)
    return DocumentListResponse(count=len(documents), documents=documents)


@router.get("/{document_id}", response_model=DocumentSummary,
            responses={status.HTTP_404_NOT_FOUND: {"model": ServiceErrorResponse}, **_SERVICE_ERRORS},
            summary="Szczegóły dokumentu i stan indeksowania")
async def get_document(document_id: UUID, request: Request) -> DocumentSummary:
    service = indexing_service(request)

    def describe() -> DocumentSummary:
        return _summary(service, service.catalog.document_details(str(document_id))[0])

    try:
        return await run_in_threadpool(describe)
    except DocumentNotFoundError:
        raise _not_found(document_id) from None


@router.delete("/{document_id}", response_model=DocumentDeleteResponse,
               responses={status.HTTP_404_NOT_FOUND: {"model": ServiceErrorResponse}, **_SERVICE_ERRORS},
               summary="Usuń dokument; wspólne treści i wektory zostają, dopóki używa ich inny dokument")
async def delete_document(document_id: UUID, request: Request) -> DocumentDeleteResponse:
    service = indexing_service(request)
    try:
        result = await run_in_threadpool(service.delete_document, str(document_id))
    except DocumentNotFoundError:
        raise _not_found(document_id) from None
    return DocumentDeleteResponse(document_id=document_id, deleted=True, content_removed=result.content_removed,
                                  removed_chunks=len(result.orphaned_chunks))

