"""Pydantic models describing the public API contract."""

from enum import Enum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.document_validation import DocumentType


class ExtractionStatus(str, Enum):
    COMPLETED = "completed"


class ExtractionResult(BaseModel):
    """Text extracted from the document."""

    status: ExtractionStatus
    text: str
    character_count: int
    page_count: int | None  # None for TXT, which has no pages
    empty_pages: list[int]  # 1-based PDF pages without a text layer


class IndexingInfo(BaseModel):
    """Background indexing of the document's text.

    ``status``: ``queued`` / ``processing`` / ``completed`` / ``failed``, ``not_indexed``
    (stored, no job yet), or ``disabled`` (the indexing service is not running, so the
    document was not stored; see INDEXING_ENABLED).
    """

    status: str
    job_id: str | None
    error: str | None = None


class DocumentUploadResponse(BaseModel):
    document_id: UUID
    filename: str
    document_type: DocumentType
    media_type: str
    size_bytes: int
    extraction: ExtractionResult
    indexing: IndexingInfo


class ErrorResponse(BaseModel):
    detail: str


# --- C3.5: persistence, indexing and search -------------------------------------------


class DocumentSummary(BaseModel):
    document_id: UUID
    filename: str
    document_type: DocumentType
    size_bytes: int
    page_count: int | None
    uploaded_at: str
    file_sha256: str
    chunk_count: int
    indexing: IndexingInfo


class DocumentListResponse(BaseModel):
    count: int
    documents: list[DocumentSummary]


class DocumentDeleteResponse(BaseModel):
    document_id: UUID
    deleted: bool
    content_removed: bool  # False when another upload of the same file still uses it
    removed_chunks: int  # unique chunks (and their vectors) no document uses any more


MAX_QUERY_CHARACTERS = 2000


class SearchScope(BaseModel):
    """Documents to search (K6). Omit ``scope`` to search every document (K2)."""

    model_config = ConfigDict(extra="forbid")

    document_ids: list[UUID]  # 1-50 distinct ids; empty -> 422 scope_empty (checked by the service)


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARACTERS)
    top_k: int = Field(default=5, ge=1, le=5)
    scope: SearchScope | None = None

    @field_validator("query")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Zapytanie nie może być puste.")
        return value


class SourceLocation(BaseModel):
    document_id: UUID
    filename: str
    page_number: int | None  # None for TXT
    chunk_index: int
    start_char: int  # offsets in the page text (whole text for TXT)
    end_char: int


class SearchResult(BaseModel):
    rank: int
    chunk_id: str  # SHA-256 of the chunk text
    text: str
    rerank_score: float
    locations: list[SourceLocation]


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
    index_id: str
    retrieval_config_id: str
    searched_chunks: int  # within the scope, if any
    pending_documents: int  # within the scope, if any
    timings_ms: dict[str, float]
    scope: SearchScope | None = None  # echo of the requested scope; None: every document


class ServiceErrorResponse(BaseModel):
    detail: str
    reason: str


class RebuildJob(BaseModel):
    job_id: str
    state: str
    attempts: int
    error: str | None = None


class RebuildResponse(BaseModel):
    created: bool  # False: a rebuild was already queued or running; no new job was made
    job: RebuildJob


class VectorSearchStatus(BaseModel):
    method: str  # "exact_cosine": in-memory matrix, ChromaDB only stores the vectors
    snapshot_loaded: bool
    snapshot_vectors: int | None
    snapshot_version: int | None
    matrix_mb: float | None
    warning_threshold: int
    warning: str | None  # set above the threshold; search keeps working


class IndexStatusResponse(BaseModel):
    state: str  # "ready" or the reason search is refused
    search_available: bool
    configured_index_id: str
    active_index_id: str | None
    compatible: bool
    differences: list[str]  # vector settings that differ (rebuild needed)
    retrieval_config_id: str
    documents: int
    pending_documents: int
    required_chunks: int
    indexed_chunks: int
    vectors: int | None  # in the ChromaDB collection; None when it is missing
    consistent: bool
    jobs: dict[str, dict[str, int]]
    last_rebuild: RebuildJob | None
    vector_search: VectorSearchStatus
    # Cleanup after deletions (journal, job history, memory). True while a purge job is
    # open; a success means the SQLite files no longer hold the deleted data, not that
    # it is physically erased from the disk (docs/AUDYT_USUWANIA.md).
    cleanup_pending: bool
    cleanup_attempts: int
    cleanup_last_error: str | None
    cleanup_last_success: str | None
