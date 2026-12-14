"""Validation of uploaded documents, independent of the HTTP layer.

The format is determined from the file content, not only from the extension:
the extension states the claimed format and the content must match it.
"""

import unicodedata
from enum import Enum
from pathlib import PurePath

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MiB
# Room for multipart boundaries and part headers on top of the document itself.
MULTIPART_OVERHEAD_BYTES = 64 * 1024
MAX_REQUEST_BODY_BYTES = MAX_FILE_SIZE_BYTES + MULTIPART_OVERHEAD_BYTES
MAX_FILENAME_LENGTH = 255
FILE_TOO_LARGE_MESSAGE = f"Plik przekracza limit {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."

# PDF header may be preceded by a few junk bytes; readers accept it within the first 1 KB.
_PDF_HEADER = b"%PDF-"
_PDF_EOF_MARKER = b"%%EOF"
_PDF_SEARCH_WINDOW = 1024


class DocumentType(str, Enum):
    PDF = "pdf"
    TXT = "txt"

    @property
    def media_type(self) -> str:
        return _MEDIA_TYPES[self]


_MEDIA_TYPES = {
    DocumentType.PDF: "application/pdf",
    DocumentType.TXT: "text/plain",
}

_EXTENSIONS = {
    ".pdf": DocumentType.PDF,
    ".txt": DocumentType.TXT,
}


class DocumentValidationError(Exception):
    """Base class for validation errors; ``message`` is safe to return to the client."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InvalidDocumentError(DocumentValidationError):
    """The file is empty, damaged or its content does not match the declared format."""


class DocumentTooLargeError(DocumentValidationError):
    """The file exceeds the size limit."""


class UnsupportedDocumentTypeError(DocumentValidationError):
    """The file format is not supported."""


class UnprocessableDocumentError(DocumentValidationError):
    """The file is valid, but its content cannot be processed (e.g. no text layer, password)."""


def sanitize_filename(filename: str | None) -> str:
    """Return the base name of a client-supplied filename, without any path parts."""
    if not filename:
        raise InvalidDocumentError("Brak nazwy pliku.")
    # Checked on the raw value, so that e.g. a trailing newline is rejected, not stripped.
    # Cc: control characters (newline, ESC, ...); Cf: invisible format characters
    # such as the right-to-left override used to disguise file extensions.
    if any(unicodedata.category(char) in ("Cc", "Cf") for char in filename):
        raise InvalidDocumentError("Nazwa pliku zawiera niedozwolone znaki sterujące.")
    # Clients may send Windows-style paths; normalise separators before taking the base name.
    name = PurePath(filename.replace("\\", "/")).name.strip()
    # macOS sends decomposed (NFD) Polish letters; NFC keeps names and their length consistent.
    name = unicodedata.normalize("NFC", name)
    if not name:
        raise InvalidDocumentError("Nieprawidłowa nazwa pliku.")
    if len(name) > MAX_FILENAME_LENGTH:
        raise InvalidDocumentError(
            f"Nazwa pliku może mieć maksymalnie {MAX_FILENAME_LENGTH} znaków."
        )
    return name


def detect_declared_type(filename: str) -> DocumentType:
    """Map the file extension to a supported document type."""
    extension = PurePath(filename).suffix.lower()
    document_type = _EXTENSIONS.get(extension)
    if document_type is None:
        supported = ", ".join(sorted(_EXTENSIONS))
        raise UnsupportedDocumentTypeError(
            f"Nieobsługiwany format pliku. Obsługiwane formaty: {supported}."
        )
    return document_type


def check_size(size_bytes: int) -> None:
    if size_bytes > MAX_FILE_SIZE_BYTES:
        raise DocumentTooLargeError(FILE_TOO_LARGE_MESSAGE)


def validate_document(filename: str, content: bytes) -> DocumentType:
    """Validate the document and return its type.

    Checks are ordered so that the cheapest and most specific error wins:
    format (415), size (413), then content (400).
    """
    document_type = detect_declared_type(filename)
    check_size(len(content))
    if not content:
        raise InvalidDocumentError("Plik jest pusty.")

    if document_type is DocumentType.PDF:
        _validate_pdf(content)
    else:
        _validate_txt(content)
    return document_type


def _validate_pdf(content: bytes) -> None:
    if _PDF_HEADER not in content[:_PDF_SEARCH_WINDOW]:
        raise InvalidDocumentError("Zawartość pliku nie jest prawidłowym dokumentem PDF.")
    if _PDF_EOF_MARKER not in content[-_PDF_SEARCH_WINDOW:]:
        raise InvalidDocumentError("Plik PDF jest niekompletny lub uszkodzony.")


def decode_txt(content: bytes) -> str:
    """Decode a TXT document as UTF-8, accepting an optional byte order mark."""
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise InvalidDocumentError("Plik tekstowy musi być zakodowany w UTF-8.") from None


def _validate_txt(content: bytes) -> None:
    text = decode_txt(content)
    if "\x00" in text:
        raise InvalidDocumentError("Plik tekstowy zawiera dane binarne.")
    if not text.strip():
        raise InvalidDocumentError("Plik tekstowy nie zawiera treści.")
