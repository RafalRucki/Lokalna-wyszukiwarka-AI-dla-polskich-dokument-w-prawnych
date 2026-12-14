"""Text extraction from validated documents, independent of the HTTP layer.

Document content is untrusted: the PDF parser runs with pypdf's built-in
decompression limits plus our own page and character limits, and the extracted
text is cleaned of control characters before it leaves this module.
"""

import logging
import re
import time
import unicodedata
from dataclasses import dataclass
from io import BytesIO

from pypdf import PasswordType, PdfReader, apply_configuration
from pypdf.errors import DependencyError, LimitReachedError

from app.document_validation import (
    MAX_FILE_SIZE_BYTES,
    DocumentType,
    InvalidDocumentError,
    UnprocessableDocumentError,
    decode_txt,
)

logger = logging.getLogger(__name__)

# ~0.05 s per dense page of real text: 500 pages stay well within MAX_EXTRACTION_SECONDS.
MAX_PDF_PAGES = 500
# Equal to the file limit, so any valid TXT fits (UTF-8 never has more characters than bytes);
# it only bites on PDFs whose compressed streams expand into very large text.
MAX_EXTRACTED_CHARACTERS = MAX_FILE_SIZE_BYTES
# A few KB of compressed content can cost seconds of CPU per page; pypdf bounds a single
# page, this bounds the whole document. Checked between pages, so it can overrun by one page.
MAX_EXTRACTION_SECONDS = 30.0
# pypdf's default (2,000,000 tokens per content stream) lets one crafted 16 KB page cost ~18 s
# of CPU. 200,000 caps that at ~0.3 s; a dense real page of text uses ~12,000 tokens.
PDF_STREAM_TOKEN_LIMIT = 200_000

_PAGE_SEPARATOR = "\n\n"
# Unicode category Cc is exactly U+0000–U+001F and U+007F–U+009F; keep tab and newline.
_CONTROL_CHARACTERS = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f]")


@dataclass(frozen=True)
class PageText:
    page_number: int  # 1-based, as shown to users
    text: str


@dataclass(frozen=True)
class ExtractedText:
    text: str
    page_count: int | None  # None for formats without pages (TXT)
    pages: tuple[PageText, ...]  # per-page text, kept for source locations in later stages
    empty_pages: tuple[int, ...]


def extract_text(document_type: DocumentType, content: bytes) -> ExtractedText:
    """Extract text from a document that has already passed ``validate_document``."""
    if document_type is DocumentType.PDF:
        return _extract_pdf(content)
    return _extract_txt(content)


def _extract_txt(content: bytes) -> ExtractedText:
    text = clean_text(decode_txt(content))
    if not text:
        raise InvalidDocumentError("Plik tekstowy nie zawiera treści.")
    return ExtractedText(text=text, page_count=None, pages=(), empty_pages=())


def _extract_pdf(content: bytes) -> ExtractedText:
    # Scoped to this call (pypdf keeps configuration in a ContextVar), not process-wide.
    with apply_configuration(stream_parsing_work_maximum_count=PDF_STREAM_TOKEN_LIMIT):
        return _extract_pdf_with_limits(content)


def _extract_pdf_with_limits(content: bytes) -> ExtractedText:
    try:
        reader = PdfReader(BytesIO(content))
        if reader.is_encrypted:
            _decrypt_without_password(reader)
        page_count = len(reader.pages)
        if page_count == 0:
            raise InvalidDocumentError("Plik PDF nie zawiera żadnych stron.")
        if page_count > MAX_PDF_PAGES:
            raise UnprocessableDocumentError(
                f"Dokument PDF ma {page_count} stron; obsługiwane są dokumenty do {MAX_PDF_PAGES} stron."
            )
        pages = _extract_pages(reader)
    except (InvalidDocumentError, UnprocessableDocumentError):
        raise
    except LimitReachedError as error:
        logger.warning("PDF rejected: pypdf safety limit reached (%s)", error)
        raise UnprocessableDocumentError(
            "Dokument PDF jest zbyt złożony, aby bezpiecznie odczytać jego treść."
        ) from error
    except Exception as error:
        # pypdf raises many exception types on malformed input; the type is logged,
        # the document content never is.
        logger.warning("PDF rejected: parsing failed with %s", type(error).__name__)
        raise InvalidDocumentError(
            "Plik PDF jest uszkodzony lub nie można odczytać jego struktury."
        ) from error

    empty_pages = tuple(page.page_number for page in pages if not page.text)
    if len(empty_pages) == len(pages):
        raise UnprocessableDocumentError(
            "Dokument PDF nie zawiera warstwy tekstowej (np. jest skanem). "
            "Rozpoznawanie tekstu ze skanów (OCR) nie jest obsługiwane."
        )
    text = _PAGE_SEPARATOR.join(page.text for page in pages if page.text)
    return ExtractedText(text=text, page_count=len(pages), pages=pages, empty_pages=empty_pages)


def _decrypt_without_password(reader: PdfReader) -> None:
    """Open PDFs that are encrypted only with an owner password (empty user password)."""
    try:
        result = reader.decrypt("")
    except DependencyError as error:
        # AES encryption needs the optional 'cryptography' package, which is not installed.
        raise UnprocessableDocumentError(
            "Dokument PDF używa nieobsługiwanego szyfrowania."
        ) from error
    if result == PasswordType.NOT_DECRYPTED:
        raise UnprocessableDocumentError("Dokument PDF jest zabezpieczony hasłem.")


def _extract_pages(reader: PdfReader) -> tuple[PageText, ...]:
    pages: list[PageText] = []
    total_characters = 0
    deadline = time.monotonic() + MAX_EXTRACTION_SECONDS
    for page_number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        total_characters += len(text)
        if total_characters > MAX_EXTRACTED_CHARACTERS:
            raise UnprocessableDocumentError(
                "Tekst dokumentu PDF przekracza dopuszczalną długość."
            )
        if time.monotonic() > deadline:
            logger.warning("PDF rejected: extraction time limit exceeded at page %d", page_number)
            raise UnprocessableDocumentError(
                "Odczyt treści dokumentu PDF trwał zbyt długo; dokument jest zbyt złożony."
            )
        pages.append(PageText(page_number=page_number, text=text))
    return tuple(pages)


def clean_text(text: str) -> str:
    """Normalise extracted text without changing its meaning.

    Unifies line endings and Unicode form, drops control characters other than
    newline and tab, and trims trailing spaces that PDF layouts often add.
    """
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = _CONTROL_CHARACTERS.sub("", text)
    lines = (line.rstrip() for line in text.split("\n"))
    return "\n".join(lines).strip()
