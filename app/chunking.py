"""Splitting extracted text into overlapping chunks with source metadata.

Independent of HTTP, embeddings and storage. Design choices:

* Chunks never cross page boundaries, so every chunk has exactly one page number.
* A chunk's text is always an exact slice ``page_text[start_char:end_char]``,
  so later citations can be traced back to the source without reconstruction.
* A chunk ends at the best available boundary within the size limit:
  paragraph, then sentence, then line, then word; a hard cut only as a last resort.
* The overlap with the previous chunk starts at a sentence boundary if one falls
  inside the overlap window, otherwise at a word boundary.
"""

import hashlib
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass

from app.law_text import MAX_BLOCK_CHARS, is_law_text, law_spans
from app.text_extraction import ExtractedText

# Bumped whenever the splitting rules change, so that stored chunks and vectors are rebuilt.
CHUNKER_VERSION = "c1-2026-11-22"

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150

CHUNK_SIZE_ENV = "CHUNK_SIZE"
CHUNK_OVERLAP_ENV = "CHUNK_OVERLAP"

# A chunk shorter than this fraction of chunk_size is only produced at the end of a page;
# below it, the search for a "nice" boundary gives up in favour of filling the chunk.
_MIN_FILL_RATIO = 0.5

# In every pattern, group 1 is the whitespace that separates two units: a chunk ends where
# the group starts and the following chunk (without overlap) starts where the match ends.
_PARAGRAPH_BREAK = re.compile(r"(\n[ \t]*\n\s*)")
_LINE_BREAK = re.compile(r"(\n\s*)")
_WHITESPACE = re.compile(r"(\s+)")
# End of sentence: terminal punctuation and optional closing quotes/brackets (kept in the
# chunk), whitespace, then something that starts a sentence: an uppercase letter, §,
# an opening quote or bracket.
_SENTENCE_END = re.compile(r"[.!?…][\"'”»)\]]*(\s+)(?=[^\W\d_a-ząćęłńóśźż]|[§„\"«(\[])")
# Lookahead needs a few characters past the window to recognise a sentence start.
_LOOKAHEAD_MARGIN = 8
# Abbreviations common in Polish legal text; a period after them does not end a sentence.
_ABBREVIATIONS = frozenset(
    "art ust pkt lit ul al np tj tzn ok dr mgr inż prof sp nr poz dz zm tel św pl os ww tzw".split()
)
_WORD_BEFORE = re.compile(r"(\w+)\.[\"'”»)\]]*$")


@dataclass(frozen=True)
class ChunkingConfig:
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP

    def __post_init__(self) -> None:
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be at least 0 and smaller than chunk_size")

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "ChunkingConfig":
        """Read ``CHUNK_SIZE`` and ``CHUNK_OVERLAP``; missing values fall back to defaults."""
        environ = os.environ if environ is None else environ
        return cls(
            chunk_size=_read_int(environ, CHUNK_SIZE_ENV, DEFAULT_CHUNK_SIZE),
            chunk_overlap=_read_int(environ, CHUNK_OVERLAP_ENV, DEFAULT_CHUNK_OVERLAP),
        )


@dataclass(frozen=True)
class ChunkMetadata:
    document_id: str
    filename: str
    page_number: int | None  # 1-based PDF page; None for TXT, which has no pages
    chunk_index: int  # 0-based, sequential across the whole document
    start_char: int  # offsets within the page text (whole text for TXT)
    end_char: int
    content_sha256: str  # hash of the chunk text, for later deduplication


@dataclass(frozen=True)
class Chunk:
    text: str
    metadata: ChunkMetadata


def sha256_hex(data: bytes | str) -> str:
    """SHA-256 of raw bytes, or of a string encoded as UTF-8."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def chunk_document(
    extracted: ExtractedText,
    *,
    document_id: str,
    filename: str,
    config: ChunkingConfig | None = None,
) -> list[Chunk]:
    """Split a document extracted in stage B into chunks with source metadata."""
    if not document_id:
        raise ValueError("document_id must not be empty")
    if not filename:
        raise ValueError("filename must not be empty")
    config = config or ChunkingConfig()

    # TXT has no pages: its whole text is one unit without a page number.
    units = [(page.page_number, page.text) for page in extracted.pages] or [(None, extracted.text)]

    chunks: list[Chunk] = []
    for page_number, page_text in units:
        for start, end in _spans(page_number, page_text, config):
            text = page_text[start:end]
            metadata = ChunkMetadata(
                document_id=document_id,
                filename=filename,
                page_number=page_number,
                chunk_index=len(chunks),
                start_char=start,
                end_char=end,
                content_sha256=sha256_hex(text),
            )
            chunks.append(Chunk(text=text, metadata=metadata))
    return chunks


def _spans(page_number: int | None, text: str, config: ChunkingConfig) -> list[tuple[int, int]]:
    """Built-in statutes: one chunk per provision (``app.law_text``); every other text: ``split_into_spans``."""
    if page_number is not None or not is_law_text(text):
        return split_into_spans(text, config)
    spans = []
    for start, end in law_spans(text):
        if end - start <= MAX_BLOCK_CHARS:
            spans.append((start, end))
        else:
            spans += [(start + a, start + b) for a, b in split_into_spans(text[start:end], config)]
    return spans


def split_into_spans(text: str, config: ChunkingConfig) -> list[tuple[int, int]]:
    """Return ``(start, end)`` offsets of chunks of ``text``, trimmed of surrounding whitespace."""
    spans: list[tuple[int, int]] = []
    position = _skip_whitespace(text, 0)
    length = len(text)

    while position < length:
        window_end = position + config.chunk_size
        if window_end >= length:
            end = length
        else:
            # The chunk must reach at least one non-whitespace character past the previous
            # chunk; otherwise it would only repeat text already covered.
            min_end = _skip_whitespace(text, spans[-1][1]) + 1 if spans else 0
            end = _best_break(text, position, window_end, config.chunk_size, min_end)

        span = _trim(text, position, end)
        # A span ending where the previous one ends lies wholly inside it (e.g. a hard cut
        # that fell into whitespace); it would add no text, only a duplicate.
        if span is not None and (not spans or span[1] > spans[-1][1]):
            spans.append(span)
        if end >= length:
            break

        next_position = _overlap_start(text, position, end, config.chunk_overlap)
        # Always move forward, even if the overlap window offers no usable boundary.
        position = next_position if next_position > position else end
        position = _skip_whitespace(text, position)

    return spans


def _best_break(text: str, start: int, window_end: int, chunk_size: int, min_end: int) -> int:
    """Pick where a chunk starting at ``start`` should end, within ``[min_end, window_end]``.

    Boundaries are searched only in the second half of the window, so that a
    preference for paragraphs does not produce many tiny chunks.
    """
    search_from = max(start + max(1, int(chunk_size * _MIN_FILL_RATIO)), min_end)
    for finder in (_last_paragraph_break, _last_sentence_end, _last_line_break, _last_word_break):
        boundary = finder(text, search_from, window_end)
        if boundary is not None:
            return boundary
    return window_end  # no boundary at all (e.g. a very long token): hard cut


def _overlap_start(text: str, chunk_start: int, chunk_end: int, overlap: int) -> int:
    """Start of the next chunk: at most ``overlap`` characters before ``chunk_end``."""
    if overlap == 0:
        return chunk_end
    window_start = max(chunk_start + 1, chunk_end - overlap)
    sentence = _first_boundary(_SENTENCE_END, text, window_start, chunk_end, sentence=True)
    if sentence is not None:
        return sentence
    word = _first_boundary(_WHITESPACE, text, window_start, chunk_end)
    return word if word is not None else chunk_end


def _last_paragraph_break(text: str, lo: int, hi: int) -> int | None:
    return _last_boundary(_PARAGRAPH_BREAK, text, lo, hi)


def _last_sentence_end(text: str, lo: int, hi: int) -> int | None:
    return _last_boundary(_SENTENCE_END, text, lo, hi, sentence=True)


def _last_line_break(text: str, lo: int, hi: int) -> int | None:
    return _last_boundary(_LINE_BREAK, text, lo, hi)


def _last_word_break(text: str, lo: int, hi: int) -> int | None:
    return _last_boundary(_WHITESPACE, text, lo, hi)


def _last_boundary(
    pattern: re.Pattern[str], text: str, lo: int, hi: int, *, sentence: bool = False
) -> int | None:
    """Offset where the last separator in ``[lo, hi]`` begins (the chunk ends there)."""
    best = None
    for match in pattern.finditer(text, lo, min(len(text), hi + _LOOKAHEAD_MARGIN)):
        boundary = match.start(1)
        if boundary > hi:
            break
        if sentence and _ends_with_abbreviation(text, boundary):
            continue
        best = boundary
    return best


def _first_boundary(
    pattern: re.Pattern[str], text: str, lo: int, hi: int, *, sentence: bool = False
) -> int | None:
    """Start of the first word that follows a separator inside ``[lo, hi)``."""
    for match in pattern.finditer(text, lo, min(len(text), hi + _LOOKAHEAD_MARGIN)):
        if match.end() >= hi:
            break
        if sentence and _ends_with_abbreviation(text, match.start(1)):
            continue
        return match.end()
    return None


def _ends_with_abbreviation(text: str, position: int) -> bool:
    """True if the period before ``position`` follows an abbreviation or a bare number.

    A period after a number is an ordinal in Polish legal text ("Art. 1.", "§ 2.", "1."),
    so breaking there would separate a provision's number from its content.
    """
    found = _WORD_BEFORE.search(text, max(0, position - 20), position)
    if not found:
        return False
    word = found.group(1)
    return word.isdigit() or word.lower() in _ABBREVIATIONS


def _skip_whitespace(text: str, position: int) -> int:
    while position < len(text) and text[position].isspace():
        position += 1
    return position


def _trim(text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _read_int(environ: Mapping[str, str], name: str, default: int) -> int:
    raw = environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None
