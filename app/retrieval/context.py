"""Context headers of chunks for the K2 retrieval profile (C4.4).

A header names the document (its first non-empty line), the parties (the text after
"pomiędzy" up to the end of that sentence) and the nearest paragraph heading ("§ n" or
"Art. n") at or before the chunk. It is a search representation only: it is added to the
text indexed by BM25 and to the reranker input. The stored chunk text, its offsets, its
identifier and every returned or cited text stay unchanged.

The rules are those of the validated experiment (``tests/retrieval_c4_experiment.py``,
frozen in ``tests/fixtures/retrieval_c4/c43_frozen.json``) and are deterministic. They are
simple: parties named only in a header table or after "między" are missed, and the
parties may include addresses. Nothing is guessed: a missing title, party or heading is
left out of the header.

The document text is rebuilt from the stored page texts exactly as the text extraction
joins them (non-empty pages separated by a blank line), so a chunk's position in the
document is the start of its page plus its offset in the page.
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from app.law_text import is_law_text
from app.storage.catalog import PageText

PAGE_SEPARATOR = "\n\n"  # app.text_extraction joins the pages of a PDF this way
TITLE_MAX = 160
PARTIES_MAX = 240
PARTIES_WINDOW = 3000
SECTION_MAX = 100
FIELDS = ("title", "parties", "section")

_SPACES = re.compile(r"\s+")
_SECTION = re.compile(r"^\s*((?:§\s*\d+[a-z]?|Art\.\s*\d+[a-z]?)\.?[^\n]{0,80})$", re.MULTILINE | re.IGNORECASE)
# Up to the end of the line that closes the sentence: "Sp. z o.o." must not end the parties.
_PARTIES = re.compile(r"\bpomiędzy\b:?(.{3,400}?)(?:\.[ \t]*\n|\n[ \t]*\n|$)", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class DocumentContext:
    title: str
    parties: str
    sections: tuple[tuple[int, str], ...]  # (offset in the document text, heading)
    page_starts: dict[int | None, int]  # page number -> offset of the page in the document text


def document_metadata(text: str) -> tuple[str, str, tuple[tuple[int, str], ...]]:
    if is_law_text(text):  # every provision already starts with its act and number
        return "", "", ()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    title = lines[0][:TITLE_MAX] if lines else ""
    match = _PARTIES.search(text[:PARTIES_WINDOW])
    parties = _SPACES.sub(" ", match.group(1)).strip(" ,:;")[:PARTIES_MAX] if match else ""
    sections = tuple((m.start(1), _SPACES.sub(" ", m.group(1)).strip()[:SECTION_MAX]) for m in _SECTION.finditer(text))
    return title, parties, sections


def document_context(pages: Sequence[PageText]) -> DocumentContext:
    page_starts: dict[int | None, int] = {}
    parts, offset = [], 0
    for page in pages:
        if not page.text:
            continue
        if parts:
            offset += len(PAGE_SEPARATOR)
        page_starts[page.page_number] = offset
        parts.append(page.text)
        offset += len(page.text)
    title, parties, sections = document_metadata(PAGE_SEPARATOR.join(parts))
    return DocumentContext(title, parties, sections, page_starts)


def section_for(start: int, sections: Iterable[tuple[int, str]]) -> str:
    """The nearest heading starting at or before the chunk's first character (or inside its first line)."""
    best = ""
    for offset, heading in sections:
        if offset <= start + 1:
            best = heading
        else:
            break
    return best


def header_lines(context: DocumentContext, chunk_text: str, page_number: int | None, start_char: int,
                 fields: Iterable[str] = FIELDS) -> list[str]:
    fields = set(fields)
    out = []
    if "title" in fields and context.title:
        out.append(f"[Dokument: {context.title}]")
    if "parties" in fields and context.parties:
        out.append(f"[Strony: {context.parties}]")
    if "section" in fields:
        heading = section_for(context.page_starts.get(page_number, 0) + start_char, context.sections)
        if heading and not chunk_text.lstrip().startswith(heading[:20]):
            out.append(f"[{heading}]")
    return out


def with_header(chunk_text: str, lines: Sequence[str]) -> str:
    return ("\n".join(lines) + "\n" + chunk_text) if lines else chunk_text


def shortened(fields: Sequence[str]) -> list[tuple[str, ...]]:
    """Header field sets from the full one to none: parties go first (the longest), then the title."""
    order = [tuple(fields)]
    for drop in ("parties", "title", "section"):
        if drop in order[-1]:
            order.append(tuple(f for f in order[-1] if f != drop))
    if order[-1]:
        order.append(())
    return order
