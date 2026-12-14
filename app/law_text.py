"""Built-in statutes: a plain-text format with one legal provision per block, and their import at start-up.

A library file (made by ``tests/law_library.py``) looks like this::

    Kodeks rodzinny i opiekuńczy
    [[przepisy-v1]]
    <two blank lines>
    Kodeks rodzinny i opiekuńczy, art. 47 § 1
    § 1. Małżonkowie mogą przez umowę ...
    <two blank lines>
    ...

Each block is one chunk, so a provision is never cut in the middle and always carries its number. Files of users do
not contain the marker and are chunked as before, so existing vectors stay valid (``CHUNKER_VERSION`` is unchanged).
"""

import hashlib
import logging
import uuid
from pathlib import Path

LAW_LIBRARY_ENV = "LAW_LIBRARY_DIR"
MARKER = "[[przepisy-v1]]"
MAX_BLOCK_CHARS = 1600  # longer blocks are not from our builder and are split like ordinary text
SEPARATOR = "\n\n\n"
logger = logging.getLogger(__name__)


def is_law_text(text: str) -> bool:
    return text[:400].split("\n", 2)[1:2] == [MARKER]


def law_spans(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` of every provision block; the title block with the marker is not one."""
    spans, offset = [], 0
    for block in text.split(SEPARATOR):
        body = block.strip()
        if body and MARKER not in body:
            start = offset + block.index(body)
            spans.append((start, start + len(body)))
        offset += len(block) + len(SEPARATOR)
    return spans


def import_library(service, directory: Path) -> int:
    """Queue library files the catalog does not have yet; returns how many were added."""
    from app.storage.catalog import PageText  # the catalog imports chunking, which imports this module

    known = {document.file_sha256 for document in service.catalog.list_documents()}
    added = 0
    for path in sorted(directory.glob("*.txt")):
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        text = content.decode("utf-8")
        if digest in known:
            continue
        if not is_law_text(text):
            logger.warning("Law library: %s is not a library file, skipped", path.name)
            continue
        service.add_document(document_id=str(uuid.uuid4()), filename=path.name, file_sha256=digest, document_type="txt",
                             size_bytes=len(content), pages=[PageText(None, text)])
        added += 1
    if added:
        logger.info("Law library: %d statutes queued for indexing", added)
    return added
