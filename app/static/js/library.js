// Document library: upload (button, drag & drop), list with indexing status, polling, deletion.
import { api, ApiError } from "./api.js";
import { h, clear, formatBytes, formatDate, toast, confirmDialog } from "./dom.js";
import { state, FINAL_INDEXING } from "./state.js";

const MAX_BYTES = 10 * 1024 * 1024;
const POLL_MS = 2000;
const STATUS_LABELS = {
  queued: "oczekuje", not_indexed: "oczekuje", processing: "indeksowanie", completed: "gotowy", failed: "błąd",
  disabled: "indeksowanie wyłączone",
};

const queue = [];
const activeKeys = new Set(); // files queued or uploading: the same file dropped twice is skipped
let uploading = false;
let pollTimer = null;
let refreshing = null;
let hooks = { changed: () => {}, removed: () => {} };

const fileKey = (file) => `${file.name}|${file.size}|${file.lastModified}`;

export function initLibrary(callbacks) {
  hooks = callbacks;
  const input = document.getElementById("file-input");
  const zone = document.getElementById("dropzone");
  document.getElementById("choose-files").addEventListener("click", (event) => { event.stopPropagation(); input.click(); });
  zone.addEventListener("click", (event) => { if (event.target !== input) input.click(); }); // input lives inside the zone
  zone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") { event.preventDefault(); input.click(); }
  });
  input.addEventListener("change", () => {
    addFiles([...input.files]);
    input.value = ""; // the same file can be chosen again later
  });
  document.getElementById("refresh-library").addEventListener("click", () => refreshCatalog({ notify: true }));
  initDragAndDrop(zone);
}

// One drop handler for the whole window (the zone only changes its look), so nested drag events cannot add the
// same files twice.
function initDragAndDrop(zone) {
  const overlay = document.getElementById("drop-overlay");
  let depth = 0;
  const hasFiles = (event) => [...(event.dataTransfer?.types || [])].includes("Files");
  window.addEventListener("dragenter", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    depth += 1;
    overlay.hidden = false;
    zone.classList.add("dragover");
  });
  window.addEventListener("dragover", (event) => { if (hasFiles(event)) event.preventDefault(); });
  window.addEventListener("dragleave", (event) => {
    if (!hasFiles(event)) return;
    depth = Math.max(0, depth - 1);
    if (depth === 0) { overlay.hidden = true; zone.classList.remove("dragover"); }
  });
  window.addEventListener("drop", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    depth = 0;
    overlay.hidden = true;
    zone.classList.remove("dragover");
    addFiles([...event.dataTransfer.files]);
  });
}

function uploadRow(file) {
  const row = h("li", { text: `${file.name}: w kolejce` });
  document.getElementById("uploads").prepend(row);
  return row;
}

function setRow(row, text, kind = "") {
  row.textContent = text;
  row.className = kind;
}

export function addFiles(files) {
  for (const file of files) {
    const key = fileKey(file);
    if (activeKeys.has(key)) continue; // already queued or uploading
    const row = uploadRow(file);
    const lower = file.name.toLowerCase();
    if (!lower.endsWith(".pdf") && !lower.endsWith(".txt")) {
      setRow(row, `${file.name}: nieobsługiwany typ pliku. Obsługiwane są pliki PDF i TXT.`, "error");
      continue;
    }
    if (file.size > MAX_BYTES) {
      setRow(row, `${file.name}: plik przekracza limit 10 MB.`, "error");
      continue;
    }
    if (file.size === 0) {
      setRow(row, `${file.name}: plik jest pusty.`, "error");
      continue;
    }
    activeKeys.add(key);
    queue.push({ file, key, row });
  }
  if (files.length) showLibraryIfHidden();
  processQueue();
}

function showLibraryIfHidden() {
  if (state.view !== "library") document.querySelector('.nav-item[data-view="library"]').click();
}

async function processQueue() {
  if (uploading) return;
  uploading = true;
  try {
    while (queue.length) {
      const item = queue.shift();
      setRow(item.row, `${item.file.name}: wysyłanie i odczyt tekstu…`);
      try {
        const response = await api.uploadDocument(item.file);
        // The response also carries the extracted text; it is not kept anywhere in the interface.
        const indexing = response.indexing.status === "disabled" ? " (indeksowanie wyłączone)" : "";
        setRow(item.row, `${response.filename}: dodano${indexing}. Indeksowanie trwa w tle.`, "ok");
      } catch (error) {
        const message = error instanceof ApiError ? error.message : "Nieznany błąd.";
        const hint = error.status === 503 ? " Serwer jest zajęty — dodaj plik ponownie za kilka sekund." : "";
        setRow(item.row, `${item.file.name}: ${message}${hint}`, "error"); // no automatic retry of an upload
      } finally {
        activeKeys.delete(item.key);
      }
      await refreshCatalog();
    }
  } finally {
    uploading = false;
  }
}

// Reloads the catalog. Documents that disappeared (deleted elsewhere, e.g. in another tab or with curl) are
// treated as deleted: their results are purged from the history.
export function refreshCatalog({ notify = false } = {}) {
  if (refreshing) return refreshing;
  refreshing = (async () => {
    try {
      const response = await api.listDocuments();
      const fresh = new Map(response.documents.map((d) => [d.document_id, d]));
      const gone = state.catalogLoaded ? [...state.documents.keys()].filter((id) => !fresh.has(id)) : [];
      // Document ids are never reused, so a document listed again was not deleted (e.g. an earlier incomplete
      // answer): it becomes searchable again. Results already purged stay purged.
      for (const id of fresh.keys()) state.deletedIds.delete(id);
      state.documents = fresh;
      state.catalogLoaded = true;
      if (gone.length) hooks.removed(gone, { external: true });
      hooks.changed();
      renderDocuments();
      schedulePolling();
      if (notify) toast("Lista dokumentów odświeżona.");
      return true;
    } catch (error) {
      renderDocuments(error);
      hooks.changed(error);
      return false;
    } finally {
      refreshing = null;
    }
  })();
  return refreshing;
}

function schedulePolling() {
  clearTimeout(pollTimer);
  const busy = [...state.documents.values()].some((d) => !FINAL_INDEXING.has(d.indexing.status));
  if (busy && document.visibilityState === "visible") pollTimer = setTimeout(() => refreshCatalog(), POLL_MS);
}

export function renderDocuments(error = null) {
  const list = document.getElementById("documents");
  const count = document.getElementById("library-count");
  clear(list);
  if (error && !state.catalogLoaded) {
    count.textContent = error.message || "Nie udało się pobrać listy dokumentów.";
    return;
  }
  const documents = [...state.documents.values()].sort((a, b) => b.uploaded_at.localeCompare(a.uploaded_at));
  const ready = documents.filter((d) => d.indexing.status === "completed").length;
  count.textContent = documents.length ? `Dokumenty: ${documents.length} (gotowe: ${ready})` : "Brak dokumentów. Dodaj plik PDF lub TXT.";
  for (const doc of documents) list.append(documentRow(doc));
}

function documentRow(doc) {
  const status = doc.indexing.status;
  const meta = [doc.document_type.toUpperCase(), formatBytes(doc.size_bytes)];
  if (doc.page_count) meta.push(`stron: ${doc.page_count}`);
  meta.push(`dodano ${formatDate(doc.uploaded_at)}`);
  if (status === "completed") meta.push(`fragmentów: ${doc.chunk_count}`);
  const remove = h("button", { className: "button small danger", text: "Usuń", attrs: { type: "button",
    "aria-label": `Usuń dokument ${doc.filename}` } });
  remove.addEventListener("click", () => deleteDocument(doc, remove));
  return h("li", { className: "document", attrs: { "data-document-id": doc.document_id } }, [
    h("div", { className: "document-main" }, [
      h("div", { className: "document-name", text: doc.filename }),
      h("div", { className: "document-meta", text: meta.join(" · ") }),
      status === "failed" ? h("div", { className: "document-meta", text: "Indeksowanie nie powiodło się. Usuń dokument i dodaj go ponownie." }) : null,
    ]),
    h("span", { className: `badge ${status === "not_indexed" ? "queued" : status}`, text: STATUS_LABELS[status] || status }),
    remove,
  ]);
}

async function deleteDocument(doc, button) {
  const ok = await confirmDialog(`Usunąć dokument „${doc.filename}”? Wyniki wyszukiwania, które go cytują, zostaną usunięte z historii tej karty.`);
  if (!ok) return;
  button.disabled = true;
  try {
    await api.deleteDocument(doc.document_id);
    hooks.removed([doc.document_id], { external: false, filename: doc.filename });
  } catch (error) {
    if (error.status === 404) {
      hooks.removed([doc.document_id], { external: true });
    } else {
      toast(`Nie usunięto dokumentu: ${error.message}`, "error");
      button.disabled = false;
      return;
    }
  }
  await refreshCatalog();
}

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && state.catalogLoaded) refreshCatalog();
});
