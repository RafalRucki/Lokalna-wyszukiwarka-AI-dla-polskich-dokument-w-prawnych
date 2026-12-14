// The only module that calls fetch(). Same-origin requests to the local FastAPI server; no other hosts.
// Errors become ApiError {status, reason, message}; network failures have status 0, timeouts reason "timeout",
// client-side cancellation reason "cancelled" (the server may still finish its work: there is no cancel endpoint).

export const SEARCH_TIMEOUT_MS = 60000;
export const UPLOAD_TIMEOUT_MS = 120000;
const DEFAULT_TIMEOUT_MS = 15000;
const MAX_RETRY_AFTER_S = 10;

export class ApiError extends Error {
  constructor(status, reason, message, retryAfter = null) {
    super(message);
    this.status = status;
    this.reason = reason;
    this.retryAfter = retryAfter;
  }
}

const MESSAGES = {
  network: "Brak połączenia z aplikacją. Czy serwer działa?",
  timeout: "Przekroczono czas oczekiwania na odpowiedź serwera. Serwer mógł nie zakończyć obliczeń.",
  cancelled: "Anulowano oczekiwanie na wynik. Serwer mógł dokończyć wyszukiwanie w tle.",
  scope_unknown_documents: "Wybrany dokument został usunięty. Zaktualizuj zakres.",
  no_active_index: "Brak zaindeksowanych dokumentów. Dodaj dokument i poczekaj na zakończenie indeksowania.",
  rebuilding: "Indeks jest przebudowywany. Wyszukiwanie wróci za chwilę.",
  indexing_disabled: "Usługa wyszukiwania nie działa (serwer się uruchamia, zamyka albo indeksowanie jest wyłączone).",
  validation: "Nieprawidłowe dane żądania.",
};

function retryAfterSeconds(response) {
  const value = Number.parseInt(response.headers.get("Retry-After") || "", 10);
  return Number.isFinite(value) && value >= 0 ? Math.min(value, MAX_RETRY_AFTER_S) : null;
}

async function errorFrom(response) {
  let body = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  const reason = body && typeof body.reason === "string" ? body.reason : `http_${response.status}`;
  let message;
  if (MESSAGES[reason]) {
    message = MESSAGES[reason];
  } else if (body && typeof body.detail === "string") {
    message = body.detail; // server messages are short Polish texts without document content
  } else if (body && Array.isArray(body.detail)) {
    message = MESSAGES.validation;
  } else {
    message = `Błąd serwera (HTTP ${response.status}).`;
  }
  return new ApiError(response.status, reason, message, retryAfterSeconds(response));
}

async function request(path, { method = "GET", json, body, signal, timeoutMs = DEFAULT_TIMEOUT_MS } = {}) {
  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => { timedOut = true; controller.abort(); }, timeoutMs);
  const onAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) controller.abort();
    else signal.addEventListener("abort", onAbort, { once: true });
  }
  const init = { method, signal: controller.signal, credentials: "same-origin", cache: "no-store", headers: {} };
  if (json !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(json);
  } else if (body !== undefined) {
    init.body = body; // FormData: the browser sets the multipart boundary
  }
  try {
    const response = await fetch(path, init);
    if (!response.ok) throw await errorFrom(response);
    return await response.json();
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (error && error.name === "AbortError") {
      throw timedOut ? new ApiError(0, "timeout", MESSAGES.timeout) : new ApiError(0, "cancelled", MESSAGES.cancelled);
    }
    throw new ApiError(0, "network", MESSAGES.network);
  } finally {
    clearTimeout(timer);
    if (signal) signal.removeEventListener("abort", onAbort);
  }
}

export const api = {
  health: () => request("/health", { timeoutMs: 5000 }),
  indexStatus: () => request("/index/status"),
  listDocuments: () => request("/documents"),
  getDocument: (id) => request(`/documents/${encodeURIComponent(id)}`),
  deleteDocument: (id) => request(`/documents/${encodeURIComponent(id)}`, { method: "DELETE", timeoutMs: 30000 }),
  uploadDocument(file, signal) {
    const form = new FormData();
    form.append("file", file, file.name);
    return request("/documents", { method: "POST", body: form, signal, timeoutMs: UPLOAD_TIMEOUT_MS });
  },
  // body: {query, top_k, scope?}; built once per search entry and reused unchanged by every retry.
  search: (body, signal) => request("/search", { method: "POST", json: body, signal, timeoutMs: SEARCH_TIMEOUT_MS }),
};
