// Application state kept in memory only. Search history (questions, results, citations) is never written to
// localStorage, sessionStorage or IndexedDB; localStorage holds only the theme and the sidebar state.

export const UI_KEYS = { theme: "ada.theme", sidebar: "ada.sidebar" };
export const FINAL_INDEXING = new Set(["completed", "failed", "disabled"]);
export const MAX_SESSIONS = 50;
export const MAX_ENTRIES_PER_SESSION = 100;

let nextId = 1;
const newId = (prefix) => `${prefix}${nextId++}`;

export const state = {
  documents: new Map(), // document_id -> DocumentSummary from GET /documents
  catalogLoaded: false,
  deletedIds: new Set(), // documents deleted while this page is open (here or elsewhere)
  scope: { mode: "all", ids: new Set() }, // "all" = K2 (no scope); "selected" = K6 with exactly these ids
  sessions: [],
  activeSessionId: null,
  view: "search",
  pendingSearch: null, // {entryId, controller}: one search at a time per page
};

export function createSession() {
  const session = { id: newId("s"), title: "", createdAt: Date.now(), entries: [] };
  state.sessions.unshift(session);
  if (state.sessions.length > MAX_SESSIONS) state.sessions.length = MAX_SESSIONS;
  state.activeSessionId = session.id;
  return session;
}

export function activeSession() {
  return state.sessions.find((s) => s.id === state.activeSessionId) || null;
}

export function findEntry(entryId) {
  for (const session of state.sessions) {
    const entry = session.entries.find((e) => e.id === entryId);
    if (entry) return { session, entry };
  }
  return null;
}

export function readyDocuments() {
  return [...state.documents.values()].filter((d) => d.indexing.status === "completed");
}

// The request scope is fixed when the entry is created: a retry sends exactly the same body. An empty
// "selected" scope is an error here, never silently turned into "all".
export function buildSearch(query, scope) {
  if (scope.mode === "selected") {
    const ids = [...scope.ids];
    if (!ids.length) return { error: "Wybierz co najmniej jeden dokument albo przełącz zakres na „Wszystkie dokumenty”." };
    if (ids.length > 50) return { error: "Zakres może obejmować najwyżej 50 dokumentów." };
    const names = ids.map((id) => state.documents.get(id)?.filename || "dokument");
    return { body: { query, top_k: 5, scope: { document_ids: ids } }, scope: { mode: "selected", ids, names } };
  }
  return { body: { query, top_k: 5 }, scope: { mode: "all", ids: [], names: [] } };
}

export function newEntry(session, query, built) {
  const entry = {
    id: newId("e"), query, body: built.body, scope: built.scope, status: "pending", token: 0,
    results: [], hiddenCount: 0, error: null, info: null, createdAt: Date.now(), clientMs: null, serverMs: null,
    pendingDocuments: 0, searchedChunks: null,
  };
  session.entries.push(entry);
  if (session.entries.length > MAX_ENTRIES_PER_SESSION) session.entries.shift();
  if (!session.title) session.title = query.slice(0, 60);
  return entry;
}

// Removes every location of a deleted (or unknown) document from a result list; a result without a remaining
// location is dropped. Returns the kept results and how many were dropped.
export function filterResults(results, isGone) {
  const kept = [];
  let dropped = 0;
  for (const result of results) {
    const locations = result.locations.filter((l) => !isGone(l.document_id));
    if (locations.length) kept.push({ ...result, locations });
    else dropped += 1;
  }
  return { kept, dropped };
}

// After a deletion: purge every session, so no result of the deleted document stays in memory or in the DOM.
export function purgeDeleted(ids) {
  for (const id of ids) {
    state.deletedIds.add(id);
    state.documents.delete(id);
    state.scope.ids.delete(id);
  }
  let removed = 0;
  for (const session of state.sessions) {
    for (const entry of session.entries) {
      const { kept, dropped } = filterResults(entry.results, (id) => state.deletedIds.has(id));
      entry.results = kept;
      if (dropped) {
        entry.hiddenCount += dropped;
        removed += dropped;
      }
      if (entry.scope.mode === "selected" && entry.scope.ids.some((id) => ids.includes(id))) {
        entry.scope = { ...entry.scope, names: entry.scope.ids.map((id) => (ids.includes(id) || state.deletedIds.has(id))
          ? "usunięty dokument" : (state.documents.get(id)?.filename || "dokument")) };
      }
    }
  }
  return removed;
}

export function clearHistory() {
  if (state.pendingSearch) state.pendingSearch.controller.abort();
  state.pendingSearch = null;
  state.sessions = [];
  createSession();
}
