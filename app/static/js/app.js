// AI Document Assistant — Source Search (MVP). Entry point: views, sidebar, scope, search history, results.
import { api } from "./api.js";
import { h, clear, queryPrefixes, highlighted, toast, copyText, confirmDialog } from "./dom.js";
import {
  state, UI_KEYS, createSession, activeSession, findEntry, readyDocuments, buildSearch, newEntry, filterResults,
  purgeDeleted, clearHistory,
} from "./state.js";
import { initLibrary, refreshCatalog, renderDocuments } from "./library.js";
import { initSettings, renderDiagnostics, readSetting, writeSetting } from "./settings.js";

const $ = (id) => document.getElementById(id);
const NOTICE = "Wyniki wyszukiwania w dokumentach — bez interpretacji generatywnej. Istotne fragmenty mogą nie zostać znalezione.";
const EXAMPLES = ["Jakie są kary umowne za opóźnienie?", "Jaki jest okres wypowiedzenia umowy?", "Kto ponosi koszty transportu?"];
const HEALTH_MS = 20000;
let lastSearch = null;
let elapsedTimer = null;

// --- views and sidebar -------------------------------------------------------------------------------------

function showView(view) {
  state.view = view;
  for (const name of ["search", "library", "settings"]) $(`view-${name}`).hidden = name !== view;
  for (const item of document.querySelectorAll(".nav-item")) {
    if (item.dataset.view === view) item.setAttribute("aria-current", "page");
    else item.removeAttribute("aria-current");
  }
  if (view === "library") refreshCatalog();
  if (view === "settings") renderDiagnostics(lastSearch);
  closeDrawer();
}

function setCollapsed(collapsed) {
  $("layout").classList.toggle("collapsed", collapsed);
  $("expand-sidebar").hidden = !collapsed;
  writeSetting(UI_KEYS.sidebar, collapsed ? "collapsed" : "expanded");
}

function openDrawer() {
  $("layout").classList.add("drawer-open");
  $("drawer-backdrop").hidden = false;
}

function closeDrawer() {
  $("layout").classList.remove("drawer-open");
  $("drawer-backdrop").hidden = true;
}

function renderHistory() {
  const list = $("history-list");
  clear(list);
  for (const session of state.sessions) {
    if (!session.entries.length && session.id !== state.activeSessionId) continue;
    const title = session.title || "Nowa sesja";
    const open = h("button", { className: "history-open", text: title, attrs: { type: "button", title } });
    open.addEventListener("click", () => { state.activeSessionId = session.id; showView("search"); renderAll(); });
    const remove = h("button", { className: "icon-button history-delete", text: "×",
      attrs: { type: "button", "aria-label": `Usuń sesję ${title}` } });
    remove.addEventListener("click", () => deleteSession(session.id));
    list.append(h("li", { className: session.id === state.activeSessionId ? "active" : "" }, [open, remove]));
  }
}

function deleteSession(sessionId) {
  const session = state.sessions.find((s) => s.id === sessionId);
  if (!session) return;
  if (state.pendingSearch && session.entries.some((e) => e.id === state.pendingSearch.entryId)) {
    state.pendingSearch.controller.abort();
    state.pendingSearch = null;
  }
  state.sessions = state.sessions.filter((s) => s.id !== sessionId);
  if (state.activeSessionId === sessionId) {
    if (state.sessions.length) state.activeSessionId = state.sessions[0].id;
    else createSession();
  }
  renderAll();
}

async function checkServer() {
  const box = $("server-status");
  const text = box.querySelector(".server-status-text");
  try {
    await api.health();
    box.className = "server-status ok";
    text.textContent = "Serwer lokalny: połączono";
  } catch {
    box.className = "server-status down";
    text.textContent = "Serwer lokalny niedostępny";
  }
}

// --- scope -------------------------------------------------------------------------------------------------

function scopeBlocked() {
  return state.scope.mode === "selected" && state.scope.ids.size === 0;
}

function renderScope() {
  const button = $("scope-button");
  const { mode, ids } = state.scope;
  if (mode === "all") button.textContent = "Zakres: Wszystkie dokumenty ▾";
  else if (!ids.size) button.textContent = "Zakres: nie wybrano dokumentów ▾";
  else if (ids.size === 1) button.textContent = `Zakres: ${state.documents.get([...ids][0])?.filename || "1 dokument"} ▾`;
  else button.textContent = `Zakres: wybrane dokumenty (${ids.size}) ▾`;
  button.classList.toggle("blocked", scopeBlocked());
  for (const radio of document.querySelectorAll('input[name="scope-mode"]')) radio.checked = radio.value === mode;
  const list = $("scope-list");
  const filter = $("scope-filter");
  list.hidden = filter.hidden = mode !== "selected";
  clear(list);
  const needle = filter.value.trim().toLowerCase();
  const documents = [...state.documents.values()].sort((a, b) => a.filename.localeCompare(b.filename, "pl"));
  for (const doc of documents) {
    if (needle && !doc.filename.toLowerCase().includes(needle)) continue;
    const ready = doc.indexing.status === "completed";
    const box = h("input", { attrs: { type: "checkbox", value: doc.document_id, checked: ids.has(doc.document_id),
      disabled: !ready } });
    box.addEventListener("change", () => {
      if (box.checked) ids.add(doc.document_id);
      else ids.delete(doc.document_id);
      renderScope();
      renderComposer();
    });
    list.append(h("li", {}, [h("label", {}, [box, h("span", { text: doc.filename }),
      ready ? null : h("span", { className: "muted", text: "(jeszcze nie gotowy do wyszukiwania)" })])]));
  }
  if (mode === "selected" && !documents.length) list.append(h("li", { className: "muted", text: "Brak dokumentów." }));
  $("scope-hint").textContent = scopeBlocked()
    ? "Nie wybrano żadnego dokumentu. Wyszukiwanie jest zablokowane do czasu wskazania dokumentu albo wyboru „Wszystkie dokumenty”."
    : "";
}

function toggleScopePanel(open) {
  const panel = $("scope-panel");
  const show = open ?? panel.hidden;
  panel.hidden = !show;
  $("scope-button").setAttribute("aria-expanded", String(show));
}

// --- composer ----------------------------------------------------------------------------------------------

function composerBlock() {
  if (!state.catalogLoaded) return "Ładowanie listy dokumentów…";
  if (!readyDocuments().length) {
    return state.documents.size ? "Dokumenty są jeszcze indeksowane — wyszukiwanie będzie dostępne po zakończeniu."
      : "Najpierw dodaj dokument PDF lub TXT (zakładka „Dokumenty”).";
  }
  if (scopeBlocked()) return "Wybierz dokument w zakresie albo przełącz na „Wszystkie dokumenty”.";
  return "";
}

function renderComposer() {
  const pending = Boolean(state.pendingSearch);
  const block = composerBlock();
  $("send").disabled = pending || Boolean(block) || !$("query").value.trim();
  $("send").hidden = pending;
  $("stop").hidden = !pending;
  $("composer-note").textContent = pending ? "" : block;
}

function autoGrow() {
  const area = $("query");
  area.rows = Math.min(6, Math.max(1, area.value.split("\n").length));
}

function submitQuery() {
  const area = $("query");
  const query = area.value.trim();
  if (!query || state.pendingSearch || composerBlock()) return;
  const built = buildSearch(query, state.scope);
  if (built.error) {
    toast(built.error, "error");
    return;
  }
  const session = activeSession() || createSession();
  const entry = newEntry(session, query, built);
  area.value = "";
  autoGrow();
  toggleScopePanel(false);
  runSearch(entry);
}

// --- search ------------------------------------------------------------------------------------------------

const sleep = (ms, signal) => new Promise((resolve, reject) => {
  const timer = setTimeout(resolve, ms);
  signal.addEventListener("abort", () => { clearTimeout(timer); reject(Object.assign(new Error("cancelled"),
    { reason: "cancelled", message: "Anulowano oczekiwanie na wynik." })); }, { once: true });
});

function isCurrent(entry, token) {
  const found = findEntry(entry.id);
  return Boolean(found) && found.entry.token === token;
}

async function runSearch(entry) {
  if (state.pendingSearch) return;
  const token = ++entry.token;
  const controller = new AbortController();
  state.pendingSearch = { entryId: entry.id, controller };
  Object.assign(entry, { status: "pending", error: null, info: null, startedAt: performance.now() });
  renderAll(true);
  let retried = false;
  try {
    for (;;) {
      try {
        const response = await api.search(entry.body, controller.signal); // the same body on every attempt
        if (!isCurrent(entry, token)) return;
        await applyResponse(entry, response, token);
        break;
      } catch (error) {
        if (!isCurrent(entry, token)) return;
        if (error.status === 503 && !retried) { // at most one automatic retry, same scope
          retried = true;
          const wait = error.retryAfter ?? 2;
          entry.info = `Serwer jest zajęty — ponawiam za ${wait} s (jedno automatyczne ponowienie).`;
          renderConversation();
          await sleep(wait * 1000, controller.signal);
          if (!isCurrent(entry, token)) return;
          continue;
        }
        throw error;
      }
    }
  } catch (error) {
    if (!isCurrent(entry, token)) return;
    entry.status = error.reason === "cancelled" ? "cancelled" : "error";
    entry.error = error.message || "Wyszukiwanie nie powiodło się.";
    entry.errorReason = error.reason || "unknown";
    entry.info = null;
  } finally {
    if (state.pendingSearch && state.pendingSearch.controller === controller) state.pendingSearch = null;
    renderAll();
  }
}

// timings_ms holds per-stage times; "total" exists only when the search stopped early, so the stages are summed.
function serverTime(timings) {
  if (!timings) return null;
  if (typeof timings.total === "number") return Math.round(timings.total);
  return Math.round(Object.values(timings).reduce((sum, value) => sum + (typeof value === "number" ? value : 0), 0));
}

// A late or stale response must not bring back results of a deleted document: documents unknown to the catalog
// trigger a catalog refresh first, then every location of a deleted or still unknown document is dropped.
async function applyResponse(entry, response, token) {
  const ids = new Set(response.results.flatMap((r) => r.locations.map((l) => l.document_id)));
  if ([...ids].some((id) => !state.documents.has(id) && !state.deletedIds.has(id))) await refreshCatalog();
  if (!isCurrent(entry, token)) return;
  const gone = (id) => state.deletedIds.has(id) || (state.catalogLoaded && !state.documents.has(id));
  const { kept, dropped } = filterResults(response.results, gone);
  Object.assign(entry, {
    status: "done", results: kept, hiddenCount: dropped, info: null,
    pendingDocuments: response.pending_documents, searchedChunks: response.searched_chunks,
    clientMs: Math.round(performance.now() - entry.startedAt),
    serverMs: serverTime(response.timings_ms),
  });
  lastSearch = { clientMs: entry.clientMs, serverMs: entry.serverMs };
}

// --- rendering ---------------------------------------------------------------------------------------------

function scopeLabel(scope) {
  return scope.mode === "all" ? "Zakres: Wszystkie dokumenty" : `Zakres: ${scope.names.join(", ")}`;
}

function welcome() {
  const block = composerBlock();
  const examples = EXAMPLES.map((text) => {
    const button = h("button", { className: "button example", text, attrs: { type: "button" } });
    button.addEventListener("click", () => { $("query").value = text; autoGrow(); renderComposer(); $("query").focus(); });
    return button;
  });
  const children = [
    h("span", { className: "logo large", attrs: { "aria-hidden": "true" } }),
    h("h2", { text: "Przeszukaj swoje dokumenty" }),
    h("p", { text: "Zadaj pytanie w języku naturalnym. Zobaczysz oryginalne fragmenty dokumentów i ich lokalizację." }),
    h("div", { className: "examples" }, examples),
  ];
  if (state.catalogLoaded && !readyDocuments().length) {
    const open = h("button", { className: "button", text: "Dodaj dokumenty", attrs: { type: "button" } });
    open.addEventListener("click", () => showView("library"));
    children.push(h("p", { className: "empty-library", text: block }), open);
  }
  return h("div", { className: "welcome" }, children);
}

function resultCard(result, prefixes) {
  const [first, ...others] = result.locations;
  const page = first.page_number ? `s. ${first.page_number}` : null;
  const quote = h("p", { className: "result-text" }, [highlighted(result.text, prefixes)]);
  const copy = h("button", { className: "button small", text: "Kopiuj cytat", attrs: { type: "button" } });
  copy.addEventListener("click", async () => {
    const source = [first.filename, page].filter(Boolean).join(", ");
    const ok = await copyText(`„${result.text}”\n— ${source} (fragment ${result.chunk_id.slice(0, 12)})`);
    toast(ok ? "Skopiowano cytat ze źródłem." : "Nie udało się skopiować — zaznacz tekst ręcznie.", ok ? "info" : "error");
  });
  const card = h("li", { className: "result", attrs: { "data-chunk-id": result.chunk_id } }, [
    h("div", { className: "result-head" }, [
      h("span", { className: "result-rank", text: `#${result.rank}` }),
      h("span", { className: "result-source", text: first.filename }),
      page ? h("span", { className: "result-meta", text: page }) : null,
      h("span", { className: "result-meta", text: `fragment ${result.chunk_id.slice(0, 12)}` }),
    ]),
    quote,
    h("div", { className: "result-actions" }, [copy]),
  ]);
  if (others.length) {
    card.append(h("p", { className: "result-meta", text: "Ten sam fragment występuje także w:" }),
      h("ul", { className: "other-locations" }, others.map((l) => h("li", {
        text: [l.filename, l.page_number ? `s. ${l.page_number}` : null].filter(Boolean).join(", ") }))));
  }
  return card;
}

function entryView(entry) {
  const children = [h("div", { className: "question" }, [
    h("div", { className: "question-text", text: entry.query }),
    h("div", { className: "question-scope", text: scopeLabel(entry.scope) }),
  ])];
  const retry = () => {
    const button = h("button", { className: "button small", text: "Ponów (ten sam zakres)", attrs: { type: "button" } });
    button.disabled = Boolean(state.pendingSearch);
    button.addEventListener("click", () => runSearch(entry));
    return button;
  };
  if (entry.status === "pending") {
    children.push(h("div", { className: "entry-status" }, [
      h("span", { text: "Wyszukiwanie w dokumentach…" }),
      h("span", { className: "elapsed", attrs: { "data-entry": entry.id }, text: "" }),
    ]));
    if (entry.info) children.push(h("p", { className: "entry-warning", text: entry.info }));
  } else if (entry.status === "error" || entry.status === "cancelled") {
    children.push(h("div", { className: "entry-error" }, [h("span", { text: entry.error }), retry()]));
  } else if (entry.status === "done") {
    children.push(h("p", { className: "entry-info", text: NOTICE }));
    if (entry.pendingDocuments) {
      children.push(h("p", { className: "entry-warning",
        text: `Dokumenty jeszcze indeksowane i nieprzeszukane: ${entry.pendingDocuments}.` }));
    }
    if (entry.hiddenCount) {
      children.push(h("p", { className: "entry-warning",
        text: `Usunięto wyniki z dokumentów, które zostały usunięte: ${entry.hiddenCount}.` }));
    }
    if (entry.results.length) {
      const prefixes = queryPrefixes(entry.query);
      children.push(h("ol", { className: "results" }, entry.results.map((r) => resultCard(r, prefixes))));
    } else if (entry.hiddenCount) {
      children.push(h("p", { className: "entry-status", text: "Wszystkie wyniki tego wyszukiwania pochodziły z usuniętych dokumentów." }));
    } else {
      children.push(h("p", { className: "entry-status", text: "Nie znaleziono pasujących fragmentów w wybranym zakresie." }));
    }
  }
  return h("article", { className: "entry", attrs: { "data-entry-id": entry.id, "data-status": entry.status } }, children);
}

function updateElapsed() {
  for (const span of document.querySelectorAll(".elapsed")) {
    const found = findEntry(span.dataset.entry);
    if (found && found.entry.status === "pending") {
      span.textContent = `${Math.floor((performance.now() - found.entry.startedAt) / 1000)} s`;
    }
  }
}

function renderConversation(scrollToEnd = false) {
  const root = $("conversation");
  clear(root);
  const session = activeSession();
  if (!session || !session.entries.length) root.append(welcome());
  else for (const entry of session.entries) root.append(entryView(entry));
  clearInterval(elapsedTimer);
  if (state.pendingSearch) {
    updateElapsed();
    elapsedTimer = setInterval(updateElapsed, 1000);
  }
  if (scrollToEnd) root.scrollTop = root.scrollHeight;
}

function renderAll(scrollToEnd = false) {
  renderHistory();
  renderScope();
  renderComposer();
  renderConversation(scrollToEnd);
}

// --- deletion ----------------------------------------------------------------------------------------------

function documentsRemoved(ids, { external, filename } = {}) {
  const removed = purgeDeleted(ids);
  const detail = removed ? ` Usunięte wyniki z historii: ${removed}.` : "";
  if (external) toast(`Dokument został usunięty poza tą kartą.${detail}`);
  else toast(`Usunięto „${filename}”.${detail}`);
  renderDocuments();
  renderAll();
}

// --- start -------------------------------------------------------------------------------------------------

function init() {
  initSettings(() => lastSearch);
  setCollapsed(readSetting(UI_KEYS.sidebar, "expanded") === "collapsed");
  createSession();
  initLibrary({ changed: () => renderAll(), removed: documentsRemoved });

  for (const item of document.querySelectorAll(".nav-item")) item.addEventListener("click", () => showView(item.dataset.view));
  $("collapse-sidebar").addEventListener("click", () => setCollapsed(true));
  $("expand-sidebar").addEventListener("click", () => setCollapsed(false));
  $("open-sidebar").addEventListener("click", openDrawer);
  $("drawer-backdrop").addEventListener("click", closeDrawer);
  $("new-session").addEventListener("click", () => {
    const session = activeSession();
    if (!session || session.entries.length) createSession();
    showView("search");
    renderAll();
    $("query").focus();
  });
  $("scope-button").addEventListener("click", () => toggleScopePanel());
  for (const radio of document.querySelectorAll('input[name="scope-mode"]')) {
    radio.addEventListener("change", () => {
      if (radio.checked) state.scope.mode = radio.value; // switching never clears or widens a selection silently
      renderScope();
      renderComposer();
    });
  }
  $("scope-filter").addEventListener("input", renderScope);
  $("composer").addEventListener("submit", (event) => { event.preventDefault(); submitQuery(); });
  $("query").addEventListener("input", () => { autoGrow(); renderComposer(); });
  $("query").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); submitQuery(); }
  });
  $("stop").addEventListener("click", () => state.pendingSearch && state.pendingSearch.controller.abort());
  $("composer-add").addEventListener("click", () => { showView("library"); $("file-input").click(); });
  $("clear-history").addEventListener("click", async () => {
    if (await confirmDialog("Wyczyścić całą historię wyszukiwania w tej karcie?", "Wyczyść")) {
      clearHistory();
      renderAll();
      toast("Historia wyszukiwania została wyczyszczona.");
    }
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") { toggleScopePanel(false); closeDrawer(); }
  });
  document.addEventListener("click", (event) => {
    const panel = $("scope-panel");
    if (!panel.hidden && !panel.contains(event.target) && event.target !== $("scope-button")) toggleScopePanel(false);
  });
  window.addEventListener("focus", () => state.catalogLoaded && refreshCatalog());

  renderAll();
  refreshCatalog();
  checkServer();
  setInterval(() => document.visibilityState === "visible" && checkServer(), HEALTH_MS);
}

// Exposed for the browser acceptance test only (read-only snapshot, no document content beyond what is rendered).
window.__adaTest = {
  snapshot: () => ({
    sessions: state.sessions.map((s) => ({ id: s.id, entries: s.entries.map((e) => ({ id: e.id, status: e.status,
      scope: e.scope.mode, scopeIds: [...e.scope.ids], results: e.results.length, hidden: e.hiddenCount,
      documents: [...new Set(e.results.flatMap((r) => r.locations.map((l) => l.document_id)))],
      clientMs: e.clientMs, serverMs: e.serverMs })) })),
    scope: { mode: state.scope.mode, ids: [...state.scope.ids] },
    documents: [...state.documents.keys()],
    deleted: [...state.deletedIds],
    pending: Boolean(state.pendingSearch),
  }),
};

init();
