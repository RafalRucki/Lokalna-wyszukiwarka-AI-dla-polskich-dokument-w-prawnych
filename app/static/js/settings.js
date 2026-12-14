// Settings: theme (stored in localStorage, the only persisted value besides the sidebar state) and diagnostics.
import { api } from "./api.js";
import { h, clear } from "./dom.js";
import { UI_KEYS } from "./state.js";

export function readSetting(key, fallback) {
  try {
    return window.localStorage.getItem(key) ?? fallback;
  } catch {
    return fallback;
  }
}

export function writeSetting(key, value) {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // private mode or storage disabled: the setting lasts for this page only
  }
}

export function applyTheme(theme) {
  const root = document.documentElement;
  if (theme === "light" || theme === "dark") root.dataset.theme = theme;
  else delete root.dataset.theme; // "system": follows prefers-color-scheme
}

export function initSettings(lastSearch) {
  const theme = readSetting(UI_KEYS.theme, "system");
  applyTheme(theme);
  for (const input of document.querySelectorAll('input[name="theme"]')) {
    input.checked = input.value === theme;
    input.addEventListener("change", () => {
      if (!input.checked) return;
      writeSetting(UI_KEYS.theme, input.value);
      applyTheme(input.value);
    });
  }
  document.getElementById("refresh-diagnostics").addEventListener("click", () => renderDiagnostics(lastSearch()));
}

const yesNo = (value) => (value ? "tak" : "nie");

export async function renderDiagnostics(last) {
  const list = document.getElementById("diagnostics");
  clear(list);
  const rows = [];
  const started = performance.now();
  try {
    await api.health();
    rows.push(["Serwer lokalny", `odpowiada (${Math.round(performance.now() - started)} ms)`]);
  } catch (error) {
    rows.push(["Serwer lokalny", error.message]);
  }
  try {
    const s = await api.indexStatus();
    rows.push(
      ["Wyszukiwanie", s.search_available ? "dostępne" : `niedostępne (${s.state})`],
      ["Dokumenty w katalogu", s.documents],
      ["Dokumenty oczekujące na indeks", s.pending_documents],
      ["Fragmenty zaindeksowane / wymagane", `${s.indexed_chunks} / ${s.required_chunks}`],
      ["Wektory w magazynie", s.vectors ?? "brak"],
      ["Indeks spójny", yesNo(s.consistent)],
      ["Konfiguracja wyszukiwania", s.retrieval_config_id],
      ["Indeks", s.active_index_id || "brak aktywnego"],
      ["Macierz wektorów w pamięci", s.vector_search.snapshot_loaded
        ? `${s.vector_search.snapshot_vectors} wektorów, ${s.vector_search.matrix_mb} MB` : "niezaładowana"],
      ["Czyszczenie po usunięciach", s.cleanup_pending ? `w toku (próby: ${s.cleanup_attempts})`
        : (s.cleanup_last_success ? `zakończone ${s.cleanup_last_success}` : "brak")],
    );
    if (s.cleanup_last_error) rows.push(["Ostatni błąd czyszczenia", s.cleanup_last_error]);
    if (s.vector_search.warning) rows.push(["Ostrzeżenie", s.vector_search.warning]);
  } catch (error) {
    rows.push(["Stan indeksu", error.message]);
  }
  if (last) {
    rows.push(["Ostatnie wyszukiwanie (interfejs)", `${last.clientMs} ms, w tym serwer ${last.serverMs ?? "?"} ms`]);
  }
  rows.push(["Praca offline", "interfejs nie ładuje zasobów z internetu; odpowiedź serwera nie jest dowodem pracy offline"]);
  for (const [label, value] of rows) list.append(h("dt", { text: label }), h("dd", { text: value }));
}
