// Safe DOM construction: text only through textContent / createTextNode, attributes from an allow-list.
// No innerHTML, outerHTML, insertAdjacentHTML, eval or inline event handlers anywhere in the interface.

const ALLOWED_ATTRIBUTES = new Set([
  "type", "value", "name", "checked", "disabled", "title", "role", "tabindex", "id", "for", "hidden",
  "aria-label", "aria-current", "aria-expanded", "aria-pressed", "aria-disabled", "aria-live", "aria-hidden",
  "placeholder",
]);

export function h(tag, options = {}, children = []) {
  const element = document.createElement(tag);
  if (options.className) element.className = options.className;
  if (options.text !== undefined && options.text !== null) element.textContent = String(options.text);
  for (const [name, value] of Object.entries(options.attrs || {})) {
    if (value === false || value === null || value === undefined) continue;
    if (!ALLOWED_ATTRIBUTES.has(name) && !name.startsWith("data-")) throw new Error(`attribute not allowed: ${name}`);
    element.setAttribute(name, value === true ? "" : String(value));
  }
  for (const [event, handler] of Object.entries(options.on || {})) element.addEventListener(event, handler);
  for (const child of [].concat(children)) {
    if (child === null || child === undefined || child === false) continue;
    element.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return element;
}

export function clear(element) {
  while (element.firstChild) element.firstChild.remove();
}

// Words of the query used for highlighting: letters/digits, at least 3 characters, compared by a short prefix
// so that Polish inflection ("kary" / "karę") still matches. The text itself is never changed: the output is the
// same characters split into text nodes and <mark> elements (textContent of the container equals the input).
const STOPWORDS = new Set(["jaka", "jaki", "jakie", "jest", "czy", "oraz", "albo", "się", "dla", "przez", "który",
  "która", "które", "kiedy", "gdzie", "ile", "wynosi", "jak", "tak", "nie", "the", "and"]);

export function queryPrefixes(query) {
  const prefixes = new Set();
  for (const match of query.toLowerCase().matchAll(/[\p{L}\p{N}]+/gu)) {
    const word = match[0];
    if (word.length < 3 || STOPWORDS.has(word)) continue;
    prefixes.add(word.length <= 4 ? word : word.slice(0, Math.max(4, Math.min(6, word.length - 2))));
  }
  return [...prefixes];
}

export function highlighted(text, prefixes) {
  const fragment = document.createDocumentFragment();
  if (!prefixes.length) {
    fragment.append(document.createTextNode(text));
    return fragment;
  }
  let last = 0;
  for (const match of text.matchAll(/[\p{L}\p{N}]+/gu)) {
    const word = match[0].toLowerCase();
    if (!prefixes.some((p) => word.startsWith(p))) continue;
    if (match.index > last) fragment.append(document.createTextNode(text.slice(last, match.index)));
    const mark = document.createElement("mark");
    mark.textContent = match[0];
    fragment.append(mark);
    last = match.index + match[0].length;
  }
  if (last < text.length) fragment.append(document.createTextNode(text.slice(last)));
  return fragment;
}

export function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1).replace(".", ",")} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1).replace(".", ",")} MB`;
}

export function formatDate(iso) {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? "" : date.toLocaleString("pl-PL", { dateStyle: "short", timeStyle: "short" });
}

let toastsRoot = null;
export function toast(message, kind = "info", ms = 5000) {
  toastsRoot = toastsRoot || document.getElementById("toasts");
  const element = h("div", { className: `toast ${kind}`, text: message });
  toastsRoot.append(element);
  setTimeout(() => element.remove(), ms);
}

export async function copyText(text) {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // fall back below
  }
  const area = h("textarea", { attrs: { "aria-hidden": "true" }, className: "copy-buffer" });
  area.value = text;
  document.body.append(area);
  area.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch {
    ok = false;
  }
  area.remove();
  return ok;
}

export function confirmDialog(text, confirmLabel = "Usuń") {
  const dialog = document.getElementById("confirm-dialog");
  document.getElementById("confirm-text").textContent = text;
  document.getElementById("confirm-ok").textContent = confirmLabel;
  dialog.returnValue = "";
  dialog.showModal();
  return new Promise((resolve) => {
    dialog.addEventListener("close", () => resolve(dialog.returnValue === "confirm"), { once: true });
  });
}
