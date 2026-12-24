/** DOM, texts, numbers, requests and the state that every view shares. */

const page = JSON.parse(document.getElementById("studio-data").textContent);
export const LANG = page.language;
export const LANGUAGES = page.languages;
export const SECTIONS = page.sections;
export const methods = page.methods;
export const screening = page.screening;

// Texts ------------------------------------------------------------------ //

/** Text by key, with named values. A missing key shows itself: a test finds it first. */
export function t(key, values = {}) {
  const found = key.split(".").reduce((group, part) => group?.[part], page.texts);
  if (typeof found !== "string") return key;
  return found.replace(/\{(\w+)\}/g, (whole, name) => (name in values ? String(values[name]) : whole));
}

export const has = (key) => typeof key.split(".").reduce((group, part) => group?.[part], page.texts) === "string";

/** Text that changes with the amount: key_one or key_other. */
export const tn = (key, n, values = {}) => t(`${key}_${n === 1 ? "one" : "other"}`, { n: num(n), ...values });

/** Label of a code of the analysis; the code itself when it has none. */
export const code = (group, key) => page.codes[group]?.[key] ?? String(key ?? "");
export const codeKeys = (group) => Object.keys(page.codes[group] ?? {});
export const capital = (value) => (value ? value.charAt(0).toLocaleUpperCase(LANG) + value.slice(1) : "");

// Numbers and dates ------------------------------------------------------- //

const REGION = LANG === "en" ? "en-GB" : LANG;
const PERCENT = LANG === "en" ? "%" : "\u00a0%";

export const num = (value, digits = 0, least = 0) =>
  value === null || value === undefined || Number.isNaN(value) ? "—"
    : !Number.isFinite(value) ? (value > 0 ? "∞" : "−∞")
      : new Intl.NumberFormat(REGION, { maximumFractionDigits: digits, minimumFractionDigits: least }).format(value).replace("-", "−");
export const fixed = (value, digits = 2) => num(value, digits, digits);
export const percent = (share, digits = 0) => (share === null || share === undefined ? "—" : `${num(100 * share, digits, digits)}${PERCENT}`);
export const pvalue = (p) => (p === null || p === undefined ? "—" : p < 0.001 ? `< ${num(0.001, 3)}` : num(p, 3, 3));
export const signed = (value, digits = 2) => (value > 0 ? "+" : "") + fixed(value, digits);
export function day(value) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "" : new Intl.DateTimeFormat(REGION, { day: "numeric", month: "short", year: "numeric" }).format(date);
}

/** A date as year, month and day, with zero for what it does not say. */
export const dated = ([year, month, day]) => (month ? new Intl.DateTimeFormat(REGION, { ...(day ? { day: "numeric" } : {}), month: "short", year: "numeric" }).format(new Date(year, month - 1, day || 1)) : String(year));

// DOM --------------------------------------------------------------------- //

function put(node, children) {
  for (const child of children.flat(Infinity)) if (child !== null && child !== undefined && child !== false && child !== "") node.append(child);
  return node;
}

/** An element. Styles go through the object model because the page allows no inline ones. */
export function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(props ?? {})) {
    if (value === null || value === undefined || value === false) continue;
    if (name === "class") node.className = value;
    else if (name === "data") Object.assign(node.dataset, value);
    else if (name === "style") for (const [property, setting] of Object.entries(value)) node.style.setProperty(property, setting);
    else if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (["value", "checked", "disabled", "selected", "hidden", "indeterminate"].includes(name)) node[name] = value;
    else node.setAttribute(name, value === true ? "" : value);
  }
  return put(node, children);
}

export function svg(tag, attributes = {}, ...children) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) if (value !== null && value !== undefined && value !== false) node.setAttribute(name, value);
  return put(node, children);
}

export function fill(node, ...children) {
  node.replaceChildren();
  return put(node, children);
}

/** HTML that the server already escaped: the essay with its citations. */
export function prose(source) {
  const holder = document.createElement("template");
  holder.innerHTML = source;
  return holder.content;
}

let serial = 0;
export const uid = (prefix = "id") => `${prefix}-${++serial}`;

// Small pieces ------------------------------------------------------------ //

export const button = (label, onclick, props = {}) => h("button", { type: "button", class: "button", onclick, ...props }, label);
export const quiet = (label, onclick, props = {}) => button(label, onclick, { ...props, class: `button quiet ${props.class ?? ""}` });
export const link = (label, href, props = {}) => h("a", { href, ...props }, label);

export function field(label, control, { help, wide } = {}) {
  const id = (control.id ||= uid("f"));
  const note = help ? h("p", { class: "help", id: `${id}-help` }, help) : null;
  if (note) control.setAttribute("aria-describedby", note.id);
  return h("div", { class: `field${wide ? " wide" : ""}` }, h("label", { for: id }, label), note, control);
}

export const check = (label, props = {}) => h("label", { class: "check" }, h("input", { type: "checkbox", ...props }), h("span", {}, label));

export function select(options, value, props = {}) {
  const node = h("select", props, options.map(([key, label]) => h("option", { value: key }, label)));
  node.value = value ?? options[0]?.[0] ?? "";
  return node;
}

export const notice = (...content) => h("div", { class: "notice" }, ...content);
export const empty = (title, body, ...actions) => h("div", { class: "empty" }, h("h2", {}, title), body && h("p", {}, body), actions.length ? h("p", { class: "actions" }, actions) : null);

export function failure(error, retry) {
  return h("div", { class: "notice problem", role: "alert" }, h("p", {}, error?.message || t("app.failed")), retry && h("p", {}, quiet(t("app.retry"), retry)));
}

/** Runs work while the place says so. The previous content stays, dimmed, until there is a new one. */
export async function loading(host, label, work, retry) {
  const turn = (host.turn = (host.turn ?? 0) + 1);
  const current = () => host.turn === turn && host.isConnected;
  host.setAttribute("aria-busy", "true");
  if (!host.childElementCount || host.querySelector(":scope > .problem, :scope > .loading")) {
    fill(host, h("div", { class: "loading", role: "status" }, h("p", {}, label), h("i"), h("i"), h("i")));
  } else host.classList.add("refreshing");
  try {
    const result = await work();
    return current() ? result : undefined;
  } catch (error) {
    if (current()) fill(host, failure(error, retry));
    return undefined;
  } finally {
    if (host.turn === turn) {
      host.classList.remove("refreshing");
      host.removeAttribute("aria-busy");
    }
  }
}

export function toast(message, { problem = false } = {}) {
  const note = h("p", { class: problem ? "toast problem" : "toast" }, message);
  document.getElementById("toasts").append(note);
  setTimeout(() => note.remove(), problem ? 9000 : 5000);
}

/** Runs an action of a button once, and says what went wrong if it fails. */
export async function attempt(control, work) {
  if (control.getAttribute("aria-disabled") === "true") return undefined;
  control.setAttribute("aria-disabled", "true");
  try {
    return await work();
  } catch (error) {
    toast(error.message, { problem: true });
    return undefined;
  } finally {
    control.removeAttribute("aria-disabled");
  }
}

/** A question that must be answered before something is lost. Resolves true or false. */
export function confirm({ title, body, action, danger = true }) {
  return new Promise((resolve) => {
    const heading = uid("dialog");
    const dialog = h("dialog", { class: "dialog", "aria-labelledby": heading, onclose: () => { dialog.remove(); resolve(dialog.returnValue === "yes"); } },
      h("h2", { id: heading }, title), h("p", {}, body),
      h("p", { class: "actions" }, button(action, () => dialog.close("yes"), { class: danger ? "button danger" : "button" }), quiet(t("app.cancel"), () => dialog.close(""), { autofocus: true })));
    document.body.append(dialog);
    dialog.showModal();
  });
}

export async function copy(value) {
  try {
    await navigator.clipboard.writeText(value);
    toast(t("app.copied"));
  } catch {
    toast(t("app.copy_failed"), { problem: true });
  }
}

// Requests ---------------------------------------------------------------- //

// The conversation page keeps the access token here when the server works with one.
const token = () => sessionStorage.getItem("discourselens-web-token") ?? "";
export const events = new EventTarget();

export async function request(path, { method = "GET", body, headers = {}, raw } = {}) {
  let response;
  const sent = { ...headers, ...(token() ? { Authorization: `Bearer ${token()}` } : {}) };
  if (body !== undefined && raw === undefined) sent["Content-Type"] = "application/json";
  try {
    response = await fetch(path, { method, credentials: "same-origin", headers: sent, body: raw ?? (body === undefined ? undefined : JSON.stringify(body)) });
  } catch {
    throw new Error(t("app.offline"));
  }
  if (!response.ok) {
    if (response.status === 401) events.dispatchEvent(new Event("signed-out"));
    const detail = await response.json().then((answer) => answer.detail, () => null);
    throw Object.assign(new Error(typeof detail === "string" ? detail : t("app.failed")), { status: response.status });
  }
  return response;
}

export async function api(path, options) {
  const response = await request(`/api${path}`, options);
  return response.status === 204 ? null : response.json();
}

export const lab = (tool, documents, options = {}) => api(`/studio/lab/${tool}`, { method: "POST", body: { documents, options } });

export function save(name, blob) {
  const address = URL.createObjectURL(blob);
  const anchor = h("a", { href: address, download: name });
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(address), 10_000);
}

export async function download(path, name) {
  const response = await request(`/api${path}`);
  const given = /filename="([^"]+)"/.exec(response.headers.get("Content-Disposition") ?? "")?.[1];
  save(given ?? name, await response.blob());
}

// Workspace and selection -------------------------------------------------- //

export const workspace = { documents: [], studies: [], languages: [], presets: [], default_preset: null, ready: false };

export async function refresh() {
  Object.assign(workspace, await api("/studio/workspace"), { ready: true });
  events.dispatchEvent(new Event("workspace"));
  return workspace;
}

const SELECTION = "dl:studio:selection";
let chosen = null;
try { chosen = JSON.parse(localStorage.getItem(SELECTION) ?? "null"); } catch { /* unreadable: start with every document */ }

/** Documents chosen for the laboratory and for new analyses, in the order of the list. */
export const selection = {
  has: (id) => !Array.isArray(chosen) || chosen.includes(id),
  documents: () => workspace.documents.filter((d) => selection.has(d.document_id)),
  ids: () => selection.documents().map((d) => d.document_id),
  set(ids) {
    chosen = [...new Set(ids)];
    try { localStorage.setItem(SELECTION, JSON.stringify(chosen)); } catch { /* private browsing: it lasts as long as the page */ }
    events.dispatchEvent(new Event("selection"));
  },
  toggle: (id, on) => selection.set(on ? [...selection.ids(), id] : selection.ids().filter((other) => other !== id)),
};

export const documentBy = (reference) => workspace.documents.find((d) => [d.document_id, d.id, d.revision_id].includes(reference));

/** A list of documents to tick, with shortcuts for all, none and each group. */
export function picker(marked, onchange, { documents = workspace.documents } = {}) {
  const current = new Set(marked);
  const boxes = new Map();
  const emit = () => onchange(documents.filter((d) => current.has(d.document_id)).map((d) => d.document_id));
  const mark = (ids) => {
    current.clear();
    ids.forEach((id) => current.add(id));
    boxes.forEach((box, id) => { box.checked = current.has(id); });
    emit();
  };
  const groups = [...new Set(documents.map((d) => d.details.group).filter(Boolean))];
  const projects = [...new Set(documents.flatMap((d) => d.projects))];
  return h("div", { class: "picker" },
    documents.length > 1 && h("p", { class: "shortcuts" },
      quiet(t("selection.all"), () => mark(documents.map((d) => d.document_id))), quiet(t("selection.none"), () => mark([])),
      projects.length > 1 && projects.map((name) => quiet(t("selection.project", { name }), () => mark(documents.filter((d) => d.projects.includes(name)).map((d) => d.document_id)))),
      groups.map((group) => quiet(t("selection.group", { name: group }), () => mark(documents.filter((d) => d.details.group === group).map((d) => d.document_id))))),
    h("ul", {}, documents.map((d) => {
      const box = h("input", { type: "checkbox", checked: current.has(d.document_id), onchange: (event) => {
        current[event.target.checked ? "add" : "delete"](d.document_id);
        emit();
      } });
      boxes.set(d.document_id, box);
      return h("li", {}, h("label", { class: "check" }, box, h("span", {}, d.name, details(d) && h("small", {}, details(d)))));
    })));
}

export const details = (d) => [d.details.author, d.details.date, d.details.genre, d.details.group].filter(Boolean).join(" · ");

export function openPicker() {
  const heading = uid("dialog");
  let ids = selection.ids();
  const dialog = h("dialog", { class: "dialog tall", "aria-labelledby": heading, onclose: () => dialog.remove() },
    h("h2", { id: heading }, t("selection.title")), h("p", { class: "help" }, t("selection.help")),
    workspace.documents.length ? picker(ids, (next) => { ids = next; }) : h("p", {}, t("texts.empty_title")),
    h("p", { class: "actions" }, button(t("selection.use"), () => { selection.set(ids); dialog.close(); }), quiet(t("app.cancel"), () => dialog.close())));
  document.body.append(dialog);
  dialog.showModal();
}

// Tables ------------------------------------------------------------------- //

/** Values for a spreadsheet: Spanish ones use a semicolon and a decimal comma. */
export function csv(columns, rows) {
  const comma = LANG === "es";
  const cell = (value) => {
    if (value === null || value === undefined) return "";
    if (typeof value === "number") return comma ? String(value).replace(".", ",") : String(value);
    const plain = /^[=+@\t\r-]/.test(value) && !/^-\d+([.,]\d+)?$/.test(value) ? `'${value}` : String(value); // never a formula
    return /[";,\n\r]/.test(plain) ? `"${plain.replaceAll('"', '""')}"` : plain;
  };
  const line = (values) => values.map(cell).join(comma ? ";" : ",");
  return `\ufeff${[line(columns.map((c) => c.label)), ...rows.map((row) => line(columns.map((c) => (c.raw ?? c.value)(row))))].join("\r\n")}`;
}

/**
 * A table that can be sorted and exported.
 * columns: {label, value(row), show(row), number, start} where value sorts and show draws.
 */
export function table({ caption, columns, rows, sort, name, limit = 40, hideCaption = false }) {
  const usable = columns.filter(Boolean).map((c) => ({ show: c.show ?? ((row) => (c.number ? num(c.value(row), 2) : c.value(row))), ...c }));
  let [order, direction] = sort ?? [null, "descending"];
  let shown = limit;
  const body = h("tbody");
  const more = h("p", { class: "more" });
  const heads = usable.map((c, index) => {
    const head = h("th", { scope: "col", class: c.number ? "number" : null }, h("button", { type: "button", onclick: () => {
      direction = order === index ? (direction === "descending" ? "ascending" : "descending") : c.number ? "descending" : "ascending";
      order = index;
      draw();
    } }, c.label));
    return head;
  });
  const sorted = () => {
    if (order === null) return rows;
    const { value } = usable[order];
    const sign = direction === "ascending" ? 1 : -1;
    return [...rows].sort((a, b) => {
      const [x, y] = [value(a), value(b)];
      if (x === y) return 0;
      if (x === null || x === undefined) return 1;
      if (y === null || y === undefined) return -1;
      return sign * (typeof x === "number" ? x - y : String(x).localeCompare(String(y), LANG));
    });
  };
  function draw() {
    heads.forEach((head, index) => (index === order ? head.setAttribute("aria-sort", direction) : head.removeAttribute("aria-sort")));
    fill(body, sorted().slice(0, shown).map((row) => h("tr", {}, usable.map((c, index) =>
      h(index === 0 ? "th" : "td", { scope: index === 0 ? "row" : null, class: c.number ? "number" : c.class }, c.show(row))))));
    fill(more, rows.length > shown && [quiet(t("table.more", { n: num(Math.min(100, rows.length - shown)) }), () => { shown += 100; draw(); }), " ",
      h("span", {}, t("table.shown", { shown: num(shown), total: num(rows.length) }))]);
  }
  draw();
  return h("div", { class: "table-block" },
    h("div", { class: "table-scroll", tabindex: "0", role: "region", "aria-label": caption },
      h("table", {}, h("caption", { class: hideCaption ? "unseen" : null }, caption), h("thead", {}, h("tr", {}, heads)), body)),
    more,
    name && rows.length > 0 && h("p", { class: "tools" }, quiet(t("table.csv"), () => save(`${name}.csv`, new Blob([csv(usable, sorted())], { type: "text/csv;charset=utf-8" })))));
}

/** How to read each measure of a result: what it says, what it does not, and where it comes from. */
export function reading(names, heading = "h2") {
  const known = [...new Set(names)].filter((name) => methods[name]);
  return known.length > 0 && h("section", { class: "howto" }, h(heading, {}, t("lab.how_to_read")), h("dl", {}, known.map((name) => {
    const m = methods[name];
    return h("div", {}, h("dt", {}, m.name), h("dd", {}, h("p", {}, m.reads), h("p", {}, m.caution), h("p", { class: "source" }, h("span", { class: "formula" }, m.formula), " ", m.source)));
  })));
}
