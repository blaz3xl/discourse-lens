/** Laboratory: tools by question, one form for all of them and their results. */

import { code, documentBy, details, field, fill, h, has, lab, link, loading, openPicker, picker, quiet, reading, select, selection, events, t, tn, toast, workspace } from "./core.js";
import { GROUPS, TOOLS } from "./tools.js";

const remembered = new Map();

export function index(host) {
  fill(host, h("header", { class: "page-head" }, h("h1", {}, t("lab.title")), h("p", { class: "lead" }, t("lab.lead"))),
    h("div", { class: "lab-index" }, GROUPS.map((group) => h("section", {}, h("h2", {}, t(`lab.group.${group}`)), h("ul", {}, Object.entries(TOOLS).filter(([, tool]) => tool.group === group).map(([id]) =>
      h("li", {}, link(t(`tool.${id}.name`), `#/lab/${id}`), h("p", {}, t(`tool.${id}.does`)))))))));
}

export function tool(host, id, query) {
  const spec = TOOLS[id];
  if (!spec) { location.replace("#/lab"); return null; }
  const only = query.get("in")?.split(",").filter((reference) => documentBy(reference));
  const documents = () => (only?.length ? only.map((reference) => documentBy(reference).document_id) : selection.ids());
  const values = { ...Object.fromEntries((spec.fields ?? []).map((f) => [f.key, structuredClone(f.default ?? "")])), ...(remembered.get(id) ?? {}) };
  let given = false;
  for (const f of spec.fields ?? []) {
    if (!query.has(f.key) || typeof (f.default ?? "") === "object") continue;
    const value = query.get(f.key);
    values[f.key] = typeof f.default === "boolean" ? value === "true" : typeof f.default === "number" ? (Number.isFinite(Number(value)) ? Number(value) : f.default) : value;
    given = true;
  }

  const results = h("div", { class: "results" });
  const inputs = h("div", { class: "form tool-form" });
  const form = h("form", { onsubmit: (event) => { event.preventDefault(); run(true); } }, inputs);
  const context = { id, documents, only: only?.length ? only : null, values };

  function draw() {
    const chosen = documents();
    fill(inputs, (spec.fields ?? []).filter((f) => !f.when || f.when(values)).map((f) => control(f)),
      spec.fields && h("p", { class: "actions wide" }, h("button", { class: "button" }, t("lab.run")), spec.example && quiet(t("lab.load_example"), () => { spec.example.forEach((key) => { values[key] = t(`lab.example.${id}`); }); draw(); toast(t("lab.example_note")); })));
    fill(scope, spec.texts !== false && (only?.length ? [t("lab.only", { names: only.map((r) => documentBy(r).name).join(", ") }), " ", link(t("lab.use_selection"), `#/lab/${id}${values.query ? `?query=${encodeURIComponent(values.query)}` : ""}`)]
      : [chosen.length ? tn("lab.on_texts", chosen.length) : t("lab.no_texts"), " ", quiet(t("selection.change"), openPicker)]));
  }

  function control(f) {
    const label = t(`lab.field.${f.key}`);
    const help = f.help && t(`lab.help.${f.help}`);
    const set = (value) => { values[f.key] = value; if (f.redraw) draw(); };
    const kinds = {
      query: () => [field(label, h("input", { type: "text", value: values[f.key], required: !f.optional, maxlength: 500, spellcheck: "false", autocapitalize: "off", class: "query", oninput: (e) => set(e.target.value) }), { help: help || t("lab.help.query"), wide: true }), syntax()],
      text: () => field(label, h("input", { type: "text", value: values[f.key], maxlength: 200, oninput: (e) => set(e.target.value) }), { help }),
      number: () => field(label, h("input", { type: "number", value: values[f.key], min: f.min, max: f.max, required: true, oninput: (e) => set(Number(e.target.value)) }), { help }),
      select: () => field(label, select(f.options().map(([value, name]) => [String(value), name]), String(values[f.key]), { onchange: (e) => set(typeof f.default === "number" ? Number(e.target.value) : e.target.value) }), { help }),
      check: () => h("label", { class: "check wide" }, h("input", { type: "checkbox", checked: values[f.key], onchange: (e) => set(e.target.checked) }), h("span", {}, label, help && h("small", {}, help))),
      lines: () => field(label, h("textarea", { rows: 9, value: values[f.key], required: true, spellcheck: "false", class: "data", oninput: (e) => set(e.target.value) }), { help, wide: true }),
      cells: () => cells(values[f.key]),
      queries: () => queries(values[f.key], label, help),
      picks: () => pick(f, label, help),
      groups: () => groups(values, label, help, documents(), f.optional),
    };
    return kinds[f.kind]();
  }

  /** Texts to tick: some of the chosen ones, or the rest of the workspace. */
  function pick(f, label, help) {
    const documentsOf = workspace.documents.filter((d) => documents().includes(d.document_id) !== Boolean(f.others));
    const none = f.others && workspace.documents.length ? "lab.no_others" : "lab.no_texts";
    return h("fieldset", { class: "wide" }, h("legend", {}, label), help && h("p", { class: "help" }, help), documentsOf.length ? picker(values[f.key], (ids) => { values[f.key] = ids; }, { documents: documentsOf }) : h("p", { class: "none" }, t(none)));
  }

  async function run(asked) {
    let options;
    if (spec.texts !== false && !documents().length) { fill(results, h("p", { class: "notice" }, t("lab.no_texts"))); return; }
    try {
      options = spec.build ? spec.build(values, context) : Object.fromEntries(Object.entries(values).filter(([, value]) => value !== ""));
    } catch (error) {
      toast(error.message, { problem: true });
      return;
    }
    remembered.set(id, values);
    if (asked) {
      const next = new URLSearchParams();
      for (const f of spec.fields ?? []) if (typeof (f.default ?? "") !== "object" && f.kind !== "lines" && values[f.key] !== (f.default ?? "")) next.set(f.key, values[f.key]);
      if (only?.length) next.set("in", only.join(","));
      history.replaceState(null, "", `#/lab/${id}${next.size ? `?${next}` : ""}`);
    }
    const answer = await loading(results, t("lab.working"), () => lab(id, spec.texts === false ? null : documents(), options), () => run(asked));
    if (!answer) return;
    const warnings = (answer.warnings ?? []).map((key) => h("p", { class: "notice" }, spec.warnings?.[key] ? t(spec.warnings[key]) : code("warnings", key)));
    fill(results, warnings, spec.show(answer, context), reading(answer.methods ?? []));
  }

  const scope = h("p", { class: "scope" });
  fill(host, h("p", { class: "back" }, link(t("lab.title"), "#/lab")), h("header", { class: "page-head" }, h("h1", {}, t(`tool.${id}.name`)), h("p", { class: "lead" }, t(`tool.${id}.does`)), has(`tool.${id}.more`) && h("p", { class: "help measure" }, t(`tool.${id}.more`))), scope, form, results);
  form.hidden = !spec.fields;
  draw();
  const ready = spec.auto || (given && (spec.fields ?? []).every((f) => f.optional || values[f.key] !== ""));
  if (ready) run(false);
  const onselection = () => { draw(); if (results.childElementCount && spec.texts !== false && (spec.auto || ready)) run(false); };
  events.addEventListener("selection", onselection);
  return () => events.removeEventListener("selection", onselection);
}

// Compound controls --------------------------------------------------------------- //

const SYNTAX = ["word", "wildcard", "lemma", "pos", "either", "sequence", "gap", "cql"];
const syntax = () => h("details", { class: "syntax wide" }, h("summary", {}, t("syntax.title")), h("dl", {}, SYNTAX.map((key) => h("div", {}, h("dt", {}, h("code", {}, t(`syntax.${key}.write`))), h("dd", {}, t(`syntax.${key}.finds`))))));

function cells(value) {
  const cell = (key) => h("td", {}, h("input", { type: "number", min: 0, step: 1, required: true, value: value[key], "aria-label": t(`lab.cell.${key}`), oninput: (e) => { value[key] = e.target.value === "" ? "" : Number(e.target.value); } }));
  return h("table", { class: "cells wide" }, h("caption", {}, t("lab.cell.caption")), h("thead", {}, h("tr", {}, h("td"), h("th", { scope: "col" }, t("lab.cell.outcome")), h("th", { scope: "col" }, t("lab.cell.no_outcome")))),
    h("tbody", {}, h("tr", {}, h("th", { scope: "row" }, t("lab.cell.feature")), cell("a"), cell("b")), h("tr", {}, h("th", { scope: "row" }, t("lab.cell.no_feature")), cell("c"), cell("d"))));
}

/** Rows with a name and a query: what each line or feature is. */
function queries(rows, label, help) {
  const list = h("div");
  const draw = () => fill(list, rows.map((row, i) => h("div", { class: "query-row" }, field(t("lab.query_name"), h("input", { type: "text", value: row.label, maxlength: 80, oninput: (e) => { row.label = e.target.value; } })),
    field(t("lab.field.query"), h("input", { type: "text", class: "query", value: row.query, maxlength: 500, spellcheck: "false", autocapitalize: "off", oninput: (e) => { row.query = e.target.value; } })), rows.length > 1 && quiet(t("lab.remove"), () => { rows.splice(i, 1); draw(); }, { "aria-label": t("lab.remove_label", { n: i + 1 }) }))));
  draw();
  return [h("fieldset", { class: "wide" }, h("legend", {}, label), help && h("p", { class: "help" }, help), list, h("p", {}, quiet(t("lab.add_query"), () => { if (rows.length >= 8) return; rows.push({ label: "", query: "" }); draw(); list.querySelectorAll(".query-row:last-child input")[0].focus(); }))), syntax()];
}

/** Each text goes to one group. The group written in the details of the texts is the start. */
function groups(values, label, help, ids, optional) {
  const documents = ids.map(documentBy).filter(Boolean);
  const state = values.groups;
  if (!state.names.length) {
    const written = [...new Set(documents.map((d) => d.details.group).filter(Boolean))].slice(0, 6);
    state.names = written.length > 1 ? written : [t("lab.group_a"), t("lab.group_b")];
    if (written.length > 1) documents.forEach((d) => { if (d.details.group) state.of[d.document_id] = written.indexOf(d.details.group); });
  }
  const list = h("div", { class: "table-scroll" });
  const draw = () => fill(list, h("table", { class: "grouping" }, h("caption", { class: "unseen" }, label), h("thead", {}, h("tr", {}, h("th", { scope: "col" }, t("lab.col.document")), state.names.map((name, i) => h("th", { scope: "col" }, h("input", { type: "text", value: name, maxlength: 60, "aria-label": t("lab.group_name", { n: i + 1 }), oninput: (e) => { state.names[i] = e.target.value; } }))), h("th", { scope: "col" }, t("lab.ungrouped")))),
    h("tbody", {}, documents.map((d, row) => h("tr", {}, h("th", { scope: "row" }, d.name, details(d) && h("small", {}, details(d))), [...state.names.keys(), -1].map((i) => h("td", {}, h("input", { type: "radio", name: `group-${row}`, checked: (state.of[d.document_id] ?? -1) === i, "aria-label": i < 0 ? t("lab.ungrouped") : state.names[i], onchange: () => { state.of[d.document_id] = i; } }))))))));
  draw();
  return h("fieldset", { class: "wide" }, h("legend", {}, label), h("p", { class: "help" }, help || t(optional ? "lab.help.groups_optional" : "lab.help.groups")), list, state.names.length < 6 && h("p", {}, quiet(t("lab.add_group"), () => { state.names.push(t("lab.group_n", { n: state.names.length + 1 })); draw(); })));
}
