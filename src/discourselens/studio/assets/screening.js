/** Screens: the list, the form for new ones and the checks on whether they work. */

import { api, attempt, code, confirm, day, documentBy, empty, events, field, fill, h, link, loading, num, picker, quiet, screening, select, selection, t, table, tn, toast, workspace } from "./core.js";
import { cuts } from "./tools.js";

export const all = () => api("/studio/screenings");
export const questions = Object.keys(screening.items);
export const who = (row) => `${row.rater} (${t(`screening.mode_${row.mode}`)})`;

/** Points as an amount and a bar in a neutral tone: more is not worse. */
export const points = (row) => h("div", { class: "points" }, h("p", {}, h("strong", {}, t("screening.points", { n: num(row.score), total: num(row.maximum) }))),
  h("span", { class: "points-bar", "aria-hidden": "true" }, h("i", { style: { width: `${row.maximum ? (100 * row.score) / row.maximum : 0}%` } })));

/** The unfinished screen of a person that asks to keep the other judgements of its text hidden. */
export const pendingFor = (row, rows) => rows.find((other) => other.id !== row.id && other.revision_id === row.revision_id && other.mode === "person" && other.status === "draft");

/** Opens the form of a new analysis with this text already chosen. */
export function analyse(row) {
  const known = documentBy(row.revision_id);
  return known && link(t("screening.analyse"), "#/analysis/new", { class: "button quiet", "aria-label": t("screening.analyse_label", { name: row.document }), onclick: () => selection.set([known.document_id]) });
}

export async function remove(row) {
  if (!(await confirm({ title: t("screening.delete_title", { name: row.document }), body: t("screening.delete_body", { rater: row.rater }), action: t("screening.delete_yes") }))) return false;
  await api(`/studio/screenings/${row.id}`, { method: "DELETE" });
  toast(t("screening.deleted"));
  return true;
}

// The list ------------------------------------------------------------------- //

export async function screenings(host) {
  const list = h("div");
  const checks = h("div");
  let timer = null, open = true, shown = 25;
  fill(host, h("header", { class: "page-head with-action" }, h("div", {}, h("h1", {}, t("screening.title")), h("p", { class: "lead" }, t("screening.lead"))), link(t("screening.new"), "#/screening/new", { class: "button" })), list, checks);

  async function load(first) {
    clearTimeout(timer);
    const data = first ? await loading(list, t("screening.opening"), all, () => load(true)) : await all().catch(() => null);
    if (!open) return;
    if (data) draw(data);
    if (!data ? !first : data.rows.some((row) => row.status === "running")) timer = setTimeout(() => load(false), 4000);
  }

  function draw({ rows, agreement, calibration }) {
    if (!rows.length) {
      fill(list, empty(t("screening.empty_title"), t("screening.empty_body"), link(t("screening.new"), "#/screening/new", { class: "button" })));
      fill(checks);
      return;
    }
    // A hidden result goes last: its place among the others would give its points away.
    const hidden = (row) => row.status === "complete" && Boolean(pendingFor(row, rows));
    const ordered = [...rows.filter((row) => !hidden(row)), ...rows.filter(hidden)];
    // Only finished ones wait behind the button: what is left to do is always in sight.
    const finished = ordered.filter((row) => row.status === "complete" && !hidden(row));
    const later = new Set(finished.slice(shown));
    const visible = ordered.filter((row) => !later.has(row));
    fill(list, h("p", { class: "help list-note" }, t("screening.order"), " ", h("button", { type: "button", class: "jump", onclick: () => { const title = checks.querySelector("h2"); title.scrollIntoView({ block: "start" }); title.focus({ preventScroll: true }); } }, t("screening.works"))), h("ul", { class: "screens" }, visible.map((row) => {
      const finished = row.status === "complete";
      return h("li", {}, h("div", {}, link(row.document, `#/screening/${row.id}`, { class: "title" }), h("p", {}, [who(row), day(row.updated_at)].join(" · "))),
        h("div", { class: "standing" }, hidden(row) ? h("p", { class: "help" }, t("screening.concealed"))
          : finished ? [points(row), h("p", { class: "help" }, row.comparable ? tn("screening.central", row.central) : t("screening.not_comparable", { n: num(row.applicable) }))]
            : [h("p", { class: `state ${row.status}` }, t(`screening.status_${row.status}`)), row.status !== "running" && h("p", { class: "help" }, t("screening.answered", { n: num(row.answered), total: num(questions.length) }))]),
        h("p", { class: "actions" }, finished ? analyse(row) : row.status !== "running" && link(t("screening.resume"), `#/screening/${row.id}`, { class: "button quiet" }),
          row.status !== "running" && quiet(t("screening.delete"), (event) => attempt(event.currentTarget, async () => { if (await remove(row)) await load(false); }), { class: "danger", "aria-label": t("screening.delete_label", { name: row.document }) })));
    })), h("p", { class: "more" }, later.size > 0 && quiet(t("table.more", { n: num(Math.min(50, later.size)) }), () => { shown += 50; draw({ rows, agreement, calibration }); })));
    fill(checks, works(rows, agreement, calibration));
  }

  await load(true);
  return () => { open = false; clearTimeout(timer); };
}

// Does it work? ---------------------------------------------------------------- //

function works(rows, agreement, calibration) {
  const finished = new Map(rows.filter((row) => row.status === "complete").map((row) => [row.revision_id, row]));
  const outcome = h("div", { "aria-live": "polite" });
  const show = (c) => fill(outcome, c.curve ? [cuts(c.curve), h("p", { class: "help measure" }, t("screening.cut_scope"))]
    : h("p", { class: "measure" }, t("screening.cut_missing", { worth: num(c.worth), not_worth: num(c.not_worth), needed: num(c.needed), a: num(Math.max(0, c.needed - c.worth)), b: num(Math.max(0, c.needed - c.not_worth)) })));
  show(calibration);
  const verdict = (row) => {
    let kept = row.verdict;
    const name = `worth-${row.revision_id}`;
    const choices = [[true, "screening.yes"], [false, "screening.no"], [null, "screening.not_yet"]].map(([value, key]) => [value, h("input", { type: "radio", name, checked: kept === value, onchange: () => record(value) }), t(key)]);
    async function record(value) {
      try {
        await api(`/studio/documents/${encodeURIComponent(row.revision_id)}/verdict`, { method: "PUT", body: { worth: value } });
        kept = value;
        show((await all()).calibration);
      } catch (error) {
        toast(error.message, { problem: true });
        choices.forEach(([other, input]) => { input.checked = other === kept; });
      }
    }
    return h("li", {}, h("fieldset", {}, h("legend", { class: "unseen" }, t("screening.worth", { name: row.document })), h("span", { class: "name", "aria-hidden": "true" }, row.document), choices.map(([, input, label]) => h("label", {}, input, label))));
  };
  return h("section", { class: "works" }, h("h2", { tabindex: "-1" }, t("screening.works")), h("p", { class: "help measure" }, t("screening.works_lead")),
    h("section", {}, h("h3", {}, t("screening.agreement")), agreementOf(agreement)),
    h("section", {}, h("h3", {}, t("screening.cut")), finished.size ? [h("p", { class: "help measure" }, t("screening.cut_help"), " ", [...finished.values()].some((row) => !row.comparable) && t("screening.cut_excluded")), h("ul", { class: "verdicts" }, [...finished.values()].map(verdict)), outcome] : h("p", { class: "help" }, t("screening.cut_none"))));
}

function agreementOf(found) {
  if (!found) return h("p", { class: "help measure" }, t("screening.agreement_none"));
  const reading = (a) => (a.alpha === null ? t("screening.no_variation") : code("agreement", a.reading));
  const items = questions.filter((key) => found.items[key]);
  return [h("p", { class: "summary" }, tn("screening.agreement_summary", found.texts, { alpha: num(found.overall?.alpha, 2, 2), reading: found.overall ? reading(found.overall) : t("screening.no_variation") }), " ", t("screening.agreement_gap", { n: num(found.mean_gap, 1) })),
    h("p", { class: "help measure" }, t("screening.agreement_reads"), " ", found.texts < 5 && t("screening.agreement_few"), " ", t("screening.agreement_raters", { names: found.raters.join(", ") })),
    items.length > 0 && table({ caption: t("screening.agreement_table"), name: "agreement", rows: items, columns: [{ label: t("screening.question"), value: (key) => screening.items[key].name }, { label: t("lab.col.alpha"), number: true, value: (key) => found.items[key].alpha, show: (key) => num(found.items[key].alpha, 2, 2) }, { label: t("screening.reading"), value: (key) => reading(found.items[key]) }] })];
}

// New screens -------------------------------------------------------------------- //

const NAME = "dl:studio:rater";
const remembered = () => { try { return localStorage.getItem(NAME) ?? ""; } catch { return ""; } };
let mode = "person";

export async function newScreening(host) {
  if (!workspace.documents.length) {
    fill(host, h("header", { class: "page-head" }, h("h1", {}, t("screening.new"))), empty(t("texts.empty_title"), t("compose.no_texts"), link(t("compose.go_texts"), "#/texts", { class: "button" })));
    return null;
  }
  const chosen = h("div");
  const amount = h("p", { class: "help", "aria-live": "polite" });
  const repeated = h("div", { "aria-live": "polite" });
  const answerer = h("div", { class: "answerer" });
  const rater = h("input", { type: "text", value: remembered(), maxlength: 80, autocomplete: "nickname", oninput: () => warn() });
  const send = h("input", { type: "checkbox" });
  const consent = h("label", { class: "check" }, send, h("span"));
  const preset = workspace.presets.length > 0 && select(workspace.presets.map((p) => [p.name, `${p.name} (${p.model})`]), workspace.default_preset ?? workspace.presets[0].name, { onchange: () => { send.checked = false; agree(); } });
  const submit = h("button", { class: "button" });
  let rows = [];

  const namesOf = () => selection.documents().slice(0, 4).map((d) => d.name).join(", ");
  const heading = () => [t("selection.count", { n: selection.ids().length, total: workspace.documents.length }), h("small", {}, namesOf())];
  function agree() {
    const p = workspace.presets.find((o) => o.name === preset.value);
    if (p) fill(consent.lastChild, t("screening.consent", { provider: p.provider, model: p.model }));
  }
  function warn() {
    const n = selection.ids().length;
    fill(amount, n ? tn("screening.amount", n) : t("compose.choose_texts"));
    const name = rater.value.trim().replace(/\s+/g, " ");
    const again = mode === "person" && name ? selection.documents().filter((d) => rows.some((row) => row.rater === name && row.revision_id === d.revision_id)) : [];
    fill(repeated, again.length > 0 && h("p", { class: "notice" }, t("screening.repeated", { rater: name, names: again.slice(0, 5).map((d) => d.name).join(", ") + (again.length > 5 ? ` ${tn("selection.more", again.length - 5)}` : "") })));
  }
  function draw() {
    const forms = {
      person: () => [field(t("screening.rater"), rater, { help: t("screening.rater_help") }), repeated],
      api: () => (preset ? [field(t("screening.model"), preset), h("p", { class: "help" }, t("screening.calls")), consent] : h("p", { class: "notice" }, t("screening.no_model"), " ", link(t("compose.open_settings"), "/"))),
      host: () => h("ol", { class: "steps-list" }, h("li", {}, t("screening.host_1"), " ", link(t("compose.how_connect"), "#/connections")), h("li", {}, t("screening.host_2")), h("li", {}, t("screening.host_3"))),
    };
    fill(answerer, forms[mode]());
    fill(submit, t(mode === "api" ? "screening.start_api" : "screening.start_person"));
    submit.hidden = mode === "host" || (mode === "api" && !preset);
    amount.hidden = submit.hidden;
    warn();
  }
  async function create() {
    if (!selection.ids().length) throw new Error(t("compose.choose_texts"));
    const name = rater.value.trim();
    if (mode === "person" && !name) { rater.focus(); throw new Error(t("screening.rater_first")); }
    if (mode === "api" && !send.checked) { send.focus(); throw new Error(t("compose.consent_first")); }
    const made = await api("/studio/screenings", { method: "POST", body: { documents: selection.ids(), mode, ...(mode === "person" ? { rater: name } : { preset: preset.value, egress_acknowledged: true }) } });
    if (mode === "person") {
      try { localStorage.setItem(NAME, name); } catch { /* private browsing: the name is asked again */ }
      location.hash = `#/screening/${made.rows[0].id}`;
    } else {
      toast(tn("screening.asked", made.rows.length));
      location.hash = "#/screening";
    }
  }

  const picks = h("details", { open: !selection.ids().length }, h("summary", {}, heading()), picker(selection.ids(), (ids) => selection.set(ids)));
  fill(chosen, picks);
  fill(host, h("p", { class: "back" }, link(t("screening.back"), "#/screening")), h("header", { class: "page-head" }, h("h1", {}, t("screening.new")), h("p", { class: "lead" }, t("screening.new_lead"))),
    h("form", { class: "compose", novalidate: true, onsubmit: (event) => { event.preventDefault(); if (!submit.hidden) attempt(submit, create); } },
      h("section", {}, h("h2", {}, t("screening.texts")), chosen),
      h("section", {}, h("h2", {}, t("screening.who")), h("div", { class: "choices", role: "radiogroup", "aria-label": t("screening.who") }, ["person", "api", "host"].map((key) =>
        h("label", { class: "check" }, h("input", { type: "radio", name: "mode", checked: mode === key, onchange: () => { mode = key; draw(); } }), h("span", {}, t(`screening.as_${key}`), h("small", {}, t(`screening.as_${key}_help`)))))), answerer),
      h("div", { class: "actions" }, submit, amount)));
  if (preset) agree();
  draw();
  const onselection = () => {
    if (picks.contains(document.activeElement)) fill(picks.querySelector("summary"), heading());
    else fill(picks, h("summary", {}, heading()), picker(selection.ids(), (ids) => selection.set(ids)));
    warn();
  };
  events.addEventListener("selection", onselection);
  all().then((data) => { rows = data.rows; if (host.isConnected) warn(); }, () => {});
  return () => events.removeEventListener("selection", onselection);
}
