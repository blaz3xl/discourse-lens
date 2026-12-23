/** The side panel: a passage, how it was coded and the decision of the researcher. */

import { api, attempt, button, capital, code, codeKeys, documentBy, field, fill, h, link, quiet, select, signed, t, toast } from "./core.js";
import { terms } from "./library.js";

const panel = document.getElementById("panel");
const app = document.getElementById("app");
const narrow = window.matchMedia("(max-width: 719px)");
let opener = null;
let closing = null;

/** Opens the panel with any content. The focus goes in, and comes back when it closes. */
export function openPanel({ title, content, from, focus = true, onclose }) {
  closing?.();
  closing = onclose ?? null;
  if (from) opener = from;
  panel.setAttribute("aria-label", title);
  const heading = h("h2", { tabindex: "-1" }, title);
  fill(panel, h("div", { class: "panel-head" }, heading, quiet(t("app.close"), () => closePanel())), h("div", { class: "panel-body" }, content));
  panel.hidden = false;
  panel.scrollTop = 0;
  document.body.classList.add("panel-open");
  app.inert = narrow.matches;
  if (focus) heading.focus({ preventScroll: true });
}

export function closePanel({ silent = false } = {}) {
  if (panel.hidden) return;
  panel.hidden = true;
  fill(panel);
  document.body.classList.remove("panel-open");
  app.inert = false;
  const done = closing;
  closing = null;
  done?.();
  if (!silent && opener?.isConnected) opener.focus({ preventScroll: true });
  opener = null;
}
narrow.addEventListener("change", () => { app.inert = narrow.matches && !panel.hidden; });
window.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !panel.hidden && !document.querySelector("dialog[open]")) { event.preventDefault(); closePanel(); }
});

// References ----------------------------------------------------------------- //

/** Page references that open their passages: (p. 3; p. 7). */
export function cites(context, ids, { limit = 6, bare = false } = {}) {
  const known = (ids ?? []).filter((id) => context.propositions.has(id));
  if (!known.length) return null;
  const reference = (id) => {
    const p = context.propositions.get(id);
    return link(p.location, context.address(id), { class: "cite", title: p.quote.slice(0, 140), data: { id }, onclick: (event) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey) return;
      event.preventDefault();
      showEvidence(context, id, { ids: known, from: event.currentTarget });
    } });
  };
  const joined = (list) => list.flatMap((id, i) => (i ? ["; ", reference(id)] : [reference(id)]));
  if (bare) return reference(known[0]);
  const holder = h("span", { class: "cites" });
  const rest = known.length - limit;
  fill(holder, "(", joined(known.slice(0, limit)), rest > 0 && ["; ", quiet(t("evidence.more", { n: rest }), () => { fill(holder, "(", joined(known), ")"); holder.querySelectorAll("a")[limit].focus(); })], ")");
  return holder;
}

// Coding of one passage --------------------------------------------------------- //

export const scale = (value) => h("span", { class: "scale", role: "img", "aria-label": t("evidence.evaluation", { value: signed(value, 0) }) },
  [-2, -1, 0, 1, 2].map((v) => h("i", { class: v === value ? (v < 0 ? "on negative" : v > 0 ? "on positive" : "on") : null })), h("b", {}, signed(value, 0)));

const entry = (label, ...content) => (content.flat().filter(Boolean).length ? h("div", {}, h("dt", {}, label), h("dd", {}, ...content)) : null);

export function showEvidence(context, id, { ids, from, focus = true, edit = false } = {}) {
  const p = context.propositions.get(id);
  if (!p) { toast(t("evidence.missing"), { problem: true }); return; }
  const place = h("div");
  const around = ids?.length > 1 ? ids : null;
  const at = around?.indexOf(id) ?? 0;
  const go = (step) => showEvidence(context, around[at + step], { ids, focus: true });
  const several = context.documents > 1;
  const content = [
    around && h("p", { class: "steps" }, quiet(t("evidence.previous"), () => go(-1), { disabled: at === 0 }), h("span", {}, t("evidence.position", { n: at + 1, total: around.length })), quiet(t("evidence.next"), () => go(1), { disabled: at === around.length - 1 })),
    h("blockquote", { class: "passage" }, h("p", {}, p.quote)),
    h("p", { class: "where" }, [several && p.document, p.location, p.id].filter(Boolean).join(" · "), " ", documentBy(p.revision_id) && link(t("evidence.in_text"), `#/reading/${p.revision_id}?at=${p.start}-${p.end}`)),
    place,
    h("details", { class: "meanings" }, h("summary", {}, t("evidence.terms")), h("dl", { class: "glossary" }, terms(["proposition", "voice", "act", "square", "presupposition", "implicature", "device", "topos", "warrant"]).map(([name, body]) => h("div", {}, h("dt", {}, name), h("dd", {}, body))))),
  ];
  openPanel({ title: t("evidence.title", { place: p.location }), content, from, focus });
  const unfit = context.results.tables?.coding.contradictions.includes(id);
  const draw = (current) => fill(place, unfit && !current.review && h("p", { class: "notice" }, t("evidence.unfit")), decision(context, current, draw), coding(current), current.original && h("details", {}, h("summary", {}, t("evidence.original")), coding(current.original)));
  if (edit) correct(); else draw(p);

  function correct() {
    fill(place, correction(context, context.propositions.get(id), (next) => { draw(next); panel.querySelector("h2")?.focus(); }));
    place.querySelector("textarea")?.focus();
  }

  function decision(ctx, current, redraw) {
    const note = h("textarea", { rows: 2, value: current.note ?? "", maxlength: 2000 });
    const act = (review) => async (event) => attempt(event.currentTarget, async () => redraw(await decide(ctx, current.id, { review, note: note.value.trim() })));
    return h("section", { class: "decision", "aria-label": t("evidence.decision") },
      h("p", { class: `state ${current.review ?? ""}` }, [t(`review.${current.review ?? "none"}`), current.review && current.review_by && t(`review.by_${current.review_by}`)].filter(Boolean).join(" ")),
      h("p", { class: "actions" }, button(t("evidence.accept"), act("accepted"), { "aria-pressed": String(current.review === "accepted") }), quiet(t("evidence.correct"), correct, { "aria-pressed": String(current.review === "edited") }), quiet(t("evidence.reject"), act("rejected"), { class: "danger", "aria-pressed": String(current.review === "rejected") })),
      h("details", { open: Boolean(current.note) }, h("summary", {}, t("evidence.note")), field(t("evidence.note_label"), note)));
  }
}

export async function decide(context, id, body) {
  const changed = await api(`/studio/studies/${context.id}/propositions/${id}`, { method: "PATCH", body });
  const next = { ...context.propositions.get(id), ...changed };
  context.propositions.set(id, next);
  context.changed(next);
  return next;
}

function coding(p) {
  return [
    h("dl", { class: "coding" },
      entry(t("evidence.proposition"), p.proposition),
      entry(t("evidence.voice"), capital(code("voices", p.voice))),
      entry(t("evidence.act"), capital(code("acts", p.act))),
      p.category !== "none" && entry(t("evidence.category"), capital(code("categories", p.category))),
      p.square !== "none" && entry(t("evidence.square"), capital(code("square", p.square))),
      entry(t("evidence.issue"), p.issue && [p.issue, p.stance && `: ${p.stance}`]),
      entry(t("evidence.salience"), t(`evidence.salience_${p.salience}`))),
    p.actors.length > 0 && h("section", {}, h("h3", {}, t("evidence.actors")), h("ul", { class: "people" }, p.actors.map((a) => h("li", {}, h("strong", {}, a.name), h("span", {}, `${code("sides", a.side)}, ${code("roles", a.role)}`), scale(a.evaluation))))),
    p.implicit.length > 0 && h("section", {}, h("h3", {}, t("evidence.implicit")), h("ul", { class: "plain" }, p.implicit.map((i) => h("li", {}, h("p", {}, i.content), h("p", { class: "help" }, capital(code("implicit", i.kind)), i.trigger && [`. ${t("evidence.trigger")} `, h("q", {}, i.trigger)]))))),
    p.devices.length > 0 && h("section", {}, h("h3", {}, t("evidence.devices")), h("ul", { class: "plain" }, p.devices.map((d) => h("li", {}, h("p", {}, h("strong", {}, capital(code("devices", d.code))), " ", h("q", {}, d.form)), h("p", { class: "help" }, d.function))))),
    p.topos && h("section", {}, h("h3", {}, t("evidence.topos", { name: code("topoi", p.topos.name) })), h("dl", { class: "coding" }, entry(t("evidence.data"), p.topos.data), entry(t("evidence.warrant"), p.topos.warrant), entry(t("evidence.conclusion"), p.topos.conclusion))),
    p.alternative && h("section", {}, h("h3", {}, t("evidence.alternative")), h("p", {}, p.alternative), h("p", { class: "help" }, t("evidence.alternative_help"))),
  ];
}

const options = (group) => codeKeys(group).map((key) => [key, capital(code(group, key))]);

/** Any number of small forms of the same kind: each one can be changed or removed, and others added. */
function entries(texts, items, controls) {
  const rows = new Set(), holder = h("div", { class: "entries" });
  const add = (item) => {
    const row = controls(item);
    rows.add(row);
    const block = h("fieldset", {}, h("legend", { class: "unseen" }, texts.one), Object.values(row).map(([label, input, wide]) => field(label, input, { wide })), quiet(texts.remove, () => { rows.delete(row); block.remove(); }));
    holder.append(block);
    return Object.values(row)[0][1];
  };
  items.forEach((item) => add(item));
  return { shown: [h("h3", {}, texts.title), holder, h("p", {}, quiet(texts.add, () => add().focus()))],
    read: () => [...rows].map((row) => Object.fromEntries(Object.entries(row).map(([key, [, input]]) => [key, input.value.trim()]))) };
}

/** The coding as a form. The quotation is not part of it: it never changes. */
function correction(context, p, done) {
  const line = (value, props = {}) => h("input", { type: "text", value, ...props });
  const area = (value, props = {}) => h("textarea", { rows: 2, value, ...props });
  const inputs = {
    proposition: h("textarea", { rows: 3, value: p.proposition, required: true, minlength: 5 }),
    voice: select(options("voices"), p.voice), act: select(options("acts"), p.act), category: select(options("categories"), p.category), square: select(options("square"), p.square),
    issue: line(p.issue), stance: line(p.stance),
    salience: select([1, 2, 3].map((n) => [String(n), t(`evidence.salience_${n}`)]), String(p.salience)),
    alternative: area(p.alternative),
  };
  const actors = entries({ title: t("evidence.actors"), one: t("evidence.actor"), add: t("evidence.add_actor"), remove: t("evidence.remove_actor") }, p.actors, (a = { name: "", side: "unclear", role: "topic", evaluation: 0 }) => ({
    name: [t("evidence.actor"), line(a.name, { maxlength: 120, required: true })], side: [t("evidence.side"), select(options("sides"), a.side)], role: [t("evidence.role"), select(options("roles"), a.role)],
    evaluation: [t("evidence.evaluation_label"), select([-2, -1, 0, 1, 2].map((v) => [String(v), signed(v, 0)]), String(a.evaluation))] }));
  const devices = entries({ title: t("evidence.devices"), one: t("evidence.device"), add: t("evidence.add_device"), remove: t("evidence.remove_device") }, p.devices, (d = {}) => ({
    code: [t("evidence.device"), select(options("devices"), d.code)], form: [t("evidence.form"), line(d.form, { required: true })], function: [t("evidence.function"), area(d.function, { required: true }), true] }));
  const implicit = entries({ title: t("evidence.implicit"), one: t("evidence.implicit"), add: t("evidence.add_implicit"), remove: t("evidence.remove_implicit") }, p.implicit, (i = {}) => ({
    content: [t("evidence.content"), area(i.content, { required: true, minlength: 3 }), true], kind: [t("evidence.kind"), select(options("implicit"), i.kind)], trigger: [t("evidence.trigger"), line(i.trigger)] }));
  const topos = { name: select([["", t("evidence.no_argument")], ...options("topoi")], p.topos?.name, { onchange: () => { argument.hidden = argument.disabled = !topos.name.value; } }), data: area(p.topos?.data), warrant: area(p.topos?.warrant, { required: true }), conclusion: area(p.topos?.conclusion, { required: true }) };
  const argument = h("fieldset", { hidden: !p.topos, disabled: !p.topos }, field(t("evidence.data"), topos.data), field(t("evidence.warrant"), topos.warrant), field(t("evidence.conclusion"), topos.conclusion));
  const read = (controls) => Object.fromEntries(Object.entries(controls).map(([key, input]) => [key, input.value.trim()]));
  const note = area(p.note ?? "", { maxlength: 2000 });
  const submit = h("button", { class: "button" }, t("evidence.save"));
  return h("form", { class: "form stacked", onsubmit: (event) => {
    event.preventDefault();
    attempt(submit, async () => {
      const changes = { ...read(inputs), actors: actors.read(), devices: devices.read(), implicit: implicit.read(), topos: topos.name.value ? read(topos) : null };
      const next = await decide(context, p.id, { changes, note: note.value.trim() });
      toast(t("evidence.saved"));
      done(next);
    });
  } }, h("p", { class: "help" }, t("evidence.correct_help")),
  field(t("evidence.proposition"), inputs.proposition), field(t("evidence.voice"), inputs.voice), field(t("evidence.act"), inputs.act), field(t("evidence.category"), inputs.category), field(t("evidence.square"), inputs.square),
  field(t("evidence.issue"), inputs.issue), field(t("evidence.stance"), inputs.stance), field(t("evidence.salience"), inputs.salience), actors.shown, implicit.shown, devices.shown, field(t("evidence.argument"), topos.name), argument,
  field(t("evidence.alternative"), inputs.alternative), field(t("evidence.note_label"), note), h("p", { class: "actions" }, submit, quiet(t("app.cancel"), () => done(p))));
}
