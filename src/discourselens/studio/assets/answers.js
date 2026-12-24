/** One screen: the text beside its questions while it is answered, and the result afterwards. */

import { api, attempt, button, confirm, day, documentBy, field, fill, h, link, loading, num, quiet, screening, select, t, tn, toast, uid } from "./core.js";
import { all, analyse, concealed, pendingFor, remove, titleOf, who } from "./screening.js";
import { denounces, origin, passage, points, profile } from "./thermometer.js";

const LETTERS = 6, LONGEST = 2000; // what the server needs to find a quotation, and what it accepts
const letters = (value) => (value.match(/[\p{L}\p{N}]/gu) ?? []).length;
const again = () => window.dispatchEvent(new Event("hashchange"));
const goTo = (address) => { if (location.hash === address) again(); else location.hash = address; };
const wide = window.matchMedia("(min-width: 1180px)");
const levels = (key) => [[0, screening.zero], [1, screening.items[key].one], [2, screening.items[key].two]];
const NOBODY = "nobody"; // what the server keeps when an answer points at no group in particular
const CLICK = 300; // leaving a field with a click must not move the page before that click has landed
const same = (a, b) => a.trim().toLowerCase() === b.trim().toLowerCase();

export async function answers(host, id, editing) {
  const found = await loading(host, t("screening.opening"), () => Promise.all([api(`/studio/screenings/${id}`), all()]), again);
  if (!found) return null;
  const [row, { rows, contextual, trial }] = found;
  if (row.status === "running") return waiting(host, row);
  // Whoever is still answering must not see another judgement, finished or not. Two drafts of people do not block each other.
  const pending = pendingFor(row, rows);
  if (pending && (row.mode !== "person" || row.status === "complete")) return concealed(host, row, pending);
  if (row.status === "complete" && !editing) return result(host, row, rows, trial);
  return sheet(host, row, rows, { contextual: new Set(contextual), trial });
}

const head = (row, ...content) => [h("p", { class: "back" }, link(t("screening.back"), "#/screening")), h("header", { class: "page-head" }, h("h1", {}, titleOf(row)), content)];

function waiting(host, row) {
  let timer = null;
  const ask = async () => {
    const now = await api(`/studio/screenings/${row.id}`).catch(() => row);
    if (!host.isConnected) return;
    if (now.status === "running") timer = setTimeout(ask, 3000); else again();
  };
  fill(host, head(row, h("p", { class: "lead" }, who(row))), h("div", { class: "loading", role: "status" }, h("p", {}, t("screening.waiting")), h("i"), h("i"), h("i")));
  timer = setTimeout(ask, 3000);
  return () => clearTimeout(timer);
}

// The result --------------------------------------------------------------------- //

function result(host, row, rows, trial) {
  const others = rows.filter((other) => other.id !== row.id && other.revision_id === row.revision_id && other.status === "complete");
  const next = row.mode === "person" && rows.find((other) => other.mode === "person" && other.status === "draft" && other.rater === row.rater);
  fill(host, head(row, h("p", { class: "lead" }, t("screening.answered_by", { rater: row.rater, mode: t(`screening.mode_${row.mode}`) }), " · ", day(row.updated_at), row.blind && [" · ", t("screening.made_blind")]),
    h("p", { class: "actions" }, next && link(t("screening.next", { name: titleOf(next) }), `#/screening/${next.id}`, { class: "button" }), analyse(row), link(t("screening.markers"), `#/lab/markers?in=${row.revision_id}`, { class: "button quiet" }), link(t("screening.edit"), `#/screening/${row.id}/answers`, { class: "button quiet" }),
      quiet(t("screening.delete"), (event) => attempt(event.currentTarget, async () => { if (await remove(row)) location.hash = "#/screening"; }), { class: "danger" }))),
  h("section", { class: "score" }, h("h2", {}, t("screening.thermometer")), points(row), h("p", { class: "measure" }, t("screening.margin_means")),
    h("p", {}, tn("screening.central", row.central), " · ", t("screening.applicable", { n: num(row.applicable), total: num(row.items.filter((key) => !trial.includes(key)).length) })), denounces(row),
    !row.comparable && h("p", { class: "notice" }, t("screening.few_apply", { n: num(row.applicable) })), h("p", { class: "measure" }, t("screening.means"), " ", t("screening.means_not")),
    h("p", { class: "help measure" }, origin(row.error_band), " ", !row.profile && t("screening.earlier_help"))),
  row.profile && profile(row, trial),
  others.length > 0 && h("section", { class: "part" }, h("h2", {}, t("screening.others")), h("ul", { class: "screens" }, others.map((other) => h("li", {}, h("div", {}, link(who(other), `#/screening/${other.id}`, { class: "title" }), h("p", {}, day(other.updated_at))), h("div", { class: "standing" }, points(other)))))),
  h("section", { class: "part" }, h("h2", {}, t("screening.answers")), h("ol", { class: "given" }, row.answers.map((a) => {
    const item = screening.items[a.item];
    return h("li", {}, h("h3", {}, item.name, trial.includes(a.item) && h("small", {}, t("screening.on_trial"))), h("div", {}, h("p", {}, h("strong", {}, a.score === null ? t("screening.na") : t("screening.level", { n: a.score })), a.score !== null && [". ", levels(a.item)[a.score][1]]),
      a.quote && h("blockquote", {}, passage(row, a)), a.voice && h("p", {}, ground(a)), a.note && h("p", { class: "note" }, a.note)));
  }))));
  return null;
}

/** Who is attacked, on what ground and in whose voice, in one line. */
const ground = (a) => [a.target === NOBODY ? t("screening.nobody") : a.target, [a.form, a.crossing].filter((form) => form && form !== "none").map((form) => screening.forms[form].name).join(" + "), screening.speakers[a.voice]?.name].filter(Boolean).join(" · ");

// Answering ------------------------------------------------------------------------- //

async function sheet(host, first, rows, { contextual, trial }) {
  const answer = await loading(host, t("reading.loading"), () => api(`/studio/documents/${encodeURIComponent(first.revision_id)}/reading`), again);
  if (!answer) return null;
  const questions = first.items;
  const grounded = first.profile !== null; // the earlier questionnaire asks for no group, ground or voice
  let row = first, current = questions[0], asked = false, latest = null;
  const values = Object.fromEntries(questions.map((key) => [key, { quote: "", note: "", start: null, end: null, location: null, target: "", form: "", crossing: "", voice: "" }]));
  for (const { item, ...given } of row.answers) Object.assign(values[item], given);
  const relations = row.relations.map((relation) => ({ ...relation }));
  const left = new Set();
  const cards = {};

  // Saving: one request at a time, always with every answer.
  let timer = null, dirty = false, saving = null, fresh = true; // fresh: the server has seen the last change
  const state = h("span", { role: "status" }, t("screening.autosave"));
  function changed(key) {
    dirty = true;
    fresh = false;
    drawCount();
    if (key) cards[key].check();
    clearTimeout(timer);
    timer = setTimeout(flush, 800);
  }
  async function flush() {
    clearTimeout(timer);
    while (saving) await saving;
    if (!dirty) return true;
    dirty = false;
    fill(state, t("screening.saving"));
    saving = send();
    return saving;
  }
  async function send() {
    const sent = questions.filter((key) => values[key].score !== undefined).map((key) => {
      const { score, quote, note, target, form, crossing, voice } = values[key];
      return { item: key, score, quote: quote.trim(), note: note.trim(), ...(grounded && { target: target.trim(), form, crossing, voice }) };
    });
    try {
      row = await api(`/studio/screenings/${row.id}`, { method: "PUT", body: { answers: sent, relations: attacked().map(relationOf) } });
      fresh = !dirty;
      for (const given of row.answers) if (given.quote === values[given.item].quote.trim()) Object.assign(values[given.item], { start: given.start, end: given.end, location: given.location });
      fill(state, t("screening.saved"));
      questions.forEach((key) => cards[key].check());
      powers.forEach((power) => power.check());
      mark();
      return true;
    } catch (error) {
      dirty = true;
      fill(state, h("span", { class: "problem" }, t("screening.unsaved"), " ", error.message, " "), quiet(t("app.retry"), flush));
      return false;
    } finally {
      saving = null;
    }
  }
  const guard = (event) => { if (dirty || saving) event.preventDefault(); };
  window.addEventListener("beforeunload", guard);

  // The text: every word is a piece, so that a quotation is always made of whole words.
  const nodes = [], tokens = [];
  const body = h("article", { class: "annotated quoting", lang: answer.language, tabindex: "0", "aria-label": titleOf(row), "aria-describedby": "quoting-keys" }, answer.paragraphs.map((p, n) => h("p", {}, p.tokens.map(([word, space, , , start], k) => {
    const node = h("span", { data: { i: tokens.length } }, word);
    tokens.push({ word, start, paragraph: n, space: space || (k === 0 && n > 0) });
    nodes.push(node);
    return space ? [" ", node] : node;
  }))));
  const scroller = h("div", { class: "scroller" }, body);
  const target = h("p", { class: "quote-for" });
  const hint = h("p", { class: "help", "aria-live": "polite" });
  const use = button(t("screening.use"), () => quote(held ?? picked()), { onpointerdown: () => { held = picked(); }, "aria-disabled": "true" });
  let held = null, cursor = null, anchor = null;

  /** Words touched by the selection of the browser: [first, last], or nothing. */
  function picked() {
    const chosen = getSelection();
    if (!chosen.rangeCount || chosen.isCollapsed) return null;
    const range = chosen.getRangeAt(0);
    if (!body.contains(range.commonAncestorContainer)) return null;
    const search = (test) => { let low = 0, high = nodes.length; while (low < high) { const mid = (low + high) >> 1; if (test(nodes[mid].firstChild)) high = mid; else low = mid + 1; } return low; };
    let from = search((word) => range.comparePoint(word, word.length) >= 0);
    let to = search((word) => range.comparePoint(word, 0) > 0) - 1;
    if (from < nodes.length && range.startContainer === nodes[from].firstChild && range.startOffset === range.startContainer.length) from += 1;
    if (to >= 0 && range.endContainer === nodes[to].firstChild && range.endOffset === 0) to -= 1;
    return from <= to ? [from, to] : null;
  }
  const textOf = ([from, to]) => tokens.slice(from, to + 1).map((token, i) => (i && token.space ? " " : "") + token.word).join("").trim();
  const fault = (value) => (letters(value) < LETTERS ? "screening.quote_short" : value.length > LONGEST ? "screening.quote_long" : null);
  function onselect() {
    const range = picked();
    const problem = range && fault(textOf(range));
    if (range && !problem) use.removeAttribute("aria-disabled"); else use.setAttribute("aria-disabled", "true");
    fill(hint, problem && t(problem));
  }
  document.addEventListener("selectionchange", onselect);

  function quote(range, keyboard = false) {
    held = null;
    if (!range || fault(textOf(range))) return;
    const key = current;
    Object.assign(values[key], { quote: textOf(range), start: tokens[range[0]].start, end: tokens[range[1]].start + tokens[range[1]].word.length, location: null });
    getSelection().removeAllRanges();
    nodes[cursor]?.classList.remove("cursor");
    anchor = null;
    cards[key].draw();
    mark();
    changed(key);
    toast(t("screening.quoted", { n: questions.indexOf(key) + 1 }));
    if (!wide.matches) show("questions", cards[key].node);
    if (keyboard || !wide.matches) cards[key].focus();
  }
  function mark() {
    body.querySelectorAll(".target").forEach((node) => node.classList.remove("target"));
    const { start, end } = values[current];
    if (start === null) return null;
    const inside = nodes.filter((_, i) => tokens[i].start >= start && tokens[i].start < end);
    inside.forEach((node) => node.classList.add("target"));
    return inside[0] ?? null;
  }
  function reveal(node) {
    if (!node) return;
    if (!wide.matches) { node.scrollIntoView({ block: "center" }); return; }
    const [inner, outer] = [node.getBoundingClientRect(), scroller.getBoundingClientRect()];
    if (inner.top < outer.top + 8 || inner.bottom > outer.bottom - 8) scroller.scrollTop += inner.top - outer.top - outer.height / 3;
  }

  // The same with the keyboard: arrows move, with Shift they select, Enter quotes.
  body.addEventListener("pointerdown", () => { nodes[cursor]?.classList.remove("cursor"); cursor = null; anchor = null; });
  body.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.key === "Enter") { event.preventDefault(); quote(picked(), true); return; }
    const step = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: 1, ArrowUp: -1 }[event.key];
    if (!step || !nodes.length) return;
    event.preventDefault();
    const from = cursor ?? -1;
    let next = cursor === null ? 0 : from + step;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      const paragraph = (tokens[from]?.paragraph ?? -1) + step;
      const start = tokens.findIndex((token) => token.paragraph === paragraph);
      next = start < 0 ? Math.max(0, from) : start;
    } else while (tokens[next] && !/[\p{L}\p{N}]/u.test(tokens[next].word)) next += step;
    if (!nodes[next]) return;
    nodes[cursor]?.classList.remove("cursor");
    if (event.shiftKey) anchor ??= Math.max(0, from); else anchor = null;
    cursor = next;
    nodes[cursor].classList.add("cursor");
    if (anchor === null) getSelection().removeAllRanges();
    else {
      const [a, b] = anchor <= cursor ? [anchor, cursor] : [cursor, anchor];
      getSelection().setBaseAndExtent(nodes[a].firstChild, 0, nodes[b].firstChild, nodes[b].firstChild.length);
    }
    reveal(nodes[cursor]);
  });

  // The questions.
  function choose(key) {
    if (key === current) return;
    if (values[current].score !== undefined || values[current].quote) left.add(current);
    const before = current;
    current = key;
    setTimeout(() => cards[before].check(), CLICK);
    drawCurrent();
    mark();
  }
  function drawCurrent() {
    questions.forEach((key) => cards[key].node.classList.toggle("current", key === current));
    fill(target, t("screening.quote_for", { n: questions.indexOf(current) + 1, name: screening.items[current].name }));
  }
  function card(key, n) {
    const item = screening.items[key], value = values[key];
    const heading = h("h3", { tabindex: "-1", id: uid("question") }, `${n + 1}. ${item.name}`);
    const evidence = h("div", { class: "evidence" });
    const problem = h("p", { class: "missing", role: "status" });
    const about = h("p", { class: "help", id: uid("about") }, item.caution);
    const level = (score, label, body) => h("label", { class: "level" }, h("input", { type: "radio", name: `score-${key}`, checked: value.score === score, onchange: () => { value.score = score; draw(); changed(key); settle(); } }), h("b", {}, label), h("span", {}, body));
    const named = grounded && grounds(key);
    const node = h("section", { class: "asked", "aria-labelledby": heading.id, onfocusin: () => choose(key), onclick: () => choose(key) }, heading, trial.includes(key) && h("p", { class: "help" }, t("screening.on_trial")), h("p", { class: "asks" }, item.question), about,
      h("fieldset", { "aria-describedby": about.id }, h("legend", { class: "unseen" }, item.name), levels(key).map(([score, body]) => level(score, String(score), body)), level(null, t("screening.na"), t("screening.na_help"))), evidence, problem);

    const write = (name, props) => h("textarea", { rows: 2, maxlength: LONGEST, value: value[name], oninput: (event) => { value[name] = event.target.value; if (name === "quote") Object.assign(value, { start: null, end: null, location: null }); changed(key); }, ...props });
    const place = h("p", { class: "actions" });
    const quoting = field(t(contextual.has(key) ? "screening.quote_optional" : "screening.quote"), write("quote", { onblur: () => check() }));
    const noting = field(t("screening.note"), write("note"));
    fill(evidence, quoting, place, named && named.node, noting);
    const links = () => fill(place, quiet(t("screening.find"), () => { choose(key); show("text"); body.focus({ preventScroll: true }); }),
      value.start !== null && value.location && quiet(t("screening.see", { place: value.location }), () => { choose(key); show("text"); reveal(mark()); }));

    /** The evidence that this answer needs: a quotation, a note or neither. */
    function draw() {
      const scored = value.score === 1 || value.score === 2;
      const input = quoting.querySelector("textarea");
      if (input.value !== value.quote) input.value = value.quote;
      quoting.hidden = place.hidden = !(scored || value.quote);
      noting.hidden = !(scored || value.score === null || value.note);
      fill(noting.querySelector("label"), t(value.score === null || (scored && contextual.has(key)) ? "screening.note_basis" : "screening.note"));
      evidence.hidden = quoting.hidden && noting.hidden;
      if (named) named.draw();
      links();
    }
    /** What is missing is said when the question has been left, or when the person asks to finish. */
    function check() {
      links();
      const found = row.problems.filter((p) => p.item === key).map((p) => p.problem);
      if (!fresh && value.score !== undefined && !found.includes("missing")) return;
      const short = letters(value.quote) < LETTERS;
      const message = value.score === undefined && value.quote ? t("screening.needs_level") : fresh && (asked || left.has(key)) ? found.map((code) => t(code === "quote" && short ? "screening.quote_short" : `screening.problem_${code}`)).join(" ") : "";
      if (problem.textContent !== message) fill(problem, message);
      node.classList.toggle("incomplete", Boolean(message));
    }
    draw();
    return { node, draw, check, offer: () => named && named.draw(), focus: () => heading.focus() };
  }

  // Who, why and in whose voice. The last group and ground used are offered again: accepting them is one click.
  const scored = (value) => value.score === 1 || value.score === 2;
  const known = h("datalist", { id: uid("groups") });
  const targets = () => [...new Set(questions.map((key) => values[key].target.trim()).filter((target) => target && target !== NOBODY))];
  const formOptions = (none) => [["", none], ...Object.entries(screening.forms).map(([form, { name }]) => [form, name])];
  function grounds(key) {
    const value = values[key];
    const update = () => { changed(key); settle(key); };
    const again = h("p", { class: "actions" });
    const target = h("input", { type: "text", maxlength: 200, list: known.id, autocomplete: "off", oninput: () => { value.target = target.value; changed(key); }, onchange: () => setTimeout(() => settle(key), CLICK) });
    const nobody = h("input", { type: "checkbox", onchange: () => { Object.assign(value, nobody.checked ? { target: NOBODY, form: "none", crossing: "" } : { target: "", form: "" }); update(); } });
    const form = select(formOptions(t("screening.form_choose")), value.form, { onchange: () => { value.form = form.value; update(); } });
    const crossing = select([["", t("screening.second_none")], ...formOptions("").slice(1).filter(([name]) => name !== "none")], value.crossing, { onchange: () => { value.crossing = crossing.value; update(); } });
    const line = h("p", { class: "help", "aria-live": "polite" });
    const [whom, why, both] = [field(t("screening.target"), target, { help: t("screening.target_help") }), field(t("screening.form"), form), field(t("screening.second"), crossing, { help: t("screening.second_help") })];
    const more = quiet(t("screening.add_second"), () => { both.hidden = false; more.hidden = true; crossing.focus(); });
    const speakers = Object.entries(screening.speakers).map(([voice, { name }]) => [voice, h("input", { type: "radio", name: `voice-${key}`, onchange: () => { value.voice = voice; update(); } }), name]);
    const said = h("p", { class: "help", "aria-live": "polite" });
    const node = h("div", { class: "ground" }, again, whom, h("label", { class: "check" }, nobody, h("span", {}, t("screening.nobody"))), why, line, h("p", { class: "actions" }, more), both,
      h("fieldset", { class: "in-row" }, h("legend", {}, t("screening.voice")), speakers.map(([, input, name]) => h("label", {}, input, name))), said);
    function draw() {
      const none = value.target === NOBODY, before = latest !== key && values[latest];
      node.hidden = !(scored(value) || value.voice);
      if (target !== document.activeElement) target.value = none ? "" : value.target;
      nobody.checked = none;
      whom.hidden = why.hidden = line.hidden = none;
      form.value = value.form;
      crossing.value = value.crossing;
      fill(line, screening.forms[value.form]?.line);
      more.hidden = none || !value.form || value.form === "none" || Boolean(value.crossing) || !both.hidden;
      both.hidden = none || (!value.crossing && both.hidden);
      speakers.forEach(([voice, input]) => { input.checked = value.voice === voice; });
      fill(said, screening.speakers[value.voice]?.line);
      fill(again, before && before.target && before.form && !value.target && !value.form && quiet(t("screening.same", { n: questions.indexOf(latest) + 1, what: ground({ ...before, voice: "" }) }), () => {
        Object.assign(value, { target: before.target, form: before.form, crossing: before.crossing });
        update();
        speakers[0][1].focus();
      }));
    }
    both.hidden = !value.crossing;
    return { node, draw };
  }

  // Power, once for each group attacked, after the questions.
  const attacked = () => (grounded ? questions.map((key) => values[key]).filter((value) => scored(value) && value.voice !== "rejected" && value.target.trim() && value.target !== NOBODY).map((value) => value.target.trim()).filter((target, i, all) => all.findIndex((other) => same(other, target)) === i) : []);
  function relationOf(target) {
    let found = relations.find((relation) => same(relation.target, target));
    if (!found) relations.push(found = { target, relation: "", reason: "", place: "", date: "" });
    return Object.assign(found, { target });
  }
  const powers = new Map();
  const balance = h("div", { class: "balance" });
  /** Draws again what depends on the groups named: the power of each and what the other questions offer. */
  function settle(key) {
    if (key && values[key].target && values[key].form) latest = key;
    fill(known, targets().map((target) => h("option", { value: target })));
    questions.forEach((key) => cards[key].offer());
    const now = attacked();
    if (now.join("\n") === [...powers.keys()].join("\n")) return;
    powers.clear();
    now.forEach((target) => powers.set(target, power(relationOf(target))));
    fill(balance, now.length > 0 && [h("h3", {}, t("screening.power")), h("p", { class: "help" }, t("screening.power_help")), [...powers.values()].map((found) => found.node)]);
  }
  function power(relation) {
    const heading = h("legend", { tabindex: "-1" }, relation.target), group = uid("power");
    const problem = h("p", { class: "missing", role: "status" });
    const write = (name, label) => {
      const input = h("input", { type: "text", maxlength: name === "reason" ? 1000 : name === "place" ? 200 : 100, value: relation[name], oninput: () => { relation[name] = input.value; changed(); } });
      return [name, input, field(t(label), input)];
    };
    const details = [write("reason", "screening.reason"), write("place", "screening.place"), write("date", "screening.date")];
    const options = Object.entries(screening.relations).map(([key, { name }]) => h("label", {}, h("input", { type: "radio", name: group, checked: relation.relation === key, onchange: () => { relation.relation = key; propose(); draw(); changed(); } }), name));
    const line = h("p", { class: "help", "aria-live": "polite" });
    const node = h("section", { class: "asked" }, h("fieldset", { class: "in-row" }, heading, options), line, h("div", { class: "evidence" }, details.map(([, , row]) => row)), problem);
    /** Place and date are usually those of the text or of the group before: they are written once and can be changed. */
    function propose() {
      if (relation.relation === "unknown") return;
      const before = relations.find((other) => other !== relation && other.place);
      relation.place ||= before?.place ?? "";
      relation.date ||= before?.date || String(documentBy(row.revision_id)?.details.date ?? "");
      details.forEach(([name, input]) => { input.value = relation[name]; });
    }
    const draw = () => {
      fill(line, screening.relations[relation.relation]?.line);
      node.querySelector(".evidence").hidden = !relation.relation || relation.relation === "unknown";
    };
    const check = () => {
      if (!fresh) return;
      const message = asked || row.mode !== "person" ? row.problems.filter((p) => p.target && same(p.target, relation.target)).map((p) => t(`screening.problem_${p.problem}`)).join(" ") : "";
      if (problem.textContent !== message) fill(problem, message);
      node.classList.toggle("incomplete", Boolean(message));
    };
    draw();
    return { node, check, focus: () => heading.focus() };
  }
  questions.forEach((key, n) => { cards[key] = card(key, n); });
  latest = questions.findLast((key) => values[key].target && values[key].form) ?? null;
  settle();

  const count = h("strong");
  const drawCount = () => fill(count, t("screening.answered", { n: num(questions.filter((key) => values[key].score !== undefined).length), total: num(questions.length) }));
  const rest = h("p", { class: "missing", role: "alert" });
  /** The first part with something missing: a question, or the power of a group. */
  function goToMissing() {
    const { item, target } = row.problems[0];
    const place = item ? cards[item] : [...powers].find(([name]) => same(name, target))[1];
    show("questions", place.node);
    place.focus();
  }
  const finish = async () => {
    asked = true;
    settle();
    if (!(await flush())) return;
    questions.forEach((key) => cards[key].check());
    powers.forEach((power) => power.check());
    if (row.status === "complete") { goTo(`#/screening/${row.id}`); return; }
    fill(rest, tn("screening.incomplete", new Set(row.problems.map((p) => p.item ?? p.target)).size));
    goToMissing();
  };

  // On a narrow screen, one after the other: each keeps its place.
  const places = { text: 0, questions: 0 };
  function show(name, node) {
    if (!wide.matches && layout.dataset.show !== name) {
      places[layout.dataset.show] = window.scrollY;
      layout.dataset.show = name;
      window.scrollTo(0, places[name]);
    }
    if (node) node.scrollIntoView({ block: "start" });
  }
  const layout = h("div", { class: row.blind ? "sheet blind" : "sheet", data: { show: row.answered ? "questions" : "text" } },
    h("section", { class: "source-text", "aria-label": t("screening.text") }, h("div", { class: "sheet-bar" }, h("div", {}, target, hint), h("p", { class: "actions" }, quiet(t("screening.to_questions"), () => { show("questions"); cards[current].focus(); }, { class: "narrow-only" }), use)), scroller),
    h("section", { class: "questions", "aria-label": t("screening.questions") }, h("div", { class: "sheet-bar" }, h("p", {}, count, " ", state), h("p", { class: "actions" }, quiet(t("screening.to_text"), () => { show("text"); body.focus({ preventScroll: true }); }, { class: "narrow-only" }), quiet(t("screening.finish"), (event) => attempt(event.currentTarget, finish)))),
      grounded && h("details", { class: "grounds" }, h("summary", {}, t("screening.forms_all")), h("dl", { class: "facts" }, [...Object.values(screening.forms), ...Object.values(screening.speakers)].map(({ name, line }) => h("div", {}, h("dt", {}, name), h("dd", {}, line))))),
      questions.map((key) => cards[key].node), balance, known, h("div", { class: "sheet-end" }, rest, button(t("screening.finish"), (event) => attempt(event.currentTarget, finish)))));

  const ask = async (control) => {
    if (!(await confirm({ title: t("screening.again"), body: t("screening.again_body", { name: row.rater }), action: t("screening.again_yes"), danger: false }))) return;
    await attempt(control, async () => { await flush(); await api(`/studio/screenings/${row.id}/run`, { method: "POST", body: { egress_acknowledged: true } }); again(); });
  };
  fill(host, head(row, h("p", { class: "lead" }, t("screening.instructions")), h("p", { class: "help", id: "quoting-keys" }, t("screening.keys")),
    row.error && h("div", { class: "notice problem" }, h("p", {}, row.error)),
    row.mode === "api" && h("div", { class: "notice" }, h("p", {}, row.status === "draft" && !row.error ? t("screening.unproved") : t("screening.of_model", { rater: row.rater })), row.status !== "complete" && h("p", { class: "actions" }, row.problems.length > 0 && row.answered > 0 && quiet(t("screening.go_missing"), goToMissing), quiet(t("screening.again"), (event) => ask(event.currentTarget)))),
    row.mode === "host" && h("p", { class: "notice" }, t("screening.of_model", { rater: row.rater })),
    row.status !== "complete" && rows.some((other) => other.id !== row.id && other.revision_id === row.revision_id && other.answered) && h("p", { class: "notice" }, t("screening.others_hidden"))), layout);
  if (row.mode !== "person") {
    questions.forEach((key) => { left.add(key); cards[key].check(); });
    powers.forEach((power) => power.check());
  }
  drawCount();
  drawCurrent();
  mark();
  return () => {
    window.removeEventListener("beforeunload", guard);
    document.removeEventListener("selectionchange", onselect);
    flush().then((kept) => { if (!kept) toast(`${t("screening.unsaved")} ${titleOf(row)}`, { problem: true }); });
  };
}
