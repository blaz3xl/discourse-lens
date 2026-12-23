/** One screen: the text beside its twelve questions while it is answered, and the result afterwards. */

import { api, attempt, button, confirm, day, field, fill, h, link, loading, num, quiet, screening, t, tn, toast, uid } from "./core.js";
import { all, analyse, pendingFor, points, questions, remove, who } from "./screening.js";

const LETTERS = 6, LONGEST = 2000; // what the server needs to find a quotation, and what it accepts
const letters = (value) => (value.match(/[\p{L}\p{N}]/gu) ?? []).length;
const again = () => window.dispatchEvent(new Event("hashchange"));
const goTo = (address) => { if (location.hash === address) again(); else location.hash = address; };
const wide = window.matchMedia("(min-width: 1180px)");
const levels = (key) => [[0, screening.zero], [1, screening.items[key].one], [2, screening.items[key].two]];

export async function answers(host, id, editing) {
  const found = await loading(host, t("screening.opening"), () => Promise.all([api(`/studio/screenings/${id}`), all()]), again);
  if (!found) return null;
  const [row, { rows, contextual }] = found;
  if (row.status === "running") return waiting(host, row);
  // Whoever is still answering must not see another judgement, finished or not. Two drafts of people do not block each other.
  const pending = pendingFor(row, rows);
  if (pending && (row.mode !== "person" || row.status === "complete")) return concealed(host, row, pending);
  if (row.status === "complete" && !editing) return result(host, row, rows);
  return sheet(host, row, rows, new Set(contextual));
}

const head = (row, ...content) => [h("p", { class: "back" }, link(t("screening.back"), "#/screening")), h("header", { class: "page-head" }, h("h1", {}, row.document), content)];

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

function concealed(host, row, pending) {
  fill(host, head(row), h("div", { class: "empty" }, h("h2", {}, t("screening.concealed_title")), h("p", {}, t("screening.concealed_body", { rater: pending.rater })), h("p", { class: "actions" }, link(t("screening.concealed_go"), `#/screening/${pending.id}`, { class: "button" }))));
  return null;
}

function result(host, row, rows) {
  const others = rows.filter((other) => other.id !== row.id && other.revision_id === row.revision_id && other.status === "complete");
  const next = row.mode === "person" && rows.find((other) => other.mode === "person" && other.status === "draft" && other.rater === row.rater);
  fill(host, head(row, h("p", { class: "lead" }, t("screening.answered_by", { rater: row.rater, mode: t(`screening.mode_${row.mode}`) }), " · ", day(row.updated_at)),
    h("p", { class: "actions" }, next && link(t("screening.next", { name: next.document }), `#/screening/${next.id}`, { class: "button" }), analyse(row), link(t("screening.markers"), `#/lab/markers?in=${row.revision_id}`, { class: "button quiet" }), link(t("screening.edit"), `#/screening/${row.id}/answers`, { class: "button quiet" }),
      quiet(t("screening.delete"), (event) => attempt(event.currentTarget, async () => { if (await remove(row)) location.hash = "#/screening"; }), { class: "danger" }))),
  h("section", { class: "score" }, points(row), h("p", {}, tn("screening.central", row.central), " · ", t("screening.applicable", { n: num(row.applicable), total: num(questions.length) })),
    !row.comparable && h("p", { class: "notice" }, t("screening.few_apply", { n: num(row.applicable) })), h("p", { class: "measure" }, t("screening.means"), " ", t("screening.means_not"))),
  others.length > 0 && h("section", { class: "part" }, h("h2", {}, t("screening.others")), h("ul", { class: "screens" }, others.map((other) => h("li", {}, h("div", {}, link(who(other), `#/screening/${other.id}`, { class: "title" }), h("p", {}, day(other.updated_at))), h("div", { class: "standing" }, points(other)))))),
  h("section", { class: "part" }, h("h2", {}, t("screening.answers")), h("ol", { class: "given" }, row.answers.map((a) => {
    const item = screening.items[a.item];
    return h("li", {}, h("h3", {}, item.name), h("div", {}, h("p", {}, h("strong", {}, a.score === null ? t("screening.na") : t("screening.level", { n: a.score })), a.score !== null && [". ", levels(a.item)[a.score][1]]),
      a.quote && h("blockquote", {}, h("q", {}, a.quote), a.start !== null && [" ", link(a.location, `#/reading/${row.revision_id}?at=${a.start}-${a.end}`, { class: "cite", title: t("screening.in_text") })]), a.note && h("p", { class: "note" }, a.note)));
  }))));
  return null;
}

// Answering ------------------------------------------------------------------------- //

async function sheet(host, first, rows, contextual) {
  const answer = await loading(host, t("reading.loading"), () => api(`/studio/documents/${encodeURIComponent(first.revision_id)}/reading`), again);
  if (!answer) return null;
  let row = first, current = questions[0], asked = false;
  const values = Object.fromEntries(questions.map((key) => [key, { quote: "", note: "", start: null, end: null, location: null }]));
  for (const { item, ...given } of row.answers) values[item] = given;
  const left = new Set();
  const cards = {};

  // Saving: one request at a time, always with every answer.
  let timer = null, dirty = false, saving = null;
  const state = h("span", { role: "status" }, t("screening.autosave"));
  function changed(key) {
    dirty = true;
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
    const sent = questions.filter((key) => values[key].score !== undefined).map((key) => ({ item: key, score: values[key].score, quote: values[key].quote.trim(), note: values[key].note.trim() }));
    try {
      row = await api(`/studio/screenings/${row.id}`, { method: "PUT", body: { answers: sent } });
      for (const given of row.answers) if (given.quote === values[given.item].quote.trim()) Object.assign(values[given.item], { start: given.start, end: given.end, location: given.location });
      fill(state, t("screening.saved"));
      questions.forEach((key) => cards[key].check());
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
  const body = h("article", { class: "annotated quoting", lang: answer.language, tabindex: "0", "aria-label": answer.name, "aria-describedby": "quoting-keys" }, answer.paragraphs.map((p, n) => h("p", {}, p.tokens.map(([word, space, , , start], k) => {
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
    if (!wide.matches) show("questions", key);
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
    cards[before].check();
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
    const level = (score, label, body) => h("label", { class: "level" }, h("input", { type: "radio", name: `score-${key}`, checked: value.score === score, onchange: () => { value.score = score; draw(); changed(key); } }), h("b", {}, label), h("span", {}, body));
    const node = h("section", { class: "asked", "aria-labelledby": heading.id, onfocusin: () => choose(key), onclick: () => choose(key) }, heading, h("p", { class: "asks" }, item.question), about,
      h("fieldset", { "aria-describedby": about.id }, h("legend", { class: "unseen" }, item.name), levels(key).map(([score, body]) => level(score, String(score), body)), level(null, t("screening.na"), t("screening.na_help"))), evidence, problem);

    const write = (name, props) => h("textarea", { rows: 2, maxlength: LONGEST, value: value[name], oninput: (event) => { value[name] = event.target.value; if (name === "quote") Object.assign(value, { start: null, end: null, location: null }); changed(key); }, ...props });
    const place = h("p", { class: "actions" });
    const quoting = field(t(contextual.has(key) ? "screening.quote_optional" : "screening.quote"), write("quote", { onblur: () => check() }));
    const noting = field(t("screening.note"), write("note"));
    fill(evidence, quoting, place, noting);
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
      links();
    }
    /** What is missing is said when the question has been left, or when the person asks to finish. */
    function check() {
      links();
      const found = row.problems.find((p) => p.item === key)?.problem;
      const settled = !dirty && !saving;
      const open = asked || left.has(key);
      const short = found === "quote" && letters(value.quote) < LETTERS;
      const message = value.score === undefined && value.quote ? t("screening.needs_level") : open && found && (settled || found !== "missing") ? t(short ? "screening.quote_short" : `screening.problem_${found}`) : "";
      if (problem.textContent !== message) fill(problem, message);
      node.classList.toggle("incomplete", Boolean(message));
    }
    draw();
    return { node, draw, check, focus: () => heading.focus() };
  }
  questions.forEach((key, n) => { cards[key] = card(key, n); });

  const count = h("strong");
  const drawCount = () => fill(count, t("screening.answered", { n: num(questions.filter((key) => values[key].score !== undefined).length), total: num(questions.length) }));
  const rest = h("p", { class: "missing", role: "alert" });
  const finish = async () => {
    asked = true;
    if (!(await flush())) return;
    questions.forEach((key) => cards[key].check());
    if (row.status === "complete") { goTo(`#/screening/${row.id}`); return; }
    const open = [...new Set(row.problems.map((p) => p.item))];
    fill(rest, tn("screening.incomplete", open.length));
    show("questions", open[0]);
    cards[open[0]].focus();
  };

  // On a narrow screen, one after the other: each keeps its place.
  const places = { text: 0, questions: 0 };
  function show(name, key) {
    if (!wide.matches && layout.dataset.show !== name) {
      places[layout.dataset.show] = window.scrollY;
      layout.dataset.show = name;
      window.scrollTo(0, places[name]);
    }
    if (key) cards[key].node.scrollIntoView({ block: "start" });
  }
  const layout = h("div", { class: "sheet", data: { show: row.answered ? "questions" : "text" } },
    h("section", { class: "source-text", "aria-label": t("screening.text") }, h("div", { class: "sheet-bar" }, h("div", {}, target, hint), h("p", { class: "actions" }, quiet(t("screening.to_questions"), () => { show("questions"); cards[current].focus(); }, { class: "narrow-only" }), use)), scroller),
    h("section", { class: "questions", "aria-label": t("screening.questions") }, h("div", { class: "sheet-bar" }, h("p", {}, count, " ", state), h("p", { class: "actions" }, quiet(t("screening.to_text"), () => { show("text"); body.focus({ preventScroll: true }); }, { class: "narrow-only" }), quiet(t("screening.finish"), (event) => attempt(event.currentTarget, finish)))),
      questions.map((key) => cards[key].node), h("div", { class: "sheet-end" }, rest, button(t("screening.finish"), (event) => attempt(event.currentTarget, finish)))));

  const ask = async (control) => {
    if (!(await confirm({ title: t("screening.again"), body: t("screening.again_body", { name: row.rater }), action: t("screening.again_yes"), danger: false }))) return;
    await attempt(control, async () => { await flush(); await api(`/studio/screenings/${row.id}/run`, { method: "POST", body: { egress_acknowledged: true } }); again(); });
  };
  fill(host, head(row, h("p", { class: "lead" }, t("screening.instructions")), h("p", { class: "help", id: "quoting-keys" }, t("screening.keys")),
    row.error && h("div", { class: "notice problem" }, h("p", {}, row.error)),
    row.mode === "api" && h("div", { class: "notice" }, h("p", {}, row.status === "draft" && !row.error ? t("screening.unproved") : t("screening.of_model", { rater: row.rater })), row.status !== "complete" && h("p", { class: "actions" }, row.problems.length > 0 && row.answered > 0 && quiet(t("screening.go_missing"), () => { show("questions", row.problems[0].item); cards[row.problems[0].item].focus(); }), quiet(t("screening.again"), (event) => ask(event.currentTarget)))),
    row.mode === "host" && h("p", { class: "notice" }, t("screening.of_model", { rater: row.rater })),
    row.status !== "complete" && rows.some((other) => other.id !== row.id && other.revision_id === row.revision_id && other.answered) && h("p", { class: "notice" }, t("screening.others_hidden"))), layout);
  if (row.mode !== "person") questions.forEach((key) => { left.add(key); cards[key].check(); });
  drawCount();
  drawCurrent();
  mark();
  return () => {
    window.removeEventListener("beforeunload", guard);
    document.removeEventListener("selectionchange", onselect);
    flush().then((kept) => { if (!kept) toast(`${t("screening.unsaved")} ${row.document}`, { problem: true }); });
  };
}
