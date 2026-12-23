/** Annotated reading: the text well set, with layers of marks that can be switched on. */

import { SERIES } from "./charts.js";
import { api, capital, code, documentBy, details, fill, h, lab, link, loading, num, t, tn, uid } from "./core.js";
import { closePanel, openPanel } from "./evidence.js";

/** Each layer keeps its colour. Lines tell them apart too: firm marks are solid, candidates dashed. */
const LAYERS = ["agency", "actors", "person", "modality", "presupposition", "polarity", "evidentiality", "intensification", "mitigation", "evaluation", "connectives", "disclaimer", "metaphor", "topos"];
const CANDIDATES = new Set(["evaluation", "metaphor", "topos", "disclaimer", "mitigation"]);
const color = (layer) => SERIES[LAYERS.indexOf(layer) % SERIES.length];
const stripe = (layer, candidate) => (candidate ? `repeating-linear-gradient(90deg, ${color(layer)} 0 4px, transparent 4px 7px)` : `linear-gradient(${color(layer)}, ${color(layer)})`);
let on = new Set(["agency", "modality", "presupposition"]);

export async function reading(host, id, query) {
  const answer = await loading(host, t("reading.loading"), () => api(`/studio/documents/${encodeURIComponent(id)}/reading`), () => window.dispatchEvent(new Event("hashchange")));
  if (!answer) return null;
  const known = documentBy(id) ?? documentBy(answer.revision_id);
  const tokens = answer.paragraphs.flatMap((p) => p.tokens);
  const nodes = [];
  const marks = answer.marks.map(([first, last, layer, type, strength]) => ({ first, last, layer, type, candidate: strength === "candidate" || CANDIDATES.has(layer) }));
  const at = new Map();
  for (const mark of marks) for (let i = mark.first; i < mark.last; i += 1) at.set(i, [...(at.get(i) ?? []), mark]);

  let index = 0, page = null;
  const text = h("article", { class: "annotated", lang: answer.language, tabindex: "0", "aria-label": t("reading.text"), "aria-describedby": "reading-keys" }, answer.paragraphs.map((p) => {
    const block = h("p", {});
    if (p.page !== null && p.page !== page) { page = p.page; block.append(h("span", { class: "folio" }, /\D/.test(String(page)) ? page : t("reading.page", { n: page }))); }
    for (const [word, space, lemma] of p.tokens) {
      if (space) block.append(" ");
      const i = index;
      index += 1;
      if (lemma || at.has(i)) { const node = h("span", { data: { i } }, word); nodes[i] = node; block.append(node); } else block.append(word);
    }
    return block;
  }));

  // Marks: up to three lines under a word, one per layer that is on.
  function paint() {
    for (const [i, found] of at) {
      const seen = new Map();
      for (const mark of found) if (on.has(mark.layer) && !seen.has(mark.layer)) seen.set(mark.layer, mark);
      const lines = [...seen.values()].slice(0, 3);
      const node = nodes[i];
      if (!node) continue;
      node.classList.toggle("marked", lines.length > 0);
      node.style.backgroundImage = lines.map((m) => stripe(m.layer, m.candidate)).join(",");
      node.style.backgroundSize = lines.map(() => "100% 2px").join(",");
      node.style.backgroundPosition = lines.map((_, n) => `0 calc(100% - ${n * 3.5}px)`).join(",");
    }
  }

  // Legend: what each layer looks for, how many, and a way to go through them.
  const totals = new Map();
  for (const m of marks) { const types = totals.get(m.layer) ?? new Map(); types.set(m.type, [...(types.get(m.type) ?? []), m]); totals.set(m.layer, types); }
  const visited = new Map();
  function follow(layer, type) {
    const list = totals.get(layer).get(type);
    const next = ((visited.get(type + layer) ?? -1) + 1) % list.length;
    visited.set(type + layer, next);
    go(list[next].first, { quietly: true });
    fill(where, t("reading.at", { type: capital(code("marks", type)), n: num(next + 1), total: num(list.length) }));
  }
  const where = h("p", { class: "help", role: "status" });
  const legend = h("div", { class: "layers" }, LAYERS.filter((layer) => totals.has(layer)).map((layer) => {
    const types = [...totals.get(layer)].sort((a, b) => b[1].length - a[1].length);
    const sample = h("i", { class: "sample", "aria-hidden": "true" });
    sample.style.backgroundImage = stripe(layer, CANDIDATES.has(layer));
    const list = h("ul", { hidden: !on.has(layer) }, types.map(([type, found]) => h("li", {}, h("button", { type: "button", class: "jump", onclick: () => follow(layer, type), "aria-label": t("reading.next_mark", { type: code("marks", type), n: found.length }) }, capital(code("marks", type)), h("b", {}, num(found.length))))));
    return h("div", {}, h("label", { class: "check" }, h("input", { type: "checkbox", checked: on.has(layer), onchange: (event) => { on = new Set(on); on[event.target.checked ? "add" : "delete"](layer); list.hidden = !event.target.checked; paint(); } }), h("span", {}, code("layers", layer), sample, h("small", {}, t(`layer.${layer}`)))), list);
  }));
  const legendId = uid("legend");
  const guide = h("details", { class: "guide", open: matchMedia("(min-width: 1180px)").matches }, h("summary", { id: legendId }, t("reading.layers")), h("p", { class: "help" }, t("reading.firm"), h("i", { class: "sample firm", "aria-hidden": "true" })), h("p", { class: "help" }, t("reading.candidate"), h("i", { class: "sample candidate", "aria-hidden": "true" })), where, legend);

  // A word: its lemma, category, marks and closest examples.
  let cursor = null;
  function go(i, { quietly = false } = {}) {
    nodes[cursor]?.classList.remove("cursor");
    cursor = i;
    nodes[i]?.classList.add("cursor");
    nodes[i]?.scrollIntoView({ block: quietly ? "center" : "nearest" });
  }
  function inspect(i, focus) {
    const [word, , lemma, pos] = tokens[i];
    const examples = h("div");
    const target = /^[\p{L}-]+$/u.test(lemma) ? `@${lemma.toLocaleLowerCase()}` : word;
    openPanel({ title: word, from: text, focus, onclose: () => { nodes[i]?.classList.remove("open"); }, content: [
      h("dl", { class: "coding" }, lemma && h("div", {}, h("dt", {}, t("reading.lemma")), h("dd", {}, lemma)), pos && h("div", {}, h("dt", {}, t("reading.category")), h("dd", {}, t(`pos.${pos}`)))),
      at.has(i) && h("section", {}, h("h3", {}, t("reading.marks")), h("ul", { class: "plain" }, at.get(i).map((m) => h("li", {}, h("p", {}, h("strong", {}, capital(code("marks", m.type))), ` · ${code("layers", m.layer)}`), h("p", { class: "help" }, t(m.candidate ? "reading.is_candidate" : "reading.is_firm")))))),
      lemma && h("section", {}, h("h3", {}, t("reading.examples")), examples)] });
    nodes[i]?.classList.add("open");
    if (!lemma) return;
    loading(examples, t("lab.working"), () => lab("concordance", [answer.revision_id], { query: target, context: 6, limit: 8 })).then((found) => {
      if (!found) return;
      fill(examples, h("p", { class: "help" }, tn("reading.occurrences", found.total)), h("ul", { class: "mini" }, found.rows.map((r) => h("li", {}, h("a", { href: `#/reading/${id}?at=${r.start}-${r.end}`, onclick: (event) => { event.preventDefault(); jump(r.start, r.end); } }, r.left, " ", h("b", {}, r.node), " ", r.right), " ", h("small", {}, r.location)))),
        h("p", {}, link(t("reading.all"), `#/lab/concordance?query=${encodeURIComponent(target)}&in=${answer.revision_id}`)));
    });
  }
  text.addEventListener("click", (event) => {
    const node = event.target.closest("[data-i]");
    if (!node || String(getSelection())) return;
    go(Number(node.dataset.i));
    inspect(Number(node.dataset.i), matchMedia("(max-width: 719px)").matches);
  });
  text.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (step) {
      event.preventDefault();
      let next = cursor === null ? (step > 0 ? 0 : tokens.length - 1) : cursor + step;
      while (next >= 0 && next < tokens.length && !nodes[next]) next += step;
      if (nodes[next]) go(next);
    } else if (event.key === "Enter" && cursor !== null) { event.preventDefault(); inspect(cursor, true); }
  });

  /** Goes to a passage given by its offsets in the document. */
  function jump(start, end) {
    text.querySelectorAll(".target").forEach((node) => node.classList.remove("target"));
    let first = null;
    tokens.forEach(([, , , , offset], i) => { if (offset >= start && offset < end && nodes[i]) { nodes[i].classList.add("target"); first ??= nodes[i]; } });
    first?.scrollIntoView({ block: "center" });
    if (first) { cursor = Number(first.dataset.i); }
  }

  fill(host, h("header", { class: "page-head" }, h("h1", {}, answer.name), h("p", { class: "lead" }, [known && details(known), code("languages", answer.language), tn("texts.words", tokens.filter(([, , lemma]) => lemma).length)].filter(Boolean).join(" · ")),
    h("p", { class: "help", id: "reading-keys" }, t("reading.help")), !answer.parsed && h("p", { class: "notice" }, t("reading.not_parsed"))),
  h("div", { class: "with-side" }, text, h("aside", { class: "beside", "aria-labelledby": legendId }, h("div", {}, guide))));
  paint();
  const place = /^(\d+)-(\d+)$/.exec(query.get("at") ?? "");
  if (place) requestAnimationFrame(() => jump(Number(place[1]), Number(place[2])));
  return () => closePanel({ silent: true });
}
