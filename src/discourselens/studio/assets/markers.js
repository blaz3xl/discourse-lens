/** Markers of a text, read like a laboratory report: the value, what is usual and the examples. */

import { hint } from "./charts.js";
import { capital, code, h, fill, link, num, percent, screening, select, t, table, tn, uid } from "./core.js";

const ENOUGH = 20; // comparison texts that the usual range needs, as in the server
const STEPS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1];
const known = (m) => m.status !== "few";
const share = (value) => percent(value, 1);
const usual = (range) => range && range.low !== null;

/** The scale of a marker: the same for every text, so that they can be compared. */
function reach(rows, range) {
  const most = Math.max(...rows.filter(known).map((m) => m.high), range?.high ?? 0, range?.median ?? 0);
  return STEPS.find((step) => step >= most) ?? 1;
}

/** One horizontal scale with the usual range, its median and whatever is placed on it. */
function strip(range, top, label, ...marks) {
  const at = (value) => `${100 * Math.min(1, value / top)}%`;
  const between = (kind, low, high) => h("i", { class: kind, style: { left: at(low), width: `${100 * (Math.min(1, high / top) - Math.min(1, low / top))}%` } });
  return h("div", { class: "strip" }, h("div", { class: "track", role: "img", "aria-label": label }, usual(range) && between("usual", range.low, range.high), range && h("i", { class: "median", style: { left: at(range.median) } }), marks.map((mark) => mark(at, between))),
    h("div", { class: "ends", "aria-hidden": "true" }, h("span", {}, percent(0)), h("span", {}, percent(top))));
}

const legend = ({ range, median, value }) => (range || median || value) && h("ul", { class: "legend" }, range && h("li", {}, h("i", { class: "sample-usual" }), t("tool.markers.range")), median && h("li", {}, h("i", { class: "sample-median" }), t("tool.markers.median")), value && h("li", {}, h("i", { class: "sample-value" }), t("tool.markers.value")));

export function showMarkers(r, context) {
  const keys = r.documents[0].markers.map((m) => m.marker);
  const of = (text, key) => text.markers.find((m) => m.marker === key);
  const tops = Object.fromEntries(keys.map((key) => [key, reach(r.documents.map((text) => of(text, key)), r.reference[key])]));
  const ranged = keys.some((key) => usual(r.reference[key]));
  const medians = Object.keys(r.reference).length > 0;
  const detail = h("div", { "aria-live": "polite" });
  const comparison = h("div");
  const many = r.documents.length > 1;
  let shown = r.documents[0];

  function draw() {
    if (many) fill(comparison, compare());
    const text = shown;
    fill(detail, h("h2", {}, link(text.document, `#/reading/${text.revision_id}`, { class: "title" })), h("p", { class: "help" }, t("tool.markers.words", { words: num(text.words), quoted: num(text.quoted) }), " ", text.quoted > 0 && t(context.values.quotations ? "tool.markers.left_in" : "tool.markers.left_out")),
      legend({ range: ranged, median: medians, value: true }), h("ul", { class: "markers" }, text.markers.map((m) => entry(text, m))));
  }

  function compare() {
    return h("section", { class: "comparison" }, h("h2", {}, t("tool.markers.compare")), h("p", { class: "help" }, t("tool.markers.compare_note")), legend({ range: ranged, median: medians }), h("ul", {}, keys.map((key) => {
      const placed = r.documents.filter((text) => known(of(text, key)));
      const missing = r.documents.length - placed.length;
      const values = placed.map((text) => `${text.document}: ${share(of(text, key).value)}`).join("; ");
      const dot = (text) => (at) => hint(h("i", { class: text === shown ? "dot on" : "dot", style: { left: at(of(text, key).value) } }), [[share(of(text, key).value), text.document], [`${num(of(text, key).cases)} / ${num(of(text, key).base)}`]]);
      return h("li", {}, h("p", {}, screening.markers[key].name, missing > 0 && h("small", {}, tn("tool.markers.unassessed", missing))),
        placed.length ? strip(r.reference[key], tops[key], `${screening.markers[key].name}. ${values}`, ...[...placed.filter((text) => text !== shown), ...placed.filter((text) => text === shown)].map(dot)) : h("p", { class: "help" }, t("tool.markers.cannot")));
    })));
  }

  function entry(text, m) {
    const words = screening.markers[m.marker];
    const range = r.reference[m.marker];
    const compared = known(m) && m.status !== "no_reference";
    return h("li", {}, h("div", { class: "marker-head" }, h("h3", {}, words.name), compared && h("p", {}, capital(code("marker_status", m.status)), m.percentile !== null && h("span", {}, ` (${t("tool.markers.percentile", { n: num(m.percentile) })})`))),
      known(m) ? [h("p", { class: "figure-line" }, t("tool.markers.figure", { count: counted(m), value: share(m.value), low: share(m.low), high: share(m.high) })),
        strip(range, tops[m.marker], `${words.name}: ${share(m.value)}`, (at, between) => between("span", m.low, m.high), (at) => h("i", { class: "dot on", style: { left: at(m.value) } })),
        range && h("p", { class: "help" }, usual(range) ? t("tool.markers.usual", { low: share(range.low), high: share(range.high), median: share(range.median) }) : t("tool.markers.usual_median", { median: share(range.median) }))]
        : h("p", { class: "unassessed" }, m.base ? t("tool.markers.few", { base: num(m.base), needed: num(r.min_cases) }) : t("tool.markers.few_none")),
      h("p", {}, words.reads), h("p", { class: "help" }, words.caution, " ", h("span", { class: "source" }, words.source)),
      h("p", { class: "help" }, h("b", {}, t("tool.markers.evidence")), " ", words.evidence),
      m.examples.length > 0 && h("details", {}, h("summary", {}, tn("tool.markers.examples", m.examples.length)), m.harm > 0 && h("p", { class: "help" }, t("tool.markers.examples_harm")), h("ul", { class: "mini" }, m.examples.map((x) => h("li", {}, marked(x), " ", link(x.location, `#/reading/${text.revision_id}?at=${x.start}-${x.end}`))))));
  }

  draw();
  const id = uid("text");
  const texts = r.reference_texts;
  return [h("p", { class: "summary" }, texts ? t(texts < ENOUGH ? "tool.markers.some" : "tool.markers.enough", { n: num(texts) }) : t("tool.markers.none")), comparison,
    many && h("div", { class: "field choose-text" }, h("label", { for: id }, t("tool.markers.choose")), select(r.documents.map((text, i) => [String(i), text.document]), "0", { id, onchange: (event) => { shown = r.documents[Number(event.target.value)]; draw(); } })),
    detail, everything(r, many)];
}

/** Cases out of occasions and, where the server counts them, how many name a harm. */
function counted(m) {
  const count = t("tool.markers.count", { cases: num(m.cases), base: num(m.base) });
  if (typeof m.harm !== "number" || !m.cases) return count;
  return `${count}, ${m.harm ? tn("tool.markers.harm", m.harm) : t("tool.markers.harm_none")}`;
}

function marked({ sentence, form }) {
  const at = sentence.indexOf(form);
  return at < 0 ? sentence : [sentence.slice(0, at), h("b", {}, form), sentence.slice(at + form.length)];
}

function everything(r, many) {
  const cannot = t("tool.markers.cannot");
  const number = (label, value, show) => ({ label: t(`lab.col.${label}`), number: true, value, show });
  return table({ caption: t("tool.markers.table"), name: "markers", rows: r.documents.flatMap((text) => text.markers.map((m) => ({ ...m, document: text.document }))), columns: [
    { label: t("lab.col.marker"), value: (m) => screening.markers[m.marker].name }, many && { label: t("lab.col.document"), value: (m) => m.document },
    number("cases", (m) => m.cases, (m) => num(m.cases)), number("base", (m) => m.base, (m) => num(m.base)), number("harm", (m) => m.harm ?? null, (m) => (typeof m.harm === "number" ? num(m.harm) : "")),
    number("share", (m) => (known(m) ? m.value : null), (m) => (known(m) ? share(m.value) : cannot)),
    number("interval", (m) => (known(m) ? m.low : null), (m) => (known(m) ? `${share(m.low)}; ${share(m.high)}` : "")),
    { label: t("lab.col.state"), value: (m) => code("marker_status", m.status) }, number("percentile", (m) => m.percentile, (m) => (m.percentile === null ? "" : num(m.percentile)))] });
}
