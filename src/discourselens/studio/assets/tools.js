/** The tools of the laboratory: their fields, what is sent and how the answer is shown. */

import { SERIES, barcode, bars, intervals, map, opposed, roc, spread, strips, survivalCurves, timeline, tree } from "./charts.js";
import { LANG, capital, code, codeKeys, copy, csv, dated, documentBy, fixed, h, lab, link, num, percent, pvalue, quiet, save, selection, signed, t, table, tn } from "./core.js";
import { showMarkers } from "./markers.js";
import { describeTable, rolesTable } from "./views.js";

export const GROUPS = ["words", "grammar", "compare", "statistics"];

const scoped = (context) => (context.only ? `&in=${context.only.join(",")}` : "");
const examples = (label, query, context) => link(label, `#/lab/concordance?query=${encodeURIComponent(query)}${scoped(context)}`);
/** The query that finds again what a row counted. */
const queryOf = (item, attribute) => (attribute === "lemma" ? `@${item}` : attribute === "lemma_pos" ? `@${item}` : item);
/** Passages where two words appear close together, in the order that finds more of them. */
function together(item, node, context) {
  if (!/^@?[\p{L}-]+$/u.test(node)) return item;
  const orders = [`${node} *{0,5} @${item}`, `@${item} *{0,5} ${node}`];
  const address = (query) => `#/lab/concordance?query=${encodeURIComponent(query)}${scoped(context)}`;
  return link(item, address(orders[0]), { onclick: async (event) => {
    if (event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    const totals = await Promise.all(orders.map((query) => lab("concordance", context.documents(), { query, limit: 1 }).then((r) => r.total, () => 0)));
    location.hash = address(totals[0] || totals[1] ? orders[totals[1] > totals[0] ? 1 : 0] : `@${item}`).slice(1);
  } });
}
const passage = (r, label = r.location) => link(label, `#/reading/${r.revision_id}?at=${r.start}-${r.end}`);
const nothing = (key = "lab.nothing") => h("p", { class: "none" }, t(key));
const summary = (...content) => h("p", { class: "summary" }, ...content);

const col = (key, value, extra = {}) => ({ label: t(`lab.col.${key}`), value, ...extra });
const amount = (key, value, digits = 0) => col(key, value, { number: true, show: (r) => num(value(r), digits, digits) });
/** As much of a date as is known, so that it can be sorted. */
const moment = (of) => col("date", (r) => of(r)?.filter(Boolean).map((n) => String(n).padStart(2, "0")).join("-") ?? null, { show: (r) => (of(r) ? dated(of(r)) : "—") });
/** The same rates by date. With fewer than three dates there is no course to see. */
function course(series, name) {
  const found = series.map(({ label, rates, texts, dates }) => ({ label, points: rates.map((value, i) => ({ value, name: texts[i], date: dates[i] })).filter((p) => p.date) })).filter((s) => s.points.length);
  return new Set(found.flatMap((s) => s.points.map((p) => p.date.join()))).size > 2 && timeline(found, { title: t("chart.timeline"), note: t("chart.timeline_note"), name, axis: t("lab.col.pmw") });
}

const attributes = () => ["lemma", "form", "lemma_pos"].map((key) => [key, t(`lab.attribute.${key}`)]);
const FILTERS = [
  { key: "attribute", kind: "select", default: "lemma", options: attributes, help: "attribute" },
  { key: "minimum", kind: "number", default: 3, min: 1, max: 1000 },
];
const CONTENT = { key: "content_only", kind: "check", default: true, help: "content_only" };
/** What the texts are compared with to find their keywords: the general use of the language, or other texts. */
const AGAINST = [{ key: "against", kind: "select", default: "general", options: () => ["general", "texts"].map((key) => [key, t(`lab.against.${key}`)]), help: "against", redraw: true }, { key: "reference", kind: "picks", others: true, default: [], when: (v) => v.against === "texts", help: "reference" }];
const compared = ({ against, reference }, context) => {
  if (against === "general") return {};
  const others = reference.filter((id) => !context.documents().includes(id));
  if (!others.length) throw new Error(t("lab.need_reference"));
  return { reference: others };
};
const word = (extra = {}) => ({ key: "query", kind: "query", default: "", ...extra });
const groupsOf = (values) => {
  const { names, of } = values.groups;
  const found = {};
  names.forEach((name, i) => { const members = Object.entries(of).filter(([id, at]) => at === i && documentBy(id)).map(([id]) => id); if (members.length) found[name.trim() || t("lab.group_n", { n: i + 1 })] = members; });
  return found;
};
const inside = (context, found) => { const ids = new Set(context.documents()); return Object.fromEntries(Object.entries(found).map(([name, members]) => [name, members.filter((id) => ids.has(id))]).filter(([, members]) => members.length)); };
/** The groups when there are two or more; without them, the chosen texts go together. */
const grouped = (values, context) => { const found = inside(context, groupsOf(values)); return Object.keys(found).length > 1 ? { groups: found } : {}; };
/** What a test with one value per text allows one to say: it holds, it does not, or with so few texts nothing could. */
const verdict = (tool, firm, least, values = {}) => t(`tool.${tool}.${firm ? "firm" : least < 0.05 ? "loose" : "cannot"}`, values);
const named = (rows) => {
  const kept = rows.filter((r) => r.query.trim());
  if (!kept.length) throw new Error(t("lab.need_query"));
  return Object.fromEntries(kept.map((r) => [r.label.trim() || r.query.trim(), r.query.trim()]));
};

/** Lines pasted from a spreadsheet: fields between tabs or semicolons, with or without a heading. */
function lines(source, width, convert) {
  const rows = source.split(/\r?\n/).map((line) => line.trim()).filter(Boolean).map((line) => line.split(/\s*[;\t]\s*/));
  const found = [];
  rows.forEach((cells, i) => {
    const row = cells.length >= width ? convert(cells) : null;
    if (row) found.push(row); else if (i > 0 || cells.length < width) throw new Error(t("lab.bad_line", { n: i + 1, line: cells.join("; ").slice(0, 60) }));
  });
  if (!found.length) throw new Error(t("lab.no_lines"));
  return found;
}
const decimal = (value) => { const n = Number(value.replace(",", ".")); return value !== "" && Number.isFinite(n) ? n : null; };
const yes = (value) => ({ 1: 1, "sí": 1, si: 1, yes: 1, 0: 0, no: 0 })[value.toLowerCase()] ?? null;

/** With curves, a model that cannot be fitted means that the groups never overlap in time. */
const APART = { separation: "lab.apart", collinear: "lab.apart" };

export const TOOLS = {
  // Words ----------------------------------------------------------------- //
  concordance: {
    group: "words", fields: [word(), { key: "sort", kind: "select", default: "text", options: () => ["text", "left", "right", "node"].map((key) => [key, t(`lab.sort.${key}`)]) }, { key: "context", kind: "number", default: 12, min: 1, max: 40 }, { key: "limit", kind: "select", default: 100, options: () => [50, 100, 300, 1000].map((n) => [n, num(n)]) }, { key: "sample", kind: "select", default: 0, options: () => [[0, t("lab.every_hit")], ...[50, 100, 200, 500].map((n) => [n, num(n)])], help: "sample" }],
    show(r, context) {
      if (!r.total) return nothing("lab.no_hits");
      const list = h("tbody");
      const add = (rows) => list.append(...rows.map((row) => h("tr", {}, h("td", { class: "left" }, h("bdi", {}, row.left)), h("td", { class: "node" }, passage(row, row.node)), h("td", { class: "right" }, h("bdi", {}, row.right)), h("td", { class: "place" }, r.texts > 1 && h("span", {}, row.document), " ", passage(row)))));
      add(r.rows);
      let shown = r.shown;
      const more = h("p", { class: "more" });
      const next = () => more.replaceChildren(...(shown < r.drawn ? [quiet(t("lab.more_hits", { n: num(Math.min(100, r.drawn - shown)) }), async (event) => {
        event.currentTarget.disabled = true;
        const answer = await lab("concordance", context.documents(), { ...context.values, limit: 100, offset: shown });
        shown += answer.shown;
        add(answer.rows);
        next();
      })] : []));
      next();
      return [summary(tn("lab.hits", r.total), ` (${t("lab.per_million", { n: num(r.pmw, 1) })}) `, t("lab.in_texts", { n: num(r.range), total: num(r.texts) }), r.drawn < r.total && ` ${t("lab.sampled", { n: num(r.drawn) })}`),
        h("table", { class: "kwic" }, h("caption", { class: "unseen" }, t("tool.concordance.name")), h("thead", { class: "unseen" }, h("tr", {}, ["left", "node", "right", "location"].map((key) => h("th", { scope: "col" }, t(`lab.col.${key}`))))), list), more,
        h("p", { class: "tools" }, quiet(t("table.csv"), async () => {
          const all = await lab("concordance", context.documents(), { ...context.values, limit: 1000 });
          const columns = ["document", "location", "left", "node", "right"].map((key) => ({ label: t(`lab.col.${key}`), value: (row) => row[key] }));
          save("concordance.csv", new Blob([csv(columns, all.rows)], { type: "text/csv;charset=utf-8" }));
        }))];
    },
  },
  frequency: {
    group: "words", auto: true, fields: [...FILTERS.map((f) => (f.key === "minimum" ? { ...f, default: 2 } : f)), { key: "contains", kind: "text", default: "", optional: true, help: "contains" }, CONTENT],
    build: (v) => ({ ...v, limit: 500 }),
    show(r, context) {
      if (!r.rows.length) return nothing();
      return [summary(tn("lab.types_found", r.total_types), " ", t("lab.of_words", { n: num(r.tokens) })),
        bars(r.rows.slice(0, 20).map((x) => ({ label: x.item, value: x.f, href: `#/lab/concordance?query=${encodeURIComponent(queryOf(x.item, r.attribute))}${scoped(context)}`, tips: [[num(x.pmw, 1), t("lab.col.pmw")]] })), { title: t("tool.frequency.chart"), note: t("tool.frequency.note"), name: "frequency" }),
        table({ caption: t("tool.frequency.table"), name: "frequency", rows: r.rows, columns: [col("item", (x) => x.item, { show: (x) => examples(x.item, queryOf(x.item, r.attribute), context) }), amount("f", (x) => x.f), amount("pmw", (x) => x.pmw, 1),
          r.part_unit === "texts" && amount("range", (x) => x.range), col("dp", (x) => x.dp, { number: true, show: (x) => num(x.dp, 2, 2) }), col(r.part_unit === "texts" ? "spread_texts" : "spread_tenths", (x) => x.parts.join(" "), { show: (x) => spread(x.parts, r.parts) })] })];
    },
  },
  ngrams: {
    group: "words", auto: true, fields: [{ key: "n", kind: "select", default: 3, options: () => [2, 3, 4, 5, 6].map((n) => [n, tn("lab.words_long", n)]) }, { key: "minimum", kind: "number", default: 3, min: 1, max: 1000 }, { key: "contains", kind: "text", default: "", optional: true, help: "contains" }],
    build: (v) => ({ ...v, limit: 500 }),
    show(r, context) {
      if (!r.rows.length) return nothing();
      return [summary(tn("lab.sequences_found", r.total_types)),
        bars(r.rows.slice(0, 18).map((x) => ({ label: x.item, value: x.f, href: `#/lab/concordance?query=${encodeURIComponent(x.item)}${scoped(context)}` })), { title: t("tool.ngrams.chart"), name: "sequences" }),
        table({ caption: t("tool.ngrams.table"), name: "sequences", rows: r.rows, columns: [col("sequence", (x) => x.item, { show: (x) => examples(x.item, x.item, context) }), amount("f", (x) => x.f), amount("pmw", (x) => x.pmw, 1), r.texts > 1 && amount("range", (x) => x.range)] })];
    },
  },
  collocations: {
    group: "words", fields: [word(), { key: "window", kind: "number", default: 5, min: 1, max: 15, help: "window" }, { key: "minimum", kind: "number", default: 3, min: 1, max: 1000 }, { key: "measure", kind: "select", default: "log_dice", options: () => ["log_dice", "mi", "mi3", "t_score", "log_likelihood", "delta_p"].map((key) => [key, t(`lab.measure.${key}`)]), help: "measure" }, { key: "content_only", kind: "check", default: true, help: "content_only" }],
    build: (v) => ({ ...v, limit: 200 }),
    show(r, context) {
      if (!r.node_frequency) return nothing("lab.no_hits");
      if (!r.rows.length) return nothing("lab.no_company");
      return [summary(tn("lab.node_hits", r.node_frequency)),
        opposed(r.rows.slice(0, 18).map((x) => ({ label: x.item, left: x.left, right: x.right, extra: num(x[r.measure], 2, 2) })), { title: t("tool.collocations.chart"), note: t("tool.collocations.note"), name: "collocations", names: [t("lab.before"), t("lab.after")], colors: [SERIES[4], SERIES[0]], extra: t(`lab.measure.${r.measure}`) }),
        table({ caption: t("tool.collocations.table"), name: "collocations", rows: r.rows, columns: [col("item", (x) => x.item, { show: (x) => together(x.item, r.query, context) }), amount("together", (x) => x.f), amount("before", (x) => x.left), amount("after", (x) => x.right), amount("total", (x) => x.total),
          ...[...new Set(["log_dice", "mi", "delta_p", r.measure])].map((key) => ({ label: t(`lab.measure.${key}`), value: (x) => x[key], number: true, show: (x) => num(x[key], key === "delta_p" ? 3 : 2, 2) }))] })];
    },
  },
  sketch: {
    group: "words", fields: [word(), { key: "minimum", kind: "number", default: 1, min: 1, max: 100 }],
    show(r, context) {
      if (!r.node_frequency) return nothing("lab.no_hits");
      const relations = Object.entries(r.relations).filter(([, items]) => items.length);
      return [summary(tn("lab.node_hits", r.node_frequency)), relations.length ? h("div", { class: "sketch" }, relations.map(([name, items]) => h("section", {}, h("h3", {}, t(`relation.${name}.name`)), h("p", { class: "help" }, t(`relation.${name}.means`)), h("ol", {}, items.map((x) => h("li", {}, x.item.includes(" ") ? x.item : together(x.item, r.query, context), h("b", {}, num(x.f)))))))) : nothing("lab.no_relations")];
    },
  },
  distribution: {
    group: "words", fields: [{ key: "queries", kind: "queries", default: [{ label: "", query: "" }, { label: "", query: "" }], help: "queries" }], build: (v) => ({ queries: named(v.queries) }),
    show: (r, context) => [barcode(r, { title: t("tool.distribution.chart"), note: t(r.texts.length > 1 ? "tool.distribution.note_many" : "tool.distribution.note_one"), name: "distribution" }),
      course(r.series.map((s) => ({ label: s.label, rates: s.pmw, texts: r.texts, dates: r.dates })), "distribution-by-date"),
      table({ caption: t("tool.distribution.totals"), name: "distribution-totals", rows: r.series, columns: [col("search", (s) => s.label, { show: (s) => examples(s.label, s.query, context) }), amount("f", (s) => s.total), r.texts.length > 1 && amount("range", (s) => s.range), col("dp", (s) => s.dp, { number: true, show: (s) => num(s.dp, 2, 2) })] }),
      r.texts.length > 1 && table({ caption: t("tool.distribution.table"), name: "distribution", rows: r.series.flatMap((s) => r.texts.map((text, i) => ({ s, text, i }))), columns: [col("search", ({ s }) => s.label, { show: ({ s }) => examples(s.label, s.query, context) }), col("document", (x) => x.text), r.dates.some(Boolean) && moment(({ i }) => r.dates[i]), amount("f", ({ s, i }) => s.counts[i]), amount("pmw", ({ s, i }) => s.pmw[i], 1)] })],
  },
  describe: { group: "words", auto: true, show: (r) => [describeTable(r), r.texts.some((x) => x.unknown_words) && table({ caption: t("describe.unknown"), name: "unlisted", rows: r.texts.filter((x) => x.unknown_words), columns: [col("document", (x) => x.document), amount("f", (x) => x.unknown_words), col("examples", (x) => x.unknown_examples.join(", "))] })] },

  // Grammar and actors ------------------------------------------------------ //
  grammar: {
    group: "grammar", auto: true,
    show(r) {
      const chart = (key, group, record, note) => Object.keys(record).length > 0 && bars(Object.entries(record).map(([name, n]) => ({ label: capital(group ? code(group, name) : personOf(name)), value: n })), { title: t(`grammar.${key}`), note, name: key });
      const layers = Object.entries(r.layers).flatMap(([layer, types]) => Object.entries(types).map(([type, n]) => ({ layer, type, n })));
      return [summary(t("grammar.summary", { words: num(r.words), sentences: num(r.sentences), clauses: num(r.clauses), negated: num(r.negated_clauses) })), !r.parsed && h("p", { class: "notice" }, t("reading.not_parsed")),
        h("div", { class: "tables" }, chart("voice", "voice", r.voice, t("grammar.voice_note", { n: num(r.clauses) })), chart("process", "process", r.process, t("grammar.process_note")), chart("person", null, r.person, t("grammar.person_note"))),
        table({ caption: t("grammar.layers"), name: "grammar", rows: layers, sort: [2, "descending"], columns: [col("layer", (x) => code("layers", x.layer), { show: (x) => link(code("layers", x.layer), `#/lab/marks?layer=${x.layer}`) }), col("type", (x) => capital(code("marks", x.type))), amount("f", (x) => x.n), amount("per_thousand", (x) => (1000 * x.n) / r.words, 2)] })];
    },
  },
  marks: {
    group: "grammar", auto: true, fields: [{ key: "layer", kind: "select", default: "agency", options: () => codeKeys("layers").map((key) => [key, code("layers", key)]) }], build: (v) => ({ ...v, limit: 500 }),
    show(r) {
      if (!r.total) return nothing();
      return [summary(tn("lab.marks_found", r.total), " ", t("lab.of_words", { n: num(r.tokens) }), " ", t(`layer.${r.layer}`)), r.rows.some((x) => x.candidate) && h("p", { class: "notice" }, t("lab.candidates")),
        bars(Object.entries(r.counts).map(([type, n]) => ({ label: capital(code("marks", type)), value: n })), { title: t("tool.marks.chart"), name: r.layer }),
        table({ caption: r.rows.length < r.total ? t("tool.marks.table_some", { shown: num(r.rows.length), total: num(r.total) }) : t("tool.marks.table"), name: r.layer, rows: r.rows, columns: [col("form", (x) => x.form), col("type", (x) => capital(code("marks", x.type))), col("sentence", (x) => x.sentence, { class: "sentence" }), col("location", (x) => `${x.document}, ${x.location}`, { show: (x) => passage(x) })] })];
    },
  },
  actors: {
    group: "grammar", auto: true, fields: [{ key: "queries", kind: "queries", default: [{ label: "", query: "" }], help: "actors", optional: true }],
    build(v) { const rows = v.queries.filter((q) => q.query.trim()); return { limit: 40, ...(rows.length ? { actors: Object.fromEntries(rows.map((q) => [q.label.trim() || q.query.trim(), [q.query.trim()]])) } : {}) }; },
    show(r, context) {
      const placed = r.rows.filter((x) => x.active + x.affected > 0).slice(0, 18);
      if (!r.rows.length) return nothing();
      const queries = Object.fromEntries(context.values.queries.filter((q) => q.query.trim()).map((q) => [q.label.trim() || q.query.trim(), [q.query.trim()]]));
      return [placed.length > 0 && opposed(placed.map((x) => ({ label: x.actor, left: x.affected, right: x.active, extra: percent(x.activation) })), { title: t("actors.grammar_chart"), note: t("actors.grammar_note"), name: "actors", names: [t("actors.affected"), t("actors.active")], colors: [SERIES[4], SERIES[2]], extra: t("actors.activation") }), rolesTable(r.rows, queries, context.only)];
    },
  },

  // Compare texts -------------------------------------------------------------- //
  keyness: {
    group: "compare", auto: true, fields: [...AGAINST, ...FILTERS.map((f) => (f.key === "attribute" ? { ...f, when: (v) => v.against === "texts" } : f)), CONTENT, { key: "spread", kind: "check", default: false, help: "spread" }, { key: "negative", kind: "check", default: false, when: (v) => v.against === "texts", help: "negative" }],
    build: ({ against, reference, attribute, negative, ...rest }, context) => ({ ...rest, ...compared({ against, reference }, context), ...(against === "texts" ? { attribute, negative } : {}), limit: 300 }),
    show(r, context) {
      if (!r.rows.length) return nothing();
      const general = r.mode === "general";
      const firm = r.rows.filter((x) => x.p_adjusted < 0.05).length;
      const item = col("item", (x) => x.item, { show: (x) => examples(x.item, queryOf(x.item, r.attribute), context) });
      const texts = (key, total, marked) => total > 1 && col(key, (x) => x[key], { number: true, show: (x) => `${num(x[key])} / ${num(total)}${x.few && marked(x) ? " *" : ""}` });
      const range = texts("range", r.texts, (x) => x.log_ratio > 0);
      return [summary(general ? t("tool.keyness.summary_general", { n: num(r.kept), words: num(r.tokens) }) : t("tool.keyness.summary", { n: num(r.kept), words: num(r.tokens), reference: num(r.tokens_ref) }), !general && r.text_test && ` ${verdict("keyness", firm, r.least, { n: num(firm), texts: num(r.texts), reference: num(r.texts_ref), candidates: num(r.candidates) })}`),
        general ? bars(r.rows.slice(0, 20).map((x) => ({ label: x.item, value: x.simple_maths, href: `#/lab/concordance?query=${encodeURIComponent(x.item)}${scoped(context)}`, tips: [[num(x.f), t("lab.col.f")]] })), { title: t("tool.keyness.chart"), note: t("tool.keyness.note_general"), name: "keywords", format: (v) => num(v, 1, 1) })
          : intervals(r.rows.slice(0, 20).map((x) => ({ label: x.item, value: x.log_ratio, low: x.low, high: x.high, href: `#/lab/concordance?query=${encodeURIComponent(queryOf(x.item, r.attribute))}` })), { title: t("tool.keyness.chart"), note: t("tool.keyness.note"), name: "keywords", axis: t("lab.col.log_ratio") }),
        table({ caption: t("tool.keyness.table"), name: "keywords", rows: r.rows, columns: general ? [item, amount("f", (x) => x.f), range, amount("pmw", (x) => x.pmw, 1), amount("pmw_general", (x) => x.pmw_ref, 1), col("log_ratio", (x) => x.log_ratio, { number: true, show: (x) => signed(x.log_ratio) }), col("simple_maths", (x) => x.simple_maths, { number: true, show: (x) => fixed(x.simple_maths) })]
          : [item, amount("f", (x) => x.f), range, amount("f_ref", (x) => x.f_ref), texts("range_ref", r.texts_ref, (x) => x.log_ratio < 0), col("log_ratio", (x) => x.log_ratio, { number: true, show: (x) => signed(x.log_ratio) }), col("interval", (x) => x.low, { number: true, show: (x) => `${fixed(x.low)}; ${fixed(x.high)}` }), amount("g2", (x) => x.g2, 1), amount("bic", (x) => x.bic, 1), amount("z", (x) => x.z, 2), r.text_test && col("p_adjusted", (x) => x.p_adjusted, { number: true, show: (x) => pvalue(x.p_adjusted) }), r.text_test && amount("cliff", (x) => x.cliff, 2)] }),
        r.rows.some((x) => x.few) && h("p", { class: "help measure" }, t("tool.keyness.star")),
        general && r.unlisted.length > 0 && h("p", { class: "help measure" }, t("tool.keyness.unlisted"), " ", r.unlisted.map((x) => `${x.item} (${num(x.f)})`).join(", "))];
    },
  },
  compare: {
    group: "compare", fields: [word(), { key: "groups", kind: "groups", default: { names: [], of: {} } }], build: (v, context) => ({ query: v.query, groups: inside(context, groupsOf(v)) }),
    show: (r, context) => [r.log_ratio !== undefined && summary(t("tool.compare.summary", { a: r.groups[0].group, b: r.groups[1].group, ratio: num(2 ** Math.abs(r.log_ratio), 1, 1), more: r.groups[r.log_ratio >= 0 ? 0 : 1].group }), r.text_test && ` ${verdict("compare", r.text_test.p < 0.05, r.text_test.least)}`),
      strips(r.groups, { title: t("tool.compare.chart"), note: t("tool.compare.note"), name: "groups", axis: t("lab.col.pmw") }),
      course(r.groups.map((g) => ({ label: g.group, rates: g.rates, texts: g.documents, dates: g.dates })), "groups-by-date"),
      table({ caption: t("tool.compare.table"), name: "groups", rows: r.groups, columns: [col("group", (x) => x.group), amount("texts", (x) => x.texts), amount("f", (x) => x.f), amount("words", (x) => x.tokens), amount("pmw", (x) => x.pmw, 1), amount("mean_rate", (x) => x.mean_rate, 1), col("interval", (x) => x.interval?.[0] ?? null, { number: true, show: (x) => (x.interval ? `${num(x.interval[0], 1)}; ${num(x.interval[1], 1)}` : "—") })] }),
      r.log_ratio !== undefined && results([[t("lab.col.log_ratio"), signed(r.log_ratio)], [t("lab.col.g2"), fixed(r.g2)], ...(r.text_test ? [[t("lab.col.p_texts"), pvalue(r.text_test.p)], [t("lab.col.p_permutation"), pvalue(r.text_test.permutation_p)], [t("lab.col.cliff"), signed(r.text_test.cliffs_delta)]] : [])]),
      !r.text_test && h("p", { class: "notice" }, t("tool.compare.few")),
      table({ caption: t("tool.compare.texts"), name: "texts", rows: r.groups.flatMap((g) => g.documents.map((document, i) => ({ document, group: g.group, date: g.dates[i], rate: g.rates[i] }))), columns: [col("document", (x) => x.document), col("group", (x) => x.group), r.groups.some((g) => g.dates.some(Boolean)) && moment((x) => x.date), amount("pmw", (x) => x.rate, 1)] }),
      h("p", {}, examples(t("lab.see_passages"), r.query, context))],
  },
  markers: {
    group: "compare", auto: true, fields: [{ key: "reference", kind: "picks", others: true, default: [], help: "usual" }, { key: "focus", kind: "text", default: "", optional: true, help: "focus" }, { key: "quotations", kind: "check", default: false, help: "quotations" }],
    build: ({ reference, focus, quotations }, context) => ({ reference: reference.filter((id) => !context.documents().includes(id)), focus: focus.split(",").map((name) => name.trim()).filter(Boolean), quotations }),
    show: showMarkers,
  },
  features: {
    group: "compare", auto: true, fields: [{ key: "groups", kind: "groups", default: { names: [], of: {} }, optional: true, help: "features_groups" }], build: grouped,
    show(r) {
      const names = r.features.map((name) => ({ name }));
      const feature = col("feature", ({ name }) => capital(code("marks", name)));
      const rates = (of) => { const top = Object.fromEntries(r.features.map((name) => [name, Math.max(...of.map((x) => x[name]), 0.0001)])); return of.map((x) => ({ value: ({ name }) => x[name], number: true, show: ({ name }) => meter(x[name], top[name]) })); };
      const several = r.rows.length > 1, test = r.text_test?.features;
      const firm = test && Object.values(test).filter((x) => x.p_adjusted < 0.05).length;
      return [!r.parsed && h("p", { class: "notice" }, t("reading.not_parsed")),
        r.groups.length === 2 && (test ? summary(verdict("features", firm, r.text_test.least, { n: num(firm), texts: num(r.groups[0].texts), reference: num(r.groups[1].texts), candidates: num(r.features.length) })) : h("p", { class: "notice" }, t("tool.features.few"))),
        r.groups.length > 1 && table({ caption: t("tool.features.by_group"), name: "features-by-group", limit: 30, rows: names, sort: [test ? 4 : 1, test ? "ascending" : "descending"], columns: [feature, ...rates(r.groups.map((g) => g.means)).map((column, i) => ({ ...column, label: r.groups[i].group })), test && col("cliff", ({ name }) => test[name].cliffs_delta, { number: true, show: ({ name }) => signed(test[name].cliffs_delta) }), test && col("p_adjusted", ({ name }) => test[name].p_adjusted, { number: true, show: ({ name }) => pvalue(test[name].p_adjusted) })] }),
        table({ caption: t("tool.features.table"), name: "features", limit: 30, rows: names, sort: [several ? r.rows.length + 1 : 1, "descending"], columns: [feature, ...rates(r.rows.map((x) => x.rates)).map((column, i) => ({ ...column, label: r.rows[i].document })),
          several && col("cramers_v", ({ name }) => r.differences[name].cramers_v, { number: true, show: ({ name }) => `${fixed(r.differences[name].cramers_v, 3)}${r.differences[name].valid ? "" : " *"}` })] }),
        several && h("p", { class: "help measure" }, t("tool.features.star"), " ", t("tool.features.described"))];
    },
  },
  stylometry: {
    group: "compare", auto: true, fields: [{ key: "words", kind: "number", default: 150, min: 20, max: 1000, help: "words" }],
    show: (r) => [r.short_texts.length > 0 && h("p", { class: "notice" }, t("tool.stylometry.short", { names: r.short_texts.join(", ") })), tree(r.texts, r.tree, { title: t("tool.stylometry.tree"), note: t("tool.stylometry.tree_note"), name: "style-tree" }),
      r.correspondence && r.correspondence.explained.length > 1 && map(r.texts, r.correspondence_words, r.correspondence, { title: t("tool.stylometry.map"), note: t("tool.stylometry.map_note"), name: "style-map" }),
      table({ caption: t("tool.stylometry.table"), name: "style", rows: r.distances, columns: [col("text_a", (x) => x.a), col("text_b", (x) => x.b), col("delta", (x) => x.delta, { number: true, show: (x) => fixed(x.delta, 3) })] })],
  },

  choose: {
    group: "compare", fields: [{ key: "lot", kind: "number", default: 5, min: 0, max: 200, help: "lot" }, { key: "by", kind: "select", default: "", options: () => [["", t("lab.undivided")], ...codeKeys("strata").map((key) => [key, capital(code("strata", key))])], help: "by" },
      { key: "typical", kind: "number", default: 3, min: 0, max: 200, help: "typical" }, { key: "odd", kind: "number", default: 2, min: 0, max: 200, help: "odd" }, ...AGAINST,
      { key: "high", kind: "number", default: 0, min: 0, max: 200, help: "high" }, { key: "low", kind: "number", default: 0, min: 0, max: 200 }, { key: "seed", kind: "number", default: 1, min: 0, max: 999999, help: "seed" }],
    build: ({ against, reference, ...rest }, context) => ({ ...rest, ...compared({ against, reference }, context), language: LANG }),
    show: (r) => [summary(t("tool.choose.summary", { n: num(r.rows.length), total: num(r.texts) })),
      r.short_texts.length > 0 && h("p", { class: "notice" }, t("tool.choose.short", { names: r.short_texts.join(", ") })), r.unscored > 0 && h("p", { class: "notice" }, tn("tool.choose.unscored", r.unscored)),
      table({ caption: t("tool.choose.table"), name: "chosen-texts", rows: r.rows, columns: [col("document", (x) => x.document, { show: (x) => link(x.document, `#/reading/${x.revision_id}`) }), col("reasons", (x) => x.reasons.map((key) => code("draws", key)).join(", ")),
        r.by && { label: capital(code("strata", r.by)), value: (x) => x.stratum || "—" }, r.keywords.length > 0 && amount("typicality", (x) => x.typicality, 1), r.rows.some((x) => x.score !== null) && col("score", (x) => x.score, { number: true, show: (x) => percent(x.score) })] }),
      h("p", { class: "actions" }, link(t("tool.choose.analyse"), "#/analysis/new", { class: "button quiet", onclick: () => selection.set(r.rows.map((x) => documentBy(x.revision_id).document_id)) })),
      h("section", { class: "howto" }, h("h2", {}, t("tool.choose.sentence")), h("p", { class: "measure" }, r.sentence), h("p", { class: "actions" }, quiet(t("app.copy"), () => copy(r.sentence)))),
      r.keywords.length > 0 && h("p", { class: "help measure" }, t("tool.choose.keywords"), " ", r.keywords.join(", "))],
  },

  // Statistics ------------------------------------------------------------------- //
  two_by_two: {
    group: "statistics", texts: false, fields: [{ key: "table", kind: "cells", default: { a: "", b: "", c: "", d: "" } }], build: (v) => v.table,
    show: (r) => [summary(t(r.low > 1 || r.high < 1 ? "tool.two_by_two.clear" : "tool.two_by_two.unclear", { with: percent(r.rate_with, 1), without: percent(r.rate_without, 1) })),
      intervals([{ label: t("lab.col.odds_ratio"), value: r.odds_ratio ?? r.estimate, low: r.low, high: r.high, p: r.fisher_p }], { title: t("tool.two_by_two.chart"), note: t("tool.two_by_two.note"), name: "odds-ratio", log: true, axis: t("lab.odds_axis") }),
      results([[t("lab.col.odds_ratio"), fixed(r.odds_ratio ?? r.estimate)], [t("lab.col.interval"), `${fixed(r.low)}; ${fixed(r.high)}`], [t("lab.col.fisher"), pvalue(r.fisher_p)], [t("lab.col.chi2"), fixed(r.chi2)], [t("lab.col.p"), pvalue(r.p)], [t("lab.col.difference"), `${signed(100 * r.difference, 1)} ${t("lab.points")}`]]), !r.valid && h("p", { class: "notice" }, t("lab.chi_invalid"))],
  },
  outcome: {
    group: "statistics", fields: [{ key: "positive", kind: "picks", default: [], help: "positive" }, { key: "features", kind: "queries", default: [{ label: "", query: "" }], help: "features" }, { key: "minimum_words", kind: "number", default: 100, min: 1, max: 10000, help: "minimum_words" }],
    build(v, context) { const positive = v.positive.filter((id) => context.documents().includes(id)); if (!positive.length) throw new Error(t("lab.need_positive")); return { positive, features: named(v.features), minimum_words: v.minimum_words }; },
    show(r, context) {
      const terms = r.joint ?? r.single;
      const row = (x) => ({ label: x.term, value: x.odds_ratio ?? NaN, low: x.low, high: x.high, p: x.p_adjusted, problem: x.problem && t("lab.cannot_estimate") });
      return [summary(t("tool.outcome.summary", { events: num(r.events), n: num(r.n) })), r.short_texts.length > 0 && h("p", { class: "notice" }, t("tool.outcome.short", { minimum: num(r.minimum_words), names: r.short_texts.join(", ") })), intervals(terms.map(row), { title: t(r.joint ? "tool.outcome.joint" : "tool.outcome.single"), note: t("tool.outcome.note"), name: "odds-ratios", log: true, axis: t("lab.odds_axis") }),
        table({ caption: t("tool.outcome.table"), name: "features", rows: r.single, columns: [col("feature", (x) => x.term, { show: (x) => examples(x.term, x.query, context) }), amount("mean_with", (x) => x.mean_with, 2), amount("mean_without", (x) => x.mean_without, 2), col("odds_ratio", (x) => x.odds_ratio ?? null, { number: true, show: (x) => `${num(x.odds_ratio, 2, 2)}${x.corrected ? " *" : ""}` }), col("interval", (x) => x.low ?? null, { number: true, show: (x) => (x.problem ? t("lab.cannot_estimate") : `${fixed(x.low)}; ${fixed(x.high)}`) }), col("p_adjusted", (x) => x.p_adjusted ?? null, { number: true, show: (x) => pvalue(x.p_adjusted) }), amount("auc", (x) => x.auc, 2)] }),
        r.single.some((x) => x.corrected) && h("p", { class: "help measure" }, t("tool.outcome.star")),
        table({ caption: t("tool.outcome.texts"), name: "outcome-texts", rows: r.rows, columns: [col("document", (x) => x.document), col("outcome", (x) => t(x.outcome ? "lab.yes" : "lab.no")), ...r.features.map((name, i) => ({ label: name, value: (x) => x.rates[i], number: true })), r.rows[0]?.probability !== undefined && col("probability", (x) => x.probability, { number: true, show: (x) => percent(x.probability) })] })];
    },
  },
  cutoff: {
    group: "statistics", texts: false, example: ["scores"], fields: [{ key: "scores", kind: "lines", default: "", help: "scores" }],
    build(v) { const rows = lines(v.scores, 2, ([score, outcome]) => (decimal(score) === null || yes(outcome) === null ? null : [decimal(score), yes(outcome)])); return { scores: rows.map((r) => r[0]), outcomes: rows.map((r) => r[1]) }; },
    show: (r) => cuts(r),
  },
  first_occurrence: {
    group: "statistics", warnings: APART, fields: [word(), { key: "axis", kind: "select", default: "words", options: () => ["words", "position"].map((key) => [key, t(`lab.axis.${key}`)]), help: "axis" }, { key: "groups", kind: "groups", default: { names: [], of: {} }, optional: true }],
    build: (v, context) => ({ query: v.query, axis: v.axis, ...grouped(v, context) }),
    show(r) {
      const place = (value) => (r.axis === "position" ? percent(value / 100) : num(value));
      const [n, events] = ["n", "events"].map((key) => r.groups.reduce((sum, g) => sum + g[key], 0));
      return [summary(t("tool.first_occurrence.summary", { events: num(events), n: num(n), share: percent(events / n) })),
        survivalCurves(r.groups, { title: t("tool.first_occurrence.chart"), note: t("tool.first_occurrence.note"), name: "first-occurrence", axis: t(`lab.axis.${r.axis}`), rising: true }),
        table({ caption: t("lab.groups_table"), name: "groups", rows: r.groups, columns: [col("group", (g) => g.group || t("chart.all_texts")), amount("texts", (g) => g.n), amount("events", (g) => g.events), col("share", (g) => g.share, { number: true, show: (g) => percent(g.share) }), col("never", (g) => g.never / g.n, { number: true, show: (g) => percent(g.never / g.n) }), col("half", (g) => g.half, { number: true, show: (g) => (g.half === null ? t("lab.not_reached") : place(g.half)) })] }),
        rates(r, t("tool.first_occurrence.rate")),
        table({ caption: t("tool.first_occurrence.table"), name: "first-occurrence", rows: r.rows, sort: [r.groups.length > 1 ? 2 : 1, "ascending"], columns: [col("document", (x) => x.document, { show: (x) => link(x.document, `#/reading/${x.revision_id}`) }), r.groups.length > 1 && col("group", (x) => x.group), amount("words_before", (x) => (x.event ? x.words : null)), col("position", (x) => (x.event ? x.position : null), { number: true, show: (x) => percent(x.event ? x.position / 100 : null) }), amount("words", (x) => x.length), col("event", (x) => t(x.event ? "lab.appears" : "lab.never")), col("location", (x) => x.location || "—")] })];
    },
  },
  survival: {
    group: "statistics", warnings: APART, texts: false, example: ["rows"], fields: [{ key: "rows", kind: "lines", default: "", help: "survival" }],
    build(v) { const rows = lines(v.rows, 2, ([time, event, group = ""]) => (decimal(time) === null || yes(event) === null ? null : [decimal(time), yes(event), group])); return { times: rows.map((r) => r[0]), events: rows.map((r) => r[1]), groups: rows.map((r) => r[2]) }; },
    show: (r) => times(r, t("lab.time"), t("tool.survival.chart"), t("tool.survival.note")),
  },
  agreement: {
    group: "statistics", texts: false, example: ["units"], fields: [{ key: "level", kind: "select", default: "nominal", options: () => ["nominal", "ordinal", "interval"].map((key) => [key, t(`lab.level.${key}`)]), help: "level" }, { key: "units", kind: "lines", default: "", help: "agreement" }],
    build(v) { const cell = (x) => (x === "" ? null : v.level === "nominal" ? x : decimal(x)); return { level: v.level, units: lines(v.units, 2, (cells) => (v.level !== "nominal" && cells.some((x) => x !== "" && decimal(x) === null) ? null : cells.map(cell))) }; },
    show(r) {
      const labels = [...new Set((r.confusion ?? []).flatMap((x) => [x.first, x.second]))].sort();
      const count = (a, b) => r.confusion.find((x) => x.first === a && x.second === b)?.n ?? 0;
      return [summary(t("tool.agreement.summary", { alpha: num(r.alpha, 2, 2), reading: code("agreement", r.reading), n: num(r.units) })), results([[t("lab.col.alpha"), num(r.alpha, 3, 3)], ...(r.kappa === undefined ? [] : [[t("lab.col.kappa"), num(r.kappa, 3, 3)], [t("lab.col.ac1"), num(r.ac1, 3, 3)], [t("lab.col.percent"), percent(r.percent, 1)]])]),
        labels.length > 0 && labels.length < 13 && h("div", { class: "table-scroll", tabindex: "0", role: "region", "aria-label": t("tool.agreement.table") }, h("table", { class: "confusion" }, h("caption", {}, t("tool.agreement.table")), h("thead", {}, h("tr", {}, h("td"), labels.map((x) => h("th", { scope: "col" }, x)))), h("tbody", {}, labels.map((a) => h("tr", {}, h("th", { scope: "row" }, a), labels.map((b) => h("td", { class: a === b ? "same" : null }, num(count(a, b))))))))),
        h("section", { class: "howto" }, h("h2", {}, t("lab.how_to_read")), h("p", { class: "measure" }, t("tool.agreement.reads")))];
    },
  },
};

/** Possible cut-offs of a score, with their curve and table. */
export const cuts = (r) => [summary(t("tool.cutoff.summary", { auc: num(r.auc, 2, 2), low: num(r.low, 2, 2), high: num(r.high, 2, 2) })), roc(r, { title: t("tool.cutoff.chart"), note: t("tool.cutoff.note"), name: "roc" }),
  table({ caption: t("tool.cutoff.table"), name: "cuts", rows: r.points, sort: [0, "descending"], columns: [amount("cut", (x) => x.cut, 3), col("sensitivity", (x) => x.sensitivity, { number: true, show: (x) => percent(x.sensitivity) }), col("specificity", (x) => x.specificity, { number: true, show: (x) => percent(x.specificity) }), col("ppv", (x) => x.ppv, { number: true, show: (x) => percent(x.ppv) }), col("npv", (x) => x.npv, { number: true, show: (x) => percent(x.npv) })] })];

const personOf = (key) => t(`person.${/^[123](sg|pl)$/.test(key) ? `p${key}` : "other"}`);
const results = (rows) => h("dl", { class: "figures" }, rows.map(([label, value]) => h("div", {}, h("dt", {}, label), h("dd", {}, value))));

function meter(value, top) {
  const bar = h("i");
  bar.style.width = `${(100 * value) / top}%`;
  return h("span", { class: "meter" }, num(value, 2, 2), h("span", { "aria-hidden": "true" }, bar));
}

/** Curves, figures of each group and the comparison between them. */
function times(r, axis, title, note) {
  const label = (g) => g.group || t("chart.all_texts");
  return [survivalCurves(r.groups, { title, note, name: "kaplan-meier", axis }),
    table({ caption: t("lab.groups_table"), name: "groups", rows: r.groups, columns: [col("group", label), amount("n", (g) => g.n), amount("events", (g) => g.events), amount("censored", (g) => g.censored), col("median", (g) => g.median, { number: true, show: (g) => (g.median === null ? t("lab.not_reached") : num(g.median)) })] }),
    rates(r)];
}

/** How fast it happens in each group, among the cases still running. */
function rates(r, note) {
  return [note && (r.log_rank || r.hazard) && h("p", { class: "help measure" }, note),
    r.log_rank && results([[t("lab.col.log_rank"), fixed(r.log_rank.statistic)], [t("lab.col.p"), pvalue(r.log_rank.p)]]),
    r.hazard && intervals(r.hazard.terms.map((x) => ({ label: x.term, value: x.hazard_ratio, low: x.low, high: x.high, p: x.p })), { title: t("lab.hazard"), note: t("lab.hazard_note", { reference: r.hazard.reference }), name: "hazard-ratio", log: true, axis: t("lab.hazard_axis") })];
}
