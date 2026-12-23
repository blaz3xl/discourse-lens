/** Views of a finished analysis: findings, ideology, actors, silences, figures and method. */

import { SERIES, bars, opposed } from "./charts.js";
import { SECTIONS, capital, code, documentBy, fill, fixed, h, link, num, percent, pvalue, reading, signed, t, table, tn } from "./core.js";
import { cites } from "./evidence.js";

export const pending = (context, what) => h("div", { class: "empty" }, h("h2", {}, t(`pending.${what}`)), h("p", {}, t(context.propositions.size ? "pending.meanwhile" : "pending.nothing")),
  context.propositions.size > 0 && h("p", { class: "actions" }, link(t("pending.propositions"), `#/analysis/${context.id}/propositions`, { class: "button quiet" }), link(t("pending.data"), `#/analysis/${context.id}/data`, { class: "button quiet" })));

/** The column beside a reading: what it contains, or how to use the references. */
export const beside = (title, items, ...rest) => h("aside", { class: "beside", "aria-label": title }, h("div", {}, items.length > 0 && [h("h2", {}, title), h("ol", {}, items.map(([label, target]) =>
  h("li", {}, h("button", { type: "button", class: "jump", onclick: () => { target.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" }); target.querySelector("h2, h3")?.focus({ preventScroll: true }); } }, label))))], rest));

/** The analyst sometimes names a passage by its code: it becomes a reference like the others. */
export function linkCodes(context, root) {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, { acceptNode: (node) => (/\bP\d+\.\d+/.test(node.data) && !node.parentElement.closest("a, button, code, svg") ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT) });
  const found = [];
  while (walker.nextNode()) found.push(walker.currentNode);
  for (const node of found) {
    node.replaceWith(...node.data.split(/\b(P\d+\.\d+)\b/).map((part, i) => (i % 2 && context.propositions.has(part) ? cites(context, [part], { bare: true }) : part)));
  }
}

/** Fields written apart, read as one paragraph. */
const joined = (...pieces) => pieces.filter(Boolean).map((piece) => capital(piece) + (/[.!?…]$/.test(piece) ? "" : ".")).join(" ");
const heading = (title, help) => [h("h2", { tabindex: "-1" }, title), help && h("p", { class: "measure help" }, help)];
const facts = (rows) => { const kept = rows.filter(([, ...content]) => content.flat().some(Boolean)); return kept.length > 0 && h("dl", { class: "facts" }, kept.map(([label, ...content]) => h("div", {}, h("dt", {}, label), h("dd", {}, content)))); };
const search = (query, documents) => `#/lab/concordance?query=${encodeURIComponent(query)}${documents ? `&in=${documents.join(",")}` : ""}`;
/** The items that survived the critical examination; before it, everything proposed. */
const examined = (context, kind, proposed) => (context.results.challenge ? context.results.approved.filter((item) => item.kind === kind) : proposed);
/** The wording that the examination corrected, or the original one. */
const said = (item, ...otherwise) => (item.verdict === "revise" ? item.statement : otherwise);
const basis = (fact) => code("basis", fact.basis) + (fact.evidence ? `: ${fact.evidence}` : "");
const provisional = (context) => !context.results.challenge && h("p", { class: "notice" }, t("study.provisional"));

// Findings --------------------------------------------------------------------- //

export function findings(host, context) {
  const { findings: found } = context.results;
  if (!found) { fill(host, pending(context, "findings")); return; }
  const places = [];
  const articles = examined(context, "finding", found.findings).map((f) => {
    const step = (name, ...said) => said.some(Boolean) && h("p", {}, h("strong", {}, `${t(`finding.${name}`)}. `), joined(...said));
    const node = h("article", { class: "finding" }, h("h2", { tabindex: "-1" }, f.title), h("p", { class: "help" }, capital(code("levels", f.level))), h("p", { class: "claim" }, f.statement ?? f.claim, " ", cites(context, f.evidence)),
      step("form", f.form, f.relation), step("model", f.model), step("society", f.society), step("function", f.function),
      facts([[t("finding.alternative"), f.alternative], [t("finding.knowledge"), f.knowledge?.map((k) => h("div", {}, k.content, h("small", {}, capital([code("knowledge", k.status), k.who, basis(k)].filter(Boolean).join("; ")))))],
        [t("finding.comparison"), f.comparison], [t("finding.rival"), f.rival], [t("finding.objection"), f.verdict && f.objection],
        [t("finding.counter"), f.counterevidence?.length ? cites(context, f.counterevidence) : t("finding.no_counter")]]));
    places.push([f.title, node]);
    return node;
  });
  fill(host, provisional(context), h("div", { class: "with-side" }, h("div", { class: "column" }, h("p", { class: "measure help" }, t("finding.help")), articles), beside(t("study.tab.findings"), places)));
}

// Ideology ---------------------------------------------------------------------- //

export function ideology(host, context) {
  const model = context.results.ideology;
  if (!model) { fill(host, pending(context, "ideology")); return; }
  const [ideologies, links, attitudes, square, reasons] = [["ideology", "ideologies"], ["link", "configuration"], ["attitude", "attitudes"], ["move", "square"], ["argument", "arguments"]].map(([kind, key]) => examined(context, kind, model[key]));
  const places = [];
  const part = (title, help, ...content) => { const node = h("section", { class: "part" }, heading(title, help), content); places.push([title, node]); return node; };
  const totals = context.results.tables?.coding.square ?? {};
  const move = (key) => [h("p", { class: "corner" }, capital(code("square", key))), h("p", { class: "tally" }, tn("ideology.propositions", totals[key] ?? 0)), square.filter((c) => c.cell === key).map((c) => h("div", {}, h("p", {}, said(c, c.content), " ", cites(context, c.evidence, { limit: 4 })), c.means && h("p", { class: "help" }, `${t("ideology.means")} ${c.means}`)))];
  const cell = ([usual, other]) => h("td", {}, move(usual), (totals[other] || square.some((c) => c.cell === other)) && move(other));
  const { power } = context.results.context ?? {};
  const orientation = (x) => x.orientation && x.orientation !== "unclear" && code("orientations", x.orientation);

  fill(host, provisional(context), h("div", { class: "with-side" }, h("div", { class: "column" },
    power && h("p", { class: "measure" }, h("strong", {}, `${t("context.orientation")}. `), joined(code("orientations", power.orientation), power.why, power.provisional && t("context.provisional"))),
    attitudes.length > 0 && part(t("ideology.attitudes"), t("ideology.attitudes_help"), h("dl", { class: "facts" }, attitudes.map((a) => h("div", {}, h("dt", {}, a.issue), h("dd", {}, said(a, a.content), " ", cites(context, a.evidence, { limit: 4 }), orientation(a) && h("small", {}, capital(orientation(a)))))))),
    part(t("ideology.ideologies"), t("ideology.ideologies_help"), ideologies.length === 0 && h("p", {}, joined(t("ideology.none"), model.no_ideology)), ideologies.map((i) => h("article", { class: "ideology" }, h("h3", {}, i.name, " ", h("span", { class: `strength ${i.strength}` }, code("strengths", i.strength))),
      i.definition && h("p", {}, i.definition), i.verdict === "revise" && i.statement ? h("p", {}, i.statement, " ", cites(context, i.evidence)) : [h("ul", {}, i.beliefs.map((b) => h("li", {}, b))), h("p", {}, cites(context, i.evidence))],
      facts([[t("ideology.group"), i.group], [t("ideology.from_attitudes"), i.attitudes?.join("; ")], [t("ideology.outside"), i.group && (i.outside ? [i.outside.value, h("small", {}, capital(basis(i.outside)))] : t("ideology.only_text"))],
        [t("finding.rival"), i.rival], [t("finding.objection"), i.verdict && i.objection], [t("finding.counter"), i.counterevidence?.length > 0 && cites(context, i.counterevidence)]])))),
    links.length > 0 && part(t("ideology.configuration"), t("ideology.configuration_help"), h("ul", { class: "relations" }, links.map((x) => h("li", {}, h("p", { class: "relation" }, h("strong", {}, x.source), h("span", { class: x.relation }, code("relations", x.relation)), h("strong", {}, x.target)), h("p", {}, said(x, x.how), " ", cites(context, x.evidence)))))),
    part(t("ideology.square"), t("ideology.square_help"), h("table", { class: "square" }, h("caption", { class: "unseen" }, t("ideology.square")),
      h("thead", {}, h("tr", {}, h("td"), h("th", { scope: "col" }, code("sides", "us")), h("th", { scope: "col" }, code("sides", "them")))),
      h("tbody", {}, h("tr", {}, h("th", { scope: "row" }, t("ideology.emphasise")), [["us_good", "us_bad"], ["them_bad", "them_good"]].map(cell)),
        h("tr", {}, h("th", { scope: "row" }, t("ideology.mitigate")), [["us_bad_mitigated", "us_good_mitigated"], ["them_good_mitigated", "them_bad_mitigated"]].map(cell))))),
    part(t("ideology.schema"), t("ideology.schema_help"), h("dl", { class: "facts" }, model.schema.map((s) => h("div", {}, h("dt", {}, capital(code("categories", s.category))), h("dd", {}, s.content, " ", cites(context, s.evidence, { limit: 4 })))))),
    reasons.length > 0 && part(t("ideology.arguments"), t("ideology.arguments_help"), reasons.map((a) => h("article", { class: "argument" }, h("h3", {}, said(a, a.claim)), h("p", {}, cites(context, a.evidence)),
      facts([[t("argument.circumstances"), a.circumstances], [t("argument.goal"), a.goal], [t("argument.value"), a.value], [t("argument.means"), a.means], [t("argument.warrant"), a.warrant], [t("argument.topos"), a.topos && capital(code("topoi", a.topos))], [t("argument.weak"), a.weak_point], [t("context.orientation"), orientation(a) && capital(orientation(a))], [t("finding.objection"), a.verdict && a.objection]])))),
    model.not_ideologies.length > 0 && part(t("ideology.not"), t("ideology.not_help"), h("dl", { class: "facts" }, model.not_ideologies.map((n) => h("div", {}, h("dt", {}, n.name), h("dd", {}, n.status, " ", cites(context, n.evidence))))))),
  beside(t("study.contents"), places)));
}

// Actors -------------------------------------------------------------------------- //

export function actors(host, context) {
  const tables = context.results.tables;
  if (!tables?.coding.actors.length) { fill(host, pending(context, "actors")); return; }
  const { coding, language } = tables;
  const shown = coding.actors.slice(0, 14);
  const polar = coding.polarization;
  const contrast = coding.device_contrast;
  const roles = language.actor_roles;
  fill(host, h("div", { class: "column broad" },
    h("section", { class: "part" }, heading(t("actors.evaluation"), t("actors.evaluation_help")),
      polar && h("p", { class: "measure" }, t("actors.polarization", { us: signed(polar.us), them: signed(polar.them), gap: fixed(Math.abs(polar.gap)), n_us: num(polar.n_us), n_them: num(polar.n_them) })),
      opposed(shown.map((a) => ({ label: a.actor, left: a.negative, right: a.positive, extra: signed(a.mean) })), { title: t("actors.evaluation_chart"), note: t("actors.evaluation_note", { n: num(coding.own_voice) }), name: "actors", names: [t("actors.negative"), t("actors.positive")], colors: [SERIES[1], SERIES[0]], extra: t("actors.mean") }),
      table({ caption: t("actors.table"), name: "actors", limit: 20, rows: coding.actors, sort: [2, "descending"], columns: [
        { label: t("actors.actor"), value: (r) => r.actor }, { label: t("actors.side"), value: (r) => code("sides", r.side) }, { label: t("actors.propositions"), value: (r) => r.propositions, number: true, show: (r) => num(r.propositions) },
        { label: t("actors.mean"), value: (r) => r.mean, number: true, show: (r) => signed(r.mean) }, { label: t("actors.positive"), value: (r) => r.positive, number: true }, { label: t("actors.neutral"), value: (r) => r.neutral, number: true }, { label: t("actors.negative"), value: (r) => r.negative, number: true },
        { label: t("actors.roles"), value: (r) => Object.entries(r.roles).slice(0, 3).map(([k, v]) => `${code("roles", k)} ${v}`).join(", ") }, { label: t("actors.passages"), value: (r) => r.ids.join(" "), show: (r) => cites(context, r.ids, { limit: 3 }) }] })),
    roles.length > 0 && h("section", { class: "part" }, heading(t("actors.grammar"), t("actors.grammar_help")),
      opposed(roles.filter((r) => r.active + r.affected > 0).slice(0, 14).map((r) => ({ label: r.actor, left: r.affected, right: r.active, extra: r.activation === null ? "—" : percent(r.activation) })), { title: t("actors.grammar_chart"), note: t("actors.grammar_note"), name: "roles", names: [t("actors.affected"), t("actors.active")], colors: [SERIES[4], SERIES[2]], extra: t("actors.activation") }),
      rolesTable(roles, language.queries, context.results.study.revision_ids)),
    contrast && h("section", { class: "part" }, heading(t("actors.contrast"), t("actors.contrast_help")),
      opposed(contrast.devices.map((d, i) => ({ label: code("devices", d), left: contrast.table[i][0], right: contrast.table[i][1] })), { title: t("actors.contrast_chart"), name: "devices", names: [code("sides", "us"), code("sides", "them")], colors: [SERIES[2], SERIES[3]] }),
      h("p", { class: "measure help" }, t("actors.contrast_test", { chi2: fixed(contrast.chi2), df: contrast.df, p: pvalue(contrast.p), v: fixed(contrast.cramers_v) }), !contrast.valid && ` ${t("lab.chi_invalid")}`), reading(["chi2"], "h3"))));
}

/** Grammatical roles by actor, with the verbs and adjectives around each one. */
export const rolesTable = (rows, queries, documents) => table({ caption: t("actors.grammar_table"), name: "actor-roles", limit: 20, rows, sort: [1, "descending"], columns: [
  { label: t("actors.actor"), value: (r) => r.actor, show: (r) => link(r.actor, search(queries?.[r.actor]?.[0] ?? (/^[\p{L}-]+$/u.test(r.actor) ? `@${r.actor.toLocaleLowerCase()}|${r.actor}` : r.actor), documents)) }, { label: t("actors.mentions"), value: (r) => r.mentions, number: true },
  { label: t("actors.active"), value: (r) => r.active, number: true }, { label: t("actors.affected"), value: (r) => r.affected, number: true }, { label: t("actors.activation"), value: (r) => r.activation, number: true, show: (r) => percent(r.activation) },
  { label: t("actors.verbs"), value: (r) => r.verbs.slice(0, 6).map(([v, n]) => `${v} ${n}`).join(", ") }, { label: t("actors.modifiers"), value: (r) => r.modifiers.slice(0, 5).map(([v, n]) => `${v} ${n}`).join(", ") }] });

// Silences -------------------------------------------------------------------------- //

export function silences(host, context) {
  const model = context.results.silences;
  if (!model) { fill(host, pending(context, "silences")); return; }
  const documents = context.results.study.revision_ids;
  fill(host, provisional(context), h("div", { class: "column" },
    h("section", { class: "part" }, heading(t("silences.title"), t("silences.help")), examined(context, "silence", model.silences).map((s) => h("article", { class: "silence" }, h("h3", { class: "claim" }, s.statement ?? s.expected),
      facts([[t("silences.basis"), s.basis], [t("silences.found"), (s.hits ?? []).length ? h("ul", { class: "hits" }, s.hits.map((hit) => h("li", {}, h("code", {}, hit.query), " ", hit.count ? link(tn("silences.hits", hit.count), search(hit.query, documents)) : h("strong", {}, t("silences.absent"))))) : t("silences.not_searched")],
        [t("silences.consequence"), s.consequence], [t("finding.objection"), s.verdict && s.objection]])))),
    model.unexpected.length > 0 && h("section", { class: "part" }, heading(t("silences.unexpected"), t("silences.unexpected_help")), model.unexpected.map((u) => h("article", { class: "silence" }, h("h3", {}, u.observation), h("p", {}, u.why, " ", cites(context, u.evidence)))))));
}

// Figures ---------------------------------------------------------------------------- //

export function data(host, context) {
  const tables = context.results.tables;
  if (!tables) { fill(host, pending(context, "data")); return; }
  const { coding, language } = tables;
  const total = coding.own_voice || 1;
  const documents = context.results.study.revision_ids;
  const counts = (group, record, base) => {
    const rows = Object.entries(record).map(([key, n]) => ({ label: capital(code(group, key)), n }));
    return rows.length > 0 && table({ caption: t(`data.${group}`), name: group, rows, sort: [1, "descending"], columns: [{ label: t("data.category"), value: (r) => r.label }, { label: t("data.n"), value: (r) => r.n, number: true }, { label: t("data.share"), value: (r) => r.n / base, number: true, show: (r) => percent(r.n / base, 1) }] });
  };
  const sides = ["us", "them", "third", "unclear"];
  const keyness = language.keyness;
  const grammar = language.grammar;
  fill(host, h("div", { class: "column broad" }, h("section", { class: "part" }, heading(t("data.coding"), t("data.coding_help", { n: num(coding.propositions), own: num(coding.own_voice) })), h("div", { class: "tables" },
    counts("voices", coding.voices, coding.propositions || 1), counts("acts", coding.acts, total), counts("square", coding.square, total),
    table({ caption: t("data.categories"), name: "schema", rows: Object.entries(coding.categories), columns: [{ label: t("data.category"), value: ([key]) => capital(code("categories", key)) }, ...sides.map((side) => ({ label: code("sides", side), value: ([, v]) => v[side] ?? 0, number: true }))] }),
    table({ caption: t("data.issues"), name: "issues", limit: 15, rows: coding.issues, columns: [{ label: t("data.issue"), value: (r) => r.issue }, { label: t("data.n"), value: (r) => r.propositions, number: true }, { label: t("data.stances"), value: (r) => r.stances.slice(0, 3).join(" / ") }, { label: t("actors.passages"), value: (r) => r.ids.join(" "), show: (r) => cites(context, r.ids, { limit: 3 }) }] }),
    coding.devices.length > 0 && table({ caption: t("data.devices"), name: "devices", limit: 15, rows: coding.devices, columns: [{ label: t("data.device"), value: (r) => capital(code("devices", r.device)) }, { label: t("data.n"), value: (r) => r.count, number: true }, { label: t("actors.passages"), value: (r) => r.ids.join(" "), show: (r) => cites(context, r.ids, { limit: 3 }) }] }),
    coding.topoi.length > 0 && counts("topoi", Object.fromEntries(coding.topoi.map((r) => [r.topos, r.count])), total), Object.keys(coding.implicit).length > 0 && h("div", {}, counts("implicit", coding.implicit, Object.values(coding.implicit).reduce((a, b) => a + b, 0)), h("p", { class: "help" }, t("data.implicit_note"))))),
  h("section", { class: "part" }, heading(t("data.language"), t("data.language_help")), describeTable(language.describe),
    grammar && h("div", { class: "tables" }, bars(Object.entries(grammar.voice).map(([key, n]) => ({ label: capital(code("voice", key)), value: n })), { title: t("grammar.voice"), note: t("grammar.voice_note", { n: num(grammar.clauses) }), name: "voice" }),
      bars(Object.entries(grammar.process).map(([key, n]) => ({ label: capital(code("process", key)), value: n })), { title: t("grammar.process"), note: t("grammar.process_note"), name: "process" })),
    keyness?.rows.length > 0 && [table({ caption: t(keyness.mode === "general" ? "data.keyness_general" : "data.keyness_reference"), name: "keywords", limit: 20, rows: keyness.rows, columns: [{ label: t("lab.col.item"), value: (r) => r.item, show: (r) => link(r.item, search(keyness.attribute === "lemma" ? `@${r.item}` : r.item, documents)) }, { label: t("lab.col.f"), value: (r) => r.f, number: true }, { label: t("lab.col.log_ratio"), value: (r) => r.log_ratio, number: true, show: (r) => fixed(r.log_ratio) }] }), reading(["log_ratio"], "h3")])));
}

/** Size, diversity and difficulty of each text. */
export const describeTable = (result) => table({ caption: t("describe.caption"), name: "texts", rows: result.texts, columns: [
  { label: t("lab.col.document"), value: (r) => r.document }, { label: t("describe.tokens"), value: (r) => r.tokens, number: true, show: (r) => num(r.tokens) }, { label: t("describe.types"), value: (r) => r.types, number: true, show: (r) => num(r.types) },
  { label: t("describe.sentence"), value: (r) => r.words_per_sentence, number: true, show: (r) => num(r.words_per_sentence, 1) }, { label: t("describe.density"), value: (r) => r.lexical_density, number: true, show: (r) => percent(r.lexical_density === null ? null : r.lexical_density / 100, 1) },
  { label: t("describe.mattr"), value: (r) => r.mattr, number: true, show: (r) => num(r.mattr, 3) }, { label: t("describe.mtld"), value: (r) => r.mtld, number: true, show: (r) => num(r.mtld, 1) },
  { label: t("describe.readability"), value: (r) => r.readability?.score ?? null, number: true, show: (r) => (r.readability ? `${num(r.readability.score, 1)}, ${code("readability", r.readability.band)}` : "—") }] });

// Method and reliability ----------------------------------------------------------------- //

export function methodOf(host, context) {
  const { study: { config }, segments, consistency, challenge, essay, readers, context: situation, findings: found, ideology: model, silences: missing } = context.results;
  const read = segments.filter((x) => x.status === "done").length, failed = segments.filter((x) => x.status === "failed").length;
  const total = config.segments_total || segments.length;
  const sum = (key) => segments.reduce((n, x) => n + (x[key] ?? 0), 0);
  const all = [...context.propositions.values()];
  const reviews = (origin) => {
    const taken = all.filter((p) => p.review && (p.review_by ?? null) === origin);
    return taken.length > 0 && t("reliability.reviewed_value", Object.fromEntries(["accepted", "edited", "rejected"].map((key) => [key, num(taken.filter((p) => p.review === key).length)])));
  };
  const unfit = context.results.tables?.coding.contradictions ?? [];
  const replaced = Object.entries(all.flatMap((p) => p.replaced ?? []).reduce((counts, key) => ({ ...counts, [key]: (counts[key] ?? 0) + 1 }), {}));
  const statements = new Map([...(found?.findings ?? []).map((f, i) => [`F${i + 1}`, f.claim]), ...(model?.attitudes ?? []).map((x, i) => [`A${i + 1}`, `${x.issue}: ${x.content}`]), ...(model?.square ?? []).map((x, i) => [`Q${i + 1}`, `${capital(code("square", x.cell))}: ${x.content}`]), ...(model?.arguments ?? []).map((x, i) => [`R${i + 1}`, x.claim]),
    ...(model?.ideologies ?? []).map((x, i) => [`I${i + 1}`, x.name]), ...(model?.configuration ?? []).map((x, i) => [`C${i + 1}`, `${x.source} ${code("relations", x.relation)} ${x.target}`]), ...(missing?.silences ?? []).map((x, i) => [`S${i + 1}`, x.expected])]);
  const dropped = (challenge?.verdicts ?? []).filter((v) => v.verdict === "drop");
  const revised = (challenge?.verdicts ?? []).filter((v) => v.verdict === "revise").length;
  const defects = essay.flatMap((e) => e.problems.map((p) => [SECTIONS[e.key], p])).concat((found?.problems ?? []).map((p) => [t("study.tab.findings"), p]), (model?.problems ?? []).map((p) => [t("study.tab.ideology"), p]));
  const level = (alpha) => (alpha === null ? "none" : alpha >= 0.8 ? "reliable" : alpha >= 0.667 ? "tentative" : "insufficient");
  const known = (label, item) => item?.value && [label, item.value, h("small", {}, capital(basis(item)))];
  const several = (label, items) => (items ?? []).filter((i) => i.value).map((i) => known(label, i));
  const person = (label, p) => p?.who && [label, [p.who, p.roles, p.relation].filter(Boolean).join(". "), h("small", {}, capital(basis(p)))];
  const powers = (p) => (p ? [known(t("context.power"), p.speaker), ...p.groups.map((g) => known(t("context.relation"), { value: `${g.who}: ${code("power", g.power)}; ${code("answers", g.answers)}`, basis: g.basis, evidence: g.evidence })), known(t("context.stake"), p.stake), known(t("context.norm"), p.norm),
    [t("context.orientation"), joined(code("orientations", p.orientation), p.why, p.provisional && t("context.provisional"))]] : []);

  fill(host, h("div", { class: "column" },
    h("section", { class: "part" }, heading(t("reliability.coverage")), facts([
      [t("reliability.read"), t("reliability.read_value", { read: num(read), total: num(total), share: percent(total ? read / total : 0) }), failed > 0 && ` ${tn("reliability.failed", failed)}`],
      [t("reliability.propositions"), num(all.length)], [t("reliability.unverified"), sum("unverified") ? t("reliability.unverified_value", { n: num(sum("unverified")) }) : "0"], [t("reliability.devices"), sum("devices_dropped") ? t("reliability.devices_value", { n: num(sum("devices_dropped")) }) : "0"], [t("reliability.triggers"), sum("triggers_dropped") > 0 && t("reliability.triggers_value", { n: num(sum("triggers_dropped")) })],
      [t("reliability.replaced"), all.some((p) => p.replaced) && (replaced.length ? t("reliability.replaced_value", { items: replaced.map(([key, n]) => `${t(`reliability.field_${key}`)}: ${num(n)}`).join("; ") }) : "0")],
      [t("reliability.unfit"), unfit.length > 0 && [t("reliability.unfit_value", { n: num(unfit.length) }), " ", cites(context, unfit)]],
      [t("reliability.reviewed"), reviews("page")], [t("reliability.recorded"), reviews("assistant")], [t("reliability.unsigned"), reviews(null)], [t("review.none"), num(all.filter((p) => !p.review).length)],
      [t("reliability.model"), readers.map((who) => h("p", {}, who))], [t("reliability.hidden"), config.hide_source && t("reliability.hidden_value")], [t("reliability.hypothesis"), config.hypothesis && t("study.hypothesis_blind")]])),
    h("section", { class: "part" }, heading(t("reliability.consistency"), t("reliability.consistency_help")), consistency ? [
      h("p", {}, t("reliability.consistency_value", { segments: num(consistency.segments), share: percent(consistency.detection), matched: num(consistency.matched) })),
      consistency.categories.length > 0 && table({ caption: t("reliability.consistency_table"), name: "consistency", rows: consistency.categories, columns: [{ label: t("reliability.field"), value: (r) => t(`reliability.field_${r.field}`) }, { label: t("reliability.cases"), value: (r) => r.n, number: true, show: (r) => num(r.n) }, { label: t("reliability.agreement"), value: (r) => r.percent, number: true, show: (r) => percent(r.percent) },
        { label: t("reliability.alpha"), value: (r) => r.alpha, number: true, show: (r) => num(r.alpha, 2, 2) }, { label: t("reliability.ac1"), value: (r) => r.ac1, number: true, show: (r) => num(r.ac1, 2, 2) }, { label: t("reliability.meaning"), value: (r) => (r.shared ? t("reliability.in_common") : capital(code("agreement", level(r.alpha)))) }] }),
      consistency.categories.some((r) => r.shared) && h("p", { class: "help" }, t("reliability.shared_note")),
      h("p", { class: "help" }, t("reliability.consistency_note"))] : h("p", {}, t("reliability.no_consistency"))),
    challenge && h("section", { class: "part" }, heading(t("reliability.examination"), t("reliability.examination_help", { total: num(challenge.verdicts.length), dropped: num(dropped.length), revised: num(revised) })), dropped.length ? h("dl", { class: "facts" }, dropped.map((v) => h("div", {}, h("dt", {}, statements.get(v.id) ?? v.id), h("dd", {}, v.objection, " ", cites(context, v.counterevidence))))) : h("p", {}, t("reliability.none_dropped"))),
    essay.length > 0 && h("section", { class: "part" }, heading(t("reliability.defects"), t("reliability.defects_help")), defects.length ? h("dl", { class: "facts" }, defects.map(([place, problem]) => h("div", {}, h("dt", {}, place), h("dd", {}, problem)))) : h("p", {}, t("reliability.no_defects"))),
    situation && h("section", { class: "part" }, heading(t("reliability.context"), t("reliability.context_help")), facts([person(t("context.speaker"), situation.speaker), ...situation.recipients.map((r) => person(t("context.recipient"), r)), known(t("context.genre"), situation.genre), known(t("context.date"), situation.date), known(t("context.place"), situation.place), known(t("context.occasion"), situation.occasion), known(t("context.action"), situation.action),
      ...several(t("context.goal"), situation.goals), ...several(t("context.shared"), situation.shared_knowledge), ...several(t("context.political"), situation.sociopolitical), ...powers(situation.power), known(t("context.trajectory"), situation.trajectory), ...several(t("context.intertext"), situation.intertexts), [t("context.unknown"), situation.unknown?.length > 0 && situation.unknown.join(" ")]].filter(Boolean))),
    (found?.derivation?.length > 0 || found?.positions?.length > 0) && h("section", { class: "part" }, heading(t("reliability.order"), t("reliability.order_help")), facts([...found.positions.map((x) => [capital(code("parts", x.part)), x.content, " ", cites(context, x.evidence, { limit: 4 })]), ...found.derivation.map((x) => [capital(code("rules", x.rule)), x.result, " ", cites(context, x.evidence, { limit: 4 })])])),
    config.sources.length > 0 && h("section", { class: "part" }, heading(t("reliability.sources")), h("ul", { class: "plain" }, config.sources.map((x) => h("li", {}, /^https?:/.test(x.url ?? "") ? link(x.title || x.url, x.url, { target: "_blank", rel: "noopener noreferrer" }) : x.title, x.retrieved && ` (${x.retrieved})`)))),
    h("section", { class: "part" }, heading(t("reliability.segments"), t("reliability.segments_help")), h("ol", { class: "segments" }, segments.map((x) => h("li", { class: x.status }, h("p", {}, x.macro || t(`reliability.segment_${x.status === "failed" ? "failed" : "waiting"}`)), x.status === "failed" && h("p", { class: "help" }, joined(code("failure", x.failure?.reason ?? "unknown"), x.failure?.detail)), h("p", { class: "help" }, x.function, " ", documentBy(x.revision_id) && link(t("evidence.in_text"), `#/reading/${x.revision_id}?at=${x.start}-${x.end}`)))))),
    h("p", { class: "measure" }, link(t("reliability.instructions"), "#/method"))));
}
