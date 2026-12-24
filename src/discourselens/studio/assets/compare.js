/** Finished screens of the same questionnaire side by side: totals with their margin, whether they differ and the forms in each. */

import { api, fill, h, link, loading, num, screening, t, table, tn } from "./core.js";
import { all, concealed, pendingFor, who } from "./screening.js";
import { apart, denounces, origin, points } from "./thermometer.js";

const verdict = ({ differ }) => t(differ === null ? "screening.pair_unknown" : differ ? "screening.pair_shown" : "screening.pair_not_shown");

export async function compare(host, ids) {
  const found = await loading(host, t("screening.opening"), () => Promise.all([api(`/studio/screenings/compare?ids=${encodeURIComponent(ids)}`), all()]), () => compare(host, ids));
  if (!found) return null;
  const [{ rows, pairs, warnings, error_band }, everything] = found;
  // Whoever is still answering one of these texts must not see its other judgements here either.
  const waiting = rows.find((row) => pendingFor(row, everything.rows));
  if (waiting) return concealed(host, waiting, pendingFor(waiting, everything.rows));
  const repeated = new Set(rows.map((row) => row.document)).size < rows.length;
  const name = (row) => (repeated ? `${row.document}, ${row.rater}` : row.document);
  const byId = Object.fromEntries(rows.map((row) => [row.id, row]));
  fill(host, h("p", { class: "back" }, link(t("screening.back"), "#/screening")), h("header", { class: "page-head" }, h("h1", {}, t("screening.compare_title")), h("p", { class: "lead" }, t("screening.compare_lead"))),
    warnings.length > 0 && h("div", { class: "notice" }, h("p", {}, h("strong", {}, t("screening.warn"))), h("ul", {}, warnings.map((code) => h("li", {}, t(`screening.warn_${code}`))))),
    h("section", { class: "part" }, h("h2", {}, t("screening.totals")), h("ul", { class: "screens side-by-side" }, rows.map((row) => h("li", {}, h("div", {}, link(row.document, `#/screening/${row.id}`, { class: "title" }), h("p", {}, [who(row), row.genre, tn("texts.words", row.words)].filter(Boolean).join(" · "))),
      h("div", { class: "standing" }, points(row), denounces(row))))),
    pairs.length === 1 ? h("p", { class: "summary" }, verdict(pairs[0]), " ", pairs[0].differ !== null && t("screening.pair_points", { gap: num(pairs[0].gap), needed: num(pairs[0].needed) })) : table({ caption: t("screening.pairs"), name: "comparison", rows: pairs, columns: [
      { label: t("screening.one_text"), value: (p) => name(byId[p.first]) }, { label: t("screening.other_text"), value: (p) => name(byId[p.second]) },
      { label: t("screening.gap"), number: true, value: (p) => p.gap, show: (p) => num(p.gap) }, { label: t("screening.needed"), number: true, value: (p) => p.needed, show: (p) => num(p.needed) }, { label: t("screening.verdict"), value: verdict }] }),
    h("p", { class: "help measure" }, apart(error_band), " ", rows.some((row) => row.maximum !== error_band.scale) && [t("screening.same_scale", { n: num(error_band.scale) }), " "], origin(error_band))),
    rows.every((row) => row.profile) && h("section", { class: "part" }, h("h2", {}, t("screening.profile")), forms(rows, name)));
  return null;
}

/** One column for each text, and the forms by the power of whoever is attacked. */
function forms(rows, name) {
  const bands = (direction, form) => rows.map((row) => row.profile.directions[direction].find((found) => found.form === form)?.band);
  const groups = Object.keys(screening.directions).map((direction) => [direction, Object.keys(screening.forms).filter((form) => bands(direction, form).some(Boolean))]).filter(([, present]) => present.length);
  if (!groups.length) return h("p", {}, t("screening.nothing"));
  return h("div", { class: "table-scroll", tabindex: "0", role: "region", "aria-label": t("screening.profile") }, h("table", { class: "forms" }, h("caption", {}, t("screening.forms_table")),
    h("thead", {}, h("tr", {}, h("th", { scope: "col" }, t("screening.form")), rows.map((row) => h("th", { scope: "col" }, name(row))))),
    groups.map(([direction, present]) => h("tbody", {}, h("tr", {}, h("th", { scope: "rowgroup", colspan: rows.length + 1 }, screening.directions[direction])),
      present.map((form) => h("tr", {}, h("th", { scope: "row" }, screening.forms[form].name), bands(direction, form).map((band) => h("td", { class: band ? null : "help" }, band ? screening.bands[band] : t("screening.not_here")))))))));
}
