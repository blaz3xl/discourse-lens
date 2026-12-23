/** The total of a screen drawn as a thermometer, always with its margin of error, and the forms of domination behind it. */

import { h, link, num, screening, t, tn } from "./core.js";

/** The total in words, with its margin, and the same as a drawing in one neutral tone: more is not worse. */
export function points(row) {
  const [low, high] = row.margin;
  const share = (value) => `${row.maximum ? (100 * value) / row.maximum : 0}%`;
  return h("div", { class: "points" },
    h("p", {}, h("strong", {}, t("screening.points", { n: num(row.score), total: num(row.maximum) })), " ", h("span", {}, t("screening.margin", { low: num(low), high: num(high) }))),
    h("div", { class: "thermometer", "aria-hidden": "true" }, h("i", { class: "bulb" }),
      h("div", { class: "tube" }, h("i", { class: "error-band", style: { left: share(low), width: share(high - low) } }), h("i", { class: "glass" }), h("i", { class: "filled", style: { width: share(row.score) } })),
      h("p", { class: "ends" }, h("span", {}, num(0)), h("span", {}, num(row.maximum)))));
}

/** From how many points on two totals differ. */
export const apart = (error) => [t("screening.apart", { n: num(error.difference) }), error.high !== null && [" ", t("screening.apart_high", { from: num(error.high), n: num(error.difference_high) })]];

/** Where the margin comes from: the raters of this workspace, or the two models of our study. */
export const origin = (error) => (error.source === "own" ? t("screening.from_own", { n: num(error.texts), names: error.raters.join(", ") })
  : t("screening.from_study", { n: num(error.texts), needed: num(error.needed), shared: num(error.shared) }));

export const formNames = (forms) => forms.map((form) => screening.forms[form].name).join(", ");
export const denounces = (row) => row.denounces > 0 && h("p", { class: "measure" }, tn("screening.denounces", row.denounces));

/** A quotation, or the note where there is none, with its place in the text. */
export const passage = (row, a) => [a.quote ? h("q", {}, a.quote) : a.note, a.quote && a.start !== null && [" ", link(a.location, `#/reading/${row.revision_id}?at=${a.start}-${a.end}`, { class: "cite", title: t("screening.in_text") })]];

/** Each form by itself, by the power of whoever is attacked. Nothing is added up, taken away or ranked. */
export function profile(row, trial) {
  const { directions, forms, loose } = row.profile;
  const given = Object.fromEntries(row.answers.map((a) => [a.item, a]));
  const tried = row.answers.filter((a) => a.score && a.voice !== "rejected" && trial.includes(a.item));
  const groups = Object.keys(screening.directions).filter((name) => name !== "unknown" || directions[name].length);
  const absent = forms.length ? Object.keys(screening.forms).filter((form) => form !== "none" && !forms.includes(form)) : [];
  const behind = (form) => (key) => {
    const a = given[key], other = a.form === form ? a.crossing : a.form;
    return h("li", {}, h("p", {}, passage(row, a)), h("p", { class: "help" }, screening.items[key].name, other && `. ${t("screening.crossing", { name: screening.forms[other].name })}`));
  };
  const found = ({ form, band, items }) => h("li", {}, h("h4", {}, screening.forms[form].name, " ", h("span", { class: "band" }, screening.bands[band])), h("ul", { class: "behind" }, items.map(behind(form))));
  return h("section", { class: "part profile" }, h("div", {}, h("h2", {}, t("screening.profile")), h("p", { class: "help measure" }, t("screening.profile_help"))),
    !forms.length ? h("p", {}, t(loose.length ? "screening.no_forms" : "screening.nothing")) : groups.map((name) =>
      h("section", {}, h("h3", {}, screening.directions[name]), directions[name].length ? h("ul", { class: "found" }, directions[name].map(found)) : h("p", { class: "help" }, t("screening.nothing")))),
    h("div", { class: "rest" }, absent.length > 0 && h("p", {}, t("screening.absent", { items: formNames(absent) })),
      loose.length > 0 && h("p", {}, t("screening.loose", { items: loose.map((key) => screening.items[key].name).join(", ") })),
      tried.length > 0 && h("p", {}, t("screening.tried", { items: tried.map((a) => `${screening.items[a.item].name} (${t("screening.level", { n: a.score })})`).join(", ") }))),
    row.relations.length > 0 && h("section", {}, h("h3", {}, t("screening.power")), h("dl", { class: "facts" }, row.relations.map((r) =>
      h("div", {}, h("dt", {}, r.target), h("dd", {}, h("p", {}, [screening.relations[r.relation].name, r.reason].filter(Boolean).join(". ")), h("p", { class: "help" }, [r.place, r.date].filter(Boolean).join(", "))))))),
    forms.some((form) => screening.look[form]) && h("section", {}, h("h3", {}, t("screening.look")), h("p", { class: "help measure" }, t("screening.look_help")),
      h("dl", { class: "facts" }, forms.filter((form) => screening.look[form]).map((form) => h("div", {}, h("dt", {}, screening.forms[form].name), h("dd", {}, h("ul", { class: "look" }, screening.look[form].map((question) => h("li", {}, question)))))))));
}
