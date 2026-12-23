/** Literature, instructions of the analysis and connections with assistants. */

import { LANG, LANGUAGES, api, attempt, button, confirm, copy, day, empty, failure, field, fill, h, link, loading, methods, notice, num, quiet, save, select, t, toast } from "./core.js";

// Literature ---------------------------------------------------------------- //

const kept = { query: "", items: null };

export function literature(host) {
  const input = h("input", { type: "search", value: kept.query, required: true, minlength: 3, maxlength: 200 });
  const results = h("div", { class: "results" });
  const submit = h("button", { class: "button" }, t("literature.search"));
  const form = h("form", { class: "search", onsubmit: async (event) => {
    event.preventDefault();
    const query = input.value.trim();
    const answer = await loading(results, t("literature.searching"), () => api(`/studio/sources/literature?q=${encodeURIComponent(query)}`), () => form.requestSubmit());
    if (!answer) return;
    Object.assign(kept, { query, items: answer.items });
    draw();
  } }, field(t("literature.query"), input), submit);

  function draw() {
    if (!kept.items) return;
    if (!kept.items.length) { fill(results, empty(t("literature.none_title"), t("literature.none_body"))); return; }
    fill(results, h("p", { class: "actions" }, quiet(t("literature.bibtex_all"), () => save("discourselens.bib", new Blob([kept.items.map(bibtex).join("\n\n")], { type: "application/x-bibtex" })))),
      h("ol", { class: "works" }, kept.items.map((work) => h("li", {}, h("h2", {}, link(work.title, work.url, { target: "_blank", rel: "noopener noreferrer" })),
        h("p", {}, [people(work.authors), work.year, work.venue].filter(Boolean).join(" · ")), h("p", { class: "help" }, `${t("literature.cited", { n: num(work.cited) })} · ${work.doi}`),
        work.abstract && h("details", {}, h("summary", {}, t("literature.abstract")), h("p", {}, work.abstract)),
        h("p", { class: "actions" }, quiet(t("literature.copy"), () => copy(citation(work))), quiet(t("literature.bibtex"), () => copy(bibtex(work))))))));
  }
  fill(host, h("header", { class: "page-head" }, h("h1", {}, t("literature.title")), h("p", { class: "lead" }, t("literature.lead"))), form, h("p", { class: "help" }, t("literature.scope")), results);
  draw();
}

const people = (authors) => (authors.length > 3 ? t("literature.et_al", { name: authors[0].split(",")[0] }) : authors.join("; "));

/** Author (year). Title. Venue. DOI: the order that most styles start from. */
function citation(work) {
  const initials = work.authors.map((a) => { const [family, given = ""] = a.split(", "); return given ? `${family}, ${given.split(/[\s-]+/).filter(Boolean).map((n) => `${n[0]}.`).join(" ")}` : family; });
  const names = initials.length > 1 ? `${initials.slice(0, -1).join(", ")} ${t("literature.and")} ${initials.at(-1)}` : initials[0] ?? "";
  return `${names} (${work.year ?? t("literature.no_date")}). ${work.title}. ${work.venue ? `${work.venue}. ` : ""}${work.url}`.trim();
}

function bibtex(work) {
  const kind = { "journal-article": "article", book: "book", monograph: "book", "edited-book": "book", "book-chapter": "incollection", "proceedings-article": "inproceedings", dissertation: "phdthesis" }[work.type] ?? "misc";
  const clean = (value) => String(value).replace(/[{}\\]/g, "");
  const ascii = (value) => value.normalize("NFD").replace(/[^A-Za-z0-9]/g, "");
  const fields = { author: work.authors.join(" and "), title: work.title, year: work.year, [kind === "article" ? "journal" : kind === "book" ? "publisher" : "booktitle"]: work.venue, doi: work.doi, url: work.url };
  const name = `${ascii((work.authors[0] ?? "anon").split(",")[0]).toLowerCase()}${work.year ?? ""}${ascii(work.title.split(/\s+/).find((w) => w.length > 3) ?? "").toLowerCase()}`;
  return `@${kind}{${name},\n${Object.entries(fields).filter(([, v]) => v).map(([k, v]) => `  ${k} = {${clean(v)}}`).join(",\n")}\n}`;
}

// Instructions and measures --------------------------------------------------- //

export function method(host) {
  const list = h("div", { class: "instructions" });
  const language = select(Object.entries(LANGUAGES), LANG, { onchange: () => draw() });
  async function draw() {
    const chosen = language.value;
    const answer = await loading(list, t("method.loading"), () => api(`/studio/instructions/${chosen}`), draw);
    if (answer) fill(list, answer.items.map((item) => instruction(item, chosen)));
  }
  function instruction(item, chosen) {
    const text = h("textarea", { rows: 16, value: item.content, lang: chosen, spellcheck: "true" });
    const state = h("span", { class: "state" }, item.edited ? t("method.edited") : "");
    const submit = h("button", { class: "button" }, t("method.save"));
    const restore = quiet(t("method.restore"), async () => {
      if (!(await confirm({ title: t("method.restore_title", { name: item.title }), body: t("method.restore_body"), action: t("method.restore") }))) return;
      attempt(restore, async () => {
        await api(`/studio/instructions/${chosen}/${item.key}`, { method: "DELETE" });
        const { items } = await api(`/studio/instructions/${chosen}`);
        text.value = items.find((other) => other.key === item.key).content;
        mark(false);
        toast(t("method.restored"));
      });
    });
    const mark = (edited) => { fill(state, edited ? t("method.edited") : ""); restore.hidden = !edited; };
    mark(item.edited);
    return h("details", {}, h("summary", {}, h("span", {}, item.title), state), h("form", { class: "form", onsubmit: (event) => {
      event.preventDefault();
      attempt(submit, async () => { await api(`/studio/instructions/${chosen}/${item.key}`, { method: "PUT", body: { content: text.value } }); mark(true); toast(t("method.saved")); });
    } }, field(t("method.content", { name: item.title }), text, { wide: true }), h("p", { class: "actions wide" }, submit, restore)));
  }
  fill(host, h("header", { class: "page-head" }, h("h1", {}, t("method.title")), h("p", { class: "lead" }, t("method.lead"))),
    h("section", {}, h("h2", {}, t("method.instructions")), h("p", { class: "measure" }, t("method.instructions_help")), field(t("method.language"), language), list),
    h("section", {}, h("h2", {}, t("method.terms")), h("dl", { class: "glossary" }, terms().map(([name, body]) => h("div", {}, h("dt", {}, name), h("dd", {}, body))))),
    h("section", { class: "howto" }, h("h2", {}, t("method.measures")), h("p", { class: "measure" }, t("method.measures_help")), h("dl", {}, Object.values(methods).map((m) =>
      h("div", {}, h("dt", {}, m.name), h("dd", {}, h("p", {}, m.reads), h("p", {}, m.caution), h("p", { class: "source" }, h("span", { class: "formula" }, m.formula), " ", m.source)))))));
  draw();
}

const TERMS = ["proposition", "voice", "act", "square", "schema", "presupposition", "implicature", "device", "topos", "warrant", "silence", "lemma", "concordance"];
/** Terms of the analysis in plain words: [name, meaning]. */
export const terms = (names = TERMS) => names.map((name) => [t(`terms.${name}.name`), t(`terms.${name}.body`)]);

// Connections ------------------------------------------------------------------ //

const command = (label, value) => h("div", { class: "command" }, h("p", {}, label), h("div", {}, h("code", {}, value), quiet(t("app.copy"), () => copy(value), { "aria-label": t("connections.copy_label", { name: label }) })));

export async function connections(host) {
  const remote = h("div");
  fill(host, h("header", { class: "page-head" }, h("h1", {}, t("connections.title")), h("p", { class: "lead" }, t("connections.lead"))), remote,
    h("section", {}, h("h2", {}, t("connections.local")), h("p", { class: "measure" }, t("connections.local_help")), command(t("connections.local_command"), `claude mcp add discourselens -- discourselens-mcp --project ${t("connections.folder")}`)),
    h("section", {}, h("h2", {}, t("connections.ask")), h("p", { class: "measure" }, t("connections.ask_help")), h("ul", { class: "plain examples" }, ["ask_1", "ask_2", "ask_3"].map((key) => h("li", {}, h("q", {}, t(`connections.${key}`)))))));
  await draw();

  async function draw() {
    let state;
    try {
      state = await api("/connections");
    } catch (error) {
      // Without accounts there is no remote address: the local command below is the way.
      fill(remote, error.status === 404 ? null : failure(error, draw));
      return;
    }
    const [url] = state.mcp_urls;
    const open = url?.startsWith("https://");
    fill(remote,
      h("section", {}, h("h2", {}, t("connections.address")), h("p", { class: "measure" }, t("connections.address_help")), state.mcp_urls.map((u) => command(t("connections.address_label"), u)), !open && notice(h("p", {}, t("connections.not_public")))),
      h("section", { class: "ways" }, h("h2", {}, t("connections.steps")),
        h("div", {}, h("h3", {}, t("connections.claude")), h("ol", {}, ["claude_1", "claude_2", "claude_3", "claude_4"].map((key) => h("li", {}, t(`connections.${key}`))))),
        h("div", {}, h("h3", {}, t("connections.chatgpt")), h("ol", {}, ["chatgpt_1", "chatgpt_2", "chatgpt_3"].map((key) => h("li", {}, t(`connections.${key}`))))),
        h("div", {}, h("h3", {}, t("connections.code")), h("p", {}, t("connections.code_help")), command(t("connections.code_command"), `claude mcp add --transport http discourselens ${url}`))),
      h("section", {}, h("h2", {}, t("connections.apps")), state.apps.length ? h("ul", { class: "granted" }, state.apps.map((app) => granted(app, app.name, "apps"))) : h("p", { class: "help" }, t("connections.no_apps"))),
      h("section", {}, h("h2", {}, t("connections.tokens")), h("p", { class: "measure" }, t("connections.tokens_help")), tokenForm(url), state.tokens.length > 0 && h("ul", { class: "granted" }, state.tokens.map((token) => granted(token, token.label, "tokens")))));
  }

  function granted(item, name, kind) {
    const facts = [item.redirect_host, t(item.read_only ? "connections.read_only" : "connections.read_write"), t("connections.created", { date: day(item.created_at) }),
      item.last_used_at ? t("connections.used", { date: day(item.last_used_at) }) : t("connections.unused"), item.expires_at && t("connections.expires", { date: day(item.expires_at) })];
    return h("li", {}, h("div", {}, h("strong", {}, name), h("p", {}, facts.filter(Boolean).join(" · "))), quiet(t("connections.revoke"), async (event) => {
      const control = event.currentTarget;
      if (await confirm({ title: t("connections.revoke_title", { name }), body: t("connections.revoke_body"), action: t("connections.revoke") }))
        attempt(control, async () => { await api(`/connections/${kind}/${encodeURIComponent(item.id)}`, { method: "DELETE" }); toast(t("connections.revoked", { name })); await draw(); });
    }, { class: "danger", "aria-label": t("connections.revoke_label", { name }) }));
  }

  function tokenForm(url) {
    const label = h("input", { type: "text", required: true, maxlength: 80 });
    const days = select([["90", t("connections.days", { n: 90 })], ["365", t("connections.days", { n: 365 })], ["", t("connections.never")]], "90");
    const only = h("input", { type: "checkbox" });
    const submit = h("button", { class: "button" }, t("connections.create"));
    const result = h("div", { "aria-live": "polite" });
    return h("div", {}, h("form", { class: "form inline", onsubmit: (event) => {
      event.preventDefault();
      attempt(submit, async () => {
        const made = await api("/connections/tokens", { method: "POST", body: { label: label.value.trim(), expires_in_days: days.value ? Number(days.value) : null, read_only: only.checked } });
        const done = button(t("connections.token_done"), draw);
        fill(result, notice(h("p", {}, h("strong", {}, t("connections.token_once"))), command(t("connections.token_label"), made.token),
          url && command(t("connections.token_command"), `claude mcp add --transport http discourselens ${url} --header "Authorization: Bearer ${made.token}"`), h("p", {}, done)));
        event.target.reset();
        done.focus();
      });
    } }, field(t("connections.token_name"), label), field(t("connections.token_days"), days), h("label", { class: "check" }, only, h("span", {}, t("connections.token_read_only"))), submit), result);
  }
}
