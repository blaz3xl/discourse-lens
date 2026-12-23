/** The list of analyses and the form that starts a new one. */

import { LANG, LANGUAGES, api, attempt, code, day, documentBy, empty, events, failure, field, fill, h, link, num, percent, picker, quiet, refresh, select, selection, t, tn, toast, workspace } from "./core.js";
import { stageName } from "./study.js";

export function studies(host) {
  const list = h("div");
  let timer = null;
  function draw() {
    clearTimeout(timer);
    if (workspace.studies.some((s) => s.status === "running")) timer = setTimeout(() => refresh().catch(() => { timer = setTimeout(draw, 10_000); }), 5000);
    if (!workspace.studies.length) {
      fill(list, empty(t("studies.empty_title"), t("studies.empty_body"), link(t("studies.new"), "#/analysis/new", { class: "button" })));
      return;
    }
    fill(list, h("ul", { class: "studies" }, workspace.studies.map((s) => {
      const p = s.progress;
      const names = s.revision_ids.map((rid) => documentBy(rid)?.name).filter(Boolean);
      return h("li", {}, h("div", {}, link(s.title, `#/analysis/${s.id}`, { class: "title" }), h("p", {}, [names[0], names.length > 1 && tn("selection.more", names.length - 1), code("languages", s.config.language), t("studies.updated", { date: day(s.updated_at) })].filter(Boolean).join(" · "))),
        h("div", { class: "standing" }, h("p", { class: `state ${s.status}` }, t(`status.${s.status}`)), s.status !== "done" && [h("progress", { max: p.total, value: p.done, "aria-label": t("study.progress") }), h("p", { class: "help" }, p.next[0] ? stageName(p.next[0], p.segments) : "")]));
    })));
  }
  fill(host, h("header", { class: "page-head with-action" }, h("div", {}, h("h1", {}, t("studies.title")), h("p", { class: "lead" }, t("studies.lead"))), workspace.studies.length > 0 && link(t("studies.new"), "#/analysis/new", { class: "button" })), list);
  draw();
  events.addEventListener("workspace", draw);
  // The list may be older than the page: ask again without hiding what is there.
  refresh().catch(() => {});
  return () => { clearTimeout(timer); events.removeEventListener("workspace", draw); };
}

// New analysis ---------------------------------------------------------------- //

/** What has been written so far survives a visit to another page. */
let draft = null;
const fresh = () => ({ title: "", question: "", context_notes: "", hypothesis: "", sources: [], reference: [], language: LANG, max_segments: 80, double_coding: true, hide_source: false, preset: workspace.default_preset ?? workspace.presets[0]?.name ?? "" });

export function compose(host) {
  draft ??= fresh();
  if (!workspace.documents.length) {
    fill(host, h("header", { class: "page-head" }, h("h1", {}, t("compose.title"))), empty(t("texts.empty_title"), t("compose.no_texts"), link(t("compose.go_texts"), "#/texts", { class: "button" })));
    return null;
  }
  const bind = (key, control) => { control.value = draft[key]; control.addEventListener("input", () => { draft[key] = control.value; }); return control; };
  const chosen = h("div");
  const namesOf = () => selection.documents().slice(0, 4).map((d) => d.name).join(", ");
  const drawChosen = () => fill(chosen, h("details", { open: !selection.ids().length }, h("summary", {}, t("selection.count", { n: selection.ids().length, total: workspace.documents.length }), h("small", {}, namesOf())), picker(selection.ids(), (ids) => selection.set(ids))));
  const reference = h("details", {}, h("summary", {}, t("compose.reference_choose")), picker(draft.reference, (ids) => { draft.reference = ids; estimateSoon(); }));
  const cost = h("div", { class: "estimate", "aria-live": "polite" });
  const send = h("input", { type: "checkbox" });
  const consent = h("label", { class: "check" }, send, h("span"));
  const submit = h("button", { class: "button" }, t("compose.start"));
  const preset = workspace.presets.length > 0 && select(workspace.presets.map((p) => [p.name, `${p.name} (${p.model})`]), draft.preset, { onchange: () => { draft.preset = preset.value; send.checked = false; drawConsent(); } });
  const drawConsent = () => {
    const p = workspace.presets.find((o) => o.name === draft.preset) ?? workspace.presets[0];
    if (p) fill(consent.lastChild, t("compose.consent", { provider: p.provider, model: p.model }));
  };
  const segments = h("input", { type: "number", min: 1, max: 400, value: draft.max_segments, onchange: () => { draft.max_segments = Math.max(1, Math.min(400, Number(segments.value) || 80)); segments.value = draft.max_segments; estimateSoon(); } });
  const twice = h("input", { type: "checkbox", checked: draft.double_coding, onchange: () => { draft.double_coding = twice.checked; estimateSoon(); } });
  const unnamed = h("input", { type: "checkbox", checked: draft.hide_source, onchange: () => { draft.hide_source = unnamed.checked; } });
  const hypothesis = bind("hypothesis", h("textarea", { rows: 3, maxlength: 4000 }));
  hypothesis.addEventListener("change", () => estimateSoon());

  const body = () => ({ title: draft.title.trim(), documents: selection.ids(), reference: draft.reference.filter((id) => !selection.has(id)), question: draft.question.trim(), context_notes: draft.context_notes.trim(), hypothesis: draft.hypothesis.trim(), sources: draft.sources, language: draft.language, max_segments: draft.max_segments, double_coding: draft.double_coding, hide_source: draft.hide_source, preset: draft.preset });

  let timer = null, turn = 0;
  function estimateSoon() { clearTimeout(timer); timer = setTimeout(estimate, 350); }
  async function estimate() {
    const mine = ++turn;
    if (!selection.ids().length) { fill(cost, h("p", {}, t("compose.choose_texts"))); return; }
    if (!cost.childElementCount) fill(cost, h("p", { class: "help" }, t("compose.estimating")));
    cost.classList.add("refreshing");
    try {
      const e = await api("/studio/studies/estimate", { method: "POST", body: body() });
      if (mine !== turn) return;
      fill(cost, h("dl", { class: "figures" }, [[t("compose.segments"), num(e.segments)], [t("compose.coverage"), percent(e.coverage)], [t("compose.calls"), num(e.calls)], [t("compose.tokens_in"), num(Math.round(e.input_tokens / 1000) * 1000)], [t("compose.tokens_out"), num(Math.round(e.output_tokens / 1000) * 1000)]].map(([label, value]) => h("div", {}, h("dt", {}, label), h("dd", {}, value)))),
        h("p", { class: "help" }, e.coverage < 1 ? t("compose.sampled", { read: num(e.segments), total: num(e.segments_total) }) : t("compose.estimate_help")));
    } catch (error) {
      if (mine === turn) fill(cost, failure(error, estimate));
    } finally {
      if (mine === turn) cost.classList.remove("refreshing");
    }
  }
  const create = (mode) => async () => {
    const made = await api("/studio/studies", { method: "POST", body: { ...body(), mode, egress_acknowledged: mode === "api" && send.checked } });
    draft = null;
    refresh().catch(() => {});
    location.hash = `#/analysis/${made.id}`;
  };
  const prepare = quiet(t("compose.prepare"), (event) => attempt(event.currentTarget, async () => { if (!selection.ids().length) throw new Error(t("compose.choose_texts")); await create("host")(); }));

  const block = (title, help, ...content) => h("section", {}, h("h2", {}, title), help && h("p", { class: "help measure" }, help), content);
  fill(host, h("header", { class: "page-head" }, h("h1", {}, t("compose.title")), h("p", { class: "lead" }, t("compose.lead"))),
    h("form", { class: "compose", onsubmit: (event) => {
      event.preventDefault();
      if (!workspace.presets.length) return;
      if (!send.checked) { toast(t("compose.consent_first"), { problem: true }); send.focus(); return; }
      attempt(submit, create("api"));
    } },
    block(t("compose.texts"), t("compose.texts_help"), chosen),
    block(t("compose.study"), null, field(t("compose.name"), bind("title", h("input", { type: "text", maxlength: 200 })), { help: t("compose.name_help") }), field(t("compose.question"), bind("question", h("textarea", { rows: 2, maxlength: 2000 })), { help: t("compose.question_help") }), field(t("compose.language"), select(Object.entries(LANGUAGES), draft.language, { onchange: (event) => { draft.language = event.target.value; } }))),
    block(t("compose.context"), t("compose.context_help"), field(t("compose.notes"), bind("context_notes", h("textarea", { rows: 5, maxlength: 12000 }))), encyclopedia()),
    block(t("compose.reference"), t("compose.reference_help"), reference),
    block(t("compose.hypothesis"), t("compose.hypothesis_help"), field(t("compose.hypothesis_label"), hypothesis)),
    block(t("compose.reading"), null, h("div", { class: "form" }, field(t("compose.max_segments"), segments, { help: t("compose.max_segments_help") })), h("label", { class: "check" }, twice, h("span", {}, t("compose.double"), h("small", {}, t("compose.double_help")))), h("label", { class: "check" }, unnamed, h("span", {}, t("compose.unnamed"), h("small", {}, t("compose.unnamed_help")))), cost),
    preset ? block(t("compose.model"), null, field(t("compose.model_label"), preset), consent, h("p", { class: "actions" }, submit), h("p", { class: "help" }, t("compose.or_claude"), " ", prepare))
      : block(t("compose.no_model"), t("compose.no_model_help"), h("div", { class: "ways" }, h("div", {}, h("h3", {}, t("compose.with_claude")), h("p", {}, t("compose.with_claude_help")), h("p", { class: "actions" }, prepare, link(t("compose.how_connect"), "#/connections"))), h("div", {}, h("h3", {}, t("compose.with_key")), h("p", {}, t("compose.with_key_help")), h("p", {}, link(t("compose.open_settings"), "/")))))));
  drawChosen();
  drawConsent();
  estimate();
  const onselection = () => { if (!chosen.contains(document.activeElement)) drawChosen(); else fill(chosen.querySelector("summary"), t("selection.count", { n: selection.ids().length, total: workspace.documents.length }), h("small", {}, namesOf())); estimateSoon(); };
  events.addEventListener("selection", onselection);
  return () => { clearTimeout(timer); events.removeEventListener("selection", onselection); };
}

/** Search in Wikipedia; what is attached goes to the analyst with its address and date. */
function encyclopedia() {
  const attached = h("div");
  const results = h("div", { "aria-live": "polite" });
  const query = h("input", { type: "search", minlength: 3, maxlength: 200, onkeydown: (event) => { if (event.key === "Enter") { event.preventDefault(); find(); } } });
  const language = select(["es", "en", "ca", "pt", "fr", "it", "de"].map((key) => [key, code("languages", key)]), LANG);
  const draw = () => fill(attached, draft.sources.length > 0 && [h("h3", {}, t("compose.attached")), h("ul", { class: "plain" }, draft.sources.map((s) => h("li", {}, link(s.title, s.url, { target: "_blank", rel: "noopener noreferrer" }), " ", quiet(t("compose.detach"), () => { draft.sources = draft.sources.filter((o) => o !== s); draw(); }, { "aria-label": t("compose.detach_label", { name: s.title }) }))))]);
  const go = quiet(t("compose.search"), () => find());
  async function find() {
    await attempt(go, async () => {
      fill(results, h("p", { class: "help" }, t("literature.searching")));
      let items;
      try {
        ({ items } = await api(`/studio/sources/encyclopedia?q=${encodeURIComponent(query.value.trim())}&language=${language.value}`));
      } catch (error) { fill(results, failure(error)); return; }
      fill(results, items.length ? h("ul", { class: "extracts" }, items.map((item) => {
        const add = quiet(t("compose.attach"), () => {
          if (draft.sources.length >= 12) { toast(t("compose.too_many"), { problem: true }); return; }
          if (!draft.sources.some((s) => s.url === item.url)) draft.sources.push(item);
          fill(add, t("compose.attached_one"));
          add.disabled = true;
          draw();
        }, { "aria-label": t("compose.attach_label", { name: item.title }), disabled: draft.sources.some((s) => s.url === item.url) });
        return h("li", {}, h("h4", {}, link(item.title, item.url, { target: "_blank", rel: "noopener noreferrer" })), h("p", {}, item.text.slice(0, 420), item.text.length > 420 && "…"), add);
      })) : h("p", {}, t("literature.none_title")));
    });
  }
  draw();
  return h("div", { class: "encyclopedia" }, h("h3", {}, t("compose.sources")), h("p", { class: "help" }, t("compose.sources_help")), h("div", { class: "form inline" }, field(t("compose.sources_query"), query), field(t("compose.sources_language"), language), go), results, attached);
}

