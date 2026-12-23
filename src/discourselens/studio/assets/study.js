/** One analysis: its progress, its essay and its propositions. The other views are in views.js. */

import { SECTIONS, api, attempt, button, capital, code, codeKeys, confirm, documentBy, download, failure, fill, h, link, loading, num, prose, quiet, refresh, select, t, tn, toast, uid, workspace } from "./core.js";
import { cites, closePanel, decide, showEvidence } from "./evidence.js";
import { actors, beside, data, findings, ideology, linkCodes, methodOf, pending, silences } from "./views.js";

const TABS = { essay, findings, ideology, actors, silences, propositions, data, method: methodOf };

export const stageName = (task, total) => {
  const [kind, detail] = String(task).split(":");
  if (kind === "essay") return t("stage.essay", { title: SECTIONS[detail] ?? detail });
  return t(`stage.${kind}`, { n: Number(detail) + 1, total: total ?? "" });
};

export async function study(host, id, first, query) {
  const place = h("div");
  fill(host, place);
  const results = await loading(place, t("study.loading"), () => api(`/studio/studies/${id}/results`), () => window.dispatchEvent(new Event("hashchange")));
  if (!results) return null;

  const context = { id, results, propositions: new Map(), documents: results.study.revision_ids.length, stale: false,
    address: (pid) => `#/analysis/${id}/${tab}?p=${pid}`,
    changed: (next) => { context.stale = true; body.dispatchEvent(new CustomEvent("reviewed", { detail: next })); } };
  const take = (answer) => { context.results = answer; context.propositions = new Map(answer.propositions.map((p) => [p.id, p])); context.stale = false; };
  take(results);
  let tab = first in TABS ? first : "essay";

  const head = h("header", { class: "page-head study-head" });
  const state = h("div", { class: "progress-place", "aria-live": "polite" });
  const tabs = h("nav", { class: "tabs", "aria-label": t("study.views") });
  const body = h("div", { class: "study-body" });
  fill(place, head, state, tabs, body);

  function frame() {
    const { study: s } = context.results;
    const names = s.revision_ids.map((rid) => documentBy(rid)?.name).filter(Boolean);
    fill(head, h("div", {}, h("h1", {}, s.title), h("p", { class: "lead" }, names.slice(0, 3).join(", ") + (names.length > 3 ? ` ${tn("selection.more", names.length - 3)}` : "")), s.config.question && h("p", { class: "question" }, s.config.question)), actionsOf(s));
    fill(tabs, h("ul", {}, Object.keys(TABS).map((key) => h("li", {}, link(t(`study.tab.${key}`), `#/analysis/${id}/${key}`, key === tab ? { "aria-current": "page" } : {})))));
    tabs.querySelector("[aria-current]")?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
    fill(state, progress(s));
  }
  async function draw({ keep = false } = {}) {
    const top = window.scrollY;
    if (context.stale) {
      const answer = await loading(body, t("study.loading"), () => api(`/studio/studies/${id}/results`), draw);
      if (!answer) return;
      take(answer);
    }
    body.className = `study-body tab-${tab}`;
    fill(body);
    TABS[tab](body, context);
    if (tab !== "propositions") linkCodes(context, body);
    if (keep) window.scrollTo(0, top);
  }
  function open(pid) {
    if (context.propositions.has(pid)) showEvidence(context, pid, { from: body.querySelector(`[data-id="${CSS.escape(pid)}"]`) });
  }

  // Actions of the page: export, do again from a stage, delete.
  function menu(label, ...items) {
    const box = h("details", { class: "menu-button", onkeydown: (event) => { if (event.key === "Escape") { event.stopPropagation(); box.open = false; box.querySelector("summary").focus(); } },
      onfocusout: (event) => { if (event.relatedTarget && !box.contains(event.relatedTarget)) box.open = false; } }, h("summary", { class: "button quiet" }, label), h("div", { class: "menu-items" }, items));
    return box;
  }
  function actionsOf(s) {
    const formats = [["docx", "word"], ["pdf", "pdf"], ["html", "html"], ["md", "markdown"]];
    const stages = s.progress.stages.filter((name) => !["context", "hypothesis"].includes(name));
    const from = select(stages.map((name) => [name, capital(stageName(name))]), "findings", { "aria-label": t("study.redo_from") });
    return h("div", { class: "actions" }, context.propositions.size > 0 && menu(t("study.export"), h("p", { class: "help" }, t("study.export_help")), formats.map(([fmt, key]) => quiet(t(`study.${key}`), (event) => attempt(event.currentTarget, () => download(`/studio/studies/${id}/report.${fmt}`, `${id}.${fmt}`))))),
      menu(t("study.more"), stages.length > 0 && [h("p", { class: "help" }, t("study.redo_help")), from, quiet(t("study.redo"), (event) => redo(event.currentTarget, from.value))], quiet(t("study.delete"), (event) => remove(event.currentTarget), { class: "danger" })));
  }
  async function redo(control, stage) {
    if (!(await confirm({ title: t("study.redo_title", { stage: stageName(stage) }), body: t("study.redo_body"), action: t("study.redo") }))) return;
    await attempt(control, async () => { await api(`/studio/studies/${id}/reopen/${stage}`, { method: "POST" }); context.stale = true; await draw(); frame(); });
  }
  async function remove(control) {
    if (!(await confirm({ title: t("study.delete_title", { name: context.results.study.title }), body: t("study.delete_body"), action: t("study.delete") }))) return;
    await attempt(control, async () => { await api(`/studio/studies/${id}`, { method: "DELETE" }); await refresh(); location.hash = "#/analysis"; toast(t("study.deleted")); });
  }

  // Progress: what it is doing, and how to go on when it stops.
  function progress(s) {
    if (s.status === "done") return null;
    const p = s.progress;
    const preset = workspace.presets.find((o) => o.name === s.config.preset) ?? workspace.presets.find((o) => o.name === workspace.default_preset);
    const send = (label) => button(label, (event) => attempt(event.currentTarget, async () => update(await api(`/studio/studies/${id}/run`, { method: "POST", body: { preset: preset?.name ?? "", egress_acknowledged: true } }))));
    const consent = preset && h("p", { class: "help" }, t("study.sends", { model: preset.model, provider: preset.provider }));
    const next = p.next[0] ? stageName(p.next[0], p.segments) : "";
    const message = { running: t("study.now", { task: next }), paused: t("study.paused", { task: next }), ready: t("study.ready", { task: next }), error: t("study.stopped", { task: next }) }[s.status] ?? next;
    const byAssistant = s.mode === "host" && s.status !== "running";
    return h("section", { class: `progress ${s.status}`, "aria-label": t("study.progress") },
      h("p", {}, h("strong", {}, message)),
      h("progress", { max: p.total, value: p.done, "aria-label": t("study.progress") }), h("p", { class: "help" }, t("study.counts", { done: num(p.done), total: num(p.total), read: num(p.segments_done), segments: num(p.segments) })),
      s.status === "error" && s.error && h("p", { class: "cause" }, s.error), s.status === "error" && h("p", {}, t("study.error_help")),
      byAssistant && h("p", {}, t("study.host_help", { title: s.title }), " ", link(t("study.host_link"), "#/connections")),
      h("p", { class: "actions" }, s.status === "running" ? quiet(t("study.pause"), (event) => attempt(event.currentTarget, async () => { update(await api(`/studio/studies/${id}/pause`, { method: "POST" })); toast(t("study.pausing")); }))
        : preset ? send(t(byAssistant ? "study.continue_here" : s.status === "ready" ? "study.start" : "study.resume")) : !byAssistant && link(t("study.connect_model"), "/")),
      s.status !== "running" && consent);
  }

  let timer = null;
  function update(s) {
    const before = context.results.study;
    const advanced = s.progress.done !== before.progress.done || s.status !== before.status;
    context.results.study = s;
    if (advanced) {
      frame();
      context.stale = true;
      const busy = body.contains(document.activeElement) || document.body.classList.contains("panel-open");
      if (busy && s.status !== "done") state.append(h("p", {}, quiet(t("study.show_new"), (event) => { event.currentTarget.remove(); draw({ keep: true }); }))); else draw({ keep: true });
      if (s.status === "done" && before.status === "running") { toast(t("study.finished")); refresh(); }
    }
    clearTimeout(timer);
    if (s.status === "running") timer = setTimeout(poll, 4000);
  }
  async function poll() {
    try {
      update(await api(`/studio/studies/${id}`));
    } catch (error) {
      if (error.status === 401 || error.status === 404) return;
      timer = setTimeout(poll, 10_000);
    }
  }

  try { frame(); await draw(); } catch (error) { fill(body, failure(error, draw)); }
  if (results.study.status === "running") timer = setTimeout(poll, 4000);
  if (query.get("p")) open(query.get("p"));
  return {
    stop: () => clearTimeout(timer),
    tab: async (next, q) => {
      const target = next in TABS ? next : "essay";
      if (target !== tab) {
        closePanel({ silent: true });
        tab = target;
        frame();
        await draw();
        const rest = place.getBoundingClientRect().top + window.scrollY;
        if (window.scrollY > rest + head.offsetHeight) window.scrollTo(0, rest + head.offsetHeight + state.offsetHeight);
      }
      if (q.get("p")) open(q.get("p"));
    },
  };
}

// Essay ------------------------------------------------------------------------ //

function essay(host, context) {
  const { essay: sections, findings: found, hypothesis, study: s } = context.results;
  if (!sections.length) { fill(host, pending(context, "essay")); return; }
  const text = h("article", { class: "essay", lang: s.config.language });
  const places = [];
  const block = (title, ...content) => { const part = h("section", {}, h("h2", { tabindex: "-1" }, title), content); places.push([title, part]); text.append(part); return part; };
  if (found) text.append(h("p", { class: "thesis" }, found.macroproposition));
  const order = [];
  for (const section of sections) {
    const part = block(SECTIONS[section.key], prose(section.html));
    for (const anchor of part.querySelectorAll("a.cite")) {
      order.push(anchor.dataset.id);
      anchor.href = context.address(anchor.dataset.id);
      anchor.title = context.propositions.get(anchor.dataset.id)?.quote.slice(0, 140) ?? "";
    }
    if (section.manipulation) part.append(h("p", { class: "help" }, h("strong", {}, `${t("study.manipulation")} `), ["speaker", "recipients", "interests", "event", "defence"].map((key) => section.manipulation[key]).join(" "), " ", cites(context, section.manipulation.evidence)));
    if (section.problems.length) part.append(h("details", { class: "defects" }, h("summary", {}, tn("study.defects", section.problems.length)), h("ul", {}, section.problems.map((problem) => h("li", {}, problem)))));
  }
  if (hypothesis) block(t("study.hypothesis"), h("p", {}, h("em", {}, s.config.hypothesis)), h("p", {}, h("strong", {}, `${capital(code("hypothesis", hypothesis.verdict))}. `), hypothesis.text, " ", cites(context, hypothesis.evidence)), h("p", { class: "help" }, t("study.hypothesis_blind")));
  const passages = [...new Set(order)];
  text.addEventListener("click", (event) => {
    const anchor = event.target.closest("a.cite");
    if (!anchor || event.ctrlKey || event.metaKey || event.shiftKey || !passages.includes(anchor.dataset.id)) return;
    event.preventDefault();
    showEvidence(context, anchor.dataset.id, { ids: passages, from: anchor });
  });
  const reviewed = passages.filter((pid) => context.propositions.get(pid)?.review).length;
  fill(host, h("div", { class: "with-side" }, text, beside(t("study.contents"), places, h("p", { class: "help" }, t("study.citations_help")), h("p", { class: "help" }, t("study.citations_count", { n: num(passages.length), reviewed: num(reviewed) })))));
}

// Propositions: filters and quick review ----------------------------------------- //

const filters = { text: "", actor: "", issue: "", device: "", voice: "", category: "", review: "", check: "" };

function propositions(host, context) {
  const all = [...context.propositions.values()];
  if (!all.length) { fill(host, pending(context, "propositions")); return; }
  const coded = context.results.tables?.coding;
  const groups = { actor: new Map(coded?.actors.map((a) => [a.actor, new Set(a.ids)])), issue: new Map(coded?.issues.map((i) => [i.issue, new Set(i.ids)])) };
  const unfit = new Set(coded?.contradictions);
  if (!unfit.size) filters.check = "";
  const present = (values) => new Set(all.flatMap(values));
  const choose = (key, options) => {
    if (filters[key] && !options.some(([value]) => value === filters[key])) filters[key] = "";
    return h("label", {}, h("span", {}, t(`propositions.${key}`)), select([["", t("propositions.any")], ...options], filters[key], { onchange: (event) => { filters[key] = event.target.value; shown = 60; draw(); } }));
  };
  const coding = (group, used) => codeKeys(group).filter((key) => used.has(key)).map((key) => [key, capital(code(group, key))]);
  const search = h("input", { type: "search", value: filters.text, oninput: () => { filters.text = search.value; draw(); } });
  const count = h("p", { class: "count", role: "status" });
  const list = h("div", { class: "propositions", role: "listbox", tabindex: "0", "aria-label": t("study.tab.propositions") });
  const more = h("p", { class: "more" });
  let shown = 60, current = null, rows = [];

  const passes = (p) => {
    const f = filters, needle = f.text.trim().toLocaleLowerCase();
    return (!f.actor || groups.actor.get(f.actor)?.has(p.id) || p.actors.some((a) => a.name === f.actor)) && (!f.issue || groups.issue.get(f.issue)?.has(p.id) || p.issue === f.issue)
      && (!f.device || p.devices.some((d) => d.code === f.device)) && (!f.voice || p.voice === f.voice) && (!f.category || p.category === f.category)
      && (!f.review || (p.review ?? "none") === f.review) && (!f.check || unfit.has(p.id)) && (!needle || `${p.quote} ${p.proposition} ${p.id}`.toLocaleLowerCase().includes(needle));
  };
  const item = (p) => h("div", { role: "option", id: `row-${p.id}`, class: p.review ?? "", "aria-selected": String(p.id === current), data: { id: p.id } },
    h("p", { class: "where" }, p.location, h("span", { class: "state" }, p.review ? t(`review.${p.review}`) : "")), h("div", {}, h("p", { class: "quote" }, p.quote), h("p", {}, p.proposition),
      h("p", { class: "help" }, [capital(code("voices", p.voice)), code("acts", p.act), p.actors.map((a) => a.name).join(", "), p.devices.map((d) => code("devices", d.code)).join(", ")].filter(Boolean).join(" · "))));

  function draw() {
    rows = [...context.propositions.values()].filter(passes);
    if (!rows.some((p) => p.id === current)) current = null;
    fill(count, t("propositions.count", { n: num(rows.length), total: num(all.length), reviewed: num([...context.propositions.values()].filter((p) => p.review).length) }));
    if (rows.length) fill(list, rows.slice(0, shown).map(item)); else fill(list, h("p", { class: "none" }, t("propositions.none")));
    fill(more, rows.length > shown && quiet(tn("propositions.more", Math.min(60, rows.length - shown)), () => { shown += 60; draw(); }));
    if (current) list.setAttribute("aria-activedescendant", `row-${current}`); else list.removeAttribute("aria-activedescendant");
  }
  const wide = window.matchMedia("(min-width: 1180px)");
  function pick(id, { open = wide.matches, focus = false, edit = false } = {}) {
    const place = rows.findIndex((p) => p.id === id);
    if (place < 0) return;
    if (place >= shown) { shown = place + 30; draw(); }
    list.querySelector("[aria-selected=true]")?.setAttribute("aria-selected", "false");
    current = id;
    const row = document.getElementById(`row-${id}`);
    row.setAttribute("aria-selected", "true");
    list.setAttribute("aria-activedescendant", row.id);
    row.scrollIntoView({ block: "nearest" });
    if (open) showEvidence(context, id, { from: list, focus, edit });
  }
  list.addEventListener("click", (event) => { const row = event.target.closest("[role=option]"); if (row && !String(getSelection())) { list.focus({ preventScroll: true }); pick(row.dataset.id, { open: true, focus: !wide.matches }); } });
  list.addEventListener("keydown", async (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const at = rows.findIndex((p) => p.id === current);
    const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
    const move = { ArrowDown: at + 1, j: at + 1, ArrowUp: at - 1, k: at - 1, Home: 0, End: rows.length - 1 }[key];
    if (move !== undefined) { event.preventDefault(); if (rows[move]) pick(rows[move].id); return; }
    if (!current) return;
    if (key === "Enter") { event.preventDefault(); pick(current, { open: true, focus: true }); }
    if (key === "e") { event.preventDefault(); pick(current, { open: true, focus: false, edit: true }); }
    if (key === "a" || key === "r") {
      event.preventDefault();
      const following = rows[at + 1]?.id;
      const id = current;
      try {
        await decide(context, id, { review: key === "a" ? "accepted" : "rejected" });
        if (following && document.activeElement === list) pick(following);
      } catch (error) { toast(error.message, { problem: true }); }
    }
  });
  const onreview = ({ detail: p }) => {
    const row = document.getElementById(`row-${p.id}`);
    if (row) { const next = item(p); next.setAttribute("aria-selected", String(p.id === current)); row.replaceWith(next); }
    rows = rows.map((other) => (other.id === p.id ? p : other));
    fill(count, t("propositions.count", { n: num(rows.length), total: num(all.length), reviewed: num([...context.propositions.values()].filter((o) => o.review).length) }));
  };
  if (host.onreview) host.removeEventListener("reviewed", host.onreview);
  host.onreview = onreview;
  host.addEventListener("reviewed", onreview);

  const help = uid("keys");
  list.setAttribute("aria-describedby", help);
  fill(host, h("div", { class: "filters" }, h("label", { class: "grow" }, h("span", {}, t("propositions.text")), search),
    choose("actor", [...groups.actor].map(([name]) => [name, name])), choose("issue", [...groups.issue].map(([name]) => [name, name])),
    choose("device", coding("devices", present((p) => p.devices.map((d) => d.code)))), choose("voice", coding("voices", present((p) => [p.voice]))), choose("category", coding("categories", present((p) => [p.category]))),
    choose("review", ["none", "accepted", "edited", "rejected"].map((key) => [key, t(`review.${key}`)])), unfit.size > 0 && choose("check", [["unfit", t("propositions.unfit")]])),
  h("div", { class: "list-head" }, count, h("p", { class: "help", id: help }, t("propositions.keys"))), h("div", { class: "with-side" }, h("div", {}, list, more), beside(t("evidence.title_empty"), [], h("p", { class: "help" }, t("propositions.pick")))));
  draw();
}
