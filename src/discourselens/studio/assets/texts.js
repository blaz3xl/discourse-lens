/** Documents: add them, describe them, choose them and delete them. */

import { attempt, api, button, code, confirm, day, details, empty, events, field, fill, h, link, num, quiet, refresh, request, select, selection, t, tn, toast, workspace } from "./core.js";

const EDITABLE = ["author", "date", "genre", "group", "source"];

export function texts(host) {
  const list = h("div", { class: "documents" });
  const progress = h("ul", { class: "uploads", "aria-live": "polite" });
  const file = h("input", { type: "file", multiple: true, class: "unseen", id: "upload", accept: ".pdf,.docx,.txt,.md,.html,.htm,.rtf,.odt,.csv", onchange: async () => {
    const files = [...file.files];
    file.value = "";
    await upload(files);
  } });
  const drop = h("div", { class: "drop", ondragover: (event) => { event.preventDefault(); drop.classList.add("over"); }, ondragleave: () => drop.classList.remove("over"),
    ondrop: (event) => { event.preventDefault(); drop.classList.remove("over"); upload([...event.dataTransfer.files]); } },
  h("p", { class: "actions" }, h("label", { for: "upload", class: "button" }, t("texts.upload")), file, quiet(t("texts.paste"), () => { paste.hidden = !paste.hidden; if (!paste.hidden) paste.querySelector("input").focus(); })),
  h("p", { class: "help" }, t("texts.upload_help")));
  const paste = pasteForm(async (name, body) => {
    await upload([new File([body], /\.\w{2,4}$/.test(name) ? name : `${name}.txt`, { type: "text/plain" })]);
  });

  async function upload(files) {
    const chosen = new Set(selection.ids());
    let added = false;
    for (const item of files) {
      const state = h("span", {}, t("texts.uploading"));
      const row = h("li", {}, h("strong", {}, item.name), " ", state);
      progress.append(row);
      try {
        const answer = await (await request("/api/documents", { method: "POST", raw: item, headers: { "Content-Type": "application/octet-stream", "X-Document-Filename": encodeURIComponent(item.name) } })).json();
        chosen.add(answer.document_id);
        added = true;
        if (answer.already_present) fill(state, t("texts.already"));
        else if (answer.warnings.length) fill(state, t("texts.uploaded_warnings", { items: answer.warnings.join(" ") }));
        else { fill(state, t("texts.uploaded")); setTimeout(() => row.remove(), 6000); }
      } catch (error) {
        row.classList.add("problem");
        fill(state, error.message);
      }
    }
    if (added) { await refresh(); selection.set([...chosen]); }
  }

  function draw() {
    const { documents } = workspace;
    if (!documents.length) {
      fill(list, empty(t("texts.empty_title"), t("texts.empty_body")));
      return;
    }
    const chosen = selection.ids().length;
    const all = h("input", { type: "checkbox", checked: chosen === documents.length, indeterminate: chosen > 0 && chosen < documents.length,
      onchange: (event) => selection.set(event.target.checked ? documents.map((d) => d.document_id) : []) });
    fill(list, h("div", { class: "documents-head" }, h("label", { class: "check" }, all, h("span", {}, t("selection.count", { n: chosen, total: documents.length }))),
      h("p", { class: "help" }, t("selection.help"))), h("ul", {}, documents.map(row)));
  }

  const editing = new Set();
  function row(d) {
    const box = h("input", { type: "checkbox", checked: selection.has(d.document_id), "aria-label": t("texts.choose", { name: d.name }), onchange: (event) => selection.toggle(d.document_id, event.target.checked) });
    const place = h("div");
    const edit = quiet(t("texts.edit"), () => {
      editing[editing.has(d.document_id) ? "delete" : "add"](d.document_id);
      open();
      if (editing.has(d.document_id)) place.querySelector("input").focus();
    }, { "aria-label": t("texts.edit_label", { name: d.name }) });
    const open = () => {
      const on = editing.has(d.document_id);
      edit.setAttribute("aria-expanded", String(on));
      fill(place, on && detailsForm(d, () => { editing.delete(d.document_id); open(); edit.focus(); }));
    };
    open();
    return h("li", {}, box, h("div", { class: "document" }, link(d.name, `#/reading/${d.document_id}`, { class: "title" }),
      h("p", {}, [details(d) || t("texts.no_details"), d.language && code("languages", d.language), t("texts.added", { date: day(d.created_at) })].filter(Boolean).join(" · "))),
    h("p", { class: "actions" }, link(t("texts.read"), `#/reading/${d.document_id}`, { class: "button quiet", "aria-label": t("texts.read_label", { name: d.name }) }), edit,
      quiet(t("texts.delete"), (event) => attempt(event.currentTarget, () => remove(d)), { class: "danger", "aria-label": t("texts.delete_label", { name: d.name }) })), place);
  }

  function detailsForm(d, close) {
    const inputs = Object.fromEntries(EDITABLE.map((key) => [key, h("input", { type: "text", value: d.details[key] ?? "", maxlength: 500, list: key === "group" ? "groups" : null })]));
    inputs.language = select([["", t("texts.language_auto")], ...workspace.languages.map((key) => [key, code("languages", key)])], d.details.language ?? "");
    const submit = h("button", { class: "button" }, t("texts.save"));
    return h("form", { class: "form details", onsubmit: (event) => {
      event.preventDefault();
      attempt(submit, async () => {
        await api(`/studio/documents/${d.document_id}/details`, { method: "PUT", body: Object.fromEntries(Object.entries(inputs).map(([key, input]) => [key, input.value.trim()])) });
        close();
        await refresh();
        toast(t("texts.saved"));
      });
    } }, h("datalist", { id: "groups" }, [...new Set(workspace.documents.map((o) => o.details.group).filter(Boolean))].map((g) => h("option", { value: g }))),
    Object.entries(inputs).map(([key, input]) => field(t(`texts.${key}`), input, { help: ["group", "date", "language"].includes(key) ? t(`texts.${key}_help`) : null })),
    h("p", { class: "actions wide" }, submit, quiet(t("app.cancel"), close)));
  }

  async function remove(d) {
    const used = workspace.studies.filter((s) => s.revision_ids.includes(d.revision_id)).length;
    const agreed = await confirm({ title: t("texts.delete_title", { name: d.name }), body: [t("texts.delete_body"), used ? tn("texts.delete_studies", used) : ""].join(" "), action: t("texts.delete_yes") });
    if (!agreed) return;
    // The route asks for the project of the conversation page that holds the document.
    const { items } = await api("/research-projects");
    for (const project of items) {
      const inside = await api(`/documents?limit=1000&research_project_id=${encodeURIComponent(project.id)}`);
      if (inside.items.some((item) => item.document_id === d.document_id)) {
        await api(`/research-projects/${encodeURIComponent(project.id)}/documents/${encodeURIComponent(d.document_id)}`, { method: "DELETE" });
        await refresh();
        toast(t("texts.deleted", { name: d.name }));
        return;
      }
    }
    throw new Error(t("texts.delete_missing"));
  }

  fill(host, h("header", { class: "page-head" }, h("h1", {}, t("texts.title")), h("p", { class: "lead" }, t("texts.lead"))), drop, paste, progress, list);
  draw();
  events.addEventListener("workspace", draw);
  events.addEventListener("selection", draw);
  return () => { events.removeEventListener("workspace", draw); events.removeEventListener("selection", draw); };
}

function pasteForm(onsave) {
  const name = h("input", { type: "text", required: true, maxlength: 180 });
  const body = h("textarea", { rows: 10, required: true });
  const count = h("p", { class: "help", "aria-live": "off" }, tn("texts.words", 0));
  body.addEventListener("input", () => fill(count, tn("texts.words", (body.value.match(/[\p{L}\p{N}]+/gu) ?? []).length)));
  const submit = h("button", { class: "button" }, t("texts.paste_save"));
  const form = h("form", { class: "form paste", hidden: true, onsubmit: (event) => {
    event.preventDefault();
    attempt(submit, async () => { await onsave(name.value.trim(), body.value); form.reset(); fill(count, tn("texts.words", 0)); form.hidden = true; });
  } }, field(t("texts.paste_name"), name, { wide: true }), field(t("texts.paste_body"), body, { wide: true }), count, h("p", { class: "actions wide" }, submit, quiet(t("app.cancel"), () => { form.hidden = true; })));
  return form;
}
