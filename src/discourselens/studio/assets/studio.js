/** Start of the studio: navigation, session and the view of each address. */

import { LANG, LANGUAGES, button, events, failure, fill, h, link, openPicker, quiet, refresh, request, selection, t, tn, toast, workspace } from "./core.js";
import { compare } from "./compare.js";
import { closePanel } from "./evidence.js";
import { index as labIndex, tool as labTool } from "./lab.js";
import { connections, literature, method } from "./library.js";
import { answers } from "./answers.js";
import { reading } from "./reading.js";
import { newScreening, screenings } from "./screening.js";
import { compose, studies } from "./studies.js";
import { study } from "./study.js";
import { texts } from "./texts.js";

const main = document.getElementById("main");
const side = document.getElementById("side");

/** Address after #: its parts and its query. */
function address() {
  const [path, query = ""] = location.hash.replace(/^#\/?/, "").split("?");
  return { parts: path.split("/").filter(Boolean).map(decodeURIComponent), query: new URLSearchParams(query) };
}

const NAVIGATION = ["texts", "screening", "analysis", "lab", "literature", "method", "connections"];

function view(parts, query) {
  const [area, id, detail] = parts;
  if (area === "texts") return texts;
  if (area === "screening") return !id ? screenings : id === "new" ? newScreening : id === "compare" ? (host) => compare(host, query.get("ids") ?? "") : (host) => answers(host, id, detail === "answers");
  if (area === "analysis") return !id ? studies : id === "new" ? compose : (host) => study(host, id, detail, query);
  if (area === "reading" && id) return (host) => reading(host, id, query);
  if (area === "lab") return id ? (host) => labTool(host, id, query) : labIndex;
  return { literature, method, connections }[area];
}

let leave = null;
let shown = "";
async function navigate() {
  const { parts, query } = address();
  const chosen = view(parts, query);
  if (!chosen) {
    location.replace("#/texts");
    return;
  }
  // Tabs of one analysis share the page: the reader keeps the place and the focus.
  const place = parts.slice(0, 2).join("/");
  const inside = parts[0] === "analysis" && parts[1] && parts[1] !== "new" && place === shown;
  if (inside && leave?.tab) {
    leave.tab(parts[2], query);
    return;
  }
  shown = place;
  leave?.stop?.();
  leave = null;
  closePanel({ silent: true });
  document.querySelectorAll("#toasts .problem").forEach((note) => note.remove());
  side.classList.remove("open");
  side.querySelector(".menu")?.setAttribute("aria-expanded", "false");
  for (const item of side.querySelectorAll("nav a")) {
    const area = parts[0] === "reading" ? "texts" : parts[0];
    if (item.dataset.area === area) item.setAttribute("aria-current", parts.length > 1 ? "true" : "page"); else item.removeAttribute("aria-current");
  }
  const host = h("div", { class: `view view-${parts[0]}` });
  fill(main, host);
  window.scrollTo(0, 0);
  try {
    const stop = await chosen(host);
    if (host.isConnected) leave = typeof stop === "function" ? { stop } : stop ?? null; else (stop?.stop ?? stop)?.();
  } catch (error) {
    if (host.isConnected) fill(host, failure(error, navigate));
  }
  const heading = host.querySelector("h1");
  document.title = heading ? `${heading.textContent} · ${t("app.title")}` : t("app.title");
  if (started) main.focus({ preventScroll: true });
  started = true;
}
let started = false;

function chosenTexts() {
  const all = workspace.documents.length;
  const documents = selection.documents();
  return h("section", { class: "chosen", "aria-label": t("selection.title") },
    h("p", {}, h("strong", {}, t("selection.count", { n: documents.length, total: all })),
      h("span", { class: "names" }, documents.length ? documents.slice(0, 2).map((d) => d.name).join(", ") + (documents.length > 2 ? ` ${tn("selection.more", documents.length - 2)}` : "") : t("selection.nothing"))),
    all > 0 && quiet(t("selection.change"), openPicker));
}

function shell() {
  const menu = quiet(t("nav.menu"), () => {
    const open = side.classList.toggle("open");
    menu.setAttribute("aria-expanded", String(open));
  }, { class: "menu", "aria-expanded": "false", "aria-controls": "navigation" });
  const place = h("div", { class: "chosen-place" });
  fill(side, link(h("span", {}, "Discourse", h("em", {}, "Lens")), "#/texts", { class: "brand", "aria-label": t("nav.home") }), place, menu,
    h("div", { class: "folded", id: "navigation" },
      h("nav", { "aria-label": t("nav.label") }, h("ul", {}, NAVIGATION.map((area) => h("li", {}, link(t(`nav.${area}`), `#/${area}`, { data: { area } }))))),
      h("div", { class: "foot" }, link(t("nav.conversation"), "/"),
        h("div", { class: "languages", role: "group", "aria-label": t("nav.language") }, Object.entries(LANGUAGES).map(([code, name]) =>
          h("button", { type: "button", lang: code, "aria-pressed": String(code === LANG), onclick: () => {
            document.cookie = `dl_lang=${code}; path=/; max-age=31536000; SameSite=Lax`;
            const next = new URL(location.href);
            next.searchParams.delete("lang");
            history.replaceState(null, "", next);
            location.reload();
          } }, name))),
        quiet(t("nav.sign_out"), signOut))));
  const update = () => fill(place, chosenTexts());
  events.addEventListener("selection", update);
  events.addEventListener("workspace", update);
  update();
}

async function signOut() {
  try {
    await request("/auth/logout", { method: "POST" });
    sessionStorage.removeItem("discourselens-web-token");
    location.assign("/");
  } catch (error) {
    toast(error.message, { problem: true });
  }
}

let signedOut = false;
function askToSignIn() {
  if (signedOut) return;
  signedOut = true;
  window.removeEventListener("hashchange", navigate);
  leave?.stop?.();
  closePanel({ silent: true });
  document.body.classList.add("signed-out");
  fill(main, h("div", { class: "view" }, h("div", { class: "empty" }, h("h1", {}, t("session.title")), h("p", {}, t("session.body")),
    h("p", { class: "actions" }, link(t("session.open"), "/", { class: "button" }), quiet(t("session.reload"), () => location.reload())))));
}
events.addEventListener("signed-out", askToSignIn);

async function start() {
  try {
    await refresh();
  } catch (error) {
    if (!signedOut) fill(main, h("div", { class: "view" }, failure(error, start)));
    return;
  }
  shell();
  if (!location.hash) history.replaceState(null, "", "#/texts");
  window.addEventListener("hashchange", navigate);
  await navigate();
}
document.querySelector(".skip").addEventListener("click", (event) => { event.preventDefault(); main.focus(); });
start();
