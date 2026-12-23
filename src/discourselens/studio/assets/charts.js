/** Charts as plain SVG, drawn at the real width of their place. Every one has a table beside it. */

import { dated, fill, h, num, fixed, percent, pvalue, quiet, save, svg, t } from "./core.js";

const INK = "#1c2b23", SOFT = "#55635a", LINE = "#dce3da", SURFACE = "#fffefa";
/** Series colours in a fixed order, checked for colour-blind readers. */
export const SERIES = ["#1f6fa8", "#c4571d", "#2b8a5e", "#8a4fa0", "#a87a00", "#c2427a"];
const DASHES = [null, "7 4", "2 4", "10 3 2 3", "4 2", "1 3"];
const FONT = "system-ui, sans-serif";

const words = (x, y, content, props = {}) => svg("text", { x, y, fill: SOFT, "font-size": 12, "font-family": FONT, ...props }, content);
const rule = (x1, y1, x2, y2, props = {}) => svg("line", { x1, y1, x2, y2, stroke: LINE, ...props });
let ruler;
/** Width of a text in the chart font, measured rather than guessed. */
function width(content, size = 12) {
  ruler ??= document.createElement("canvas").getContext("2d");
  ruler.font = `${size}px ${FONT}`;
  return ruler.measureText(content).width;
}
function cut(content, room, size = 12) {
  let result = String(content);
  if (width(result, size) <= room) return result;
  while (result.length > 1 && width(`${result}…`, size) > room) result = result.slice(0, -1);
  return `${result.trimEnd()}…`;
}

// Tooltip ------------------------------------------------------------------ //

const tip = document.getElementById("tip");
function place(event) {
  const box = tip.getBoundingClientRect();
  const left = Math.min(event.clientX + 14, window.innerWidth - box.width - 8);
  const top = event.clientY + 18 + box.height > window.innerHeight ? event.clientY - box.height - 12 : event.clientY + 18;
  tip.style.left = `${Math.max(8, left)}px`;
  tip.style.top = `${Math.max(8, top)}px`;
}
const hide = () => { tip.hidden = true; };
window.addEventListener("scroll", hide, { passive: true, capture: true });
window.addEventListener("hashchange", hide);

/** Shows the exact values of a mark while the pointer is on it. lines: [value, name]. */
export function hint(node, lines) {
  node.addEventListener("pointermove", (event) => {
    fill(tip, (typeof lines === "function" ? lines(event) : lines).map(([value, name]) => h("p", {}, h("strong", {}, value), name && ` ${name}`)));
    tip.hidden = false;
    place(event);
  });
  node.addEventListener("pointerleave", hide);
  return node;
}

// Frame -------------------------------------------------------------------- //

/** A figure that redraws itself when its width changes, with its legend and a copy to keep. */
export function figure({ title, note, legend, name, draw }) {
  const host = h("div", { class: "plot" });
  let last = 0;
  const paint = (room) => {
    if (!room || Math.abs(room - last) < 2) return;
    last = room;
    const picture = draw(Math.floor(room));
    picture.setAttribute("role", "img");
    picture.setAttribute("aria-label", note ? `${title}. ${note}` : title);
    fill(host, picture);
  };
  new ResizeObserver(([entry]) => paint(entry.contentRect.width)).observe(host);
  const keep = () => {
    const copy = host.querySelector("svg").cloneNode(true);
    copy.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    copy.prepend(svg("rect", { width: "100%", height: "100%", fill: SURFACE }));
    save(`${name ?? "figure"}.svg`, new Blob([new XMLSerializer().serializeToString(copy)], { type: "image/svg+xml" }));
  };
  return h("figure", { class: "figure" }, h("figcaption", {}, h("strong", {}, title), note && h("span", {}, note)),
    legend && h("ul", { class: "legend" }, legend.map(([label, color, shape = "box", dash]) => h("li", {},
      svg("svg", { width: 22, height: 12, "aria-hidden": "true" }, shape === "line"
        ? svg("line", { x1: 1, x2: 21, y1: 6, y2: 6, stroke: color, "stroke-width": 2.5, "stroke-dasharray": dash })
        : shape === "dot" ? svg("circle", { cx: 11, cy: 6, r: 4.5, fill: color })
          : shape === "tick" ? svg("line", { x1: 11, x2: 11, y1: 1, y2: 11, stroke: color, "stroke-width": 2 })
            : svg("rect", { x: 4, y: 1, width: 14, height: 10, rx: 2, fill: color })), label))),
    host, h("p", { class: "tools" }, quiet(t("chart.save"), keep)));
}

const canvas = (w, height, ...content) => svg("svg", { width: w, height, viewBox: `0 0 ${w} ${height}` }, ...content);

/** Round steps between two values. */
function ticks(low, high, wanted = 5) {
  if (!(high > low)) return [low];
  const raw = (high - low) / wanted;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].find((m) => m * power >= raw) * power;
  const found = [];
  for (let v = Math.ceil(low / step - 1e-9) * step; v <= high + step * 1e-9; v += step) found.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return found;
}
const plain = (v) => num(v, Math.abs(v) >= 100 ? 0 : 3);

/** Room for the names on the left: what they need, never more than a share of the width. */
const gutter = (names, w, share = 0.38) => Math.min(Math.ceil(Math.max(...names.map((n) => width(n, 13)), 20)) + 14, Math.floor(w * share));

function name(row, y, room) {
  const label = words(room - 10, y, cut(row.label, room - 12, 13), { "text-anchor": "end", fill: INK, "font-size": 13 });
  hint(label, [[row.label]]);
  return row.href ? svg("a", { href: row.href, class: "mark-link" }, label) : label;
}

// Bars --------------------------------------------------------------------- //

/** Ranked amounts. rows: {label, value, href, tips} */
export function bars(rows, { title, note, name: file, format = plain, color = SERIES[0] }) {
  return figure({ title, note, name: file, draw: (w) => {
    const left = gutter(rows.map((r) => r.label), w);
    const top = Math.max(...rows.map((r) => r.value), 1e-9);
    const end = Math.max(...rows.map((r) => width(format(r.value)))) + 12;
    const scale = (v) => Math.max(1.5, (v / top) * (w - left - end));
    return canvas(w, rows.length * 25 + 6, rows.map((row, i) => {
      const y = i * 25 + 5;
      return hint(svg("g", {}, svg("rect", { x: 0, y: y - 3, width: w, height: 25, fill: "transparent" }), name(row, y + 13, left),
        svg("path", { d: tipped(left, y + 2, scale(row.value), 14), fill: color }),
        words(left + scale(row.value) + 7, y + 13, format(row.value), { fill: INK })), [[format(row.value), row.label], ...(row.tips ?? [])]);
    }), rule(left, 0, left, rows.length * 25 + 4, { stroke: "#a9b5aa" }));
  } });
}

/** A bar with a rounded end and a square base; a negative length grows to the left. */
function tipped(x, y, length, height) {
  const r = Math.min(4, Math.abs(length));
  const s = Math.sign(length) || 1;
  return `M${x} ${y}h${length - s * r}q${s * r} 0 ${s * r} ${r}v${height - 2 * r}q0 ${r} ${-s * r} ${r}h${-(length - s * r)}z`;
}

/** Two amounts that grow from one axis in opposite directions. rows: {label, left, right, extra} */
export function opposed(rows, { title, note, name: file, names, colors, extra }) {
  return figure({ title, note, name: file, legend: names.map((label, i) => [label, colors[i]]), draw: (w) => {
    const room = gutter(rows.map((r) => r.label), w, 0.36);
    const side = extra ? Math.max(...rows.map((r) => width(r.extra ?? "")), width(extra)) + 14 : 0;
    const most = Math.max(...rows.flatMap((r) => [r.left, r.right]), 1);
    const pad = 28;
    const leftMost = Math.max(...rows.map((r) => r.left)), rightMost = Math.max(...rows.map((r) => r.right));
    const unit = Math.min((w - room - side - 2 * pad) / Math.max(leftMost + rightMost, 1), 120 / most * 3);
    const axis = room + pad + leftMost * unit;
    const head = extra ? 20 : 4;
    return canvas(w, rows.length * 27 + head + 4,
      extra && words(w - 2, 12, extra, { "text-anchor": "end" }),
      rows.map((row, i) => {
        const y = head + i * 27;
        return hint(svg("g", {}, svg("rect", { x: 0, y, width: w, height: 27, fill: "transparent" }), name(row, y + 17, room),
          row.left > 0 && [svg("path", { d: tipped(axis - 1, y + 6, -Math.max(2, row.left * unit), 14), fill: colors[0] }), words(axis - row.left * unit - 7, y + 17, num(row.left), { "text-anchor": "end" })],
          row.right > 0 && [svg("path", { d: tipped(axis + 1, y + 6, Math.max(2, row.right * unit), 14), fill: colors[1] }), words(axis + row.right * unit + 7, y + 17, num(row.right))],
          extra && words(w - 2, y + 17, row.extra ?? "", { "text-anchor": "end", fill: INK })),
        [[num(row.left), names[0]], [num(row.right), names[1]], ...(extra ? [[row.extra, extra]] : [])]);
      }), rule(axis, head, axis, rows.length * 27 + head, { stroke: "#77857b" }));
  } });
}

// Estimates with their interval --------------------------------------------- //

/** rows: {label, value, low, high, p, href}. A log axis for ratios, where 1 means no difference. */
export function intervals(rows, { title, note, name: file, log = false, axis, reference = log ? 1 : 0 }) {
  return figure({ title, note, name: file, draw: (w) => {
    const usable = rows.filter((r) => Number.isFinite(r.value));
    const go = log ? (v) => Math.log(Math.max(v, 1e-6)) : (v) => v;
    const back = log ? Math.exp : (v) => v;
    // One enormous interval must not flatten the rest: it is cut and gets an arrow.
    const reach = log ? [Math.log(1 / 200), Math.log(200)] : [-Infinity, Infinity];
    const all = usable.flatMap((r) => [r.low ?? r.value, r.high ?? r.value, r.value]).map(go).concat(go(reference)).filter(Number.isFinite);
    const low = Math.max(reach[0], Math.min(...all)), high = Math.min(reach[1], Math.max(...all));
    const margin = (high - low || 1) * 0.06;
    const left = gutter(rows.map((r) => r.label), w, 0.34);
    const figureText = (r) => `${fixed(r.value)} (${r.low === undefined ? "—" : `${fixed(r.low)}; ${fixed(r.high)}`})`;
    const right = w > 560 ? Math.max(...usable.map((r) => width(figureText(r))), 40) + 16 : 10;
    const x = (v) => left + 8 + ((Math.min(high + margin, Math.max(low - margin, v)) - low + margin) / (high - low + 2 * margin)) * (w - left - right - 16);
    const bottom = rows.length * 28 + 8;
    const wanted = log ? [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100].filter((v) => go(v) >= low - margin && go(v) <= high + margin) : ticks(low, high, w > 500 ? 6 : 4);
    let edge = -Infinity;
    const marks = wanted.filter((v) => { const at = x(go(v)); if (at - edge < 34) return false; edge = at; return true; });
    return canvas(w, bottom + 38,
      marks.map((v) => [rule(x(go(v)), 4, x(go(v)), bottom), words(x(go(v)), bottom + 15, plain(v), { "text-anchor": "middle" })]),
      rule(x(go(reference)), 0, x(go(reference)), bottom, { stroke: SOFT, "stroke-width": 1.5, "stroke-dasharray": "6 4" }),
      words(left + (w - left - right) / 2, bottom + 33, axis, { "text-anchor": "middle" }),
      rows.map((row, i) => {
        const y = i * 28 + 18;
        if (!Number.isFinite(row.value)) return [name(row, y + 4, left), words(left + 12, y + 4, row.problem ?? "—")];
        const [a, b] = [x(go(row.low ?? row.value)), x(go(row.high ?? row.value))];
        const over = go(row.high ?? row.value) > high + margin, under = go(row.low ?? row.value) < low - margin;
        return hint(svg("g", {}, svg("rect", { x: 0, y: y - 14, width: w, height: 28, fill: "transparent" }), name(row, y + 4, left),
          svg("line", { x1: a, x2: b, y1: y, y2: y, stroke: SERIES[0], "stroke-width": 2 }),
          [[a, under, 1], [b, over, -1]].map(([at, cutOff, s]) => svg("path", { d: cutOff ? `M${at + s * 6} ${y - 4}L${at} ${y}L${at + s * 6} ${y + 4}` : `M${at} ${y - 4}v8`, fill: "none", stroke: SERIES[0], "stroke-width": 2 })),
          svg("rect", { x: x(go(row.value)) - 5, y: y - 5, width: 10, height: 10, fill: SERIES[0], stroke: SURFACE, "stroke-width": 2 }),
          right > 20 && words(w - 2, y + 4, figureText(row), { "text-anchor": "end", fill: INK })),
        [[fixed(row.value), row.label], [row.low === undefined ? "—" : `${fixed(row.low)}; ${fixed(row.high)}`, t("chart.interval")], ...(row.p === undefined || row.p === null ? [] : [[pvalue(row.p), t("chart.p")]])]);
      }));
  } });
}

// Time to an event ------------------------------------------------------------ //

/** Steps with their band, ticks where a unit ends without the event and how many are left below.
 *  The share falls (not yet, Kaplan-Meier) or rises (already, over all the units). */
export function survivalCurves(groups, { title, note, name: file, axis, rising }) {
  const label = (g) => g.group || t("chart.all_texts");
  const [value, ends, start] = rising ? ["share", "ended_at", 0] : ["survival", "censored_at", 1];
  return figure({ title, note, name: file, legend: [...groups.map((g, i) => [label(g), SERIES[i % 6], "line", DASHES[i % 6]]), [t(rising ? "chart.ended" : "chart.censored"), SOFT, "tick"]], draw: (w) => {
    const last = Math.max(...groups.map((g) => g.last), 1);
    const left = Math.max(46, Math.min(gutter(groups.map(label), w, 0.3), 170));
    const height = Math.min(330, Math.max(220, w * 0.42)), top = 10, right = 16;
    const x = (v) => left + (v / last) * (w - left - right);
    const y = (v) => top + (1 - v) * (height - top);
    const marks = ticks(0, last, w > 560 ? 6 : 3).filter((v) => v <= last);
    const riskAt = (g, time) => {
      const events = g.steps.filter((s) => s.time < time).reduce((sum, s) => sum + s.events, 0);
      return g.n - events - g[ends].filter((c) => c < time).length;
    };
    const step = (points, key) => points.reduce((d, p, i) => (i ? `${d}H${x(p.time)}V${y(p[key])}` : `M${x(p.time)} ${y(p[key])}`), "");
    const at = (g, time) => g.steps.filter((s) => s.time <= time).at(-1)?.[value] ?? start;
    const table = height + 58;
    return canvas(w, table + groups.length * 20 + 6,
      [0, 0.25, 0.5, 0.75, 1].map((v) => [rule(left, y(v), w - right, y(v), v === 0 ? { stroke: "#77857b" } : {}), words(left - 8, y(v) + 4, percent(v), { "text-anchor": "end" })]),
      marks.map((v) => [rule(x(v), height, x(v), height + 5, { stroke: "#77857b" }), words(x(v), height + 19, num(v), { "text-anchor": "middle" })]),
      words(w - right, height + 36, axis, { "text-anchor": "end" }),
      groups.map((g, i) => {
        const color = SERIES[i % 6];
        const points = [{ time: 0, [value]: start, low: start, high: start }, ...g.steps];
        const closing = { ...points.at(-1), time: g.last };
        const path = [...points, closing];
        const band = `${step(path, "high")}V${y(closing.low)}${path.slice().reverse().map((p, k, all) => (k === all.length - 1 ? "" : `H${x(p.time)}V${y(all[k + 1].low)}`)).join("")}H${x(0)}Z`;
        return [svg("path", { d: band, fill: color, opacity: 0.11 }),
          svg("path", { d: step(path, value), fill: "none", stroke: color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-dasharray": DASHES[i % 6] }),
          g[ends].map((c) => svg("line", { x1: x(c), x2: x(c), y1: y(at(g, c)) - 6, y2: y(at(g, c)) + 6, stroke: color, "stroke-width": 2 }))];
      }),
      words(0, table - 6, t(rising ? "chart.running" : "chart.at_risk"), { fill: INK, "font-weight": 600 }),
      groups.map((g, i) => [words(left - 14, table + 14 + i * 20, cut(label(g), left - 16), { "text-anchor": "end" }),
        marks.map((v) => words(x(v), table + 14 + i * 20, num(riskAt(g, v)), { "text-anchor": "middle", fill: INK }))]),
      hint(svg("rect", { x: left, y: top, width: Math.max(1, w - left - right), height: height - top, fill: "transparent" }), (event) => {
        const box = event.currentTarget.getBoundingClientRect();
        const time = Math.max(0, ((event.clientX - box.left) / box.width) * last);
        return [[num(time), axis], ...groups.map((g) => [percent(at(g, time)), label(g)])];
      }));
  } });
}

/** Sensitivity against false alarms, with the chosen cut. */
export function roc(result, { title, note, name: file }) {
  return figure({ title, note, name: file, draw: (room) => {
    const w = Math.min(room, 460), left = 48, bottom = 44, side = w - left - 12;
    const x = (v) => left + v * side, y = (v) => 10 + (1 - v) * side;
    const points = [{ x: 0, y: 0 }, ...result.points.map((p) => ({ x: 1 - p.specificity, y: p.sensitivity, p })), { x: 1, y: 1 }];
    const best = { x: 1 - result.best.specificity, y: result.best.sensitivity };
    const nearRight = best.x > 0.55;
    return canvas(w, side + 10 + bottom,
      [0, 0.25, 0.5, 0.75, 1].map((v) => [rule(x(0), y(v), x(1), y(v)), words(left - 7, y(v) + 4, num(v, 2), { "text-anchor": "end" }), words(x(v), y(0) + 16, num(v, 2), { "text-anchor": "middle" })]),
      svg("line", { x1: x(0), y1: y(0), x2: x(1), y2: y(1), stroke: SOFT, "stroke-width": 1.5, "stroke-dasharray": "6 4" }),
      svg("path", { d: points.map((p, i) => `${i ? "L" : "M"}${x(p.x)} ${y(p.y)}`).join(""), fill: "none", stroke: SERIES[0], "stroke-width": 2, "stroke-linejoin": "round" }),
      result.points.map((p) => hint(svg("circle", { cx: x(1 - p.specificity), cy: y(p.sensitivity), r: 4, fill: SERIES[0], stroke: SURFACE, "stroke-width": 1.5 }),
        [[num(p.cut, 3), t("chart.cut")], [percent(p.sensitivity), t("chart.sensitivity")], [percent(p.specificity), t("chart.specificity")]])),
      svg("circle", { cx: x(best.x), cy: y(best.y), r: 8, fill: "none", stroke: SERIES[1], "stroke-width": 2.5 }),
      words(x(best.x) + (nearRight ? -14 : 14), y(best.y) + 20, t("chart.best_cut", { cut: num(result.best.cut, 3) }), { fill: INK, "text-anchor": nearRight ? "end" : "start" }),
      words(x(0.5), y(0) + 36, t("chart.false_alarms"), { "text-anchor": "middle" }),
      svg("text", { transform: `translate(12 ${y(0.5)}) rotate(-90)`, "text-anchor": "middle", fill: SOFT, "font-size": 12, "font-family": FONT }, t("chart.sensitivity")));
  } });
}

// Position and comparison ------------------------------------------------------- //

/** One stroke per occurrence, from the beginning to the end of each text. */
export function barcode(result, { title, note, name: file }) {
  return figure({ title, note, name: file, legend: result.series.length > 1 && result.texts.length > 1 ? result.series.map((s, i) => [s.label, SERIES[i % 6]]) : null, draw: (w) => {
    const single = result.texts.length === 1;
    const rows = single ? result.series.map((s, i) => ({ label: s.label, count: s.counts[0], found: s.positions[0], color: SERIES[i % 6] }))
      : result.texts.flatMap((text, n) => result.series.map((s, i) => ({ label: i ? "" : text, count: s.counts[n], found: s.positions[n], color: SERIES[i % 6], last: i === result.series.length - 1, series: s.label })));
    const left = gutter(rows.map((r) => r.label), w, 0.32), right = 42;
    const x = (v) => left + v * (w - left - right);
    let y = 4;
    const drawn = rows.map((row) => {
      const at = y;
      y += single || row.last ? 34 : 24;
      return hint(svg("g", {}, svg("rect", { x: left, y: at, width: Math.max(1, w - left - right), height: 20, fill: "#eef1ea" }), row.label && name(row, at + 14, left),
        row.found.map((p) => svg("line", { x1: x(p), x2: x(p), y1: at, y2: at + 20, stroke: row.color, "stroke-width": 1.5 })),
        words(w - 2, at + 14, num(row.count), { "text-anchor": "end", fill: INK })), [[num(row.count), row.series ?? row.label]]);
    });
    return canvas(w, y + 18, drawn, words(left, y + 12, t("chart.beginning")), words(w - right, y + 12, t("chart.end"), { "text-anchor": "end" }));
  } });
}

/** Every text is a point; the diamond is the mean of its group, with its interval. */
export function strips(groups, { title, note, name: file, axis }) {
  return figure({ title, note, name: file, draw: (w) => {
    const top = Math.max(...groups.flatMap((g) => [...g.rates, g.interval?.[1] ?? 0]), 1);
    const left = gutter(groups.map((g) => g.group), w, 0.34);
    const x = (v) => left + 10 + (v / top) * (w - left - 26);
    const bottom = groups.length * 54 + 4;
    return canvas(w, bottom + 38, ticks(0, top, w > 500 ? 5 : 3).map((v) => [rule(x(v), 0, x(v), bottom), words(x(v), bottom + 15, num(v), { "text-anchor": "middle" })]),
      words(x(top / 2), bottom + 33, axis, { "text-anchor": "middle" }),
      groups.map((g, i) => {
        const y = i * 54 + 26;
        return [name({ label: g.group }, y + 4, left), g.interval && svg("line", { x1: x(g.interval[0]), x2: x(g.interval[1]), y1: y + 13, y2: y + 13, stroke: INK, "stroke-width": 2 }),
          g.rates.map((v) => hint(svg("circle", { cx: x(v), cy: y - 4, r: 5, fill: SERIES[0], "fill-opacity": 0.75, stroke: SURFACE, "stroke-width": 1.5 }), [[num(v, 1), axis]])),
          hint(svg("path", { d: `M${x(g.mean_rate)} ${y + 6}l7 7l-7 7l-7 -7z`, fill: INK }), [[num(g.mean_rate, 1), t("chart.mean")]])];
      }));
  } });
}

/** One point per text at its date, and a line through the mean of each date. series: {label, points: [{date, value, name}]} */
export function timeline(series, { title, note, name: file, axis }) {
  const at = ({ date: [year, month, day] }) => year + (Math.max(month, 1) - 1) / 12 + (Math.max(day, 1) - 1) / 372;
  return figure({ title, note, name: file, legend: series.length > 1 ? series.map((s, i) => [s.label, SERIES[i % 6], "line", DASHES[i % 6]]) : null, draw: (w) => {
    const points = series.flatMap((s) => s.points).sort((a, b) => at(a) - at(b));
    const [first, last] = [at(points[0]), at(points.at(-1))];
    const top = Math.max(...points.map((p) => p.value), 1), marks = ticks(0, top, 4);
    const left = Math.max(...marks.map((v) => width(num(v)))) + 32, right = 42, height = Math.min(300, Math.max(200, w * 0.38));
    const x = (v) => left + 8 + ((v - first) / (last - first)) * (w - left - right - 8);
    const y = (v) => 10 + (1 - v / top) * (height - 10);
    let edge = -Infinity;
    const days = points.filter((p) => { const half = width(dated(p.date)) / 2; if (x(at(p)) - half < edge + 10) return false; edge = x(at(p)) + half; return true; });
    return canvas(w, height + 28,
      marks.map((v) => [rule(left, y(v), w - right + 8, y(v), v === 0 ? { stroke: "#77857b" } : {}), words(left - 7, y(v) + 4, num(v), { "text-anchor": "end" })]),
      days.map((p) => [rule(x(at(p)), height, x(at(p)), height + 5, { stroke: "#77857b" }), words(x(at(p)), height + 20, dated(p.date), { "text-anchor": "middle" })]),
      words(0, 0, axis, { transform: `translate(12 ${y(top / 2)}) rotate(-90)`, "text-anchor": "middle" }),
      series.map((s, i) => {
        const color = SERIES[i % 6], means = new Map();
        for (const p of s.points) means.set(at(p), [...(means.get(at(p)) ?? []), p.value]);
        const path = [...means].sort(([a], [b]) => a - b).map(([v, all], n) => `${n ? "L" : "M"}${x(v)} ${y(all.reduce((sum, value) => sum + value, 0) / all.length)}`).join("");
        return [svg("path", { d: path, fill: "none", stroke: color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-dasharray": DASHES[i % 6] }),
          s.points.map((p) => hint(svg("circle", { cx: x(at(p)), cy: y(p.value), r: 5, fill: color, "fill-opacity": 0.75, stroke: SURFACE, "stroke-width": 1.5 }), [[num(p.value, 1), axis], [dated(p.date), p.name]]))];
      }));
  } });
}

/** Texts joined by how close their style is: the further right they join, the less alike. */
export function tree(texts, merges, { title, note, name: file }) {
  return figure({ title, note, name: file, draw: (w) => {
    // Leaves in the order that keeps branches from crossing.
    const last = merges.at(-1);
    const order = [...last.left, ...last.right];
    const expand = (members) => {
      const merge = merges.find((m) => m.left.length + m.right.length === members.length && [...m.left, ...m.right].every((n) => members.includes(n)));
      return merge && members.length > 1 ? [...expand(merge.left), ...expand(merge.right)] : members;
    };
    const leaves = expand(order);
    const left = gutter(texts, w, 0.42);
    const most = last.height || 1;
    const x = (v) => left + (v / most) * (w - left - 14);
    const bottom = leaves.length * 26;
    const nodes = new Map(leaves.map((n, i) => [n, { x: left, y: i * 26 + 13 }]));
    const key = (members) => [...members].sort().join("\u0000");
    const clusters = new Map(leaves.map((n) => [key([n]), nodes.get(n)]));
    const lines = merges.map((m) => {
      const [a, b] = [clusters.get(key(m.left)), clusters.get(key(m.right))];
      const at = x(m.height);
      clusters.set(key([...m.left, ...m.right]), { x: at, y: (a.y + b.y) / 2 });
      return hint(svg("path", { d: `M${a.x} ${a.y}H${at}V${b.y}H${b.x}`, fill: "none", stroke: SERIES[0], "stroke-width": 2 }), [[fixed(m.height, 3), t("chart.distance")]]);
    });
    return canvas(w, bottom + 38, ticks(0, most, 4).map((v) => [rule(x(v), 0, x(v), bottom), words(x(v), bottom + 15, num(v, 2), { "text-anchor": "middle" })]),
      lines, leaves.map((n) => name({ label: n }, nodes.get(n).y + 4, left)), words(w - 14, bottom + 33, t("chart.distance"), { "text-anchor": "end" }));
  } });
}

/** Texts and words on the two axes that separate them most. */
export function map(texts, words_, ca, { title, note, name: file }) {
  return figure({ title, note, name: file, legend: [[t("chart.text"), SERIES[0], "dot"], [t("chart.word"), SOFT, "box"]], draw: (w) => {
    const height = Math.min(460, Math.max(300, w * 0.6));
    const points = [...ca.rows.map((p, i) => ({ p, label: texts[i], text: true })), ...ca.columns.map((p, i) => ({ p, label: words_[i] }))].map((d) => ({ ...d, a: d.p[0] ?? 0, b: d.p[1] ?? 0 }));
    const [ax, bx] = [Math.max(...points.map((d) => Math.abs(d.a)), 1e-6), Math.max(...points.map((d) => Math.abs(d.b)), 1e-6)];
    const x = (v) => w / 2 + (v / ax) * (w / 2 - 60), y = (v) => height / 2 - (v / bx) * (height / 2 - 24);
    const taken = [];
    const free = (box) => taken.every((o) => box[2] < o[0] || box[0] > o[2] || box[3] < o[1] || box[1] > o[3]);
    return canvas(w, height + 22, rule(0, height / 2, w, height / 2), rule(w / 2, 0, w / 2, height),
      points.map((d) => {
        const px = x(d.a), py = y(d.b), content = cut(d.label, 130), wide = width(content, 12);
        const box = d.text ? [px + 7, py - 8, px + 11 + wide, py + 6] : [px - wide / 2, py - 8, px + wide / 2, py + 6];
        const flip = d.text && box[2] > w;
        if (flip) { box[0] = px - 11 - wide; box[2] = px - 7; }
        const room = free(box);
        if (room) taken.push(box);
        return hint(svg("g", {}, svg("rect", { x: px - 12, y: py - 12, width: 24, height: 24, fill: "transparent" }),
          d.text ? svg("circle", { cx: px, cy: py, r: 5, fill: SERIES[0], stroke: SURFACE, "stroke-width": 2 }) : !room && svg("circle", { cx: px, cy: py, r: 2, fill: SOFT }),
          room && words(d.text ? (flip ? px - 9 : px + 9) : px, py + 4, content, { "text-anchor": d.text ? (flip ? "end" : "start") : "middle", fill: d.text ? INK : SOFT, "font-weight": d.text ? 600 : 400 })), [[d.label]]);
      }),
      words(w - 2, height + 16, ca.explained.map((v, i) => t("chart.axis", { n: i + 1, share: percent(v) })).join(" · "), { "text-anchor": "end" }));
  } });
}

/** A strip with the share of each part, to see at a glance if a word is spread or concentrated. */
export function spread(parts, names) {
  const top = Math.max(...parts, 1);
  const each = Math.min(12, 96 / parts.length);
  return svg("svg", { width: Math.ceil(each * parts.length), height: 18, role: "img", "aria-label": parts.map((v, i) => `${names[i]}: ${v}`).join("; ") },
    parts.map((v, i) => svg("rect", { x: i * each, y: v ? 17 - Math.max(2, (v / top) * 16) : 16, width: Math.max(1, each - 1.5), height: v ? Math.max(2, (v / top) * 16) : 1, fill: v ? SERIES[0] : "#a9b5aa" })));
}
