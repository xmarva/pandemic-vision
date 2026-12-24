"use strict";

const HOUR = 3600 * 1000;
const DAY = 24 * HOUR;

const METRICS = {
  people: { label: "People", color: "var(--people)" },
  with_mask: { label: "With a mask", color: "var(--ok)" },
  no_mask: { label: "Without a mask", color: "var(--violation)" },
  violations: { label: "Distance violations", color: "var(--violation)" },
};

const CHARTS = {
  masks: { metrics: ["with_mask", "no_mask"], draw: drawLines, key: "line" },
  distance: { metrics: ["people", "violations"], draw: drawBars, key: "bar" },
};

const NOT_TRACKED = "Not tracked in this mode";

const $ = (selector, root = document) => root.querySelector(selector);
const number = new Intl.NumberFormat("en-US");
const hourLabel = new Intl.DateTimeFormat("en-GB", { hour: "2-digit", minute: "2-digit" });
const dayLabel = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric" });
const dateTime = (date) => `${dayLabel.format(date)}, ${hourLabel.format(date)}`;

let data = null;
let range = "day";
let pollTimer = null;

/* Data */

// data.js calls this function. It is reloaded as a script because browsers
// do not let pages opened from disk fetch other files.
window.pandemicVision = (next) => {
  data = next;
  data.hours.forEach((hour) => {
    hour.time = new Date(hour.time);
    // Without person detection the only people we know about are the faces
    hour.people = Math.max(hour.people, hour.with_mask + hour.no_mask);
  });
  render();
};

function loadData() {
  const script = document.createElement("script");
  script.src = `data.js?${Date.now()}`;
  script.onload = script.onerror = () => {
    script.remove();
    clearTimeout(pollTimer);
    if (!data?.simulated) pollTimer = setTimeout(loadData, 1000 * Math.max(data?.interval ?? 5, 2));
  };
  document.head.append(script);
}

const startOfDay = (date) => new Date(date.getFullYear(), date.getMonth(), date.getDate());
const addDays = (date, days) => new Date(date.getFullYear(), date.getMonth(), date.getDate() + days);

function total(hours) {
  const sum = { people: 0, with_mask: 0, no_mask: 0, violations: 0 };
  for (const hour of hours) for (const metric in sum) sum[metric] += hour[metric];
  return sum;
}

// Both ranges end with the last recorded hour, so the page stays useful after closing time
function selectRange() {
  const last = data.hours.at(-1).time;
  const between = (from, to) => data.hours.filter(({ time }) => time >= from && time < to);

  if (range === "week") {
    const today = startOfDay(last);
    const start = addDays(today, -6);
    const days = Array.from({ length: 7 }, (_, i) => addDays(start, i));
    const slots = days.map((day) => slot(dayLabel.format(day), between(day, addDays(day, 1))));
    return { slots: trim(slots), current: between(start, addDays(today, 1)), previous: between(addDays(start, -7), start) };
  }

  const end = new Date(+last + HOUR);
  const start = new Date(+end - DAY);
  const slots = Array.from({ length: 24 }, (_, i) => {
    const time = new Date(+start + i * HOUR);
    return slot(hourLabel.format(time), between(time, new Date(+time + HOUR)));
  });
  return { slots: trim(slots), current: between(start, end), previous: between(new Date(+start - DAY), start) };
}

const slot = (label, hours) => ({ label, values: hours.length ? total(hours) : null });

function trim(slots) {
  const first = slots.findIndex(({ values }) => values);
  return slots.slice(first, slots.findLastIndex(({ values }) => values) + 1);
}

/* Page */

function render() {
  const hasData = Boolean(data?.hours.length);
  $("#empty").hidden = hasData;
  $("#dashboard").hidden = !hasData;
  renderStatus();
  if (!hasData) return;

  document.querySelectorAll("#range button").forEach((button) => {
    button.setAttribute("aria-pressed", button.dataset.range === range);
  });
  const { slots, current, previous } = selectRange();
  const from = current[0].time;
  const to = new Date(+current.at(-1).time + HOUR);
  $("#period").textContent = `${dateTime(from)} – ${from.toDateString() === to.toDateString() ? hourLabel.format(to) : dateTime(to)}`;
  $("#source").textContent = data.source;

  const sum = total(current);
  // History may come from an earlier run in another mode
  const tracked = {
    masks: data.mode !== "dist" || sum.with_mask + sum.no_mask > 0,
    distance: data.mode !== "masks" || sum.violations > 0,
  };
  renderTiles(sum, total(previous), tracked);
  renderShots(tracked);
  renderChart($('[data-chart="masks"]'), CHARTS.masks, tracked.masks ? slots : null);
  const { metrics, ...bars } = CHARTS.distance;
  renderChart($('[data-chart="distance"]'), { ...bars, metrics: tracked.distance ? metrics : ["people"] }, slots);
}

function renderStatus() {
  const status = $("#status");
  if (!data) return;
  const updated = new Date(data.updated);
  const isLive = Date.now() - updated < 1000 * Math.max(3 * data.interval, 30);
  status.dataset.state = data.simulated ? "simulated" : isLive ? "live" : "stopped";
  status.textContent = data.simulated ? "Demo, simulated numbers" : isLive ? "Live" : `Stopped ${dateTime(updated)}`;
}

function renderTiles(current, previous, tracked) {
  const before = range === "day" ? "the 24 hours before" : "the 7 days before";
  const faces = current.with_mask + current.no_mask;
  const share = faces ? Math.round((100 * current.with_mask) / faces) : null;

  const change = (metric) => {
    if (!previous[metric]) return [];
    const percent = Math.round((100 * (current[metric] - previous[metric])) / previous[metric]);
    return [`${percent > 0 ? "+" : percent < 0 ? "−" : ""}${Math.abs(percent)}%`, ` vs ${before}`];
  };
  const off = ["", NOT_TRACKED];

  setTile("people", number.format(current.people), change("people"));
  setTile("compliance", share === null ? "–" : `${share}%`, tracked.masks ? ["", `${number.format(current.with_mask)} of ${number.format(faces)} faces`] : off);
  setTile("no_mask", tracked.masks ? number.format(current.no_mask) : "–", tracked.masks ? change("no_mask") : off);
  setTile("violations", tracked.distance ? number.format(current.violations) : "–", tracked.distance ? change("violations") : off);
  $(".meter i").style.width = `${share ?? 0}%`;
}

function setTile(name, value, [strong = "", text = ""]) {
  const tile = $(`[data-tile="${name}"]`);
  $(".value", tile).textContent = value;
  const bold = document.createElement("b");
  bold.textContent = strong;
  $(".note", tile).replaceChildren(bold, text);
}

function renderShots(tracked) {
  document.querySelectorAll("[data-shot]").forEach((card) => {
    const shot = data.screenshots[card.dataset.shot];
    const link = $("a", card);
    link.hidden = !shot;
    $(".empty", card).hidden = Boolean(shot);
    $(".empty", card).textContent = tracked[card.dataset.tracks] ? card.dataset.empty : NOT_TRACKED;
    if (!shot) return;
    const url = `${shot.file}?${encodeURIComponent(shot.time)}`;
    if (link.getAttribute("href") !== url) {
      link.href = url;
      $("img", card).src = url;
    }
    $("time", card).textContent = dateTime(new Date(shot.time));
    $("time", card).dateTime = shot.time;
  });
}

/* Charts */

function svg(name, attributes, parent, text) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  if (text !== undefined) element.textContent = text;
  parent?.append(element);
  return element;
}

function renderChart(card, chart, slots) {
  const plot = $(".plot", card);
  $("header button", card).hidden = !slots;
  $(".legend", card).hidden = !slots;
  if (!slots) {
    const note = document.createElement("p");
    note.className = "empty";
    note.textContent = NOT_TRACKED;
    plot.replaceChildren(note);
    return;
  }
  $(".legend", card).replaceChildren(
    ...chart.metrics.map((metric) => {
      const item = document.createElement("span");
      const mark = document.createElement("i");
      mark.className = chart.key;
      mark.style.setProperty("--color", METRICS[metric].color);
      item.append(mark, METRICS[metric].label);
      return item;
    }),
  );
  if ($("header button", card).getAttribute("aria-pressed") === "true") {
    plot.replaceChildren(buildTable(chart, slots));
  } else {
    plot.replaceChildren();
    drawPlot(plot, chart, slots, $("h2", card).textContent);
  }
}

function buildTable(chart, slots) {
  const box = document.createElement("div");
  box.className = "table";
  box.tabIndex = 0;
  const table = document.createElement("table");
  const addRow = (parent, tag, cells) => {
    const row = parent.insertRow();
    for (const cell of cells) row.append(Object.assign(document.createElement(tag), { textContent: cell }));
  };
  addRow(table.createTHead(), "th", [range === "day" ? "Hour" : "Day", ...chart.metrics.map((metric) => METRICS[metric].label)]);
  const body = table.createTBody();
  for (const { label, values } of slots) {
    addRow(body, "td", [label, ...chart.metrics.map((metric) => (values ? number.format(values[metric]) : "–"))]);
  }
  box.append(table);
  return box;
}

function niceStep(max, count) {
  const rough = Math.max(max, 1) / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].find((factor) => factor * power >= rough) * power;
  return Math.max(step, 1);
}

function drawPlot(plot, chart, slots, title) {
  const width = plot.clientWidth;
  const height = plot.clientHeight;
  const max = Math.max(...slots.flatMap(({ values }) => (values ? chart.metrics.map((metric) => values[metric]) : 0)));
  const step = niceStep(max, 4);
  const top = Math.ceil(Math.max(max, 1) / step) * step;
  const area = { left: 12 + 7 * number.format(top).length, right: width - 8, top: 20, bottom: height - 26 };
  const band = (area.right - area.left) / slots.length;
  const x = (index) => area.left + band * (index + 0.5);
  const y = (value) => area.bottom - ((area.bottom - area.top) * value) / top;

  const root = svg("svg", { width, height, tabindex: 0, role: "img", "aria-label": `${title}. Use the arrow keys to read values, or switch to the table.` }, plot);
  for (let tick = 0; tick <= top; tick += step) {
    svg("line", { x1: area.left, x2: area.right, y1: y(tick), y2: y(tick), stroke: tick ? "var(--grid)" : "var(--axis)" }, root);
    svg("text", { x: area.left - 8, y: y(tick) + 4, "text-anchor": "end" }, root, number.format(tick));
  }
  const every = Math.ceil(52 / band);
  slots.forEach(({ label }, index) => {
    if (index % every === 0) svg("text", { x: x(index), y: height - 6, "text-anchor": "middle" }, root, label);
  });

  const focus = chart.draw({ root, slots, metrics: chart.metrics, area, band, x, y });
  addTooltip({ plot, root, slots, metrics: chart.metrics, area, band, x, focus });
}

function drawLines({ root, slots, metrics, area, x, y }) {
  const cursor = svg("line", { y1: area.top, y2: area.bottom, stroke: "var(--axis)", visibility: "hidden" }, root);
  const dots = metrics.map((metric) => {
    const color = METRICS[metric].color;
    let path = "";
    let pen = "M";
    slots.forEach(({ values }, index) => {
      if (values) path += `${pen}${x(index)} ${y(values[metric])}`;
      pen = values ? "L" : "M";
    });
    svg("path", { d: path, fill: "none", stroke: color, "stroke-width": 2, "stroke-linecap": "round", "stroke-linejoin": "round" }, root);
    return svg("circle", { r: 5, fill: color, stroke: "var(--card)", "stroke-width": 2 }, root);
  });
  const place = (index) => {
    dots.forEach((dot, i) => {
      const values = slots[index].values;
      dot.setAttribute("visibility", values ? "visible" : "hidden");
      if (!values) return;
      dot.setAttribute("cx", x(index));
      dot.setAttribute("cy", y(values[metrics[i]]));
    });
  };
  place(slots.length - 1);
  return (index) => {
    cursor.setAttribute("visibility", index === null ? "hidden" : "visible");
    if (index !== null) {
      cursor.setAttribute("x1", x(index));
      cursor.setAttribute("x2", x(index));
    }
    place(index ?? slots.length - 1);
  };
}

function drawBars({ root, slots, metrics, area, band, x, y }) {
  const barWidth = Math.min(24, Math.max(3, band * 0.34));
  const barLeft = (index, i) => x(index) + (i - metrics.length / 2) * (barWidth + 2) + 1;
  const groups = slots.map(({ values }, index) => {
    const group = svg("g", {}, root);
    if (!values) return group;
    metrics.forEach((metric, i) => {
      const height = area.bottom - y(values[metric]);
      if (height <= 0) return;
      const radius = Math.min(4, height, barWidth / 2);
      svg("path", {
        d: `M${barLeft(index, i)} ${area.bottom}v${radius - height}q0 ${-radius} ${radius} ${-radius}h${barWidth - 2 * radius}q${radius} 0 ${radius} ${radius}V${area.bottom}z`,
        fill: METRICS[metric].color,
      }, group);
    });
    return group;
  });

  // Only the worst moment gets a number, the rest is in the tooltip and the table
  const main = metrics.at(-1);
  const worst = slots.reduce((best, { values }, index) => ((values?.[main] ?? 0) > (slots[best].values?.[main] ?? 0) ? index : best), 0);
  const peak = slots[worst].values?.[main];
  if (peak) svg("text", { x: barLeft(worst, metrics.length - 1) + barWidth / 2, y: y(peak) - 6, "text-anchor": "middle", class: "strong" }, groups[worst], number.format(peak));

  return (index) => groups.forEach((group, i) => group.setAttribute("opacity", index === null || index === i ? 1 : 0.4));
}

function addTooltip({ plot, root, slots, metrics, area, band, x, focus }) {
  const tooltip = document.createElement("div");
  tooltip.className = "tooltip";
  tooltip.hidden = true;
  tooltip.setAttribute("aria-live", "polite");
  plot.append(tooltip);
  let active = null;

  const show = (index) => {
    active = index;
    focus(index);
    tooltip.hidden = index === null;
    if (index === null) return;
    const { label, values } = slots[index];
    const heading = document.createElement("span");
    heading.className = "muted";
    heading.textContent = label;
    const rows = values ? metrics.map((metric) => {
      const row = document.createElement("div");
      const mark = document.createElement("i");
      mark.style.setProperty("--color", METRICS[metric].color);
      const value = document.createElement("b");
      value.textContent = number.format(values[metric]);
      row.append(mark, value, METRICS[metric].label);
      return row;
    }) : ["No data"];
    tooltip.replaceChildren(heading, ...rows);
    const left = x(index) + 14;
    const fits = left + tooltip.offsetWidth < plot.clientWidth;
    tooltip.style.left = `${fits ? left : Math.max(x(index) - 14 - tooltip.offsetWidth, 0)}px`;
  };

  root.addEventListener("pointermove", ({ offsetX }) => {
    const index = Math.floor((offsetX - area.left) / band);
    show(Math.min(Math.max(index, 0), slots.length - 1));
  });
  root.addEventListener("pointerleave", () => show(null));
  root.addEventListener("blur", () => show(null));
  root.addEventListener("keydown", (event) => {
    const move = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (!move) return;
    event.preventDefault();
    show(Math.min(Math.max((active ?? (move > 0 ? -1 : slots.length)) + move, 0), slots.length - 1));
  });
}

/* Controls */

$("#range").addEventListener("click", ({ target }) => {
  if (!target.dataset.range) return;
  range = target.dataset.range;
  render();
});

document.querySelectorAll(".chart header button").forEach((button) => {
  button.addEventListener("click", () => {
    button.setAttribute("aria-pressed", button.getAttribute("aria-pressed") !== "true");
    render();
  });
});

const storedTheme = () => {
  try {
    return localStorage.getItem("theme");
  } catch {
    return null; // storage can be blocked for local files
  }
};

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
}

const systemDark = matchMedia("(prefers-color-scheme: dark)");
const systemTheme = () => (systemDark.matches ? "dark" : "light");
applyTheme(storedTheme() ?? systemTheme());
systemDark.addEventListener("change", () => storedTheme() ?? applyTheme(systemTheme()));

$("#theme").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  applyTheme(next);
  try {
    localStorage.setItem("theme", next);
  } catch {
    /* the choice lasts until the page is closed */
  }
});

let lastWidth = innerWidth;
addEventListener("resize", () => {
  if (innerWidth === lastWidth) return;
  lastWidth = innerWidth;
  render();
});

loadData();
