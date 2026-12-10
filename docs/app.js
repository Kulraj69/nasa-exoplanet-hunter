/* Kepler Vetting Observatory
   In-browser logistic model matches the previous page's fit.
   Research metrics are rendered only from results.json. */

const FEATURE_KEYS = ["snr", "sec_ratio", "oe_diff", "dur_over_P", "depth"];
const REQUIRED_COLUMNS = ["n", "y", "depth", "sec", "odd", "even", "noise", "P", "dur", ...FEATURE_KEYS];

const MODEL_FIT = {
  iterations: 600,
  step: 0.5,
  l2: 0.05,
  l2RowScale: 10,
};
const DEPTH_FLOOR = 1e-6;
const SNR_FLOOR = 0.01;
const DECISION = 0.5;
const HOURS_PER_DAY = 24;
const PPM = 1e6;
const Z_NEAR = 0.15;
const SNR_MISMATCH = 0.05;
const MEDIAN_TOLERANCE = 1e-9;
const INPUT_MATCH_TOLERANCE = 1e-6;
const HIST_BINS = 8;
const PLOT_PAD = { left: 56, right: 14, top: 14, bottom: 40 };
const POINT_RADIUS = 5;
const HIT_RADIUS = 14;

const FEATURE_LABEL = {
  snr: "Transit SNR",
  sec_ratio: "Secondary ratio",
  oe_diff: "Odd/even gap",
  dur_over_P: "Duration / period",
  depth: "Transit depth",
  P: "Orbital period",
  dur: "Duration",
};
const IMPORTANCE_LABEL = {
  depth: "Transit depth",
  snr: "Transit SNR",
  sec_ratio: "Secondary-eclipse ratio",
  oe_diff: "Odd/even depth gap",
  dur_over_P: "Duration / period",
  P: "Catalog period",
  dur: "Catalog duration",
};
const SORT_LABEL = {
  n: "KOI",
  disposition: "Archive",
  P: "Period (d)",
  snr: "SNR",
  depth: "Depth (ppm)",
  score: "Planet score",
};
const SORT_DEFAULT_DIR = {
  file: 1,
  n: 1,
  disposition: 1,
  P: 1,
  snr: -1,
  depth: -1,
  score: -1,
};
const METRIC_ROWS = [
  { key: "majority_baseline", name: "Majority baseline", baseline: true },
  { key: "rf_catalog_only", name: "Random forest, catalog period and duration only" },
  { key: "rf_light_curve_only", name: "Random forest, light-curve features only" },
  { key: "rf_all_features", name: "Random forest, all features" },
  { key: "gradient_boosting_all", name: "Gradient boosting, all features" },
];
const COMPARE_KEYS = ["snr", "sec_ratio", "oe_diff", "dur_over_P", "depth", "P", "dur"];

const state = {
  rows: [],
  model: null,
  loo: null,
  medians: null,
  metrics: null,
  counts: { confirmed: 0, falsePositive: 0, other: 0 },
  query: "",
  disposition: "all",
  onlyDisagree: false,
  sortKey: "file",
  sortDir: 1,
  selectedId: null,
  custom: false,
  ready: false,
};

let populatedFor = null;

const $ = (id) => document.getElementById(id);

function esc(value) {
  return String(value).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[ch]));
}

function formatFixed(value, digits) {
  if (!Number.isFinite(value)) return "—";
  return value.toFixed(digits);
}

function formatSig(value, digits = 3) {
  if (!Number.isFinite(value)) return "—";
  if (value === 0) return "0";
  const abs = Math.abs(value);
  if (abs >= 1000 || abs < 0.001) return value.toExponential(2);
  return String(Number(value.toPrecision(digits)));
}

function formatPpm(depth) {
  if (!Number.isFinite(depth)) return "—";
  const ppm = depth * PPM;
  if (Math.abs(ppm) >= 100) return Math.round(ppm).toLocaleString("en-US");
  return ppm.toFixed(1);
}

function formatTick(value) {
  if (!Number.isFinite(value)) return "";
  const abs = Math.abs(value);
  if (abs !== 0 && (abs >= 100 || abs < 0.01)) return value.toExponential(0);
  if (abs >= 10) return value.toFixed(1);
  if (abs >= 1) return value.toFixed(2);
  return value.toFixed(3);
}

function median(values) {
  const xs = values.filter(Number.isFinite).slice().sort((a, b) => a - b);
  if (!xs.length) return NaN;
  const mid = Math.floor(xs.length / 2);
  if (xs.length % 2) return xs[mid];
  return (xs[mid - 1] + xs[mid]) / 2;
}

function nearlyEqual(a, b) {
  const scale = Math.max(1, Math.abs(a), Math.abs(b));
  return Math.abs(a - b) <= MEDIAN_TOLERANCE * scale;
}

function dispositionOf(row) {
  const label = String(row.y).trim();
  if (label === "1") return "confirmed";
  if (label === "0") return "false_positive";
  return "other";
}

function dispositionLabel(code) {
  if (code === "confirmed") return "Confirmed";
  if (code === "false_positive") return "False positive";
  return "Unrecognized";
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;
  const src = text.replace(/^\uFEFF/, "");
  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (inQuotes) {
      if (ch === '"') {
        if (src[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\n") {
      row.push(field);
      field = "";
      if (row.some((cell) => cell.length)) rows.push(row);
      row = [];
    } else if (ch !== "\r") {
      field += ch;
    }
  }
  if (field.length || row.length) {
    row.push(field);
    if (row.some((cell) => cell.length)) rows.push(row);
  }
  if (!rows.length) throw new Error("features.csv is empty.");
  const headers = rows.shift().map((h) => h.trim());
  const missing = REQUIRED_COLUMNS.filter((col) => !headers.includes(col));
  if (missing.length) throw new Error(`features.csv is missing columns: ${missing.join(", ")}.`);
  return rows.map((cells) => {
    const obj = {};
    headers.forEach((header, index) => {
      obj[header] = cells[index] == null ? "" : cells[index];
    });
    return obj;
  });
}

function transformFeature(key, value) {
  const numeric = Number(value);
  const safe = Number.isFinite(numeric) ? numeric : 0;
  if (key === "depth") return Math.log10(Math.max(DEPTH_FLOOR, Math.abs(safe)));
  if (key === "snr") return Math.log10(Math.max(SNR_FLOOR, Math.abs(safe)));
  return safe;
}

function featureVector(row) {
  return FEATURE_KEYS.map((key) => transformFeature(key, row[key] === "" ? 0 : row[key]));
}

function fitLogistic(X, y) {
  const n = X.length;
  const d = FEATURE_KEYS.length;
  const means = Array(d).fill(0);
  const scales = Array(d).fill(0);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) means[j] += X[i][j] / n;
  }
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) {
      const dev = X[i][j] - means[j];
      scales[j] += (dev * dev) / n;
    }
  }
  for (let j = 0; j < d; j++) scales[j] = Math.sqrt(scales[j]) || 1;
  const weights = Array(d + 1).fill(0);
  const standardized = X.map((vector) => vector.map((value, j) => (value - means[j]) / scales[j]));
  for (let iter = 0; iter < MODEL_FIT.iterations; iter++) {
    const grad = Array(d + 1).fill(0);
    for (let i = 0; i < n; i++) {
      let logit = weights[d];
      const z = standardized[i];
      for (let j = 0; j < d; j++) logit += weights[j] * z[j];
      const predicted = 1 / (1 + Math.exp(-logit));
      const error = predicted - y[i];
      for (let j = 0; j < d; j++) grad[j] += (error * z[j]) / n;
      grad[d] += error / n;
    }
    for (let j = 0; j <= d; j++) {
      const penalty = j < d ? (MODEL_FIT.l2 * weights[j] / n) * MODEL_FIT.l2RowScale : 0;
      weights[j] -= MODEL_FIT.step * (grad[j] + penalty);
    }
  }
  return { means, scales, weights };
}

function probability(model, vector) {
  let logit = model.weights[vector.length];
  for (let j = 0; j < vector.length; j++) {
    logit += model.weights[j] * ((vector[j] - model.means[j]) / model.scales[j]);
  }
  return 1 / (1 + Math.exp(-logit));
}

function contributions(model, vector) {
  return FEATURE_KEYS.map((key, j) => {
    const z = (vector[j] - model.means[j]) / model.scales[j];
    return { key, z, value: model.weights[j] * z };
  }).sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
}

function leaveOneOut(X, y) {
  const calls = [];
  let correct = 0;
  for (let i = 0; i < X.length; i++) {
    const trainX = [];
    const trainY = [];
    for (let j = 0; j < X.length; j++) {
      if (j === i) continue;
      trainX.push(X[j]);
      trainY.push(y[j]);
    }
    const fitted = fitLogistic(trainX, trainY);
    const score = probability(fitted, X[i]);
    const calledPlanet = score >= DECISION;
    const isPlanet = y[i] === 1;
    if (calledPlanet === isPlanet) correct += 1;
    calls.push({ score, calledPlanet, isPlanet });
  }
  const ones = y.filter((value) => value === 1).length;
  const zeros = y.filter((value) => value === 0).length;
  return {
    calls,
    correct,
    total: y.length,
    accuracy: correct / y.length,
    baseline: Math.max(ones, zeros) / y.length,
  };
}

async function fetchText(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path} returned ${response.status}`);
  return response.text();
}

async function fetchJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path} returned ${response.status}`);
  return response.json();
}

function computeMedians(rows) {
  const pack = (list) => {
    const out = {};
    for (const key of COMPARE_KEYS) {
      out[key] = median(list.map((row) => Number(row[key])).filter(Number.isFinite));
    }
    return out;
  };
  return {
    all: pack(rows),
    confirmed: pack(rows.filter((row) => dispositionOf(row) === "confirmed")),
    falsePositive: pack(rows.filter((row) => dispositionOf(row) === "false_positive")),
  };
}

function ingest(csvText) {
  const raw = parseCsv(csvText);
  if (!raw.length) throw new Error("features.csv has headers but no targets.");
  const X = raw.map(featureVector);
  const y = raw.map((row) => Number(row.y));
  const model = fitLogistic(X, y);
  const loo = leaveOneOut(X, y);
  state.model = model;
  state.loo = loo;
  state.rows = raw.map((row, index) => {
    const vector = X[index];
    const score = probability(model, vector);
    return {
      ...row,
      _i: index,
      score,
      looScore: loo.calls[index].score,
      callPlanet: score >= DECISION,
    };
  });
  state.medians = computeMedians(state.rows);
  state.counts.confirmed = state.rows.filter((row) => dispositionOf(row) === "confirmed").length;
  state.counts.falsePositive = state.rows.filter((row) => dispositionOf(row) === "false_positive").length;
  state.counts.other = state.rows.length - state.counts.confirmed - state.counts.falsePositive;
  state.ready = true;
}

function bound(id) {
  const raw = $(id).value.trim();
  if (raw === "") return null;
  const value = Number(raw);
  return Number.isFinite(value) ? value : NaN;
}

function rangeProblem() {
  const pairs = [
    ["min-P", "max-P", "Period"],
    ["min-snr", "max-snr", "SNR"],
    ["min-score", "max-score", "Planet score"],
    ["min-depth", "max-depth", "Transit depth"],
  ];
  for (const [minId, maxId, label] of pairs) {
    const lo = bound(minId);
    const hi = bound(maxId);
    if (Number.isNaN(lo) || Number.isNaN(hi)) return `${label} has a value that is not a number.`;
    if (lo != null && hi != null && lo > hi) return `${label}: the minimum is above the maximum.`;
  }
  return "";
}

function inside(value, minId, maxId) {
  const lo = bound(minId);
  const hi = bound(maxId);
  if (Number.isNaN(lo) || Number.isNaN(hi)) return false;
  if (!Number.isFinite(value)) return false;
  if (lo != null && value < lo) return false;
  if (hi != null && value > hi) return false;
  return true;
}

function passes(row) {
  if (state.disposition !== "all" && dispositionOf(row) !== state.disposition) return false;
  if (state.query) {
    const query = state.query.toLowerCase().replace(/\s+/g, "");
    const name = String(row.n).toLowerCase().replace(/\s+/g, "");
    if (!name.includes(query)) return false;
  }
  if (!inside(Number(row.P), "min-P", "max-P")) return false;
  if (!inside(Number(row.snr), "min-snr", "max-snr")) return false;
  if (!inside(row.score * 100, "min-score", "max-score")) return false;
  if (!inside(Number(row.depth) * PPM, "min-depth", "max-depth")) return false;
  const agrees = row.callPlanet === (dispositionOf(row) === "confirmed");
  if (state.onlyDisagree && agrees) return false;
  return true;
}

function visibleRows() {
  if (rangeProblem()) return [];
  return sortRows(state.rows.filter(passes));
}

function sortRows(rows) {
  const dir = state.sortDir;
  const key = state.sortKey;
  return rows.slice().sort((a, b) => {
    let cmp = 0;
    if (key === "file") cmp = a._i - b._i;
    else if (key === "n") cmp = a.n.localeCompare(b.n, "en", { numeric: true });
    else if (key === "disposition") cmp = dispositionLabel(dispositionOf(a)).localeCompare(dispositionLabel(dispositionOf(b)));
    else if (key === "score") cmp = a.score - b.score;
    else cmp = Number(a[key]) - Number(b[key]);
    if (!Number.isFinite(cmp)) cmp = 0;
    if (cmp === 0) cmp = a._i - b._i;
    return cmp * dir;
  });
}

function selected() {
  return state.rows.find((row) => row.n === state.selectedId) || null;
}

function inputString(value) {
  if (value == null || String(value).trim() === "") return "";
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return "";
  return String(Number(numeric.toPrecision(6)));
}

function fillInputs(row) {
  for (const key of FEATURE_KEYS) $(`f-${key}`).value = inputString(row[key]);
}

function inputsMatch(row) {
  return FEATURE_KEYS.every((key) => {
    const typed = $(`f-${key}`).value.trim();
    const saved = String(row[key] ?? "").trim();
    if (typed === "" && saved === "") return true;
    const a = Number(typed);
    const b = Number(saved === "" ? "0" : saved);
    if (!Number.isFinite(a) || !Number.isFinite(b)) return false;
    const scale = Math.max(1, Math.abs(b));
    return Math.abs(a - b) <= INPUT_MATCH_TOLERANCE * scale;
  });
}

function activeFeatures(row) {
  if (!state.custom) {
    const values = {};
    const blanks = [];
    for (const key of FEATURE_KEYS) {
      if (String(row[key]).trim() === "") blanks.push(key);
      const numeric = Number(row[key] === "" ? 0 : row[key]);
      values[key] = Number.isFinite(numeric) ? numeric : 0;
    }
    return { values, blanks, invalid: [], custom: false };
  }
  const values = {};
  const blanks = [];
  const invalid = [];
  for (const key of FEATURE_KEYS) {
    const raw = $(`f-${key}`).value.trim();
    if (raw === "") {
      blanks.push(key);
      values[key] = 0;
      continue;
    }
    const numeric = Number(raw);
    if (!Number.isFinite(numeric)) {
      invalid.push(key);
      values[key] = 0;
      continue;
    }
    values[key] = numeric;
  }
  return { values, blanks, invalid, custom: true };
}

function vectorFromValues(values) {
  return FEATURE_KEYS.map((key) => transformFeature(key, values[key]));
}

function widthFraction(row, feat) {
  if (feat.custom) return feat.values.dur_over_P / HOURS_PER_DAY;
  const period = Number(row.P);
  const duration = Number(row.dur);
  if (Number.isFinite(period) && period !== 0 && Number.isFinite(duration)) {
    return (duration / HOURS_PER_DAY) / period;
  }
  return Number(row.dur_over_P) / HOURS_PER_DAY;
}

function secondaryDepth(row, feat) {
  if (feat.custom) return feat.values.depth * feat.values.sec_ratio;
  if (String(row.sec).trim() === "") return null;
  const value = Number(row.sec);
  return Number.isFinite(value) ? value : null;
}

function qualityNotes(row) {
  const notes = [];
  const missing = ["sec", "odd", "even"].filter((key) => String(row[key]).trim() === "");
  if (missing.length) {
    const names = missing.map((key) => ({ sec: "secondary depth", odd: "odd depth", even: "even depth" }[key]));
    notes.push(`Blank in the saved table: ${names.join(", ")}.`);
  }
  const filled = [];
  for (const key of ["depth", "snr", "sec_ratio", "oe_diff"]) {
    const others = state.rows
      .filter((other) => other.n !== row.n)
      .map((other) => Number(other[key]))
      .filter(Number.isFinite);
    const mid = median(others);
    const value = Number(row[key]);
    if (Number.isFinite(value) && Number.isFinite(mid) && nearlyEqual(value, mid)) filled.push(FEATURE_LABEL[key]);
  }
  if (filled.length) {
    notes.push(`${filled.join(", ")} equal the median of the other rows. That is the value median fill writes, so read ${filled.length > 1 ? "those fields" : "that field"} as filled in rather than a fresh measurement of this target.`);
  }
  const depth = Number(row.depth);
  const noise = Number(row.noise);
  const snr = Number(row.snr);
  if (Number.isFinite(depth) && Number.isFinite(noise) && noise !== 0 && Number.isFinite(snr)) {
    const computed = depth / noise;
    const scale = Math.max(Math.abs(snr), 1e-9);
    if (Math.abs(computed - snr) / scale > SNR_MISMATCH) {
      notes.push(`Stored SNR (${formatSig(snr)}) is not depth ÷ noise (${formatSig(computed)}).`);
    }
  }
  return notes;
}

function termSentence(item) {
  const where = Math.abs(item.z) < Z_NEAR
    ? "near the sample mean"
    : (item.z > 0 ? "above the sample mean" : "below the sample mean");
  const scale = item.key === "snr" || item.key === "depth" ? "On the log scale the model uses, it sits" : "It sits";
  const toward = item.value >= 0 ? "planet" : "false positive";
  return `${FEATURE_LABEL[item.key]}. ${scale} ${where}. That term moves the score toward ${toward}.`;
}

function readingBlocks(row, feat) {
  const values = feat.values;
  const ratioNote = !feat.custom && String(row.sec).trim() === ""
    ? " The raw secondary depth is blank in the file."
    : "";
  let oddEven = `The odd/even gap is the absolute difference between odd and even transit depths, divided by the primary depth. A large gap can appear when an eclipsing binary is folded at half its true period. The gap in use is ${formatSig(values.oe_diff)}.`;
  if (!feat.custom && String(row.odd).trim() !== "" && String(row.even).trim() !== "") {
    oddEven += ` Saved odd depth ${formatSig(Number(row.odd))}, even depth ${formatSig(Number(row.even))}.`;
  }
  const fraction = widthFraction(row, feat);
  let catalog = `Catalog period is ${formatFixed(Number(row.P), 3)} days and catalog duration is ${formatFixed(Number(row.dur), 2)} hours. Those two columns are not inputs to the in-browser logistic model.`;
  const catalogMetric = state.metrics && state.metrics.rf_catalog_only;
  if (catalogMetric && Number.isFinite(Number(catalogMetric.mean))) {
    catalog += ` The research random forest using only period and duration scored ${formatFixed(Number(catalogMetric.mean), 3)} ± ${formatFixed(Number(catalogMetric.std), 3)}.`;
  } else {
    catalog += " The research random forest can use them; that result is in the model record when results.json has loaded.";
  }
  return [
    {
      title: "Transit SNR",
      body: `Signal-to-noise here is transit depth divided by the scatter in the light curve. The value in use is ${formatSig(values.snr)}. The median SNR in this file is ${formatSig(state.medians.all.snr)}. A higher SNR means the dip stands out more from the noise. It does not, by itself, decide planet versus false positive.`,
    },
    {
      title: "Secondary eclipse",
      body: `The secondary ratio is the phase-0.5 dip divided by the primary depth. A positive ratio means a second dip halfway around the orbit, a typical eclipsing-binary pattern. The ratio in use is ${formatSig(values.sec_ratio)}.${ratioNote}`,
    },
    { title: "Odd and even transits", body: oddEven },
    {
      title: "Duration and period",
      body: `The model’s duration feature is catalog duration in hours divided by period in days. The mixed-unit number in use is ${formatSig(values.dur_over_P)}. As a fraction of the orbit the event covers ${formatFixed(fraction * 100, 2)}%, from (hours ÷ ${HOURS_PER_DAY}) ÷ period. ${catalog}`,
    },
    {
      title: "Transit depth",
      body: `Transit depth in use is ${formatSig(values.depth)} of the star’s light (${formatPpm(values.depth)} ppm). Planet radius is not in the file and is not estimated, because that also needs the host star’s radius.`,
    },
  ];
}

function formatCompare(key, value) {
  if (!Number.isFinite(value)) return "—";
  if (key === "depth") return `${formatPpm(value)} ppm`;
  if (key === "P") return `${formatFixed(value, 3)} d`;
  if (key === "dur") return `${formatFixed(value, 2)} h`;
  if (key === "snr") return formatFixed(value, 2);
  return formatSig(value);
}

function renderTape() {
  $("stat-n").textContent = String(state.rows.length);
  $("stat-planet").textContent = String(state.counts.confirmed);
  $("stat-fp").textContent = String(state.counts.falsePositive);
}

function renderScoreSource() {
  if (!state.loo) return;
  const percent = (state.loo.accuracy * 100).toFixed(1);
  $("score-source").textContent = `Percents in this catalog are in-sample scores from the logistic model fit on all ${state.rows.length} rows. Leave-one-out accuracy of that same model is ${percent}%. The random-forest numbers are a separate result, loaded from results.json.`;
}

function renderLoo() {
  const block = $("loo-block");
  if (!state.loo) {
    block.hidden = true;
    return;
  }
  block.hidden = false;
  const percent = (state.loo.accuracy * 100).toFixed(1);
  const baseline = (state.loo.baseline * 100).toFixed(1);
  $("loo-summary").textContent = `Leave-one-out accuracy ${percent}% (${state.loo.correct} of ${state.loo.total} rows). Always guessing the majority class scores ${baseline}%.`;
  const calls = state.loo.calls;
  const cells = [
    ["Confirmed, called planet", calls.filter((c) => c.isPlanet && c.calledPlanet).length],
    ["Confirmed, called false positive", calls.filter((c) => c.isPlanet && !c.calledPlanet).length],
    ["False positive, called planet", calls.filter((c) => !c.isPlanet && c.calledPlanet).length],
    ["False positive, called false positive", calls.filter((c) => !c.isPlanet && !c.calledPlanet).length],
  ];
  $("loo-counts").innerHTML = cells.map(([label, count]) =>
    `<div><span class="loo-label">${esc(label)}</span><span class="loo-value">${count}</span></div>`).join("");
}

function renderTable() {
  const rows = visibleRows();
  const problem = rangeProblem();
  const empty = $("empty");
  const count = $("result-count");
  if (!state.ready) return;
  if (problem) {
    empty.hidden = false;
    empty.textContent = problem;
  } else if (state.disposition === "candidate") {
    empty.hidden = false;
    empty.textContent = "No candidates in this file. The archive query kept CONFIRMED and FALSE POSITIVE only, so this filter matches nothing.";
  } else if (!rows.length) {
    empty.hidden = false;
    empty.textContent = "No KOIs match these filters.";
  } else {
    empty.hidden = true;
    empty.textContent = "";
  }
  count.textContent = problem ? "" : `Showing ${rows.length} of ${state.rows.length}`;
  $("rows").innerHTML = rows.map((row) => {
    const code = dispositionOf(row);
    const cls = code === "confirmed" ? "disp-planet" : code === "false_positive" ? "disp-fp" : "disp-other";
    const label = dispositionLabel(code);
    const on = row.n === state.selectedId;
    const pct = (row.score * 100).toFixed(1);
    const differs = row.callPlanet !== (code === "confirmed");
    const width = Math.max(0, Math.min(100, row.score * 100));
    return `<tr tabindex="0" data-id="${esc(row.n)}" class="${on ? "is-selected" : ""}" aria-selected="${on ? "true" : "false"}" aria-label="${esc(row.n)}, ${esc(label)}, planet score ${pct} percent">
      <td data-label="KOI" class="num">${esc(row.n)}</td>
      <td data-label="Archive"><span class="disp ${cls}"><i aria-hidden="true"></i>${esc(label)}</span></td>
      <td data-label="Period (days)" class="num">${formatFixed(Number(row.P), 3)}</td>
      <td data-label="SNR" class="num">${formatFixed(Number(row.snr), 2)}</td>
      <td data-label="Depth (ppm)" class="num">${formatPpm(Number(row.depth))}</td>
      <td data-label="Planet score"><div class="score-cell"><div class="score-bar" aria-hidden="true"><span style="width:${width}%"></span></div><span class="num">${pct}%</span>${differs ? '<span class="differs">Differs</span>' : ""}</div></td>
    </tr>`;
  }).join("");
  const blanks = state.rows.filter((row) => String(row.sec).trim() === "").map((row) => row.n);
  $("quality-foot").textContent = blanks.length
    ? `Blank secondary depth in the file: ${blanks.join(", ")}. Open the row for which other fields match a median fill.`
    : "";
}

function renderInspector() {
  const row = selected();
  const blocks = ["score-block", "why-block", "read-block", "compare-block", "schematic-block", "whatif"];
  if (!row) return;
  if (populatedFor !== row.n) {
    fillInputs(row);
    populatedFor = row.n;
    state.custom = false;
  }
  const feat = activeFeatures(row);
  const vector = vectorFromValues(feat.values);
  const score = probability(state.model, vector);
  const callPlanet = score >= DECISION;
  const code = dispositionOf(row);
  const archivePlanet = code === "confirmed";
  const terms = contributions(state.model, vector);
  const top = terms[0];

  $("inspector-title").textContent = row.n;
  document.title = `${row.n} — Kepler Vetting Observatory`;
  const badge = $("inspector-badge");
  badge.hidden = false;
  badge.className = `disp ${code === "confirmed" ? "disp-planet" : code === "false_positive" ? "disp-fp" : "disp-other"}`;
  badge.innerHTML = `<i aria-hidden="true"></i>${esc(dispositionLabel(code))}`;
  $("inspector-facts").textContent = `Catalog period ${formatFixed(Number(row.P), 3)} days · duration ${formatFixed(Number(row.dur), 2)} hours · saved depth ${formatPpm(Number(row.depth))} ppm`;

  const disagree = $("disagree");
  if (code === "other") {
    disagree.hidden = false;
    disagree.textContent = `The archive label in this file is “${row.y}”, which is neither confirmed nor false positive.`;
  } else if (callPlanet !== archivePlanet) {
    disagree.hidden = false;
    disagree.textContent = feat.custom
      ? `Edited checks call this a ${callPlanet ? "planet" : "false positive"}. The archive label on the saved row is ${dispositionLabel(code).toLowerCase()}.`
      : `The archive label is ${dispositionLabel(code).toLowerCase()}. The in-sample model call is ${callPlanet ? "planet" : "false positive"}. Neither one rewrites the other.`;
  } else {
    disagree.hidden = true;
    disagree.textContent = "";
  }

  const notes = feat.custom ? [] : qualityNotes(row);
  const quality = $("quality");
  quality.hidden = notes.length === 0;
  quality.textContent = notes.join(" ");

  for (const id of blocks) $(id).hidden = false;
  $("verdict").textContent = callPlanet ? "Model call: planet" : "Model call: false positive";
  $("verdict").style.color = callPlanet ? "var(--planet)" : "var(--fp)";
  $("score-num").textContent = `${(score * 100).toFixed(1)}%`;
  $("meter-pin").style.setProperty("--score", String(Math.min(1, Math.max(0, score))));
  $("meter-track").setAttribute("role", "img");
  $("meter-track").setAttribute("aria-label", `Planet score ${score.toFixed(3)} on a scale from 0, false positive, to 1, planet. The decision line is 0.5.`);
  const looText = feat.custom
    ? "This score uses the edited checks and the model fit on the whole table."
    : `In-sample score ${formatFixed(row.score, 3)}. Leave-one-out score ${formatFixed(row.looScore, 3)}, from a fit that never saw this row.`;
  $("score-help").textContent = `${looText} The score is the logistic output, not a calibrated probability and not a measured chance the object is a planet.`;

  $("why-lead").textContent = top
    ? `Largest term: ${FEATURE_LABEL[top.key]}, which moves the score toward ${top.value >= 0 ? "planet" : "false positive"}.`
    : "";
  const maxAbs = Math.max(...terms.map((item) => Math.abs(item.value)), 1e-9);
  $("contrib").innerHTML = terms.map((item) => {
    const toward = item.value >= 0 ? "toward planet" : "toward false positive";
    const dir = item.value >= 0 ? "is-planet" : "is-fp";
    const mag = Math.abs(item.value) / maxAbs;
    return `<li><div class="contrib-top"><span class="contrib-name">${esc(FEATURE_LABEL[item.key])}</span><span class="contrib-track" aria-hidden="true"><span class="contrib-bar ${dir}" style="--mag:${mag}"></span></span><span class="contrib-dir">${esc(toward)}</span></div><p class="contrib-sentence">${esc(termSentence(item))}</p></li>`;
  }).join("");
  const intercept = state.model.weights[FEATURE_KEYS.length];
  $("intercept-note").textContent = `The intercept is ${formatFixed(intercept, 3)}. On its own it points toward ${intercept >= 0 ? "planet" : "false positive"}, before the feature terms are added.`;

  $("readings").innerHTML = readingBlocks(row, feat).map((block) =>
    `<article><h4>${esc(block.title)}</h4><p>${esc(block.body)}</p></article>`).join("");

  $("compare-body").innerHTML = COMPARE_KEYS.map((key) => {
    const value = Number(row[key]);
    return `<tr><th scope="row">${esc(FEATURE_LABEL[key])}</th><td class="num">${esc(formatCompare(key, value))}</td><td class="num">${esc(formatCompare(key, state.medians.confirmed[key]))}</td><td class="num">${esc(formatCompare(key, state.medians.falsePositive[key]))}</td></tr>`;
  }).join("");

  const note = $("whatif-note");
  if (feat.custom) {
    const extra = [];
    if (feat.blanks.length) extra.push("Empty checks are read as zero.");
    if (feat.invalid.length) extra.push("Non-numeric checks are read as zero.");
    note.hidden = false;
    note.textContent = `Edited checks. The catalog, the plots, and the median table stay on the saved row. ${extra.join(" ")}`.trim();
  } else {
    note.hidden = true;
    note.textContent = "";
  }

  const launcherName = $("launcher-name");
  const launcherMeta = $("launcher-meta");
  if (launcherName) launcherName.textContent = row.n;
  if (launcherMeta) launcherMeta.textContent = `${dispositionLabel(code)} · ${callPlanet ? "planet" : "false positive"} ${(score * 100).toFixed(1)}%`;
  drawSchematic(row, feat, score);
}

function renderLists() {
  renderTable();
  drawAll();
  const row = selected();
  if (row) historyReplace(row.n);
}

function historyReplace(name) {
  const next = `#${encodeURIComponent(name)}`;
  if (location.hash !== next) history.replaceState(null, "", next);
}

function selectRow(name, options = {}) {
  if (!state.rows.some((row) => row.n === name)) return;
  state.selectedId = name;
  if (options.open) openDrawer();
  renderTable();
  renderInspector();
  drawAll();
  historyReplace(name);
  const tr = document.querySelector(`tr[data-id="${CSS.escape(name)}"]`);
  if (tr && options.scroll) tr.scrollIntoView({ block: "nearest" });
}

function metricMean(entry) {
  if (entry == null) return NaN;
  if (typeof entry === "number") return entry;
  return Number(entry.mean);
}

function metricStd(entry) {
  if (entry == null || typeof entry === "number") return null;
  const std = Number(entry.std);
  return Number.isFinite(std) ? std : null;
}

function renderMetrics(metrics) {
  state.metrics = metrics;
  const chart = $("metric-chart");
  const error = $("record-error");
  if (!metrics || typeof metrics !== "object") {
    error.hidden = false;
    error.textContent = "results.json did not contain a metric object. Research accuracies are hidden rather than replaced.";
    return;
  }
  const baseline = metricMean(metrics.majority_baseline);
  const headline = metrics.rf_all_features;
  if (!Number.isFinite(baseline) || !headline || !Number.isFinite(metricMean(headline))) {
    error.hidden = false;
    error.textContent = "results.json is missing majority_baseline or rf_all_features. Those research numbers are hidden rather than replaced.";
    return;
  }
  const rows = METRIC_ROWS.map((spec) => {
    const entry = metrics[spec.key];
    const mean = metricMean(entry);
    return { ...spec, mean, std: spec.baseline ? null : metricStd(entry), present: Number.isFinite(mean) };
  }).filter((row) => row.present);
  chart.innerHTML = rows.map((row) => {
    const meanPct = Math.max(0, Math.min(100, row.mean * 100));
    const std = row.std == null ? 0 : row.std;
    const left = Math.max(0, (row.mean - std) * 100);
    const right = Math.min(100, (row.mean + std) * 100);
    const whisker = row.std == null ? "" : `<span class="acc-err" style="left:${left}%;width:${Math.max(0, right - left)}%"></span>`;
    const rule = `<span class="acc-base" style="left:${Math.max(0, Math.min(100, baseline * 100))}%"></span>`;
    const number = row.std == null ? formatFixed(row.mean, 3) : `${formatFixed(row.mean, 3)} ± ${formatFixed(row.std, 3)}`;
    return `<div class="acc"><span class="acc-name">${esc(row.name)}</span><span class="acc-num">${esc(number)}</span><span class="acc-plot" aria-hidden="true"><span class="acc-bar${row.baseline ? " is-base" : ""}" style="width:${meanPct}%"></span>${whisker}${rule}</span></div>`;
  }).join("");
  $("stat-rf").textContent = `${formatFixed(metricMean(headline), 3)} ± ${formatFixed(Number(headline.std), 3)}`;
  $("stat-rf-note").textContent = "5×5 cross-validation, from results.json";

  const p = Number(metrics.permutation_p_value_rf_all);
  $("perm-line").textContent = Number.isFinite(p)
    ? `Permutation p-value for the random forest with all features: ${formatFixed(p, 4)}. The repository notes that this used 100 shuffles, which is also the smallest p that test can return.`
    : "";

  const importance = metrics.feature_importance;
  const host = $("importance");
  if (!importance || typeof importance !== "object") {
    host.innerHTML = "<p class=\"footnote\">results.json has no feature_importance object.</p>";
  } else {
    const entries = Object.entries(importance)
      .map(([key, value]) => ({ key, value: Number(value) }))
      .filter((item) => Number.isFinite(item.value))
      .sort((a, b) => b.value - a.value);
    const max = Math.max(...entries.map((item) => item.value), 1e-9);
    host.innerHTML = entries.map((item) => {
      const label = IMPORTANCE_LABEL[item.key] || item.key;
      return `<div class="imp"><span>${esc(label)}</span><span class="imp-plot" aria-hidden="true"><span class="imp-bar" style="width:${(item.value / max) * 100}%"></span></span><span class="imp-num">${esc(formatFixed(item.value, 3))}</span></div>`;
    }).join("");
  }

  if (
    Number(metrics.n) !== state.rows.length
    || Number(metrics.planets) !== state.counts.confirmed
    || Number(metrics.false_positives) !== state.counts.falsePositive
  ) {
    error.hidden = false;
    error.textContent = `results.json reports n=${metrics.n}, planets=${metrics.planets}, false positives=${metrics.false_positives}. The feature table has ${state.rows.length} rows, ${state.counts.confirmed} confirmed, ${state.counts.falsePositive} false positives. Both are shown as stored.`;
  }
}

function theme() {
  const style = getComputedStyle(document.documentElement);
  const pick = (name, fallback) => style.getPropertyValue(name).trim() || fallback;
  return {
    ink: pick("--ink", "#f6f2e8"),
    muted: pick("--muted", "#d4cdc0"),
    faint: pick("--faint", "#b7b0a2"),
    brass: pick("--brass", "#e4c27a"),
    planet: pick("--planet", "#8ee0c2"),
    fp: pick("--fp", "#f0a588"),
    grid: "rgba(246, 242, 232, 0.08)",
    frame: "rgba(246, 242, 232, 0.28)",
  };
}

function setupCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, rect.width);
  const h = Math.max(1, rect.height);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  if (!ctx) return { ctx: null, w, h };
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function niceTicks(min, max, count) {
  const span = max - min || 1;
  const step0 = span / Math.max(1, count);
  const mag = 10 ** Math.floor(Math.log10(step0));
  const err = step0 / mag;
  const nice = err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1;
  const step = nice * mag;
  const start = Math.ceil((min + step * 1e-6) / step) * step;
  const ticks = [];
  for (let value = start; value <= max + step * 0.001; value += step) {
    ticks.push(Number(value.toPrecision(12)));
    if (ticks.length > 8) break;
  }
  return ticks;
}

function drawMark(ctx, x, y, planet, radius) {
  ctx.beginPath();
  if (planet) {
    ctx.arc(x, y, radius, 0, Math.PI * 2);
  } else {
    ctx.moveTo(x, y - radius);
    ctx.lineTo(x + radius, y);
    ctx.lineTo(x, y + radius);
    ctx.lineTo(x - radius, y);
    ctx.closePath();
  }
  ctx.fill();
  ctx.stroke();
}

function drawScatter(canvas, spec) {
  const { ctx, w, h } = setupCanvas(canvas);
  if (!ctx || w < 40 || h < 40) return;
  const colors = theme();
  ctx.clearRect(0, 0, w, h);
  const finite = spec.points.filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y));
  if (!finite.length) return;
  let xMin = Math.min(...finite.map((point) => point.x));
  let xMax = Math.max(...finite.map((point) => point.x));
  let yMin = Math.min(...finite.map((point) => point.y));
  let yMax = Math.max(...finite.map((point) => point.y));
  if (spec.includeXZero) xMin = Math.min(0, xMin);
  if (spec.includeYZero) yMin = Math.min(0, yMin);
  const xPad = (xMax - xMin || 1) * 0.06;
  const yPad = (yMax - yMin || 1) * 0.1;
  xMin -= xPad;
  xMax += xPad;
  yMin -= yPad;
  yMax += yPad;
  const plotW = w - PLOT_PAD.left - PLOT_PAD.right;
  const plotH = h - PLOT_PAD.top - PLOT_PAD.bottom;
  const xOf = (value) => PLOT_PAD.left + ((value - xMin) / (xMax - xMin)) * plotW;
  const yOf = (value) => PLOT_PAD.top + (1 - (value - yMin) / (yMax - yMin)) * plotH;

  ctx.font = '11px "IBM Plex Mono", ui-monospace, monospace';
  ctx.lineWidth = 1;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillStyle = colors.faint;
  for (const tick of niceTicks(xMin, xMax, 4)) {
    const x = xOf(tick);
    ctx.strokeStyle = colors.grid;
    ctx.beginPath();
    ctx.moveTo(x, PLOT_PAD.top);
    ctx.lineTo(x, PLOT_PAD.top + plotH);
    ctx.stroke();
    ctx.fillText(formatTick(tick), x, PLOT_PAD.top + plotH + 8);
  }
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const tick of niceTicks(yMin, yMax, 4)) {
    const y = yOf(tick);
    ctx.strokeStyle = colors.grid;
    ctx.beginPath();
    ctx.moveTo(PLOT_PAD.left, y);
    ctx.lineTo(PLOT_PAD.left + plotW, y);
    ctx.stroke();
    ctx.fillStyle = colors.faint;
    ctx.fillText(formatTick(tick), PLOT_PAD.left - 8, y);
  }
  if (spec.xReference != null && spec.xReference >= xMin && spec.xReference <= xMax) {
    ctx.strokeStyle = colors.brass;
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(xOf(spec.xReference), PLOT_PAD.top);
    ctx.lineTo(xOf(spec.xReference), PLOT_PAD.top + plotH);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.strokeStyle = colors.frame;
  ctx.strokeRect(PLOT_PAD.left, PLOT_PAD.top, plotW, plotH);
  ctx.fillStyle = colors.muted;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(spec.xLabel, PLOT_PAD.left + plotW / 2, h - 2);
  ctx.save();
  ctx.translate(14, PLOT_PAD.top + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(spec.yLabel, 0, 0);
  ctx.restore();

  const hits = [];
  const ordered = finite.slice().sort((a, b) => Number(a.selected) - Number(b.selected));
  for (const point of ordered) {
    const x = xOf(point.x);
    const y = yOf(point.y);
    ctx.globalAlpha = point.active || point.selected ? 1 : 0.16;
    ctx.fillStyle = point.planet ? colors.planet : colors.fp;
    ctx.strokeStyle = "rgba(11, 13, 17, 0.9)";
    ctx.lineWidth = 1;
    drawMark(ctx, x, y, point.planet, point.selected ? POINT_RADIUS + 2 : POINT_RADIUS);
    if (point.selected) {
      ctx.globalAlpha = 1;
      ctx.beginPath();
      ctx.arc(x, y, POINT_RADIUS + 7, 0, Math.PI * 2);
      ctx.strokeStyle = colors.brass;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    if (point.active || point.selected) hits.push({ x, y, row: point.row, r: HIT_RADIUS });
  }
  canvas._plot = { hits };
}

function drawHist(canvas, spec) {
  const { ctx, w, h } = setupCanvas(canvas);
  if (!ctx || w < 40 || h < 40) return;
  const colors = theme();
  ctx.clearRect(0, 0, w, h);
  const project = (value) => (spec.log ? Math.log10(value) : value);
  const usable = (value) => Number.isFinite(value) && (!spec.log || value > 0);
  const all = spec.series.flatMap((series) => series.values).filter(usable);
  if (!all.length) return;
  let lo = Math.min(...all.map(project));
  let hi = Math.max(...all.map(project));
  if (!(hi > lo)) hi = lo + 1;
  const pad = (hi - lo) * 0.05;
  lo -= pad;
  hi += pad;
  if (!spec.log && Math.min(...all) >= 0) lo = Math.max(0, lo);
  const step = (hi - lo) / HIST_BINS;
  const counts = spec.series.map(() => Array(HIST_BINS).fill(0));
  spec.series.forEach((series, seriesIndex) => {
    for (const value of series.values) {
      if (!usable(value)) continue;
      let index = Math.floor((project(value) - lo) / step);
      index = Math.min(HIST_BINS - 1, Math.max(0, index));
      counts[seriesIndex][index] += 1;
    }
  });
  const maxCount = Math.max(1, ...counts.flat());
  const padL = 28;
  const padR = 8;
  const padT = 10;
  const padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const groupW = plotW / HIST_BINS;
  const barW = groupW / (spec.series.length + 1);
  ctx.strokeStyle = colors.grid;
  ctx.strokeRect(padL, padT, plotW, plotH);
  spec.series.forEach((series, seriesIndex) => {
    counts[seriesIndex].forEach((count, index) => {
      const barH = (count / maxCount) * (plotH - 2);
      const x = padL + index * groupW + barW * (seriesIndex + 0.5);
      const y = padT + plotH - barH;
      ctx.globalAlpha = 0.9;
      ctx.fillStyle = series.planet ? colors.planet : colors.fp;
      ctx.fillRect(x, y, barW, barH);
      ctx.globalAlpha = 1;
    });
  });
  ctx.fillStyle = colors.faint;
  ctx.font = '10px "IBM Plex Mono", ui-monospace, monospace';
  ctx.textBaseline = "top";
  const edgeLabel = (edge) => (spec.log ? formatPpm(10 ** edge) : formatTick(edge));
  ctx.textAlign = "left";
  ctx.fillText(edgeLabel(lo), padL, padT + plotH + 6);
  ctx.textAlign = "center";
  ctx.fillText(edgeLabel((lo + hi) / 2), padL + plotW / 2, padT + plotH + 6);
  ctx.textAlign = "right";
  ctx.fillText(edgeLabel(hi), padL + plotW, padT + plotH + 6);
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("0", padL - 4, padT + plotH);
  ctx.fillText(String(maxCount), padL - 4, padT + 4);
  if (usable(spec.marker)) {
    const x = padL + ((project(spec.marker) - lo) / (hi - lo)) * plotW;
    if (x >= padL && x <= padL + plotW) {
      ctx.strokeStyle = colors.brass;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();
    }
  }
}

function drawSchematic(row, feat, score) {
  const canvas = $("schematic");
  const caption = $("schematic-caption");
  if (!canvas || !row || !feat) return;
  const { ctx, w, h } = setupCanvas(canvas);
  if (!ctx) return;
  const colors = theme();
  ctx.clearRect(0, 0, w, h);
  const depth = feat.values.depth;
  const sec = secondaryDepth(row, feat);
  const fraction = widthFraction(row, feat);
  const half = Math.max(0, fraction) / 2;
  const primary = depth > 0 ? depth : 0;
  const secondary = sec != null && sec > 0 ? sec : 0;
  const samples = 360;
  const phaseAt = (index) => -0.25 + (index / (samples - 1));
  const fluxAt = (phase) => {
    let flux = 1;
    if (primary > 0 && Math.abs(phase) < half) flux -= primary;
    if (secondary > 0 && Math.abs(phase - 0.5) < half) flux -= secondary;
    return flux;
  };
  const forced = [0, half, -half, 0.5, 0.5 - half, 0.5 + half];
  let yMin = 1;
  for (let i = 0; i < samples; i++) yMin = Math.min(yMin, fluxAt(phaseAt(i)));
  for (const phase of forced) yMin = Math.min(yMin, fluxAt(phase));
  const span = Math.max(primary, secondary, 1e-5);
  yMin = Math.min(yMin, 1 - span);
  const yLo = yMin - span * 0.22;
  const yHi = 1 + span * 0.16;
  const gap = 16;
  const stacked = w < 560;
  const panels = stacked
    ? [
      { x: 8, y: 8, w: w - 16, h: (h - 24) / 2, x0: -0.25, x1: 0.75, title: "Full orbit" },
      { x: 8, y: 12 + (h - 24) / 2, w: w - 16, h: (h - 24) / 2, x0: -Math.max(half * 4, 0.02), x1: Math.max(half * 4, 0.02), title: "Primary, zoomed in phase" },
    ]
    : [
      { x: 8, y: 8, w: (w - gap - 16) * 0.62, h: h - 16, x0: -0.25, x1: 0.75, title: "Full orbit" },
      { x: 8 + (w - gap - 16) * 0.62 + gap, y: 8, w: (w - gap - 16) * 0.38, h: h - 16, x0: -Math.max(half * 4, 0.02), x1: Math.max(half * 4, 0.02), title: "Primary, zoomed in phase" },
    ];

  function strokePanel(panel) {
    const xOf = (phase) => panel.x + ((phase - panel.x0) / (panel.x1 - panel.x0)) * panel.w;
    const yOf = (flux) => panel.y + (1 - (flux - yLo) / (yHi - yLo)) * (panel.h - 18);
    ctx.strokeStyle = colors.frame;
    ctx.strokeRect(panel.x, panel.y, panel.w, panel.h - 14);
    ctx.fillStyle = colors.faint;
    ctx.font = '11px "IBM Plex Mono", ui-monospace, monospace';
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(panel.title, panel.x + 6, panel.y + 4);
    ctx.beginPath();
    ctx.strokeStyle = colors.brass;
    ctx.lineWidth = 1.6;
    let started = false;
    const push = (phase) => {
      if (phase < panel.x0 || phase > panel.x1) return;
      const x = xOf(phase);
      const y = yOf(fluxAt(phase));
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    };
    push(panel.x0);
    const marks = [panel.x0, -half, half, 0.5 - half, 0.5, 0.5 + half, panel.x1]
      .filter((phase, index, list) => list.indexOf(phase) === index)
      .sort((a, b) => a - b);
    for (let i = 0; i < marks.length - 1; i++) {
      const a = Math.max(marks[i], panel.x0);
      const b = Math.min(marks[i + 1], panel.x1);
      if (b <= a) continue;
      const steps = 24;
      for (let s = 0; s <= steps; s++) push(a + ((b - a) * s) / steps);
    }
    ctx.stroke();
    ctx.fillStyle = colors.muted;
    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    ctx.fillText("1.0", panel.x + panel.w - 4, yOf(1) - 2);
  }
  for (const panel of panels) strokePanel(panel);

  const secSentence = (() => {
    if (feat.custom) {
      return secondary > 0
        ? `The secondary notch is the typed depth times the typed ratio (${formatSig(secondary)}), not a stored light curve.`
        : "The edited secondary product is not a positive dip, so phase 0.5 is flat.";
    }
    if (sec == null) return "Secondary depth is blank in the file, so phase 0.5 is left flat. The stored ratio is not used to invent a dip.";
    if (sec > 0) return `A stored secondary depth of ${formatSig(sec)} is drawn at phase 0.5.`;
    return `The stored secondary depth is ${formatSig(sec)} (not a dip), so phase 0.5 is flat.`;
  })();
  caption.textContent = `Schematic from the ${feat.custom ? "edited" : "saved"} summary numbers, not from Kepler pixels. Primary depth ${formatSig(primary)} (${formatPpm(primary)} ppm). Event width ${formatFixed(Math.max(0, fraction) * 100, 2)}% of the orbit. Vertical scale is set from this target so the dip can be seen; it is not shared across the sample. ${secSentence} In-sample score ${score.toFixed(3)}.`;
}

function scatterPoints() {
  const visible = new Set(visibleRows().map((row) => row.n));
  return state.rows.map((row) => ({
    row,
    planet: dispositionOf(row) === "confirmed",
    active: visible.has(row.n),
    selected: row.n === state.selectedId,
  }));
}

function drawAll() {
  if (!state.ready) return;
  const points = scatterPoints();
  const shown = points.filter((point) => point.active).length;
  drawScatter($("plot-period"), {
    xLabel: "Orbital period (days)",
    yLabel: "Transit SNR",
    includeYZero: true,
    points: points.map((point) => ({ ...point, x: Number(point.row.P), y: Number(point.row.snr) })),
  });
  drawScatter($("plot-binary"), {
    xLabel: "Secondary ratio",
    yLabel: "Odd/even gap",
    includeXZero: true,
    includeYZero: true,
    xReference: 0,
    points: points.map((point) => ({ ...point, x: Number(point.row.sec_ratio), y: Number(point.row.oe_diff) })),
  });
  const confirmed = state.rows.filter((row) => dispositionOf(row) === "confirmed");
  const fps = state.rows.filter((row) => dispositionOf(row) === "false_positive");
  const row = selected();
  const specs = [
    ["hist-P", "P", false],
    ["hist-snr", "snr", false],
    ["hist-depth", "depth", true],
    ["hist-sec", "sec_ratio", false],
  ];
  for (const [id, key, log] of specs) {
    drawHist($(id), {
      log,
      marker: row ? Number(row[key]) : NaN,
      series: [
        { planet: true, values: confirmed.map((item) => Number(item[key])) },
        { planet: false, values: fps.map((item) => Number(item[key])) },
      ],
    });
  }
  const cap = (id, text) => {
    const el = $(id);
    if (el) el.textContent = `${text} ${shown} of ${state.rows.length} pass the current filters; the others are faint.`;
  };
  cap("cap-period", "Orbital period against transit signal-to-noise.");
  cap("cap-binary", "Secondary-eclipse ratio against the odd/even depth gap. The dashed line is a secondary ratio of zero, a physical reference, not a decision threshold.");
  if (row) drawSchematic(row, activeFeatures(row), probability(state.model, vectorFromValues(activeFeatures(row).values)));
}

function showTip(event, row, outside) {
  const tip = $("tip");
  tip.hidden = false;
  tip.innerHTML = `<strong>${esc(row.n)}</strong><br>${esc(dispositionLabel(dispositionOf(row)))}<br>Period ${formatFixed(Number(row.P), 3)} d · SNR ${formatFixed(Number(row.snr), 2)}<br>In-sample score ${(row.score * 100).toFixed(1)}%${outside ? "<br>Outside the current filters" : ""}`;
  const width = 220;
  tip.style.left = `${Math.min(window.innerWidth - width, event.clientX + 14)}px`;
  tip.style.top = `${Math.max(8, event.clientY - 20)}px`;
}

function hideTip() {
  $("tip").hidden = true;
}

function hitTest(canvas, event) {
  const plot = canvas._plot;
  if (!plot) return null;
  const rect = canvas.getBoundingClientRect();
  const x = event.clientX - rect.left;
  const y = event.clientY - rect.top;
  let best = null;
  let bestDistance = Infinity;
  for (const hit of plot.hits) {
    const distance = Math.hypot(hit.x - x, hit.y - y);
    if (distance <= hit.r && distance < bestDistance) {
      best = hit;
      bestDistance = distance;
    }
  }
  return best;
}

function bindPlots() {
  for (const id of ["plot-period", "plot-binary"]) {
    const canvas = $(id);
    canvas.addEventListener("mousemove", (event) => {
      const hit = hitTest(canvas, event);
      if (!hit) {
        hideTip();
        return;
      }
      const visible = new Set(visibleRows().map((row) => row.n));
      showTip(event, hit.row, !visible.has(hit.row.n));
    });
    canvas.addEventListener("mouseleave", hideTip);
    canvas.addEventListener("click", (event) => {
      const hit = hitTest(canvas, event);
      if (!hit) return;
      selectRow(hit.row.n, { open: true, scroll: true });
    });
  }
}

function isMobileDrawer() {
  return window.matchMedia("(max-width: 959px)").matches;
}

function setInert(on) {
  document.querySelectorAll("header, nav.contents, #catalog, #figures, #record, #sources, #launcher").forEach((el) => {
    el.inert = on;
  });
}

function syncDrawerA11y() {
  const inspector = $("inspector");
  if (!isMobileDrawer()) {
    inspector.removeAttribute("aria-hidden");
    return;
  }
  inspector.setAttribute("aria-hidden", inspector.classList.contains("is-open") ? "false" : "true");
}

function openDrawer() {
  if (!isMobileDrawer()) return;
  const inspector = $("inspector");
  inspector.classList.add("is-open");
  $("backdrop").hidden = false;
  $("backdrop").classList.add("is-open");
  document.body.classList.add("drawer-open");
  inspector.setAttribute("role", "dialog");
  inspector.setAttribute("aria-modal", "true");
  setInert(true);
  syncDrawerA11y();
  $("close-inspector").focus();
  drawAll();
}

function closeDrawer() {
  const inspector = $("inspector");
  inspector.classList.remove("is-open");
  $("backdrop").hidden = true;
  $("backdrop").classList.remove("is-open");
  document.body.classList.remove("drawer-open");
  inspector.removeAttribute("role");
  inspector.removeAttribute("aria-modal");
  setInert(false);
  syncDrawerA11y();
}

function syncSortControls() {
  $("sort-select").value = state.sortKey;
  const dirButton = $("sort-dir");
  dirButton.textContent = state.sortDir === 1 ? "Ascending" : "Descending";
  dirButton.setAttribute("aria-label", `Sort direction, currently ${state.sortDir === 1 ? "ascending" : "descending"}`);
  document.querySelectorAll("th button[data-sort]").forEach((button) => {
    const key = button.dataset.sort;
    const header = button.closest("th");
    const active = state.sortKey === key;
    header.setAttribute("aria-sort", active ? (state.sortDir === 1 ? "ascending" : "descending") : "none");
    const arrow = active ? (state.sortDir === 1 ? " ↑" : " ↓") : "";
    button.textContent = `${SORT_LABEL[key]}${arrow}`;
  });
}

function resetFilters() {
  state.query = "";
  state.disposition = "all";
  state.onlyDisagree = false;
  state.sortKey = "file";
  state.sortDir = 1;
  $("search").value = "";
  $("only-disagree").checked = false;
  for (const id of ["min-P", "max-P", "min-snr", "max-snr", "min-score", "max-score", "min-depth", "max-depth"]) {
    $(id).value = "";
  }
  document.querySelectorAll(".chip").forEach((button) => {
    const on = button.dataset.disposition === "all";
    button.classList.toggle("is-on", on);
    button.setAttribute("aria-pressed", on ? "true" : "false");
  });
  syncSortControls();
  renderLists();
}

function setPlaceholders() {
  const nums = (key, scale = 1) => state.rows.map((row) => Number(row[key]) * scale).filter(Number.isFinite);
  const period = nums("P");
  const snr = nums("snr");
  const depth = nums("depth", PPM);
  $("min-P").placeholder = `min ${formatFixed(Math.min(...period), 2)}`;
  $("max-P").placeholder = `max ${formatFixed(Math.max(...period), 2)}`;
  $("min-snr").placeholder = `min ${formatFixed(Math.min(...snr), 2)}`;
  $("max-snr").placeholder = `max ${formatFixed(Math.max(...snr), 2)}`;
  $("min-depth").placeholder = `min ${formatPpm(Math.min(...depth) / PPM)}`;
  $("max-depth").placeholder = `max ${formatPpm(Math.max(...depth) / PPM)}`;
  $("min-score").placeholder = "0";
  $("max-score").placeholder = "100";
}

function showFatal(message) {
  const error = $("app-error");
  error.hidden = false;
  error.innerHTML = `<p>${esc(message)}</p><p><button type="button" id="retry" class="ghost">Try again</button></p>`;
  $("retry").addEventListener("click", () => {
    error.hidden = true;
    error.textContent = "";
    boot();
  });
  $("app-status").textContent = "";
}

function bind() {
  $("filters").addEventListener("submit", (event) => event.preventDefault());
  $("whatif").addEventListener("submit", (event) => event.preventDefault());
  $("search").addEventListener("input", (event) => {
    state.query = event.target.value.trim();
    renderLists();
  });
  for (const id of ["min-P", "max-P", "min-snr", "max-snr", "min-score", "max-score", "min-depth", "max-depth"]) {
    $(id).addEventListener("input", () => renderLists());
  }
  document.querySelectorAll(".chip").forEach((button) => {
    button.addEventListener("click", () => {
      state.disposition = button.dataset.disposition;
      document.querySelectorAll(".chip").forEach((chip) => {
        const on = chip === button;
        chip.classList.toggle("is-on", on);
        chip.setAttribute("aria-pressed", on ? "true" : "false");
      });
      renderLists();
    });
  });
  $("only-disagree").addEventListener("change", (event) => {
    state.onlyDisagree = event.target.checked;
    renderLists();
  });
  $("reset-filters").addEventListener("click", resetFilters);
  $("random-koi").addEventListener("click", () => {
    const pool = visibleRows();
    const source = pool.length ? pool : state.rows;
    if (!source.length) return;
    const row = source[Math.floor(Math.random() * source.length)];
    selectRow(row.n, { open: true, scroll: true });
  });
  $("sort-select").addEventListener("change", (event) => {
    state.sortKey = event.target.value;
    state.sortDir = SORT_DEFAULT_DIR[state.sortKey] || 1;
    syncSortControls();
    renderLists();
  });
  $("sort-dir").addEventListener("click", () => {
    state.sortDir *= -1;
    syncSortControls();
    renderLists();
  });
  document.querySelectorAll("th button[data-sort]").forEach((button) => {
    button.addEventListener("click", () => {
      const key = button.dataset.sort;
      if (state.sortKey === key) state.sortDir *= -1;
      else {
        state.sortKey = key;
        state.sortDir = SORT_DEFAULT_DIR[key];
      }
      syncSortControls();
      renderLists();
    });
  });
  $("rows").addEventListener("click", (event) => {
    const tr = event.target.closest("tr");
    if (!tr) return;
    selectRow(tr.dataset.id, { open: true });
  });
  $("rows").addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    const tr = event.target.closest("tr");
    if (!tr) return;
    event.preventDefault();
    selectRow(tr.dataset.id, { open: true });
  });
  $("close-inspector").addEventListener("click", closeDrawer);
  $("backdrop").addEventListener("click", closeDrawer);
  $("launcher").addEventListener("click", openDrawer);
  for (const key of FEATURE_KEYS) {
    $(`f-${key}`).addEventListener("input", () => {
      const row = selected();
      if (!row) return;
      state.custom = !inputsMatch(row);
      renderInspector();
    });
  }
  $("reset-whatif").addEventListener("click", () => {
    const row = selected();
    if (!row) return;
    fillInputs(row);
    state.custom = false;
    renderInspector();
  });
  $("copy-link").addEventListener("click", async () => {
    const row = selected();
    if (!row) return;
    const url = new URL(location.href);
    url.hash = encodeURIComponent(row.n);
    const status = $("copy-status");
    try {
      await navigator.clipboard.writeText(url.toString());
      status.textContent = "Link copied.";
    } catch (err) {
      status.textContent = url.toString();
    }
  });
  document.addEventListener("keydown", (event) => {
    const typing = event.target && (event.target.matches("input, textarea, select") || event.target.isContentEditable);
    if (event.key === "/" && !typing) {
      event.preventDefault();
      $("search").focus();
      return;
    }
    const inspector = $("inspector");
    if (!inspector.classList.contains("is-open")) return;
    if (event.key === "Escape") {
      closeDrawer();
      return;
    }
    if (event.key !== "Tab") return;
    const focusable = [...inspector.querySelectorAll("button, a, input, select, textarea")].filter((el) => !el.disabled && el.offsetParent !== null);
    if (!focusable.length) return;
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  });
  bindPlots();
  const drawerMedia = window.matchMedia("(max-width: 959px)");
  drawerMedia.addEventListener("change", () => {
    if (!drawerMedia.matches) closeDrawer();
    syncDrawerA11y();
  });
  const observer = new ResizeObserver(() => drawAll());
  observer.observe($("figures"));
  observer.observe($("schematic"));
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => drawAll());
}

async function boot() {
  $("app-status").textContent = "Reading the saved feature table…";
  $("catalog").setAttribute("aria-busy", "true");
  let csvText = null;
  let metrics = null;
  let csvError = null;
  let metricsError = null;
  try {
    csvText = await fetchText("features.csv");
  } catch (err) {
    csvError = err;
  }
  try {
    metrics = await fetchJson("results.json");
  } catch (err) {
    metricsError = err;
  }
  if (csvError) {
    showFatal(`Could not read features.csv (${csvError.message}). The catalog needs that file beside this page.`);
    $("catalog").setAttribute("aria-busy", "false");
    return;
  }
  $("app-status").textContent = "Fitting the in-browser logistic model…";
  await new Promise((resolve) => setTimeout(resolve, 0));
  try {
    ingest(csvText);
  } catch (err) {
    showFatal(err.message || "The feature table could not be read.");
    $("catalog").setAttribute("aria-busy", "false");
    return;
  }
  renderTape();
  renderScoreSource();
  renderLoo();
  setPlaceholders();
  if (metricsError) {
    $("record-error").hidden = false;
    $("record-error").textContent = `Could not read results.json (${metricsError.message}). Research accuracies are hidden rather than replaced.`;
    $("stat-rf-note").textContent = "results.json did not load";
  } else {
    renderMetrics(metrics);
  }
  const hash = decodeURIComponent(location.hash.replace(/^#/, ""));
  const hashed = state.rows.find((row) => row.n === hash);
  state.selectedId = hashed ? hashed.n : state.rows[0].n;
  $("app-status").textContent = "";
  $("catalog").setAttribute("aria-busy", "false");
  $("launcher").hidden = false;
  syncSortControls();
  syncDrawerA11y();
  renderTable();
  renderInspector();
  drawAll();
  historyReplace(state.selectedId);
  if (hashed) openDrawer();
}

bind();
boot();
