/* Client-side Heart Disease Prediction (Standardized L2 Logistic Regression) */

(function () {
  "use strict";

  const FEATURES = [
    { key: "age", label: "Age" },
    { key: "sex", label: "Sex" },
    { key: "cp", label: "Chest Pain (cp)" },
    { key: "trestbps", label: "Resting BP" },
    { key: "chol", label: "Cholesterol" },
    { key: "fbs", label: "Fasting Sugar" },
    { key: "restecg", label: "Resting ECG" },
    { key: "thalach", label: "Max Heart Rate" },
    { key: "exang", label: "Ex. Angina" },
    { key: "oldpeak", label: "ST Depression" },
    { key: "slope", label: "ST Slope" },
    { key: "ca", label: "Vessels (ca)" },
    { key: "thal", label: "Thalassemia" },
  ];

  const PRESETS = {
    low: {
      age: 62,
      sex: 0,
      cp: 0,
      trestbps: 140,
      chol: 268,
      fbs: 0,
      restecg: 0,
      thalach: 140,
      exang: 1,
      oldpeak: 3.6,
      slope: 0,
      ca: 2,
      thal: 3,
    },
    high: {
      age: 41,
      sex: 0,
      cp: 2,
      trestbps: 118,
      chol: 198,
      fbs: 0,
      restecg: 1,
      thalach: 178,
      exang: 0,
      oldpeak: 0.2,
      slope: 2,
      ca: 0,
      thal: 2,
    },
  };

  const state = {
    rows: [],
    threshold: 0.5,
    model: null,
    testResults: [],
    rocPoints: [],
    auc: 0,
    cohortFilter: "all",
    cohortSearch: "",
  };

  const el = {};

  function cacheElements() {
    [
      "dataset-badge",
      "preset-low",
      "preset-high",
      "theme-toggle",
      "theme-icon",
      "kpi-auc",
      "kpi-split-meta",
      "kpi-acc",
      "kpi-acc-meta",
      "kpi-recall",
      "kpi-precision",
      "kpi-f1-meta",
      "threshold-slider",
      "threshold-value",
      "verdict-badge",
      "prob-value",
      "prob-meta",
      "gauge-fill",
      "gauge-marker",
      "contrib-list",
      "roc-auc-pill",
      "roc-chart",
      "cm-grid",
      "weights-list",
      "table-meta",
      "cohort-filter",
      "cohort-search",
      "cohort-body",
    ].forEach((id) => {
      el[id] = document.getElementById(id);
    });
  }

  /* -------------------- Deterministic Split & Logistic Regression -------------------- */

  function createRng(seed) {
    let s = seed >>> 0;
    return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  }

  function shuffle(arr, rng) {
    const copy = arr.slice();
    for (let i = copy.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    return copy;
  }

  function stratifiedSplit(rows, testRatio = 0.2, seed = 42) {
    const rng = createRng(seed);
    const pos = shuffle(
      rows.filter((r) => r.target === 1),
      rng
    );
    const neg = shuffle(
      rows.filter((r) => r.target === 0),
      rng
    );
    const posTestCount = Math.round(pos.length * testRatio);
    const negTestCount = Math.round(neg.length * testRatio);

    return {
      train: pos.slice(posTestCount).concat(neg.slice(negTestCount)),
      test: pos.slice(0, posTestCount).concat(neg.slice(0, negTestCount)),
    };
  }

  function fitScaler(rows) {
    const keys = FEATURES.map((f) => f.key);
    const means = keys.map(
      (k) => rows.reduce((a, r) => a + r[k], 0) / rows.length
    );
    const stds = keys.map((k, idx) => {
      const variance =
        rows.reduce((a, r) => a + (r[k] - means[idx]) ** 2, 0) / rows.length;
      return Math.sqrt(variance) || 1;
    });
    return { keys, means, stds };
  }

  function transform(row, scaler) {
    return scaler.keys.map((k, i) => (row[k] - scaler.means[i]) / scaler.stds[i]);
  }

  function sigmoid(z) {
    if (z >= 0) {
      const ez = Math.exp(-z);
      return 1 / (1 + ez);
    }
    const ez = Math.exp(z);
    return ez / (1 + ez);
  }

  function trainLogisticRegression(trainRows, lr = 0.12, epochs = 1400, l2 = 1.0) {
    const scaler = fitScaler(trainRows);
    const X = trainRows.map((r) => transform(r, scaler));
    const y = trainRows.map((r) => r.target);
    const n = X.length;
    const d = scaler.keys.length;

    const weights = new Array(d).fill(0);
    let bias = 0;

    for (let ep = 0; ep < epochs; ep++) {
      const gradW = new Array(d).fill(0);
      let gradB = 0;

      for (let i = 0; i < n; i++) {
        let z = bias;
        for (let j = 0; j < d; j++) z += weights[j] * X[i][j];
        const err = sigmoid(z) - y[i];
        gradB += err;
        for (let j = 0; j < d; j++) gradW[j] += err * X[i][j];
      }

      bias -= (lr * gradB) / n;
      for (let j = 0; j < d; j++) {
        const reg = (l2 / n) * weights[j];
        weights[j] -= lr * (gradW[j] / n + reg);
      }
    }

    return { scaler, weights, bias };
  }

  function predictProba(row, model) {
    const x = transform(row, model.scaler);
    let z = model.bias;
    const contributions = FEATURES.map((f, j) => {
      const c = model.weights[j] * x[j];
      z += c;
      return { key: f.key, label: f.label, value: c };
    });
    return { prob: sigmoid(z), z, contributions };
  }

  function computeRoc(results) {
    const thresholds = [];
    for (let t = 0; t <= 100; t++) thresholds.push(t / 100);
    const totalPos = results.filter((r) => r.target === 1).length || 1;
    const totalNeg = results.filter((r) => r.target === 0).length || 1;

    const points = thresholds
      .map((thr) => {
        let tp = 0;
        let fp = 0;
        results.forEach((r) => {
          if (r.prob >= thr) {
            if (r.target === 1) tp++;
            else fp++;
          }
        });
        return { thr, fpr: fp / totalNeg, tpr: tp / totalPos };
      })
      .sort((a, b) => a.fpr - b.fpr || a.tpr - b.tpr);

    let auc = 0;
    for (let i = 1; i < points.length; i++) {
      auc +=
        (points[i].fpr - points[i - 1].fpr) *
        (points[i].tpr + points[i - 1].tpr) *
        0.5;
    }
    return { points, auc };
  }

  function computeMetricsAt(results, thr) {
    let tp = 0;
    let tn = 0;
    let fp = 0;
    let fn = 0;

    results.forEach((r) => {
      const pred = r.prob >= thr ? 1 : 0;
      if (pred === 1 && r.target === 1) tp++;
      else if (pred === 0 && r.target === 0) tn++;
      else if (pred === 1 && r.target === 0) fp++;
      else fn++;
    });

    const total = Math.max(1, tp + tn + fp + fn);
    const acc = (tp + tn) / total;
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 =
      precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    const fpr = fp + tn > 0 ? fp / (fp + tn) : 0;

    return { tp, tn, fp, fn, acc, precision, recall, f1, fpr };
  }

  /* -------------------- Rendering -------------------- */

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function svgEl(tag, attrs = {}) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, String(v)));
    return node;
  }

  function renderDivergingBars(container, items, maxAbs) {
    const safeMax = Math.max(0.25, maxAbs);
    container.innerHTML = items
      .map((item) => {
        const pct = Math.min(50, (Math.abs(item.value) / safeMax) * 50);
        const isPos = item.value >= 0;
        const left = isPos ? 50 : 50 - pct;
        const color = isPos ? "var(--risk-high)" : "var(--risk-low)";
        const sign = isPos ? "+" : "";
        return `
          <div class="bar-row">
            <span class="bar-label" title="${item.label}">${item.label}</span>
            <div class="bar-track">
              <div class="bar-center"></div>
              <div class="bar-fill" style="left:${left}%; width:${pct}%; background:${color}"></div>
            </div>
            <span class="bar-val">${sign}${item.value.toFixed(2)}</span>
          </div>
        `;
      })
      .join("");
  }

  function readPatientForm() {
    const obj = {};
    FEATURES.forEach((f) => {
      const node = document.getElementById(`f-${f.key}`);
      obj[f.key] = Number(node.value);
    });
    return obj;
  }

  function applyPreset(presetKey) {
    const p = PRESETS[presetKey];
    if (!p) return;
    Object.entries(p).forEach(([k, v]) => {
      const node = document.getElementById(`f-${k}`);
      if (node) node.value = String(v);
    });
    renderPrediction();
  }

  function renderPrediction() {
    const patient = readPatientForm();
    const { prob, contributions } = predictProba(patient, state.model);
    const isHigh = prob >= state.threshold;

    el["prob-value"].textContent = `${(prob * 100).toFixed(1)}%`;
    el["prob-meta"].textContent = `Threshold ${state.threshold.toFixed(2)}`;
    el["verdict-badge"].textContent = isHigh ? "Target = 1 (Elevated)" : "Target = 0 (Lower)";
    el["verdict-badge"].className = `verdict-badge ${isHigh ? "is-high" : "is-low"}`;

    el["gauge-fill"].style.width = `${(prob * 100).toFixed(1)}%`;
    el["gauge-fill"].style.background = isHigh ? "var(--risk-high)" : "var(--risk-low)";
    el["gauge-marker"].style.left = `${(state.threshold * 100).toFixed(1)}%`;

    const top = contributions
      .slice()
      .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
      .slice(0, 7);
    const maxAbs = Math.max(...top.map((t) => Math.abs(t.value)), 0.5);
    renderDivergingBars(el["contrib-list"], top, maxAbs);
  }

  function renderRoc(metrics) {
    const svg = el["roc-chart"];
    svg.innerHTML = "";
    const W = 360;
    const H = 250;
    const pad = { top: 16, right: 18, bottom: 38, left: 42 };
    const iw = W - pad.left - pad.right;
    const ih = H - pad.top - pad.bottom;

    const sx = (v) => pad.left + v * iw;
    const sy = (v) => pad.top + ih - v * ih;

    const border = cssVar("--border");
    const muted = cssVar("--text-muted");
    const textCol = cssVar("--text");
    const riskHigh = cssVar("--risk-high");
    const surface = cssVar("--surface");

    for (let i = 0; i <= 4; i++) {
      const val = i / 4;
      svg.appendChild(
        svgEl("line", {
          x1: pad.left,
          x2: W - pad.right,
          y1: sy(val),
          y2: sy(val),
          stroke: border,
          "stroke-dasharray": i === 0 ? "none" : "2 3",
        })
      );
      const yLbl = svgEl("text", {
        x: pad.left - 8,
        y: sy(val) + 4,
        "text-anchor": "end",
        fill: muted,
        "font-size": 10,
        "font-family": "JetBrains Mono, monospace",
      });
      yLbl.textContent = val.toFixed(2);
      svg.appendChild(yLbl);
    }

    // Random diagonal
    svg.appendChild(
      svgEl("line", {
        x1: sx(0),
        y1: sy(0),
        x2: sx(1),
        y2: sy(1),
        stroke: muted,
        "stroke-dasharray": "4 4",
        opacity: 0.6,
      })
    );

    // ROC path
    const d = state.rocPoints
      .map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.fpr)},${sy(p.tpr)}`)
      .join(" ");
    svg.appendChild(
      svgEl("path", { d, fill: "none", stroke: textCol, "stroke-width": 2 })
    );

    // Operating point
    svg.appendChild(
      svgEl("circle", {
        cx: sx(metrics.fpr),
        cy: sy(metrics.recall),
        r: 6,
        fill: riskHigh,
        stroke: surface,
        "stroke-width": 2,
      })
    );

    const xT = svgEl("text", {
      x: pad.left + iw / 2,
      y: H - 8,
      "text-anchor": "middle",
      fill: muted,
      "font-size": 11,
    });
    xT.textContent = "False Positive Rate";
    svg.appendChild(xT);

    const yT = svgEl("text", {
      x: 12,
      y: pad.top + ih / 2,
      "text-anchor": "middle",
      fill: muted,
      "font-size": 11,
      transform: `rotate(-90 12 ${pad.top + ih / 2})`,
    });
    yT.textContent = "True Positive Rate";
    svg.appendChild(yT);

    el["roc-auc-pill"].textContent = `AUC ${state.auc.toFixed(3)}`;
  }

  function renderMetricsAndDiagnostics() {
    const m = computeMetricsAt(state.testResults, state.threshold);
    el["threshold-value"].textContent = state.threshold.toFixed(2);
    el["kpi-auc"].textContent = state.auc.toFixed(3);
    el["kpi-acc"].textContent = `${(m.acc * 100).toFixed(1)}%`;
    el["kpi-recall"].textContent = `${(m.recall * 100).toFixed(1)}%`;
    el["kpi-precision"].textContent = `${(m.precision * 100).toFixed(1)}%`;
    el["kpi-f1-meta"].textContent = `F1 ${m.f1.toFixed(3)}`;

    el["cm-grid"].innerHTML = `
      <div></div>
      <div class="cm-axis">Pred 0</div>
      <div class="cm-axis">Pred 1</div>

      <div class="cm-axis">Actual 0</div>
      <div class="cm-cell is-correct">
        <span class="cm-num">${m.tn}</span>
        <span class="cm-tag">True Neg</span>
      </div>
      <div class="cm-cell is-error">
        <span class="cm-num">${m.fp}</span>
        <span class="cm-tag">False Pos</span>
      </div>

      <div class="cm-axis">Actual 1</div>
      <div class="cm-cell is-error">
        <span class="cm-num">${m.fn}</span>
        <span class="cm-tag">False Neg</span>
      </div>
      <div class="cm-cell is-correct">
        <span class="cm-num">${m.tp}</span>
        <span class="cm-tag">True Pos</span>
      </div>
    `;

    renderRoc(m);
  }

  function renderGlobalWeights() {
    const items = FEATURES.map((f, i) => ({
      label: f.label,
      value: state.model.weights[i],
    })).sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
    const maxAbs = Math.max(...items.map((x) => Math.abs(x.value)), 0.5);
    renderDivergingBars(el["weights-list"], items, maxAbs);
  }

  function renderCohort() {
    const q = state.cohortSearch.trim();
    const filtered = state.rows
      .map((r, idx) => ({
        ...r,
        idx: idx + 1,
        prob: predictProba(r, state.model).prob,
      }))
      .filter((r) => {
        if (state.cohortFilter !== "all" && String(r.target) !== state.cohortFilter) {
          return false;
        }
        if (!q) return true;
        return (
          String(r.age).includes(q) ||
          String(r.chol).includes(q) ||
          String(r.thalach).includes(q) ||
          String(r.idx) === q
        );
      });

    el["table-meta"].textContent = `Showing ${filtered.length} of ${state.rows.length} deduplicated records`;
    el["cohort-body"].innerHTML = filtered
      .slice(0, 120)
      .map(
        (r) => `
          <tr>
            <td class="mono">${r.idx}</td>
            <td class="mono">${r.age}</td>
            <td>${r.sex === 1 ? "M" : "F"}</td>
            <td class="mono">${r.cp}</td>
            <td class="mono">${r.trestbps}</td>
            <td class="mono">${r.chol}</td>
            <td class="mono">${r.thalach}</td>
            <td class="mono">${r.oldpeak.toFixed(1)}</td>
            <td class="mono">${r.ca}</td>
            <td>
              <span class="target-chip ${r.target === 1 ? "is-pos" : "is-neg"}">
                ${r.target}
              </span>
            </td>
            <td class="mono">${(r.prob * 100).toFixed(1)}%</td>
          </tr>
        `
      )
      .join("");
  }

  function syncThemeIcon() {
    const dark = document.documentElement.getAttribute("data-theme") === "dark";
    el["theme-icon"].textContent = dark ? "☀" : "☾";
  }

  function bindEvents() {
    el["theme-toggle"].addEventListener("click", () => {
      const dark = document.documentElement.getAttribute("data-theme") === "dark";
      const next = dark ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("hd-theme", next);
      syncThemeIcon();
      renderMetricsAndDiagnostics();
    });

    el["threshold-slider"].addEventListener("input", (e) => {
      state.threshold = Number(e.target.value);
      renderMetricsAndDiagnostics();
      renderPrediction();
    });

    FEATURES.forEach((f) => {
      const node = document.getElementById(`f-${f.key}`);
      node.addEventListener("input", renderPrediction);
      node.addEventListener("change", renderPrediction);
    });

    el["preset-low"].addEventListener("click", () => applyPreset("low"));
    el["preset-high"].addEventListener("click", () => applyPreset("high"));

    el["cohort-filter"].addEventListener("change", (e) => {
      state.cohortFilter = e.target.value;
      renderCohort();
    });

    el["cohort-search"].addEventListener("input", (e) => {
      state.cohortSearch = e.target.value;
      renderCohort();
    });
  }

  function parseCsv(text) {
    const clean = text.replace(/^\uFEFF/, "");
    const lines = clean.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    const headers = lines[0].split(",").map((h) => h.trim());
    const seen = new Set();
    const rows = [];

    for (let i = 1; i < lines.length; i++) {
      const raw = lines[i].trim();
      if (seen.has(raw)) continue;
      seen.add(raw);
      const cols = raw.split(",");
      if (cols.length !== headers.length) continue;
      const row = {};
      headers.forEach((h, idx) => {
        row[h] = Number(cols[idx]);
      });
      if (Number.isFinite(row.target)) rows.push(row);
    }
    return rows;
  }

  async function loadData() {
    try {
      const res = await fetch("./HeartDiseasePrediction/heart.csv");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return parseCsv(await res.text());
    } catch {
      if (Array.isArray(window.HEART_DATA) && window.HEART_DATA.length) {
        return window.HEART_DATA.slice();
      }
      throw new Error("Could not load heart.csv");
    }
  }

  async function init() {
    cacheElements();
    syncThemeIcon();
    bindEvents();

    state.rows = await loadData();
    const split = stratifiedSplit(state.rows, 0.2, 42);
    state.model = trainLogisticRegression(split.train, 0.12, 1400, 1.0);
    state.testResults = split.test.map((r) => ({
      ...r,
      prob: predictProba(r, state.model).prob,
    }));

    const roc = computeRoc(state.testResults);
    state.rocPoints = roc.points;
    state.auc = roc.auc;

    el["dataset-badge"].textContent = `heart.csv · ${state.rows.length} unique records (train ${split.train.length} / test ${split.test.length})`;
    el["kpi-split-meta"].textContent = `Hold-out test set (n=${split.test.length})`;

    renderGlobalWeights();
    renderMetricsAndDiagnostics();
    renderPrediction();
    renderCohort();
  }

  init().catch((err) => {
    if (el["dataset-badge"]) el["dataset-badge"].textContent = `Error: ${err.message}`;
  });
})();
