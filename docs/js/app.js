/* VeriLab Studio — Full 6-Stage CRISP-DM Web Application Controller */
(function () {
  "use strict";
  const E = window.VeriLabEngine;

  const THEME_PALETTES = {
    dark: {
      bg: "#1a2030", grid: "#2a344a", fg: "#cbd5e1",
      colors: ["#5b8def", "#e2b94b", "#34b88a", "#e88d55", "#9f7aea", "#d975a4", "#38b2ac", "#9ec856"]
    },
    light: {
      bg: "#f3f6f9", grid: "#d5dde8", fg: "#2c384a",
      colors: ["#3b6fd4", "#c28e18", "#1e8e68", "#d16d36", "#7452c7", "#bd4e84", "#1f8c96", "#6c942c"]
    }
  };

  const STAT_GUIDES = {
    normality: "<strong>Jarque-Bera Normallik Testi:</strong> H₀: Veri normal dağılıma uyar. p &lt; 0.05 ise normal dağılım reddedilir ve parametrik olmayan testler (Mann-Whitney U, Spearman) tercih edilir.",
    two_group: "<strong>İki Grup Karşılaştırması:</strong> İki bağımsız kategori arasında sayısal değişken ortalaması/sıralaması farkını test eder. Welch t-testi ve Mann-Whitney U birlikte raporlanır.",
    anova: "<strong>Tek Yönlü ANOVA:</strong> 3 veya daha fazla grubun ortalamaları arasında istatistiksel olarak anlamlı fark olup olmadığını (F istatistiği) ölçer.",
    chi_square: "<strong>Ki-Kare Bağımsızlık Testi:</strong> İki kategorik değişkenin birbirinden bağımsız olup olmadığını test eder. Cramér's V ilişkinin gücünü (0–1) gösterir.",
    correlation: "<strong>Korelasyon Analizi:</strong> Pearson doğrusal ilişkiyi, Spearman ise monoton ilişkiyi ölçer. |r| ≥ 0.50 güçlü, 0.30–0.49 orta düzey ilişki olarak yorumlanır."
  };

  const state = {
    theme: "dark",
    page: 0,
    spec: null,
    name: "",
    rawDf: null,
    df: null,
    lastReport: null,
    statDone: false,
    vizDone: false,
    mlResult: null,
    predDone: false,
    mlTab: 0
  };

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  function chartLayout(title, extra = {}) {
    const p = THEME_PALETTES[state.theme];
    return Object.assign({
      title: { text: title, font: { color: p.fg, size: 14, family: "Segoe UI" } },
      paper_bgcolor: p.bg,
      plot_bgcolor: p.bg,
      font: { color: p.fg, family: "Segoe UI", size: 12 },
      margin: { t: 44, r: 22, b: 48, l: 58 },
      xaxis: { gridcolor: p.grid, zerolinecolor: p.grid, automargin: true },
      yaxis: { gridcolor: p.grid, zerolinecolor: p.grid, automargin: true },
      legend: { orientation: "h", y: -0.18 }
    }, extra);
  }
  const PLOT_CFG = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"] };

  function renderTable(el, headers, rows) {
    if (!rows.length) {
      el.innerHTML = `<div style="padding:16px;color:var(--muted);">Görüntülenecek kayıt bulunamadı.</div>`;
      return;
    }
    const ths = headers.map(h => `<th>${esc(h)}</th>`).join("");
    const trs = rows.map(r => `<tr>${r.map(v => {
      const num = typeof v === "number";
      const txt = (v === null || v === undefined || (num && Number.isNaN(v))) ? "—" : String(v);
      return `<td class="${num ? "num" : ""}">${esc(txt)}</td>`;
    }).join("")}</tr>`).join("");
    el.innerHTML = `<table><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table>`;
  }

  // ---------------- Theme & Navigation ----------------
  function applyTheme(t) {
    state.theme = t;
    document.documentElement.setAttribute("data-theme", t);
    $("themeBtn").textContent = t === "dark" ? "Yumuşak Açık Tema" : "Gece Koyu Tema";
    if (state.df) {
      renderPrepChart();
      renderVizChart();
      if (state.mlResult) renderMlCharts();
      else renderStatDefaultChart();
    }
  }

  function switchPage(idx) {
    state.page = idx;
    document.querySelectorAll(".nav-btn").forEach((b, i) => b.classList.toggle("active", i === idx));
    document.querySelectorAll(".page").forEach((p, i) => p.classList.toggle("active", i === idx));
    if (idx === 3) { state.vizDone = true; updateCrispChecklist(); }
    if (idx === 5) updateCrispChecklist();
    window.scrollTo({ top: 0, behavior: "instant" });
    setTimeout(() => {
      document.querySelectorAll(".js-plotly-plot").forEach(el => {
        if (window.Plotly && el.offsetParent !== null) Plotly.Plots.resize(el);
      });
    }, 30);
  }

  // ---------------- Dataset Loading ----------------
  async function loadBuiltinDataset(key) {
    const spec = E.BUILTIN_DATASETS.find(s => s.key === key);
    if (!spec) return;
    $("loadingOverlay").classList.add("open");
    $("loadingText").textContent = `${spec.title} yükleniyor...`;
    try {
      const resp = await fetch(spec.filename);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} — ${spec.filename}`);
      const text = await resp.text();
      const df = E.parseCSV(text);
      state.spec = spec;
      state.name = spec.title;
      setDataFrame(df);
    } catch (err) {
      alert("Veri seti yüklenemedi: " + err.message);
    } finally {
      $("loadingOverlay").classList.remove("open");
    }
  }

  function handleCustomCSV(file) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const df = E.parseCSV(String(reader.result || ""));
        state.spec = null;
        state.name = file.name;
        setDataFrame(df);
      } catch (err) {
        alert("CSV okunamadı: " + err.message);
      }
    };
    reader.readAsText(file, "utf-8");
  }

  function setDataFrame(df) {
    state.rawDf = df;
    state.df = { columns: df.columns.slice(), rows: df.rows.map(r => Object.assign({}, r)) };
    state.lastReport = null;
    state.statDone = false;
    state.vizDone = false;
    state.mlResult = null;
    state.predDone = false;
    refreshAllViews();
  }

  function refreshAllViews() {
    document.querySelectorAll(".ds-badge").forEach(el => el.textContent = state.name);
    refreshEDA();
    refreshPreprocess();
    refreshStats();
    refreshViz();
    refreshMlControls();
    rebuildPredictionForm();
    updateCrispChecklist();
  }

  // ---------------- Page 1: EDA ----------------
  function refreshEDA() {
    const df = state.df;
    const prof = E.profileDataFrame(df);
    const effMiss = prof.missing_cells + prof.hidden_missing_cells;

    if (state.spec) {
      $("edaTitle").textContent = `${state.spec.title} — ${state.spec.subtitle}`;
      $("edaDomain").textContent = state.spec.domain;
      $("edaDesc").textContent = `${state.spec.description}  •  Kaynak: ${state.spec.source_name}`;
      $("edaGoal").innerHTML = `<strong>CRISP-DM İş Hedefi:</strong> ${esc(state.spec.business_goal)}`;
      $("edaTags").innerHTML = state.spec.curriculum_tags.map(t => `<span class="tag-pill"># ${esc(t)}</span>`).join("");
    } else {
      $("edaTitle").textContent = `Özel Veri Seti — ${state.name}`;
      $("edaDomain").textContent = "Özel CSV";
      $("edaDesc").textContent = "Kullanıcı tarafından yüklenen özel CSV dosyası üzerinde tüm 6 CRISP-DM aşaması canlı çalışır.";
      $("edaGoal").innerHTML = "<strong>CRISP-DM İş Hedefi:</strong> Veri kalitesini değerlendirip istatistiksel testler ve makine öğrenmesi ile öngörü üretmek.";
      $("edaTags").innerHTML = ["Özel CSV", "CRISP-DM", "Canlı Analiz"].map(t => `<span class="tag-pill"># ${t}</span>`).join("");
    }

    const qBadge = $("edaQuality");
    qBadge.textContent = `Veri Kalitesi: ${prof.quality_score}/100`;
    qBadge.className = "badge " + (prof.quality_score >= 92 ? "badge-ok" : "badge-warn");

    $("kpiRows").textContent = E.fmtInt(prof.rows);
    $("kpiCols").textContent = String(prof.cols);
    $("kpiColsNote").textContent = `${prof.numeric_cols.length} sayısal, ${prof.categorical_cols.length} kategorik`;
    $("kpiMiss").textContent = E.fmtInt(effMiss);
    $("kpiMissNote").textContent = prof.hidden_missing_cells > 0
      ? `${prof.missing_cells} NaN + ${prof.hidden_missing_cells} gizli boşluk`
      : `Toplamın %${prof.missing_pct.toFixed(2)}'i`;
    $("kpiDup").textContent = E.fmtInt(prof.duplicate_rows);
    $("kpiMem").textContent = `${prof.memory_kb.toFixed(1)} KB`;

    // Dynamic EDA insights
    const bullets = [];
    if (effMiss > 0) {
      const mCounts = E.effectiveMissingCounts(df);
      const top = Object.entries(mCounts).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1])[0];
      if (top) bullets.push(`<strong>Eksik Veri Uyarısı:</strong> En fazla eksik/boşluk <strong>${esc(top[0])}</strong> sütununda (${E.fmtInt(top[1])} kayıt). 2. sekmede tek tıkla temizleyebilirsiniz.`);
    } else {
      bullets.push("<strong>Temiz Veri:</strong> Aktif çalışma verisinde eksik veya gizli boşluklu hücre bulunmuyor.");
    }
    const corr = E.correlationMatrix(df);
    if (corr.cols.length >= 2) {
      let bestP = null, bestV = 0;
      for (let i = 0; i < corr.cols.length; i++) {
        for (let j = i + 1; j < corr.cols.length; j++) {
          const v = corr.matrix[i][j];
          if (Math.abs(v) > Math.abs(bestV)) { bestV = v; bestP = [corr.cols[i], corr.cols[j]]; }
        }
      }
      if (bestP) bullets.push(`<strong>En Güçlü Sayısal Korelasyon:</strong> <strong>${esc(bestP[0])}</strong> ↔ <strong>${esc(bestP[1])}</strong> (r = ${bestV >= 0 ? "+" : ""}${bestV.toFixed(3)}).`);
    }
    if (state.spec) {
      state.spec.key_insights.slice(0, 2).forEach(x => bullets.push(esc(x)));
      bullets.push(`<strong>Önerilen Akış:</strong> ${esc(state.spec.recommended_workflow)}`);
    }
    $("edaInsights").innerHTML = bullets.map(b => `<li>${b}</li>`).join("");

    renderTable(
      $("edaProfileTable"),
      ["Sütun", "Tip", "Tür", "Eksik", "Eksik %", "Benzersiz", "Özet İstatistik"],
      prof.columns.map(c => [c.name, c.dtype, c.kind, c.missing_count, `%${c.missing_pct.toFixed(2)}`, c.unique_count, c.summary])
    );

    renderPreviewTable();
  }

  function renderPreviewTable() {
    const df = state.df;
    if (!df) return;
    const q = ($("previewSearch").value || "").trim().toLowerCase();
    let rows = df.rows;
    if (q) {
      rows = rows.filter(r => df.columns.some(c => String(r[c] ?? "").toLowerCase().includes(q)));
    }
    const slice = rows.slice(0, 50);
    $("previewCount").textContent = q ? `${E.fmtInt(rows.length)} eşleşmeden ilk ${slice.length} kayıt` : `İlk ${slice.length} / ${E.fmtInt(df.rows.length)} kayıt`;
    renderTable($("edaPreviewTable"), df.columns, slice.map(r => df.columns.map(c => r[c])));
  }

  // ---------------- Page 2: Preprocessing ----------------
  function refreshPreprocess() {
    const rawMiss = Object.values(E.effectiveMissingCounts(state.rawDf)).reduce((a, b) => a + b, 0);
    const curMiss = Object.values(E.effectiveMissingCounts(state.df)).reduce((a, b) => a + b, 0);
    $("prepRowsBefore").textContent = E.fmtInt(state.rawDf.rows.length);
    $("prepRowsAfter").textContent = E.fmtInt(state.df.rows.length);
    $("prepMissBefore").textContent = E.fmtInt(rawMiss);
    $("prepMissAfter").textContent = E.fmtInt(curMiss);
    $("prepMissAfterNote").textContent = curMiss === 0 ? "Temiz veri (OK)" : `${curMiss} eksik kaldı`;
    $("prepLog").textContent = state.lastReport
      ? state.lastReport.logs.map(l => "• " + l).join("\n")
      : "Henüz ön işleme uygulanmadı. Soldaki parametreleri ayarlayıp 'Ön İşlemeyi Uygula' düğmesine tıklayın.";
    renderPrepChart();
  }

  function renderPrepChart() {
    if (!window.Plotly || !state.df) return;
    const counts = E.effectiveMissingCounts(state.df);
    const entries = Object.entries(counts).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]);
    const el = $("prepChart");
    if (!entries.length) {
      Plotly.newPlot(el, [], chartLayout("Eksik Değer Dağılımı", {
        annotations: [{ text: "Harika! Bu veri setinde eksik veya gizli boşluklu hücre bulunmuyor.", showarrow: false, font: { size: 14, color: THEME_PALETTES[state.theme].fg } }],
        xaxis: { visible: false }, yaxis: { visible: false }
      }), PLOT_CFG);
      return;
    }
    Plotly.newPlot(el, [{
      type: "bar",
      x: entries.map(e => e[0]),
      y: entries.map(e => e[1]),
      marker: { color: THEME_PALETTES[state.theme].colors[1] },
      text: entries.map(e => e[1]),
      textposition: "outside"
    }], chartLayout("Sütunlara Göre Eksik / Gizli Boşluk Sayısı", { yaxis: { title: "Kayıt Sayısı", gridcolor: THEME_PALETTES[state.theme].grid } }), PLOT_CFG);
  }

  function onApplyPreprocessing() {
    const cfg = {
      coerceNumericStrings: $("chkCoerce").checked,
      dropDuplicates: $("chkDups").checked,
      missingStrategy: $("cmbMissing").value,
      outlierStrategy: $("cmbOutlier").value,
      scaler: $("cmbScaler").value
    };
    const idCols = E.detectIdColumns(state.rawDf);
    const { df, report } = E.applyPreprocessing(state.rawDf, cfg, idCols);
    state.df = df;
    state.lastReport = report;
    state.mlResult = null;
    state.predDone = false;
    refreshAllViews();
  }

  function onResetRaw() {
    setDataFrame(state.rawDf);
  }

  function onDownloadCleanCSV() {
    const csv = E.toCSV(state.df);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "temiz_veri.csv";
    a.click();
  }

  // ---------------- Page 3: Statistics ----------------
  function refreshStats() {
    const desc = E.descriptiveStats(state.df);
    if (desc.length) {
      const headers = Object.keys(desc[0]);
      renderTable($("statDescTable"), headers, desc.map(r => headers.map(h => r[h])));
    } else {
      renderTable($("statDescTable"), ["Bilgi"], [["Sayısal sütun bulunamadı."]]);
    }
    syncStatSelectors();
    renderStatDefaultChart();
  }

  function syncStatSelectors() {
    const { numeric, categorical } = E.splitColumns(state.df);
    const ttype = $("cmbTestType").value;
    const c1 = $("cmbStatCol1"), c2 = $("cmbStatCol2"), row2 = $("statCol2Row");
    $("statGuide").innerHTML = STAT_GUIDES[ttype] || "";
    const fill = (sel, items) => { sel.innerHTML = items.map(x => `<option value="${esc(x)}">${esc(x)}</option>`).join(""); };

    if (ttype === "normality") {
      $("lblStatCol1").textContent = "Sayısal Sütun:";
      row2.style.display = "none";
      fill(c1, numeric);
    } else if (ttype === "two_group" || ttype === "anova") {
      $("lblStatCol1").textContent = "Sayısal Sütun:";
      $("lblStatCol2").textContent = "Grup Sütunu:";
      row2.style.display = "";
      fill(c1, numeric);
      fill(c2, categorical);
      if (state.spec && state.spec.default_target && categorical.includes(state.spec.default_target)) {
        c2.value = state.spec.default_target;
      }
    } else if (ttype === "chi_square") {
      $("lblStatCol1").textContent = "Kategori 1:";
      $("lblStatCol2").textContent = "Kategori 2:";
      row2.style.display = "";
      fill(c1, categorical);
      fill(c2, categorical);
      if (categorical.length > 1) c2.selectedIndex = 1;
    } else {
      $("lblStatCol1").textContent = "Sayısal X:";
      $("lblStatCol2").textContent = "Sayısal Y:";
      row2.style.display = "";
      fill(c1, numeric);
      fill(c2, numeric);
      if (numeric.length > 1) c2.selectedIndex = 1;
    }
  }

  function renderStatDefaultChart() {
    if (!window.Plotly || !state.df) return;
    const corr = E.correlationMatrix(state.df);
    if (corr.cols.length >= 2) {
      plotHeatmap("statChart", corr, "Sayısal Değişkenler Korelasyon Isı Haritası");
    } else {
      Plotly.newPlot("statChart", [], chartLayout("İstatistiksel Grafik"), PLOT_CFG);
    }
  }

  function onRunStatTest() {
    const ttype = $("cmbTestType").value;
    const c1 = $("cmbStatCol1").value;
    const c2 = $("cmbStatCol2").value;
    try {
      let res;
      if (ttype === "normality") {
        res = E.normalityTest(state.df, c1);
        plotHistogram("statChart", c1, null);
      } else if (ttype === "two_group") {
        res = E.twoGroupTest(state.df, c1, c2);
        plotBoxplot("statChart", c1, c2);
      } else if (ttype === "anova") {
        res = E.anovaTest(state.df, c1, c2);
        plotBoxplot("statChart", c1, c2);
      } else if (ttype === "chi_square") {
        res = E.chiSquareTest(state.df, c1, c2);
        plotCategoryBar("statChart", c1, c2);
      } else {
        res = E.correlationAnalysis(state.df, c1, c2);
        plotScatter("statChart", c1, c2, null);
      }
      const st = res.significant ? "Anlamlı (p < 0.05)" : "Anlamlı Değil (p ≥ 0.05)";
      $("statResTitle").textContent = `${res.test_name} — ${st}`;
      $("statResMetrics").textContent = `${res.statistic_label} = ${res.statistic.toFixed(4)}   |   p-değeri = ${res.p_value < 0.001 ? res.p_value.toExponential(3) : res.p_value.toFixed(4)}`;
      $("statResSec").textContent = res.secondary_info;
      $("statResInterp").textContent = res.interpretation;
      state.statDone = true;
      updateCrispChecklist();
    } catch (err) {
      alert("Test Hatası: " + err.message);
    }
  }

  // ---------------- Page 4: Visualization ----------------
  function refreshViz() {
    const { numeric, categorical } = E.splitColumns(state.df);
    const fill = (sel, items) => { sel.innerHTML = items.map(x => `<option value="${esc(x)}">${esc(x)}</option>`).join(""); };
    fill($("cmbVizX"), numeric.concat(categorical));
    fill($("cmbVizY"), numeric);
    if (numeric.length > 1) $("cmbVizY").selectedIndex = 1;
    const hueOpts = [{ v: "", t: "(Yok)" }].concat(
      categorical.filter(c => new Set(state.df.rows.map(r => r[c])).size <= 12).map(c => ({ v: c, t: c }))
    );
    $("cmbVizHue").innerHTML = hueOpts.map(o => `<option value="${esc(o.v)}">${esc(o.t)}</option>`).join("");
    if (state.spec && state.spec.default_target && hueOpts.some(o => o.v === state.spec.default_target)) {
      $("cmbVizHue").value = state.spec.default_target;
    }
    renderVizChart();
  }

  function plotHistogram(elId, xCol, hueCol) {
    const p = THEME_PALETTES[state.theme];
    const traces = [];
    if (hueCol) {
      const groups = new Map();
      for (const r of state.df.rows) {
        const v = r[xCol], g = String(r[hueCol] ?? "—");
        if (typeof v === "number" && !Number.isNaN(v)) {
          if (!groups.has(g)) groups.set(g, []);
          groups.get(g).push(v);
        }
      }
      let idx = 0;
      for (const [g, vals] of groups.entries()) {
        traces.push({ type: "histogram", x: vals, name: g, opacity: 0.68, marker: { color: p.colors[idx++ % p.colors.length] } });
      }
    } else {
      const vals = state.df.rows.map(r => r[xCol]).filter(v => typeof v === "number" && !Number.isNaN(v));
      traces.push({ type: "histogram", x: vals, name: xCol, marker: { color: p.colors[0] } });
    }
    Plotly.newPlot(elId, traces, chartLayout(`${xCol} Dağılımı (Histogram)`, { barmode: "overlay", xaxis: { title: xCol, gridcolor: p.grid }, yaxis: { title: "Frekans", gridcolor: p.grid } }), PLOT_CFG);
  }

  function plotBoxplot(elId, xCol, hueCol) {
    const p = THEME_PALETTES[state.theme];
    const traces = [];
    if (hueCol) {
      const groups = new Map();
      for (const r of state.df.rows) {
        const v = r[xCol], g = String(r[hueCol] ?? "—");
        if (typeof v === "number" && !Number.isNaN(v)) {
          if (!groups.has(g)) groups.set(g, []);
          groups.get(g).push(v);
        }
      }
      let idx = 0;
      for (const [g, vals] of Array.from(groups.entries()).slice(0, 10)) {
        traces.push({ type: "box", y: vals, name: g, marker: { color: p.colors[idx++ % p.colors.length] } });
      }
    } else {
      const vals = state.df.rows.map(r => r[xCol]).filter(v => typeof v === "number" && !Number.isNaN(v));
      traces.push({ type: "box", y: vals, name: xCol, marker: { color: p.colors[0] } });
    }
    Plotly.newPlot(elId, traces, chartLayout(`${xCol} Kutu Grafiği${hueCol ? ` (${hueCol})` : ""}`, { yaxis: { title: xCol, gridcolor: p.grid } }), PLOT_CFG);
  }

  function plotScatter(elId, xCol, yCol, hueCol) {
    const p = THEME_PALETTES[state.theme];
    const rows = state.df.rows;
    const step = Math.max(1, Math.floor(rows.length / 2500));
    const traces = [];
    if (hueCol) {
      const groups = new Map();
      for (let i = 0; i < rows.length; i += step) {
        const r = rows[i], x = r[xCol], y = r[yCol], g = String(r[hueCol] ?? "—");
        if (typeof x === "number" && typeof y === "number") {
          if (!groups.has(g)) groups.set(g, { x: [], y: [] });
          groups.get(g).x.push(x); groups.get(g).y.push(y);
        }
      }
      let idx = 0;
      for (const [g, pts] of groups.entries()) {
        traces.push({ type: "scattergl", mode: "markers", x: pts.x, y: pts.y, name: g, marker: { size: 6, opacity: 0.72, color: p.colors[idx++ % p.colors.length] } });
      }
    } else {
      const xs = [], ys = [];
      for (let i = 0; i < rows.length; i += step) {
        const x = rows[i][xCol], y = rows[i][yCol];
        if (typeof x === "number" && typeof y === "number") { xs.push(x); ys.push(y); }
      }
      traces.push({ type: "scattergl", mode: "markers", x: xs, y: ys, name: `${xCol} vs ${yCol}`, marker: { size: 6, opacity: 0.72, color: p.colors[0] } });
    }
    Plotly.newPlot(elId, traces, chartLayout(`${xCol} vs ${yCol} Saçılım Grafiği`, { xaxis: { title: xCol, gridcolor: p.grid }, yaxis: { title: yCol, gridcolor: p.grid } }), PLOT_CFG);
  }

  function plotCategoryBar(elId, xCol, hueCol) {
    const p = THEME_PALETTES[state.theme];
    const traces = [];
    if (hueCol && hueCol !== xCol) {
      const xFreq = new Map();
      for (const r of state.df.rows) { const k = String(r[xCol] ?? "—"); xFreq.set(k, (xFreq.get(k) || 0) + 1); }
      const topX = Array.from(xFreq.entries()).sort((a, b) => b[1] - a[1]).slice(0, 10).map(e => e[0]);
      const hVals = Array.from(new Set(state.df.rows.map(r => String(r[hueCol] ?? "—")))).slice(0, 8);
      hVals.forEach((hv, idx) => {
        const counts = topX.map(xv => state.df.rows.filter(r => String(r[xCol] ?? "—") === xv && String(r[hueCol] ?? "—") === hv).length);
        traces.push({ type: "bar", x: topX, y: counts, name: hv, marker: { color: p.colors[idx % p.colors.length] } });
      });
    } else {
      const freq = new Map();
      for (const r of state.df.rows) { const k = String(r[xCol] ?? "—"); freq.set(k, (freq.get(k) || 0) + 1); }
      const top = Array.from(freq.entries()).sort((a, b) => b[1] - a[1]).slice(0, 12);
      traces.push({ type: "bar", x: top.map(e => e[0]), y: top.map(e => e[1]), marker: { color: p.colors[0] }, text: top.map(e => e[1]), textposition: "outside" });
    }
    Plotly.newPlot(elId, traces, chartLayout(`${xCol} Kategori Dağılımı`, { barmode: "group", yaxis: { title: "Adet", gridcolor: p.grid } }), PLOT_CFG);
  }

  function plotHeatmap(elId, corr, title) {
    Plotly.newPlot(elId, [{
      type: "heatmap",
      z: corr.matrix,
      x: corr.cols,
      y: corr.cols,
      colorscale: "RdBu",
      zmin: -1, zmax: 1,
      text: corr.matrix.map(r => r.map(v => v.toFixed(2))),
      texttemplate: "%{text}",
      hoverongaps: false
    }], chartLayout(title || "Korelasyon Isı Haritası", { margin: { t: 44, r: 22, b: 90, l: 110 } }), PLOT_CFG);
  }

  function renderVizChart() {
    if (!window.Plotly || !state.df) return;
    const vtype = $("cmbVizType").value;
    const x = $("cmbVizX").value;
    const y = $("cmbVizY").value;
    const hue = $("cmbVizHue").value || null;
    $("cmbVizX").disabled = vtype === "heatmap";
    $("cmbVizY").disabled = vtype !== "scatter";
    $("cmbVizHue").disabled = vtype === "heatmap";

    if (vtype === "hist") {
      plotHistogram("vizChart", x, hue);
      const vals = state.df.rows.map(r => r[x]).filter(v => typeof v === "number" && !Number.isNaN(v)).sort((a, b) => a - b);
      if (vals.length) {
        const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
        const med = vals[Math.floor(vals.length / 2)];
        $("vizInsight").innerHTML = `<strong>Histogram (${esc(x)}):</strong> Ortalama = <strong>${mean.toFixed(2)}</strong> • Medyan = <strong>${med.toFixed(2)}</strong> • Aralık: [${vals[0].toFixed(2)}, ${vals[vals.length - 1].toFixed(2)}].`;
      } else {
        $("vizInsight").innerHTML = `<strong>Not:</strong> '${esc(x)}' kategorik bir sütundur; sayısal bir sütun seçebilir veya Kategori Çubuk Grafiğine geçebilirsiniz.`;
      }
    } else if (vtype === "box") {
      plotBoxplot("vizChart", x, hue);
      $("vizInsight").innerHTML = `<strong>Kutu Grafiği (${esc(x)}):</strong> Medyan, çeyreklikler (Q1–Q3) ve aykırı değer noktalarını interaktif olarak inceleyebilirsiniz.`;
    } else if (vtype === "scatter") {
      plotScatter("vizChart", x, y, hue);
      const res = (() => { try { return E.correlationAnalysis(state.df, x, y); } catch { return null; } })();
      $("vizInsight").innerHTML = res
        ? `<strong>Saçılım (${esc(x)} vs ${esc(y)}):</strong> Pearson <strong>r = ${res.statistic.toFixed(3)}</strong> (p = ${res.p_value.toExponential(2)}).`
        : `<strong>Saçılım (${esc(x)} vs ${esc(y)}):</strong> İki sayısal değişkenin ilişkisini gösterir.`;
    } else if (vtype === "bar") {
      plotCategoryBar("vizChart", x, hue);
      const uniq = new Set(state.df.rows.map(r => String(r[x] ?? "—"))).size;
      $("vizInsight").innerHTML = `<strong>Kategori Grafiği (${esc(x)}):</strong> Toplam <strong>${uniq}</strong> benzersiz kategori bulunuyor.`;
    } else {
      const corr = E.correlationMatrix(state.df);
      plotHeatmap("vizChart", corr, "Korelasyon Isı Haritası");
      $("vizInsight").innerHTML = `<strong>Korelasyon Isı Haritası:</strong> ${corr.cols.length} sayısal değişken arasındaki doğrusal ilişkiler (+1 güçlü pozitif, -1 güçlü negatif).`;
    }
  }

  // ---------------- Page 5: Machine Learning ----------------
  function refreshMlControls() {
    if (state.spec) $("cmbMlTask").value = state.spec.task_type;
    const cols = state.df.columns;
    $("cmbMlTarget").innerHTML = cols.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join("");
    if (state.spec && state.spec.default_target && cols.includes(state.spec.default_target)) {
      $("cmbMlTarget").value = state.spec.default_target;
    } else if (cols.length) {
      $("cmbMlTarget").selectedIndex = cols.length - 1;
    }

    const idSet = new Set(E.detectIdColumns(state.df));
    const defFeats = state.spec ? new Set(state.spec.default_features) : null;
    const defTarget = state.spec ? state.spec.default_target : null;
    $("mlFeatures").innerHTML = cols.map(c => {
      const checked = defFeats ? defFeats.has(c) : (!idSet.has(c) && c !== defTarget);
      return `<label class="feat-item"><input type="checkbox" value="${esc(c)}" ${checked ? "checked" : ""}><span>${esc(c)}</span></label>`;
    }).join("");

    syncMlTaskVisibility();
    $("mlBestBadge").textContent = "Model bekleniyor";
    $("mlStatus").textContent = "Hazır";
    $("mlInsight").textContent = "Model eğitildiğinde en iyi algoritmanın değerlendirme özeti burada görüntülenir.";
    $("mlMetricsTable").innerHTML = `<div style="padding:14px;color:var(--muted);">Sonuçları görmek için 'Modelleri Eğit ve Karşılaştır' düğmesine tıklayın.</div>`;
    if (window.Plotly) Plotly.newPlot("mlChart", [], chartLayout("Model Grafiği — Eğitim Bekleniyor"), PLOT_CFG);
  }

  function syncMlTaskVisibility() {
    const isClu = $("cmbMlTask").value === "clustering";
    $("mlSupOpts").style.display = isClu ? "none" : "";
    $("mlCluOpts").style.display = isClu ? "" : "none";
  }

  function onTrainML(afterCb) {
    const task = $("cmbMlTask").value;
    const target = task === "clustering" ? null : $("cmbMlTarget").value;
    let feats = Array.from($("mlFeatures").querySelectorAll("input:checked")).map(i => i.value);
    if (target) feats = feats.filter(f => f !== target);
    if (!feats.length) { alert("Lütfen en az bir özellik sütunu seçin."); return; }

    $("btnTrain").disabled = true;
    $("mlStatus").textContent = "Modeller eğitiliyor ve çapraz doğrulama yapılıyor...";

    setTimeout(() => {
      try {
        const opts = {
          testSize: Number($("inpTestSize").value) / 100,
          scaler: $("cmbScaler").value,
          nEstimators: Number($("inpEstimators").value),
          maxDepth: Number($("inpMaxDepth").value),
          cvFolds: $("chkCV").checked ? 5 : 0,
          clusterK: $("cmbClusterK").value ? Number($("cmbClusterK").value) : null
        };
        let res;
        if (task === "classification") res = E.runClassification(state.df, target, feats, opts);
        else if (task === "regression") res = E.runRegression(state.df, target, feats, opts);
        else res = E.runClustering(state.df, feats, opts);

        state.mlResult = res;
        state.predDone = false;
        state.mlTab = 0;

        if (res.task_type === "clustering") {
          $("mlBestBadge").textContent = `k = ${res.chosen_k}  |  Silhouette: ${res.silhouette.toFixed(3)}`;
          $("mlStatus").textContent = `Kümeleme tamamlandı (Davies-Bouldin: ${res.davies_bouldin.toFixed(3)}, Inertia: ${res.inertia.toFixed(1)}).`;
          $("mlInsight").innerHTML = `<strong>Kümeleme Özeti:</strong> K-Means algoritması <strong>k = ${res.chosen_k}</strong> küme ile en iyi Silhouette skorunu (<strong>${res.silhouette.toFixed(3)}</strong>) elde etti. PCA 2B eksenleri varyansın <strong>%${((res.pca_variance[0] + res.pca_variance[1]) * 100).toFixed(1)}</strong>'ini açıklıyor.`;
          const hdrs = Object.keys(res.cluster_profile[0]);
          renderTable($("mlMetricsTable"), hdrs, res.cluster_profile.map(r => hdrs.map(h => r[h])));
          setMlTabs(["Elbow & Silhouette", "PCA 2B Kümeler", "Küme Dağılımı"]);
        } else {
          $("mlBestBadge").textContent = `En İyi: ${res.best_model_name}`;
          $("mlStatus").textContent = `Tamamlandı (${E.fmtInt(res.train_size)} eğitim, ${E.fmtInt(res.test_size)} test kaydı).`;
          const top = res.metrics_table[0];
          const topFeat = res.feature_importances[0] ? res.feature_importances[0][0] : "—";
          if (res.task_type === "classification") {
            $("mlInsight").innerHTML = `<strong>Değerlendirme Özeti:</strong> <strong>${esc(res.best_model_name)}</strong> en iyi performansı gösterdi (Accuracy: <strong>%${(top.Accuracy * 100).toFixed(1)}</strong> • F1: <strong>${top.F1}</strong> • ROC-AUC: <strong>${top["ROC-AUC"]}</strong>). En belirleyici özellik: <strong>${esc(topFeat)}</strong>.`;
            setMlTabs(["Model Karşılaştırma", "Karışıklık Matrisi", "ROC Eğrileri", "Özellik Önemi"]);
          } else {
            $("mlInsight").innerHTML = `<strong>Değerlendirme Özeti:</strong> <strong>${esc(res.best_model_name)}</strong> hedef varyansın <strong>%${(Math.max(0, top["R²"]) * 100).toFixed(1)}</strong>'ini açıklıyor (R² = <strong>${top["R²"]}</strong>, RMSE = <strong>${top.RMSE}</strong>). En etkili değişken: <strong>${esc(topFeat)}</strong>.`;
            setMlTabs(["Model Karşılaştırma", "Gerçek vs Tahmin", "Artık (Residual)", "Özellik Önemi"]);
          }
          const hdrs = Object.keys(res.metrics_table[0]);
          renderTable($("mlMetricsTable"), hdrs, res.metrics_table.map(r => hdrs.map(h => r[h])));
        }
        renderMlCharts();
        rebuildPredictionForm();
        updateCrispChecklist();
        if (afterCb) afterCb();
      } catch (err) {
        $("mlStatus").textContent = "Hata: " + err.message;
        alert("Model Eğitimi Hatası: " + err.message);
      } finally {
        $("btnTrain").disabled = false;
      }
    }, 40);
  }

  function setMlTabs(labels) {
    $("mlTabBar").innerHTML = labels.map((l, i) => `<button type="button" class="tab-btn ${i === state.mlTab ? "active" : ""}" data-idx="${i}">${esc(l)}</button>`).join("");
    $("mlTabBar").querySelectorAll(".tab-btn").forEach(b => {
      b.addEventListener("click", () => {
        state.mlTab = Number(b.dataset.idx);
        $("mlTabBar").querySelectorAll(".tab-btn").forEach((x, idx) => x.classList.toggle("active", idx === state.mlTab));
        renderMlCharts();
      });
    });
  }

  function renderMlCharts() {
    const r = state.mlResult;
    if (!r || !window.Plotly) return;
    const p = THEME_PALETTES[state.theme];

    if (r.task_type === "clustering") {
      if (state.mlTab === 0) {
        Plotly.newPlot("mlChart", [
          { type: "scatter", mode: "lines+markers", x: r.k_values, y: r.inertias, name: "Inertia (Dirsek)", line: { color: p.colors[0], width: 2.5 } },
          { type: "scatter", mode: "lines+markers", x: r.k_values, y: r.silhouettes, name: "Silhouette Skoru", yaxis: "y2", line: { color: p.colors[1], width: 2.5 } }
        ], chartLayout(`Elbow & Silhouette Analizi (Seçilen k = ${r.chosen_k})`, {
          xaxis: { title: "Küme Sayısı (k)", gridcolor: p.grid },
          yaxis: { title: "Inertia", gridcolor: p.grid },
          yaxis2: { title: "Silhouette", overlaying: "y", side: "right", showgrid: false }
        }), PLOT_CFG);
      } else if (state.mlTab === 1) {
        const traces = [];
        for (let c = 0; c < r.chosen_k; c++) {
          const xs = [], ys = [];
          r.pca_coords.forEach((pt, idx) => { if (r.labels[idx] === c) { xs.push(pt[0]); ys.push(pt[1]); } });
          traces.push({ type: "scattergl", mode: "markers", x: xs, y: ys, name: `Küme ${c}`, marker: { size: 7, opacity: 0.8, color: p.colors[c % p.colors.length] } });
        }
        Plotly.newPlot("mlChart", traces, chartLayout(`PCA 2B Küme Görünümü (PC1: %${(r.pca_variance[0] * 100).toFixed(1)}, PC2: %${(r.pca_variance[1] * 100).toFixed(1)})`), PLOT_CFG);
      } else {
        const names = r.cluster_profile.map(x => x.Küme);
        const cnts = r.cluster_profile.map(x => x.Kayıt);
        Plotly.newPlot("mlChart", [{ type: "bar", x: names, y: cnts, marker: { color: names.map((_, i) => p.colors[i % p.colors.length]) }, text: cnts, textposition: "outside" }], chartLayout("Küme Başına Müşteri / Kayıt Sayısı"), PLOT_CFG);
      }
      return;
    }

    if (state.mlTab === 0) {
      const names = r.metrics_table.map(m => m.Model);
      if (r.task_type === "classification") {
        Plotly.newPlot("mlChart", [
          { type: "bar", name: "Accuracy", x: names, y: r.metrics_table.map(m => m.Accuracy), marker: { color: p.colors[0] } },
          { type: "bar", name: "F1", x: names, y: r.metrics_table.map(m => m.F1), marker: { color: p.colors[1] } },
          { type: "bar", name: "ROC-AUC", x: names, y: r.metrics_table.map(m => m["ROC-AUC"]), marker: { color: p.colors[2] } }
        ], chartLayout("Sınıflandırma Modelleri Karşılaştırması", { barmode: "group", yaxis: { range: [0, 1.08], gridcolor: p.grid } }), PLOT_CFG);
      } else {
        Plotly.newPlot("mlChart", [
          { type: "bar", name: "R² Skoru", x: names, y: r.metrics_table.map(m => m["R²"]), marker: { color: p.colors[0] }, text: r.metrics_table.map(m => m["R²"]), textposition: "outside" }
        ], chartLayout("Regresyon Modelleri Karşılaştırması (R²)", { yaxis: { title: "R²", gridcolor: p.grid } }), PLOT_CFG);
      }
    } else if (state.mlTab === 1) {
      if (r.task_type === "classification") {
        Plotly.newPlot("mlChart", [{
          type: "heatmap", z: r.confusion, x: r.class_labels, y: r.class_labels,
          colorscale: "Blues", text: r.confusion.map(row => row.map(String)), texttemplate: "%{text}"
        }], chartLayout(`Karışıklık Matrisi (${r.best_model_name})`, { xaxis: { title: "Tahmin" }, yaxis: { title: "Gerçek", autorange: "reversed" } }), PLOT_CFG);
      } else {
        const minV = Math.min(...r.y_test_sample), maxV = Math.max(...r.y_test_sample);
        Plotly.newPlot("mlChart", [
          { type: "scattergl", mode: "markers", x: r.y_test_sample, y: r.y_pred_sample, name: "Tahminler", marker: { color: p.colors[0], opacity: 0.65, size: 6 } },
          { type: "scatter", mode: "lines", x: [minV, maxV], y: [minV, maxV], name: "İdeal (y = x)", line: { color: p.colors[1], dash: "dash" } }
        ], chartLayout(`Gerçek vs Tahmin (${r.best_model_name})`, { xaxis: { title: "Gerçek", gridcolor: p.grid }, yaxis: { title: "Tahmin", gridcolor: p.grid } }), PLOT_CFG);
      }
    } else if (state.mlTab === 2) {
      if (r.task_type === "classification") {
        const traces = Object.entries(r.roc_curves).map(([name, rc], idx) => ({
          type: "scatter", mode: "lines", x: rc.fpr, y: rc.tpr,
          name: `${name} (AUC=${rc.auc.toFixed(3)})`, line: { width: 2.5, color: p.colors[idx % p.colors.length] }
        }));
        traces.push({ type: "scatter", mode: "lines", x: [0, 1], y: [0, 1], name: "Rastgele", line: { dash: "dash", color: p.fg } });
        Plotly.newPlot("mlChart", traces, chartLayout("ROC Eğrileri", { xaxis: { title: "False Positive Rate", gridcolor: p.grid }, yaxis: { title: "True Positive Rate", gridcolor: p.grid } }), PLOT_CFG);
      } else {
        const resid = r.y_test_sample.map((y, i) => y - r.y_pred_sample[i]);
        Plotly.newPlot("mlChart", [
          { type: "scattergl", mode: "markers", x: r.y_pred_sample, y: resid, name: "Artıklar", marker: { color: p.colors[2], opacity: 0.65, size: 6 } }
        ], chartLayout(`Artık (Residual) Grafiği (${r.best_model_name})`, { xaxis: { title: "Tahmin", gridcolor: p.grid }, yaxis: { title: "Hata (Gerçek − Tahmin)", gridcolor: p.grid } }), PLOT_CFG);
      }
    } else {
      const top = r.feature_importances.slice(0, 12).reverse();
      Plotly.newPlot("mlChart", [{
        type: "bar", orientation: "h", x: top.map(x => Number(x[1].toFixed(2))), y: top.map(x => x[0]),
        marker: { color: p.colors[0] }, text: top.map(x => `%${x[1].toFixed(1)}`), textposition: "outside"
      }], chartLayout(`Özellik Önemi — ${r.best_model_name}`, { margin: { t: 44, r: 45, b: 45, l: 140 }, xaxis: { title: "Görece Önem (%)", gridcolor: p.grid } }), PLOT_CFG);
    }
  }

  // ---------------- Page 6: Live Prediction & CRISP-DM ----------------
  function rebuildPredictionForm() {
    const host = $("predFormGrid");
    $("predProbBox").innerHTML = "";
    if (!state.mlResult) {
      $("predHint").textContent = "Önce '05 • Makine Öğrenmesi' sekmesinden bir model eğitin (veya soldan 'Tek Tıkla Hızlı Analiz'e basın).";
      host.innerHTML = "";
      $("btnPredict").disabled = true;
      $("predVal").textContent = "—";
      $("predSub").textContent = "Model eğitildikten sonra canlı sonuç burada görüntülenir.";
      $("predRiskBadge").textContent = "Bekleniyor";
      $("predRiskBadge").className = "badge badge-accent";
      $("predActionText").textContent = "Tahmin çalıştırıldığında risk seviyesi ve önerilen iş aksiyonu burada oluşturulur.";
      return;
    }

    const r = state.mlResult;
    $("predHint").textContent = r.task_type === "clustering"
      ? `Aktif Model: K-Means (k=${r.chosen_k}, Silhouette=${r.silhouette.toFixed(3)}). Değerleri düzenleyip 'Tahmin Et'e basın.`
      : `Aktif Model: ${r.best_model_name} • Hedef: ${r.target_col}. Varsayılan değerler medyan/mod olarak doldurulmuştur.`;

    host.innerHTML = r.feature_meta.map(fm => {
      if (fm.kind === "numeric") {
        return `<div class="field"><label>${esc(fm.name)}</label><input type="number" step="any" data-feat="${esc(fm.name)}" data-kind="numeric" value="${Number(fm.default_value).toFixed(2)}"></div>`;
      }
      return `<div class="field"><label>${esc(fm.name)}</label><select data-feat="${esc(fm.name)}" data-kind="categorical">${fm.categories.map(c => `<option value="${esc(c)}" ${c === fm.default_value ? "selected" : ""}>${esc(c)}</option>`).join("")}</select></div>`;
    }).join("");
    $("btnPredict").disabled = false;
  }

  function onRunPrediction() {
    if (!state.mlResult) return;
    const values = {};
    $("predFormGrid").querySelectorAll("[data-feat]").forEach(el => {
      const k = el.dataset.feat;
      values[k] = el.dataset.kind === "numeric" ? Number(el.value) : el.value;
    });
    const out = E.predictSingle(state.mlResult, values);
    $("predProbBox").innerHTML = "";

    if (out.task_type === "classification") {
      $("predVal").textContent = `Tahmin: ${out.label}`;
      $("predSub").textContent = `Model: ${state.mlResult.best_model_name} • Sınıf Olasılıkları:`;
      const sorted = Object.entries(out.probabilities).sort((a, b) => b[1] - a[1]);
      $("predProbBox").innerHTML = sorted.map(([cls, pct]) => `
        <div class="prob-row">
          <div style="display:flex;justify-content:space-between;font-size:13px;margin-bottom:4px;"><span>${esc(cls)}</span><strong>%${pct.toFixed(1)}</strong></div>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.round(pct)}%"></div></div>
        </div>
      `).join("");

      const posPct = out.probabilities.Yes ?? out.probabilities["1"] ?? sorted[0][1];
      if (state.mlResult.target_col.toLowerCase() === "churn") {
        if (posPct >= 60) {
          $("predRiskBadge").textContent = "Yüksek Kayıp Riski";
          $("predRiskBadge").className = "badge badge-danger";
          $("predActionText").innerHTML = `<strong>Acil Elde Tutma (Churn %${posPct.toFixed(1)}):</strong> 12/24 aylık indirimli sözleşme teklifi, ek güvenlik paketi ve proaktif müşteri temsilcisi araması önerilir.`;
        } else if (posPct >= 35) {
          $("predRiskBadge").textContent = "Orta Risk — İzleme";
          $("predRiskBadge").className = "badge badge-warn";
          $("predActionText").innerHTML = `<strong>Önleyici Aksiyon (Churn %${posPct.toFixed(1)}):</strong> Aylık sözleşmeden yıllık plana geçiş teşviki ve otomatik ödeme indirimi ile bağlılık güçlendirilmelidir.`;
        } else {
          $("predRiskBadge").textContent = "Düşük Risk — Sadık";
          $("predRiskBadge").className = "badge badge-ok";
          $("predActionText").innerHTML = `<strong>Sadakat & Çapraz Satış (Churn %${posPct.toFixed(1)}):</strong> Müşteri profili stabil; sadakat puanı veya üst paket (upsell) fırsatları değerlendirilebilir.`;
        }
      } else {
        $("predRiskBadge").textContent = `Güven: %${sorted[0][1].toFixed(1)}`;
        $("predRiskBadge").className = "badge badge-ok";
        $("predActionText").innerHTML = `<strong>Karar Özeti:</strong> Model <strong>${esc(sorted[0][0])}</strong> sınıfını %${sorted[0][1].toFixed(1)} olasılıkla tahmin etti.`;
      }
    } else if (out.task_type === "regression") {
      $("predVal").textContent = out.value.toLocaleString("tr-TR", { maximumFractionDigits: 2 });
      $("predSub").textContent = `Hedef '${state.mlResult.target_col}' için ${state.mlResult.best_model_name} tahmini.`;
      const vals = state.df.rows.map(r => r[state.mlResult.target_col]).filter(v => typeof v === "number");
      const mean = vals.reduce((a, b) => a + b, 0) / Math.max(1, vals.length);
      const diff = mean ? ((out.value - mean) / mean) * 100 : 0;
      $("predRiskBadge").textContent = `${diff >= 0 ? "+" : ""}${diff.toFixed(1)}% Ortalama`;
      $("predRiskBadge").className = "badge " + (diff >= 0 ? "badge-ok" : "badge-warn");
      $("predActionText").innerHTML = `<strong>Piyasa Kıyaslaması:</strong> Tahmin edilen değer veri seti ortalamasının (<strong>${mean.toLocaleString("tr-TR", { maximumFractionDigits: 1 })}</strong>) <strong>${diff >= 0 ? "üzerinde" : "altında"}</strong> yer alıyor.`;
    } else {
      $("predVal").textContent = out.label;
      $("predSub").textContent = Object.entries(out.profile).filter(([k]) => k !== "Küme").map(([k, v]) => `${k}: ${v}`).join(" • ");
      $("predRiskBadge").textContent = out.label;
      $("predRiskBadge").className = "badge badge-gold";
      $("predActionText").innerHTML = `<strong>Segmentasyon Önerisi:</strong> Bu müşteri <strong>${esc(out.label)}</strong> profiline atandı; segmentin harcama/gelir düzeyine göre hedefli kampanya kurgulanabilir.`;
    }
    state.predDone = true;
    updateCrispChecklist();
  }

  function currentCrispSteps() {
    return [
      ["1. İşi Anlama (Business Understanding)", Boolean(state.df)],
      ["2. Veriyi Anlama (Data Understanding / EDA)", Boolean(state.df)],
      ["3. Veriyi Hazırlama (Data Preparation)", Boolean(state.lastReport)],
      ["4. İstatistik & Görsel Keşif", Boolean(state.statDone || state.vizDone)],
      ["5. Modelleme & Değerlendirme (ML)", Boolean(state.mlResult)],
      ["6. Kullanıma Alma (Canlı Tahmin)", Boolean(state.predDone)]
    ];
  }

  function updateCrispChecklist() {
    const steps = currentCrispSteps();
    const done = steps.filter(s => s[1]).length;
    $("sideProgLbl").textContent = `CRISP-DM İlerlemesi: ${done} / 6`;
    $("sideProgFill").style.width = `${Math.round((done / 6) * 100)}%`;
    $("crispProgFill").style.width = `${Math.round((done / 6) * 100)}%`;
    $("crispProgText").textContent = `${done} / 6 Aşama Tamamlandı`;

    const details = [
      `Aktif veri seti ve iş problemi tanımlandı (${state.name}).`,
      "Veri kalitesi skoru, sütun profili ve otomatik içgörüler çıkarıldı.",
      state.lastReport ? "Eksik/gizli boşluk, duplike ve aykırı değer temizliği tamamlandı." : "Henüz ön işleme uygulanmadı (2. sekme).",
      (state.statDone || state.vizDone) ? "Hipotez testleri ve görsel dağılım keşfi gerçekleştirildi." : "İstatistik veya görselleştirme sekmesi bekleniyor.",
      state.mlResult ? (state.mlResult.task_type === "clustering" ? `K-Means kümeleme tamamlandı (k=${state.mlResult.chosen_k}).` : `En iyi model hazır (${state.mlResult.best_model_name}).`) : "Model eğitimi bekleniyor (5. sekme).",
      state.predDone ? "Canlı tekil tahmin ve iş aksiyonu önerisi üretildi." : "Canlı tahmin çalıştırılması bekleniyor."
    ];
    $("crispList").innerHTML = steps.map(([title, ok], i) => `
      <div class="crisp-row">
        <span class="${ok ? "ok" : "pend"}">${ok ? "[OK]" : "[--]"}</span>
        <strong>${esc(title)}</strong> <span class="muted">— ${esc(details[i])}</span>
      </div>
    `).join("");
  }

  function onDownloadHtmlReport() {
    if (!state.df) return;
    const html = E.buildHtmlReport({
      datasetName: state.name,
      profile: E.profileDataFrame(state.df),
      preprocessReport: state.lastReport,
      statSummary: E.descriptiveStats(state.df),
      mlResult: state.mlResult,
      crispSteps: currentCrispSteps(),
      businessGoal: state.spec ? state.spec.business_goal : ""
    });
    const blob = new Blob([html], { type: "text/html;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "verilab_crisp_dm_rapor.html";
    a.click();
  }

  function onQuickAutoPilot() {
    if (!state.rawDf) return;
    onApplyPreprocessing();
    state.vizDone = true;
    try { onRunStatTest(); } catch {}
    switchPage(4);
    onTrainML(() => {
      onRunPrediction();
    });
  }

  // ---------------- Boot ----------------
  function init() {
    // Populate dataset combo
    $("dsSelect").innerHTML = E.BUILTIN_DATASETS.map(s => `<option value="${s.key}">${esc(s.title)}</option>`).join("");
    $("dsSelect").addEventListener("change", (e) => loadBuiltinDataset(e.target.value));
    $("btnCsv").addEventListener("click", () => $("csvInput").click());
    $("csvInput").addEventListener("change", (e) => { if (e.target.files[0]) handleCustomCSV(e.target.files[0]); });

    document.querySelectorAll(".nav-btn").forEach((b, i) => b.addEventListener("click", () => switchPage(i)));
    document.querySelectorAll("[data-goto]").forEach(b => b.addEventListener("click", () => switchPage(Number(b.dataset.goto))));

    $("themeBtn").addEventListener("click", () => applyTheme(state.theme === "dark" ? "light" : "dark"));
    $("btnAutoPilot").addEventListener("click", onQuickAutoPilot);
    $("btnGuide").addEventListener("click", () => $("guideModal").classList.add("open"));
    $("btnCloseGuide").addEventListener("click", () => $("guideModal").classList.remove("open"));
    $("guideModal").addEventListener("click", (e) => { if (e.target === $("guideModal")) $("guideModal").classList.remove("open"); });

    $("previewSearch").addEventListener("input", renderPreviewTable);
    $("btnApplyPrep").addEventListener("click", onApplyPreprocessing);
    $("btnResetRaw").addEventListener("click", onResetRaw);
    $("btnSaveCsv").addEventListener("click", onDownloadCleanCSV);

    $("cmbTestType").addEventListener("change", syncStatSelectors);
    $("btnRunStat").addEventListener("click", onRunStatTest);

    ["cmbVizType", "cmbVizX", "cmbVizY", "cmbVizHue"].forEach(id => $(id).addEventListener("change", renderVizChart));
    $("btnSavePng").addEventListener("click", () => {
      if (window.Plotly) Plotly.downloadImage("vizChart", { format: "png", width: 1100, height: 620, filename: "verilab_grafik" });
    });

    $("cmbMlTask").addEventListener("change", syncMlTaskVisibility);
    $("btnFeatAll").addEventListener("click", () => $("mlFeatures").querySelectorAll("input").forEach(i => i.checked = true));
    $("btnFeatNone").addEventListener("click", () => $("mlFeatures").querySelectorAll("input").forEach(i => i.checked = false));
    $("btnTrain").addEventListener("click", () => onTrainML());

    $("btnPredict").addEventListener("click", onRunPrediction);
    $("btnExportHtml").addEventListener("click", onDownloadHtmlReport);

    loadBuiltinDataset(E.BUILTIN_DATASETS[0].key);
  }

  window.addEventListener("DOMContentLoaded", init);
})();
