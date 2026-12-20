/* VeriLab Studio — Real Browser Data Science, Statistics & ML Engine */
(function (global) {
  "use strict";

  const BUILTIN_DATASETS = [
    {
      key: "telco_churn",
      title: "Telco Müşteri Kaybı (Churn)",
      subtitle: "Sınıflandırma • 7.043 müşteri • 21 sütun",
      filename: "data/telco_customer_churn.csv",
      task_type: "classification",
      default_target: "Churn",
      default_features: [
        "gender","SeniorCitizen","Partner","Dependents","tenure","PhoneService",
        "MultipleLines","InternetService","OnlineSecurity","OnlineBackup",
        "DeviceProtection","TechSupport","StreamingTV","StreamingMovies",
        "Contract","PaperlessBilling","PaymentMethod","MonthlyCharges","TotalCharges"
      ],
      description: "Telekomünikasyon müşterilerinin sözleşme türü, hizmet tercihleri ve fatura bilgilerinden abonelik iptali (Churn) olasılığını tahmin eder. TotalCharges sütunu ham veride metin/boşluk içerdiği için ön işleme aşamasını gerçekçi biçimde gösterir.",
      source_name: "IBM Sample Data — Telco Customer Churn",
      domain: "Telekomünikasyon • CRM",
      business_goal: "Aboneliğini iptal etme riski yüksek müşterileri önceden tespit ederek proaktif elde tutma (retention) kampanyalarıyla müşteri kayıp oranını düşürmek.",
      key_insights: [
        "TotalCharges sütununda 11 kayıt boşluk (' ') karakteri nedeniyle metin olarak saklanır; ön işlemede sayısala çevrilip medyanla doldurulmalıdır.",
        "Aylık (Month-to-month) sözleşmeli ve düşük kıdemli (tenure) müşterilerde Churn riski belirgin biçimde yüksektir.",
        "Sınıf dağılımı dengesizdir (~%26.5 Yes / ~%73.5 No); bu yüzden yalnızca Accuracy değil F1 ve ROC-AUC metrikleri birlikte değerlendirilmelidir."
      ],
      recommended_workflow: "Ön İşleme (TotalCharges dönüştür + Medyan doldur) → İstatistik (MonthlyCharges vs Churn Welch t-testi) → ML (5-Fold CV Sınıflandırma) → Canlı Tahmin.",
      curriculum_tags: ["Veri Ön İşleme", "İstatistik 201", "Sınıflandırma", "ROC-AUC & CV"]
    },
    {
      key: "california_housing",
      title: "California Konut Fiyatları",
      subtitle: "Regresyon • 20.640 bölge • 10 sütun",
      filename: "data/california_housing.csv",
      task_type: "regression",
      default_target: "median_house_value",
      default_features: [
        "longitude","latitude","housing_median_age","total_rooms","total_bedrooms",
        "population","households","median_income","ocean_proximity"
      ],
      description: "California nüfus sayımı bölgelerindeki gelir, oda sayısı, nüfus ve kıyıya yakınlık değişkenleriyle medyan konut fiyatını tahmin eder. total_bedrooms sütununda 207 gerçek eksik kayıt bulunur.",
      source_name: "California Housing (Pace & Barry / Géron)",
      domain: "Gayrimenkul • Değerleme",
      business_goal: "Bölgesel demografik ve coğrafi göstergelerden yola çıkarak konut medyan değerini yüksek doğrulukla (düşük RMSE, yüksek R²) tahmin etmek.",
      key_insights: [
        "total_bedrooms sütununda 207 gerçek eksik (NaN) değer bulunur; medyan ile doldurma dağılımı bozmadan temizlik sağlar.",
        "median_income (medyan gelir) ile median_house_value arasında güçlü pozitif korelasyon (r ≈ 0.69) vardır.",
        "Ağaç tabanlı topluluk modelleri doğrusal olmayan coğrafi etkileri doğrusal regresyondan daha iyi yakalar."
      ],
      recommended_workflow: "Ön İşleme (207 eksik değer + IQR kontrolü) → İstatistik (median_income Korelasyon & ANOVA) → ML (Regresyon + Artık Analizi) → Canlı Değerleme.",
      curriculum_tags: ["Pandas & NumPy", "Aykırı Değer (IQR)", "Regresyon", "R² & RMSE"]
    },
    {
      key: "mall_customers",
      title: "AVM Müşteri Segmentasyonu",
      subtitle: "Kümeleme • 200 müşteri • 5 sütun",
      filename: "data/mall_customers.csv",
      task_type: "clustering",
      default_target: null,
      default_features: ["Age", "Annual Income (k$)", "Spending Score (1-100)"],
      description: "Denetimsiz öğrenme (K-Means + PCA) ile müşterileri yaş, yıllık gelir ve harcama skoruna göre anlamlı segmentlere ayırır. Pazarlama stratejisi ve hedef kitle analizi için idealdir.",
      source_name: "Mall Customers Segmentation Dataset",
      domain: "Perakende • Pazarlama",
      business_goal: "Etiketsiz müşteri verilerinden doğal harcama ve gelir segmentleri keşfederek kişiselleştirilmiş kampanya ve sadakat programları tasarlamak.",
      key_insights: [
        "Veri setinde eksik değer yoktur; ancak Age, Annual Income ve Spending Score farklı ölçeklerde olduğu için StandardScaler kritiktir.",
        "K-Means + Silhouette optimizasyonu ile VIP müşteriler ve tutumlu segmentler net biçimde ayrışır.",
        "PCA 2B izdüşümü çok boyutlu kümelerin görsel olarak doğrulanmasını kolaylaştırır."
      ],
      recommended_workflow: "EDA (Ölçek farklarını incele) → Görselleştirme (Scatter: Gelir vs Harcama) → ML (K-Means + PCA 2B) → Segment Atama.",
      curriculum_tags: ["Denetimsiz Öğrenme", "K-Means", "PCA 2B", "Silhouette Skoru"]
    }
  ];

  // ---------------- Utilities ----------------
  function isNullish(v) {
    return v === null || v === undefined || (typeof v === "number" && Number.isNaN(v)) || v === "";
  }
  function isHiddenBlank(v) {
    return typeof v === "string" && v.length > 0 && v.trim() === "";
  }
  function isEffectiveMissing(v) {
    return isNullish(v) || isHiddenBlank(v);
  }
  function toNum(v) {
    if (typeof v === "number") return Number.isFinite(v) ? v : NaN;
    if (typeof v === "string") {
      const s = v.trim();
      if (!s) return NaN;
      const n = Number(s);
      return Number.isFinite(n) ? n : NaN;
    }
    return NaN;
  }
  function fmtInt(n) {
    return Math.round(n).toLocaleString("tr-TR");
  }
  function cloneDF(df) {
    return {
      columns: df.columns.slice(),
      rows: df.rows.map(r => Object.assign({}, r))
    };
  }
  function seededRandom(seed) {
    let s = seed % 2147483647;
    if (s <= 0) s += 2147483646;
    return function () {
      s = (s * 16807) % 2147483647;
      return (s - 1) / 2147483646;
    };
  }

  // ---------------- CSV Parser & Serializer ----------------
  function parseCSV(text) {
    const clean = text.replace(/^\uFEFF/, "");
    const firstLine = clean.split(/\r?\n/)[0] || "";
    const commas = (firstLine.match(/,/g) || []).length;
    const semis = (firstLine.match(/;/g) || []).length;
    const tabs = (firstLine.match(/\t/g) || []).length;
    const delim = semis > commas && semis >= tabs ? ";" : (tabs > commas ? "\t" : ",");

    const rowsRaw = [];
    let cur = [];
    let field = "";
    let inQuotes = false;
    for (let i = 0; i < clean.length; i++) {
      const ch = clean[i];
      if (inQuotes) {
        if (ch === '"') {
          if (clean[i + 1] === '"') { field += '"'; i++; }
          else inQuotes = false;
        } else {
          field += ch;
        }
      } else {
        if (ch === '"') inQuotes = true;
        else if (ch === delim) { cur.push(field); field = ""; }
        else if (ch === "\n") { cur.push(field); rowsRaw.push(cur); cur = []; field = ""; }
        else if (ch !== "\r") field += ch;
      }
    }
    if (field.length > 0 || cur.length > 0) {
      cur.push(field);
      rowsRaw.push(cur);
    }

    const filtered = rowsRaw.filter(r => r.length > 1 || (r.length === 1 && r[0].trim() !== ""));
    if (filtered.length < 2) throw new Error("CSV dosyası geçerli başlık ve satır içermiyor.");

    const columns = filtered[0].map(c => c.trim());
    const colTypes = {};
    // Determine pure numeric columns (like pandas read_csv: if ANY non-empty string fails numeric, keep string!)
    for (let c = 0; c < columns.length; c++) {
      let allNum = true;
      let hasVal = false;
      for (let r = 1; r < filtered.length; r++) {
        const raw = filtered[r][c] !== undefined ? filtered[r][c] : "";
        if (raw === "") continue;
        hasVal = true;
        // Preserve whitespace-only strings (e.g. TotalCharges " ") as string!
        if (raw.trim() === "" || !Number.isFinite(Number(raw))) {
          allNum = false;
          break;
        }
      }
      colTypes[columns[c]] = (hasVal && allNum) ? "number" : "string";
    }

    const rows = [];
    for (let r = 1; r < filtered.length; r++) {
      const arr = filtered[r];
      const obj = {};
      for (let c = 0; c < columns.length; c++) {
        const col = columns[c];
        const raw = arr[c] !== undefined ? arr[c] : "";
        if (raw === "") {
          obj[col] = null;
        } else if (colTypes[col] === "number") {
          obj[col] = Number(raw);
        } else {
          obj[col] = raw;
        }
      }
      rows.push(obj);
    }
    return { columns, rows };
  }

  function toCSV(df) {
    const esc = (v) => {
      if (v === null || v === undefined) return "";
      const s = String(v);
      return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
    };
    const lines = [df.columns.map(esc).join(",")];
    for (const r of df.rows) {
      lines.push(df.columns.map(c => esc(r[c])).join(","));
    }
    return "\uFEFF" + lines.join("\n");
  }

  // ---------------- Profiling & Splitting ----------------
  function splitColumns(df) {
    const numeric = [];
    const categorical = [];
    for (const col of df.columns) {
      let numCnt = 0, strCnt = 0;
      for (let i = 0; i < df.rows.length; i++) {
        const v = df.rows[i][col];
        if (v === null || v === undefined || (typeof v === "number" && Number.isNaN(v))) continue;
        if (typeof v === "number") numCnt++;
        else strCnt++;
      }
      if (numCnt > 0 && strCnt === 0) numeric.push(col);
      else categorical.push(col);
    }
    return { numeric, categorical };
  }

  function detectIdColumns(df) {
    const idCols = [];
    const n = df.rows.length;
    if (!n) return idCols;
    const { numeric } = splitColumns(df);
    const numSet = new Set(numeric);
    for (const col of df.columns) {
      const low = col.trim().toLowerCase();
      const nameHit = ["id", "customerid", "customer_id", "user_id", "userid", "row_id"].includes(low) || low.endsWith("_id");
      const set = new Set();
      let nonNull = 0;
      for (const r of df.rows) {
        const v = r[col];
        if (!isNullish(v)) { set.add(v); nonNull++; }
      }
      const ratio = set.size / Math.max(1, n);
      if (nameHit && ratio >= 0.90) idCols.push(col);
      else if (ratio === 1.0 && !numSet.has(col) && n >= 20) idCols.push(col);
    }
    return idCols;
  }

  function quantile(sorted, q) {
    if (!sorted.length) return NaN;
    const pos = (sorted.length - 1) * q;
    const base = Math.floor(pos);
    const rest = pos - base;
    return sorted[base + 1] !== undefined
      ? sorted[base] + rest * (sorted[base + 1] - sorted[base])
      : sorted[base];
  }

  function effectiveMissingCounts(df) {
    const out = {};
    for (const col of df.columns) {
      let c = 0;
      for (const r of df.rows) if (isEffectiveMissing(r[col])) c++;
      out[col] = c;
    }
    return out;
  }

  function profileDataFrame(df) {
    const n = df.rows.length;
    const m = df.columns.length;
    const { numeric, categorical } = splitColumns(df);
    const numSet = new Set(numeric);

    let missingCells = 0;
    let hiddenMissingCells = 0;
    const colProfiles = [];

    for (const col of df.columns) {
      let nanCnt = 0, hidCnt = 0;
      const uniq = new Set();
      const nums = [];
      const freq = new Map();

      for (const r of df.rows) {
        const v = r[col];
        if (isNullish(v)) { nanCnt++; continue; }
        if (isHiddenBlank(v)) { hidCnt++; continue; }
        uniq.add(v);
        if (numSet.has(col)) nums.push(v);
        else freq.set(String(v), (freq.get(String(v)) || 0) + 1);
      }
      missingCells += nanCnt;
      hiddenMissingCells += hidCnt;
      const effMiss = nanCnt + hidCnt;

      let summary = "—";
      let dtype = numSet.has(col) ? "float64" : "str";
      if (numSet.has(col) && nums.length) {
        let isInt = true;
        let sum = 0;
        for (const x of nums) { sum += x; if (!Number.isInteger(x)) isInt = false; }
        dtype = isInt ? "int64" : "float64";
        nums.sort((a, b) => a - b);
        const mean = sum / nums.length;
        const med = quantile(nums, 0.5);
        summary = `Ort: ${mean.toFixed(2)} | Med: ${med.toFixed(2)} | Aralık: [${nums[0].toFixed(2)}, ${nums[nums.length - 1].toFixed(2)}]`;
      } else if (freq.size) {
        let bestK = "", bestV = -1;
        for (const [k, v] of freq.entries()) if (v > bestV) { bestV = v; bestK = k; }
        summary = `Mod: ${bestK} (${bestV} kayıt)`;
      }

      colProfiles.push({
        name: col,
        dtype,
        kind: numSet.has(col) ? "Sayısal" : "Kategorik",
        missing_count: effMiss,
        missing_pct: n ? (100 * effMiss / n) : 0,
        unique_count: uniq.size,
        summary
      });
    }

    // Duplicate rows
    const seen = new Set();
    let dupRows = 0;
    for (const r of df.rows) {
      const key = df.columns.map(c => r[c] === null ? "\0" : String(r[c])).join("\x1f");
      if (seen.has(key)) dupRows++;
      else seen.add(key);
    }

    const totalCells = Math.max(1, n * m);
    const effTotal = missingCells + hiddenMissingCells;
    const qualityScore = Math.max(0, Math.min(100, Math.round(
      100 - (effTotal / totalCells) * 220 - (dupRows / Math.max(1, n)) * 120 - (hiddenMissingCells > 0 ? 3 : 0)
    )));
    const memoryKb = (JSON.stringify(df.rows.slice(0, Math.min(200, n))).length / Math.max(1, Math.min(200, n))) * n / 1024;

    return {
      rows: n,
      cols: m,
      missing_cells: missingCells,
      hidden_missing_cells: hiddenMissingCells,
      missing_pct: (100 * effTotal) / totalCells,
      duplicate_rows: dupRows,
      memory_kb: memoryKb,
      quality_score: qualityScore,
      numeric_cols: numeric,
      categorical_cols: categorical,
      columns: colProfiles
    };
  }

  // ---------------- Preprocessing ----------------
  function applyPreprocessing(rawDf, cfg, excludeCols) {
    const excl = new Set(excludeCols || []);
    const df = cloneDF(rawDf);
    const logs = [];
    const rowsBefore = df.rows.length;
    const effBefore = Object.values(effectiveMissingCounts(df)).reduce((a, b) => a + b, 0);

    // 1. Hidden blanks -> null
    let hiddenCount = 0;
    for (const col of df.columns) {
      for (const r of df.rows) {
        if (isHiddenBlank(r[col])) { r[col] = null; hiddenCount++; }
      }
    }
    if (hiddenCount > 0) logs.push(`Boşluk karakterinden oluşan ${hiddenCount} hücre eksik (NaN) olarak işaretlendi.`);

    // 2. Coerce numeric strings
    const coerced = [];
    if (cfg.coerceNumericStrings) {
      const { categorical } = splitColumns(df);
      for (const col of categorical) {
        if (excl.has(col)) continue;
        let nonNull = 0, parsed = 0;
        for (const r of df.rows) {
          const v = r[col];
          if (isNullish(v)) continue;
          nonNull++;
          if (!Number.isNaN(toNum(v))) parsed++;
        }
        if (nonNull > 0 && parsed / nonNull >= 0.85) {
          for (const r of df.rows) {
            const v = r[col];
            if (isNullish(v)) r[col] = null;
            else {
              const nv = toNum(v);
              r[col] = Number.isNaN(nv) ? null : nv;
            }
          }
          coerced.push(col);
        }
      }
      if (coerced.length) logs.push(`Sayısal tipe dönüştürülen sütunlar: ${coerced.join(", ")}`);
    }

    // 3. Drop duplicates
    let dupsRemoved = 0;
    if (cfg.dropDuplicates) {
      const seen = new Set();
      const next = [];
      for (const r of df.rows) {
        const key = df.columns.map(c => r[c] === null ? "\0" : String(r[c])).join("\x1f");
        if (seen.has(key)) dupsRemoved++;
        else { seen.add(key); next.push(r); }
      }
      df.rows = next;
      logs.push(dupsRemoved > 0 ? `${dupsRemoved} tekrarlanan satır kaldırıldı.` : "Tekrarlanan satır bulunmadı.");
    }

    // 4. Outliers (IQR)
    let outliersAffected = 0;
    const { numeric } = splitColumns(df);
    if (cfg.outlierStrategy !== "none") {
      const bounds = {};
      for (const col of numeric) {
        if (excl.has(col)) continue;
        const vals = df.rows.map(r => r[col]).filter(v => typeof v === "number" && !Number.isNaN(v)).sort((a, b) => a - b);
        if (vals.length < 8) continue;
        const q1 = quantile(vals, 0.25), q3 = quantile(vals, 0.75), iqr = q3 - q1;
        if (iqr <= 0) continue;
        bounds[col] = [q1 - 1.5 * iqr, q3 + 1.5 * iqr];
      }
      if (cfg.outlierStrategy === "iqr_clip") {
        for (const [col, [lo, hi]] of Object.entries(bounds)) {
          for (const r of df.rows) {
            const v = r[col];
            if (typeof v === "number") {
              if (v < lo) { r[col] = lo; outliersAffected++; }
              else if (v > hi) { r[col] = hi; outliersAffected++; }
            }
          }
        }
        logs.push(`IQR baskılama (clip) ile ${outliersAffected} aykırı değer sınırlandırıldı.`);
      } else if (cfg.outlierStrategy === "iqr_drop") {
        const next = [];
        for (const r of df.rows) {
          let bad = false;
          for (const [col, [lo, hi]] of Object.entries(bounds)) {
            const v = r[col];
            if (typeof v === "number" && (v < lo || v > hi)) { bad = true; break; }
          }
          if (bad) outliersAffected++;
          else next.push(r);
        }
        df.rows = next;
        logs.push(`IQR yöntemiyle ${outliersAffected} aykırı satır çıkarıldı.`);
      }
    } else {
      logs.push("Aykırı değerlere dokunulmadı.");
    }

    // 5. Missing values
    let imputed = 0;
    if (cfg.missingStrategy === "drop_rows") {
      const before = df.rows.length;
      df.rows = df.rows.filter(r => !df.columns.some(c => isEffectiveMissing(r[c])));
      const dropped = before - df.rows.length;
      logs.push(`Eksik değer içeren ${dropped} satır silindi.`);
    } else {
      const { numeric: nCols, categorical: cCols } = splitColumns(df);
      for (const col of nCols) {
        const vals = df.rows.map(r => r[col]).filter(v => typeof v === "number" && !Number.isNaN(v)).sort((a, b) => a - b);
        if (!vals.length) continue;
        const fill = cfg.missingStrategy === "mean_mode"
          ? vals.reduce((a, b) => a + b, 0) / vals.length
          : quantile(vals, 0.5);
        for (const r of df.rows) {
          if (isEffectiveMissing(r[col])) { r[col] = fill; imputed++; }
        }
      }
      for (const col of cCols) {
        const freq = new Map();
        for (const r of df.rows) {
          if (!isEffectiveMissing(r[col])) freq.set(r[col], (freq.get(r[col]) || 0) + 1);
        }
        let mode = "Bilinmiyor", best = -1;
        for (const [k, v] of freq.entries()) if (v > best) { best = v; mode = k; }
        for (const r of df.rows) {
          if (isEffectiveMissing(r[col])) { r[col] = mode; imputed++; }
        }
      }
      logs.push(
        imputed > 0
          ? `Eksik ${imputed} hücre ${cfg.missingStrategy === "mean_mode" ? "ortalama/mod" : "medyan/mod"} yöntemiyle dolduruldu.`
          : "Doldurulacak eksik değer bulunmadı."
      );
    }

    const scalerLabel = cfg.scaler === "standard" ? "StandardScaler (Z-skoru)" : (cfg.scaler === "minmax" ? "MinMaxScaler [0, 1]" : "Ölçekleme Yok");
    logs.push(`Seçilen ölçekleyici (${scalerLabel}) ML aşamasında veri sızıntısını önlemek için eğitim setine uygulanacaktır.`);

    const effAfter = Object.values(effectiveMissingCounts(df)).reduce((a, b) => a + b, 0);
    return {
      df,
      report: {
        rows_before: rowsBefore,
        rows_after: df.rows.length,
        effective_missing_before: effBefore,
        missing_after: effAfter,
        duplicates_removed: dupsRemoved,
        values_imputed: imputed,
        outliers_affected: outliersAffected,
        coerced_columns: coerced,
        logs
      }
    };
  }

  // ---------------- Statistics & Distributions ----------------
  function erf(x) {
    const sign = x >= 0 ? 1 : -1;
    x = Math.abs(x);
    const a1 = 0.254829592, a2 = -0.284496736, a3 = 1.421413741, a4 = -1.453152027, a5 = 1.061405429, p = 0.3275911;
    const t = 1 / (1 + p * x);
    const y = 1 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * Math.exp(-x * x);
    return sign * y;
  }
  function normCdf(z) { return 0.5 * (1 + erf(z / Math.SQRT2)); }
  function logGamma(z) {
    const g = 7;
    const c = [0.99999999999980993,676.5203681218851,-1259.1392167224028,771.32342877765313,-176.61502916214059,12.507343278686905,-0.13857109526572012,9.9843695780195716e-6,1.5056327351493116e-7];
    if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
    z -= 1;
    let x = c[0];
    for (let i = 1; i < g + 2; i++) x += c[i] / (z + i);
    const t = z + g + 0.5;
    return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
  }
  function betacf(a, b, x) {
    const MAXIT = 150, EPS = 3e-7, FPMIN = 1e-30;
    let qab = a + b, qap = a + 1, qam = a - 1;
    let c = 1, d = 1 - qab * x / qap;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    d = 1 / d;
    let h = d;
    for (let m = 1; m <= MAXIT; m++) {
      let m2 = 2 * m;
      let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
      d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN;
      c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN;
      d = 1 / d; h *= d * c;
      aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
      d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN;
      c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN;
      d = 1 / d;
      const del = d * c;
      h *= del;
      if (Math.abs(del - 1) < EPS) break;
    }
    return h;
  }
  function incBeta(a, b, x) {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    const bt = Math.exp(logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x));
    if (x < (a + 1) / (a + b + 2)) return bt * betacf(a, b, x) / a;
    return 1 - bt * betacf(b, a, 1 - x) / b;
  }
  function tTestPValue(t, df) {
    const x = df / (df + t * t);
    return Math.min(1, Math.max(0, incBeta(df / 2, 0.5, x)));
  }
  function fTestPValue(F, d1, d2) {
    if (F <= 0) return 1;
    const x = d2 / (d2 + d1 * F);
    return Math.min(1, Math.max(0, incBeta(d2 / 2, d1 / 2, x)));
  }
  function chiSquarePValue(chi2, df) {
    if (chi2 <= 0) return 1;
    // Wilson-Hilferty approximation for upper tail
    const z = (Math.pow(chi2 / df, 1 / 3) - (1 - 2 / (9 * df))) / Math.sqrt(2 / (9 * df));
    return Math.min(1, Math.max(0, 1 - normCdf(z)));
  }

  function descriptiveStats(df) {
    const { numeric } = splitColumns(df);
    const out = [];
    for (const col of numeric) {
      const vals = df.rows.map(r => r[col]).filter(v => typeof v === "number" && !Number.isNaN(v)).sort((a, b) => a - b);
      const n = vals.length;
      if (!n) continue;
      const mean = vals.reduce((a, b) => a + b, 0) / n;
      let m2 = 0, m3 = 0, m4 = 0;
      for (const v of vals) {
        const d = v - mean;
        m2 += d * d; m3 += d * d * d; m4 += d * d * d * d;
      }
      const variance = n > 1 ? m2 / (n - 1) : 0;
      const std = Math.sqrt(variance);
      const skew = std > 0 ? (m3 / n) / Math.pow(m2 / n, 1.5) : 0;
      const kurt = std > 0 ? (m4 / n) / Math.pow(m2 / n, 2) - 3 : 0;
      const q1 = quantile(vals, 0.25), med = quantile(vals, 0.5), q3 = quantile(vals, 0.75);
      const iqr = q3 - q1;
      let outliers = 0;
      if (iqr > 0) {
        const lo = q1 - 1.5 * iqr, hi = q3 + 1.5 * iqr;
        for (const v of vals) if (v < lo || v > hi) outliers++;
      }
      out.push({
        Sütun: col,
        Adet: n,
        Ortalama: Number(mean.toFixed(3)),
        Medyan: Number(med.toFixed(3)),
        "Std. Sapma": Number(std.toFixed(3)),
        Min: Number(vals[0].toFixed(3)),
        Q1: Number(q1.toFixed(3)),
        Q3: Number(q3.toFixed(3)),
        Max: Number(vals[n - 1].toFixed(3)),
        Çarpıklık: Number(skew.toFixed(3)),
        Basıklık: Number(kurt.toFixed(3)),
        "Aykırı (IQR)": outliers
      });
    }
    return out;
  }

  function pearsonR(xs, ys) {
    const n = xs.length;
    if (n < 3) return { r: 0, p: 1 };
    let mx = 0, my = 0;
    for (let i = 0; i < n; i++) { mx += xs[i]; my += ys[i]; }
    mx /= n; my /= n;
    let num = 0, dx = 0, dy = 0;
    for (let i = 0; i < n; i++) {
      const a = xs[i] - mx, b = ys[i] - my;
      num += a * b; dx += a * a; dy += b * b;
    }
    if (dx === 0 || dy === 0) return { r: 0, p: 1 };
    const r = Math.max(-1, Math.min(1, num / Math.sqrt(dx * dy)));
    const t = r * Math.sqrt((n - 2) / Math.max(1e-12, 1 - r * r));
    return { r, p: tTestPValue(Math.abs(t), n - 2) };
  }

  function ranks(arr) {
    const indexed = arr.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
    const out = new Array(arr.length);
    for (let i = 0; i < indexed.length; ) {
      let j = i;
      while (j + 1 < indexed.length && indexed[j + 1][0] === indexed[i][0]) j++;
      const avg = (i + j) / 2 + 1;
      for (let k = i; k <= j; k++) out[indexed[k][1]] = avg;
      i = j + 1;
    }
    return out;
  }

  function correlationMatrix(df) {
    const { numeric } = splitColumns(df);
    if (numeric.length < 2) return { cols: [], matrix: [] };
    const cols = numeric.slice(0, 15);
    const matrix = cols.map(() => new Array(cols.length).fill(1));
    for (let i = 0; i < cols.length; i++) {
      for (let j = i + 1; j < cols.length; j++) {
        const xs = [], ys = [];
        for (const r of df.rows) {
          const a = r[cols[i]], b = r[cols[j]];
          if (typeof a === "number" && typeof b === "number" && !Number.isNaN(a) && !Number.isNaN(b)) {
            xs.push(a); ys.push(b);
          }
        }
        const { r } = pearsonR(xs, ys);
        matrix[i][j] = Number(r.toFixed(3));
        matrix[j][i] = Number(r.toFixed(3));
      }
    }
    return { cols, matrix };
  }

  function normalityTest(df, col) {
    const vals = df.rows.map(r => r[col]).filter(v => typeof v === "number" && !Number.isNaN(v));
    const n = vals.length;
    if (n < 8) throw new Error("Normallik testi için en az 8 sayısal gözlem gerekir.");
    const mean = vals.reduce((a, b) => a + b, 0) / n;
    let m2 = 0, m3 = 0, m4 = 0;
    for (const v of vals) { const d = v - mean; m2 += d * d; m3 += d * d * d; m4 += d * d * d * d; }
    const skew = (m3 / n) / Math.pow(m2 / n || 1, 1.5);
    const kurt = (m4 / n) / Math.pow(m2 / n || 1, 2) - 3;
    const jb = (n / 6) * (skew * skew + (kurt * kurt) / 4);
    const p = Math.exp(-jb / 2); // Chi-square(2) exact survival function!
    const sig = p < 0.05;
    return {
      test_name: `Jarque-Bera Normallik Testi (${col})`,
      statistic_label: "JB",
      statistic: jb,
      p_value: p,
      significant: sig,
      secondary_info: `n = ${n} | Çarpıklık = ${skew.toFixed(3)} | Basıklık = ${kurt.toFixed(3)}`,
      interpretation: sig
        ? `p = ${p.toExponential(3)} < 0.05 olduğundan H₀ (normal dağılım) reddedilir. '${col}' normal dağılmıyor; parametrik olmayan testler (Mann-Whitney U, Spearman) tercih edilebilir.`
        : `p = ${p.toFixed(4)} ≥ 0.05 olduğundan '${col}' dağılımı normal dağılımla uyumludur.`
    };
  }

  function twoGroupTest(df, numCol, catCol) {
    const groups = new Map();
    for (const r of df.rows) {
      const g = r[catCol], v = r[numCol];
      if (!isEffectiveMissing(g) && typeof v === "number" && !Number.isNaN(v)) {
        const k = String(g);
        if (!groups.has(k)) groups.set(k, []);
        groups.get(k).push(v);
      }
    }
    const sortedG = Array.from(groups.entries()).sort((a, b) => b[1].length - a[1].length);
    if (sortedG.length < 2) throw new Error("İki grup testi için kategorik sütunda en az 2 grup olmalıdır.");
    const [g1Name, g1] = sortedG[0];
    const [g2Name, g2] = sortedG[1];
    const n1 = g1.length, n2 = g2.length;
    const m1 = g1.reduce((a, b) => a + b, 0) / n1;
    const m2 = g2.reduce((a, b) => a + b, 0) / n2;
    const v1 = g1.reduce((a, b) => a + (b - m1) ** 2, 0) / Math.max(1, n1 - 1);
    const v2 = g2.reduce((a, b) => a + (b - m2) ** 2, 0) / Math.max(1, n2 - 1);
    const se = Math.sqrt(v1 / n1 + v2 / n2) || 1e-9;
    const t = (m1 - m2) / se;
    const dfWelch = ((v1 / n1 + v2 / n2) ** 2) / (((v1 / n1) ** 2) / Math.max(1, n1 - 1) + ((v2 / n2) ** 2) / Math.max(1, n2 - 1));
    const p = tTestPValue(Math.abs(t), dfWelch);

    // Mann-Whitney U
    const combined = g1.concat(g2);
    const rks = ranks(combined);
    let r1 = 0;
    for (let i = 0; i < n1; i++) r1 += rks[i];
    const u1 = r1 - (n1 * (n1 + 1)) / 2;
    const mu = (n1 * n2) / 2;
    const sigU = Math.sqrt((n1 * n2 * (n1 + n2 + 1)) / 12) || 1;
    const pU = 2 * (1 - normCdf(Math.abs(u1 - mu) / sigU));

    const med1 = quantile(g1.slice().sort((a, b) => a - b), 0.5);
    const med2 = quantile(g2.slice().sort((a, b) => a - b), 0.5);
    const sig = p < 0.05;
    return {
      test_name: "Bağımsız İki Örneklem Welch t-Testi & Mann-Whitney U",
      statistic_label: "t",
      statistic: t,
      p_value: p,
      significant: sig,
      secondary_info: `${g1Name}: ort=${m1.toFixed(2)}, med=${med1.toFixed(2)} (n=${n1}) | ${g2Name}: ort=${m2.toFixed(2)}, med=${med2.toFixed(2)} (n=${n2}) | Mann-Whitney U=${Math.round(u1)} (p=${pU.toExponential(2)})`,
      interpretation: sig
        ? `Welch t-testi p = ${p.toExponential(3)} < 0.05 olduğundan H₀ reddedilir: '${g1Name}' ve '${g2Name}' gruplarının '${numCol}' ortalamaları arasında istatistiksel olarak anlamlı fark vardır.`
        : `p = ${p.toFixed(4)} ≥ 0.05 olduğundan iki grubun '${numCol}' ortalamaları arasında anlamlı fark bulunamamıştır.`
    };
  }

  function anovaTest(df, numCol, catCol) {
    const groups = new Map();
    for (const r of df.rows) {
      const g = r[catCol], v = r[numCol];
      if (!isEffectiveMissing(g) && typeof v === "number" && !Number.isNaN(v)) {
        const k = String(g);
        if (!groups.has(k)) groups.set(k, []);
        groups.get(k).push(v);
      }
    }
    const entries = Array.from(groups.entries()).filter(([, arr]) => arr.length >= 2);
    if (entries.length < 2) throw new Error("ANOVA için en az 2 grup gereklidir.");
    let all = [];
    for (const [, arr] of entries) all = all.concat(arr);
    const grandMean = all.reduce((a, b) => a + b, 0) / all.length;
    let ssBetween = 0, ssWithin = 0;
    const summary = [];
    for (const [k, arr] of entries.slice(0, 6)) {
      const m = arr.reduce((a, b) => a + b, 0) / arr.length;
      summary.push(`${k}: ${m.toFixed(2)} (n=${arr.length})`);
    }
    for (const [, arr] of entries) {
      const m = arr.reduce((a, b) => a + b, 0) / arr.length;
      ssBetween += arr.length * (m - grandMean) ** 2;
      for (const v of arr) ssWithin += (v - m) ** 2;
    }
    const df1 = entries.length - 1;
    const df2 = all.length - entries.length;
    const F = (ssBetween / df1) / ((ssWithin / df2) || 1e-9);
    const p = fTestPValue(F, df1, df2);
    const sig = p < 0.05;
    return {
      test_name: `One-Way ANOVA (${numCol} ~ ${catCol})`,
      statistic_label: "F",
      statistic: F,
      p_value: p,
      significant: sig,
      secondary_info: `Grup sayısı: ${entries.length} | ${summary.join(" • ")}`,
      interpretation: sig
        ? `F = ${F.toFixed(3)}, p = ${p.toExponential(3)} < 0.05 olduğundan '${catCol}' gruplarından en az birinin '${numCol}' ortalaması diğerlerinden anlamlı düzeyde farklıdır.`
        : `p = ${p.toFixed(4)} ≥ 0.05 olduğundan gruplar arasında anlamlı ortalama farkı saptanmamıştır.`
    };
  }

  function chiSquareTest(df, col1, col2) {
    const rKeys = new Map(), cKeys = new Map();
    const table = new Map();
    let total = 0;
    for (const r of df.rows) {
      const a = r[col1], b = r[col2];
      if (isEffectiveMissing(a) || isEffectiveMissing(b)) continue;
      const ka = String(a), kb = String(b);
      rKeys.set(ka, (rKeys.get(ka) || 0) + 1);
      cKeys.set(kb, (cKeys.get(kb) || 0) + 1);
      const pair = ka + "\x1f" + kb;
      table.set(pair, (table.get(pair) || 0) + 1);
      total++;
    }
    const R = rKeys.size, C = cKeys.size;
    if (R < 2 || C < 2) throw new Error("Ki-Kare testi için her iki kategoride en az 2 sınıf gerekir.");
    let chi2 = 0;
    for (const [ka, rSum] of rKeys.entries()) {
      for (const [kb, cSum] of cKeys.entries()) {
        const obs = table.get(ka + "\x1f" + kb) || 0;
        const exp = (rSum * cSum) / total;
        if (exp > 0) chi2 += ((obs - exp) ** 2) / exp;
      }
    }
    const dof = (R - 1) * (C - 1);
    const p = chiSquarePValue(chi2, dof);
    const cramersV = Math.sqrt(chi2 / (total * Math.max(1, Math.min(R - 1, C - 1))));
    const sig = p < 0.05;
    return {
      test_name: `Ki-Kare Bağımsızlık Testi (${col1} × ${col2})`,
      statistic_label: "χ²",
      statistic: chi2,
      p_value: p,
      significant: sig,
      secondary_info: `Serbestlik derecesi = ${dof} | Cramér's V = ${cramersV.toFixed(3)} | n = ${total}`,
      interpretation: sig
        ? `p = ${p.toExponential(3)} < 0.05 olduğundan '${col1}' ve '${col2}' değişkenleri arasında istatistiksel olarak anlamlı bir ilişki vardır (Cramér's V = ${cramersV.toFixed(3)}).`
        : `p = ${p.toFixed(4)} ≥ 0.05 olduğundan iki kategorik değişken bağımsız kabul edilir.`
    };
  }

  function correlationAnalysis(df, col1, col2) {
    const xs = [], ys = [];
    for (const r of df.rows) {
      const a = r[col1], b = r[col2];
      if (typeof a === "number" && typeof b === "number" && !Number.isNaN(a) && !Number.isNaN(b)) {
        xs.push(a); ys.push(b);
      }
    }
    if (xs.length < 5) throw new Error("Korelasyon için en az 5 geçerli sayısal çift gerekir.");
    const pr = pearsonR(xs, ys);
    const sr = pearsonR(ranks(xs), ranks(ys));
    const absR = Math.abs(pr.r);
    const strength = absR >= 0.7 ? "çok güçlü" : (absR >= 0.5 ? "güçlü" : (absR >= 0.3 ? "orta düzey" : "zayıf"));
    const dir = pr.r >= 0 ? "pozitif" : "negatif";
    const sig = pr.p < 0.05;
    return {
      test_name: `Korelasyon Analizi (${col1} ↔ ${col2})`,
      statistic_label: "Pearson r",
      statistic: pr.r,
      p_value: pr.p,
      significant: sig,
      secondary_info: `Spearman ρ = ${sr.r.toFixed(4)} (p = ${sr.p.toExponential(2)}) | n = ${xs.length}`,
      interpretation: sig
        ? `İki değişken arasında ${strength} ve ${dir} yönlü istatistiksel olarak anlamlı bir ilişki vardır (r = ${pr.r.toFixed(3)}, p = ${pr.p.toExponential(2)}).`
        : `p = ${pr.p.toFixed(4)} ≥ 0.05 olduğundan anlamlı doğrusal korelasyon bulunmamıştır.`
    };
  }

  // ---------------- Feature Encoder (No Leakage) ----------------
  function fitEncoder(rows, featureCols, scalerType) {
    const meta = [];
    const colSpecs = [];
    let totalDim = 0;

    for (const col of featureCols) {
      let numCnt = 0, strCnt = 0;
      const nums = [];
      const cats = new Map();
      for (const r of rows) {
        const v = r[col];
        if (isEffectiveMissing(v)) continue;
        if (typeof v === "number") { numCnt++; nums.push(v); }
        else { strCnt++; cats.set(String(v), (cats.get(String(v)) || 0) + 1); }
      }
      if (numCnt > 0 && strCnt === 0) {
        nums.sort((a, b) => a - b);
        const mean = nums.reduce((a, b) => a + b, 0) / nums.length;
        const std = Math.sqrt(nums.reduce((a, b) => a + (b - mean) ** 2, 0) / nums.length) || 1;
        const min = nums[0], max = nums[nums.length - 1], med = quantile(nums, 0.5);
        meta.push({ name: col, kind: "numeric", default_value: med, min_val: min, max_val: max, categories: [] });
        colSpecs.push({ name: col, kind: "numeric", mean, std, min, max, med, offset: totalDim, dim: 1 });
        totalDim += 1;
      } else {
        const topCats = Array.from(cats.entries()).sort((a, b) => b[1] - a[1]).slice(0, 12).map(e => e[0]);
        const mode = topCats[0] || "";
        meta.push({ name: col, kind: "categorical", default_value: mode, categories: topCats });
        colSpecs.push({ name: col, kind: "categorical", categories: topCats, mode, offset: totalDim, dim: Math.max(1, topCats.length) });
        totalDim += Math.max(1, topCats.length);
      }
    }

    function transformRow(row) {
      const vec = new Float64Array(totalDim);
      for (const s of colSpecs) {
        const v = row[s.name];
        if (s.kind === "numeric") {
          const val = (typeof v === "number" && !Number.isNaN(v)) ? v : (Number.isFinite(toNum(v)) ? toNum(v) : s.med);
          if (scalerType === "standard") vec[s.offset] = (val - s.mean) / s.std;
          else if (scalerType === "minmax") vec[s.offset] = (s.max > s.min) ? (val - s.min) / (s.max - s.min) : 0;
          else vec[s.offset] = val;
        } else {
          const str = isEffectiveMissing(v) ? s.mode : String(v);
          const idx = s.categories.indexOf(str);
          if (idx >= 0) vec[s.offset + idx] = 1;
        }
      }
      return vec;
    }

    const outNames = [];
    for (const s of colSpecs) {
      if (s.kind === "numeric") outNames.push(s.name);
      else for (const c of s.categories) outNames.push(`${s.name}=${c}`);
    }

    return { meta, colSpecs, totalDim, outNames, transformRow, transformAll: (rs) => rs.map(transformRow) };
  }

  // ---------------- ML Algorithms ----------------
  function fitLogisticRegression(X, y, l2 = 0.05, lr = 0.25, epochs = 140) {
    const n = X.length, d = X[0].length;
    const w = new Float64Array(d);
    let b = 0;
    for (let ep = 0; ep < epochs; ep++) {
      const gw = new Float64Array(d);
      let gb = 0;
      for (let i = 0; i < n; i++) {
        let z = b;
        const xi = X[i];
        for (let j = 0; j < d; j++) z += w[j] * xi[j];
        const p = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
        const err = p - y[i];
        gb += err;
        for (let j = 0; j < d; j++) gw[j] += err * xi[j];
      }
      const step = lr / (1 + ep * 0.01);
      b -= step * (gb / n);
      for (let j = 0; j < d; j++) w[j] -= step * (gw[j] / n + l2 * w[j]);
    }
    const predictProba = (x) => {
      let z = b;
      for (let j = 0; j < d; j++) z += w[j] * x[j];
      return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
    };
    return { w, b, predictProba, importances: Array.from(w).map(Math.abs) };
  }

  function fitRidgeRegression(X, y, alpha = 1.0) {
    const n = X.length, d = X[0].length;
    const p = d + 1; // bias at index 0
    const A = Array.from({ length: p }, () => new Float64Array(p));
    const B = new Float64Array(p);
    for (let i = 0; i < n; i++) {
      const xi = X[i], yi = y[i];
      A[0][0] += 1; B[0] += yi;
      for (let j = 0; j < d; j++) {
        const v = xi[j];
        A[0][j + 1] += v;
        A[j + 1][0] += v;
        B[j + 1] += v * yi;
        for (let k = j; k < d; k++) A[j + 1][k + 1] += v * xi[k];
      }
    }
    for (let j = 1; j < p; j++) {
      A[j][j] += alpha;
      for (let k = 1; k < j; k++) A[j][k] = A[k][j];
    }
    // Gaussian elimination with partial pivoting
    const M = A.map((row, i) => Array.from(row).concat([B[i]]));
    for (let i = 0; i < p; i++) {
      let piv = i;
      for (let r = i + 1; r < p; r++) if (Math.abs(M[r][i]) > Math.abs(M[piv][i])) piv = r;
      const tmp = M[i]; M[i] = M[piv]; M[piv] = tmp;
      const diag = M[i][i] || 1e-9;
      for (let c = i; c <= p; c++) M[i][c] /= diag;
      for (let r = 0; r < p; r++) {
        if (r === i) continue;
        const f = M[r][i];
        for (let c = i; c <= p; c++) M[r][c] -= f * M[i][c];
      }
    }
    const coef = M.map(r => r[p]);
    const b = coef[0], w = coef.slice(1);
    const predict = (x) => {
      let s = b;
      for (let j = 0; j < d; j++) s += w[j] * x[j];
      return s;
    };
    return { w, b, predict, importances: w.map(Math.abs) };
  }

  // Fast Decision Tree for Bagged Forest & Gradient Boosting
  function buildTree(X, y, indices, depth, maxDepth, minLeaf, featSubset, rand, impAcc) {
    const n = indices.length;
    let sum = 0;
    for (let i = 0; i < n; i++) sum += y[indices[i]];
    const val = sum / n;
    if (depth >= maxDepth || n < minLeaf * 2) return { leaf: true, val };

    const d = X[0].length;
    const cols = [];
    for (let c = 0; c < d; c++) cols.push(c);
    // Shuffle subset
    const tryCols = Math.min(d, featSubset || d);
    for (let i = 0; i < tryCols; i++) {
      const j = i + Math.floor(rand() * (d - i));
      const tmp = cols[i]; cols[i] = cols[j]; cols[j] = tmp;
    }

    let bestGain = 0, bestCol = -1, bestThr = 0;
    const totalVar = indices.reduce((acc, idx) => acc + (y[idx] - val) ** 2, 0);
    if (totalVar < 1e-9) return { leaf: true, val };

    for (let ci = 0; ci < tryCols; ci++) {
      const col = cols[ci];
      // Sample up to 8 candidate thresholds for speed
      let minV = Infinity, maxV = -Infinity;
      for (let i = 0; i < n; i++) {
        const v = X[indices[i]][col];
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
      if (maxV - minV < 1e-9) continue;
      for (let step = 1; step <= 6; step++) {
        const thr = minV + ((maxV - minV) * step) / 7;
        let lSum = 0, lN = 0, rSum = 0, rN = 0;
        for (let i = 0; i < n; i++) {
          const idx = indices[i];
          if (X[idx][col] <= thr) { lSum += y[idx]; lN++; }
          else { rSum += y[idx]; rN++; }
        }
        if (lN < minLeaf || rN < minLeaf) continue;
        const lMean = lSum / lN, rMean = rSum / rN;
        const gain = lN * lMean * lMean + rN * rMean * rMean - n * val * val;
        if (gain > bestGain) { bestGain = gain; bestCol = col; bestThr = thr; }
      }
    }

    if (bestCol === -1) return { leaf: true, val };
    if (impAcc) impAcc[bestCol] += bestGain;
    const leftIdx = [], rightIdx = [];
    for (let i = 0; i < n; i++) {
      const idx = indices[i];
      if (X[idx][bestCol] <= bestThr) leftIdx.push(idx);
      else rightIdx.push(idx);
    }
    return {
      leaf: false,
      col: bestCol,
      thr: bestThr,
      left: buildTree(X, y, leftIdx, depth + 1, maxDepth, minLeaf, featSubset, rand, impAcc),
      right: buildTree(X, y, rightIdx, depth + 1, maxDepth, minLeaf, featSubset, rand, impAcc)
    };
  }

  function evalTree(node, x) {
    while (!node.leaf) node = x[node.col] <= node.thr ? node.left : node.right;
    return node.val;
  }

  function fitRandomForest(X, y, nTrees = 24, maxDepth = 6, isClf = false) {
    const n = X.length, d = X[0].length;
    const rand = seededRandom(42);
    const imp = new Float64Array(d);
    const featSub = Math.max(2, Math.round(Math.sqrt(d)));
    const sampleN = Math.min(n, 2500);
    const trees = [];
    for (let t = 0; t < nTrees; t++) {
      const idx = [];
      for (let i = 0; i < sampleN; i++) idx.push(Math.floor(rand() * n));
      trees.push(buildTree(X, y, idx, 0, Math.min(maxDepth, 7), 8, featSub, rand, imp));
    }
    const predict = (x) => {
      let s = 0;
      for (const tr of trees) s += evalTree(tr, x);
      const out = s / trees.length;
      return isClf ? Math.max(0.01, Math.min(0.99, out)) : out;
    };
    return { trees, predict, predictProba: predict, importances: Array.from(imp) };
  }

  function fitGradientBoosting(X, y, nTrees = 28, maxDepth = 4, lr = 0.14, isClf = false) {
    const n = X.length, d = X[0].length;
    const rand = seededRandom(99);
    const imp = new Float64Array(d);
    const sampleIdx = [];
    const stride = Math.max(1, Math.floor(n / 2500));
    for (let i = 0; i < n; i += stride) sampleIdx.push(i);

    let init = y.reduce((a, b) => a + b, 0) / n;
    if (isClf) init = Math.log(Math.max(1e-4, init) / Math.max(1e-4, 1 - init));
    const preds = new Float64Array(n).fill(init);
    const trees = [];

    for (let t = 0; t < nTrees; t++) {
      const resid = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        if (isClf) {
          const p = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, preds[i]))));
          resid[i] = y[i] - p;
        } else {
          resid[i] = y[i] - preds[i];
        }
      }
      const tr = buildTree(X, resid, sampleIdx, 0, Math.min(maxDepth, 4), 10, Math.max(3, Math.round(d * 0.7)), rand, imp);
      trees.push(tr);
      for (let i = 0; i < n; i++) preds[i] += lr * evalTree(tr, X[i]);
    }
    const predict = (x) => {
      let s = init;
      for (const tr of trees) s += lr * evalTree(tr, x);
      return isClf ? 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, s)))) : s;
    };
    return { trees, init, lr, predict, predictProba: predict, importances: Array.from(imp) };
  }

  function aggregateImportances(rawImp, colSpecs) {
    const map = [];
    let total = 0;
    for (const s of colSpecs) {
      let val = 0;
      for (let k = 0; k < s.dim; k++) val += rawImp[s.offset + k] || 0;
      total += val;
      map.push([s.name, val]);
    }
    if (total <= 0) return map.map(([n]) => [n, 100 / Math.max(1, map.length)]);
    return map.map(([n, v]) => [n, (100 * v) / total]).sort((a, b) => b[1] - a[1]);
  }

  function computeRocAuc(yTrue, yProb) {
    const pairs = yTrue.map((y, i) => [yProb[i], y]).sort((a, b) => b[0] - a[0]);
    const pos = yTrue.filter(y => y === 1).length;
    const neg = yTrue.length - pos;
    if (!pos || !neg) return { auc: 0.5, fpr: [0, 1], tpr: [0, 1] };
    let tp = 0, fp = 0, auc = 0, prevFpr = 0, prevTpr = 0;
    const fpr = [0], tpr = [0];
    const step = Math.max(1, Math.floor(pairs.length / 45));
    for (let i = 0; i < pairs.length; i++) {
      if (pairs[i][1] === 1) tp++;
      else fp++;
      const curFpr = fp / neg, curTpr = tp / pos;
      auc += (curFpr - prevFpr) * (curTpr + prevTpr) / 2;
      prevFpr = curFpr; prevTpr = curTpr;
      if (i % step === 0 || i === pairs.length - 1) { fpr.push(curFpr); tpr.push(curTpr); }
    }
    return { auc, fpr, tpr };
  }

  function runClassification(df, targetCol, featureCols, opts) {
    const validRows = df.rows.filter(r => !isEffectiveMissing(r[targetCol]));
    if (validRows.length < 30) throw new Error("Sınıflandırma için en az 30 geçerli kayıt gereklidir.");
    const freq = new Map();
    for (const r of validRows) { const k = String(r[targetCol]); freq.set(k, (freq.get(k) || 0) + 1); }
    const classes = Array.from(freq.entries()).sort((a, b) => a[0].localeCompare(b[0])).map(e => e[0]);
    if (classes.length < 2) throw new Error("Hedef sütunda en az 2 sınıf olmalıdır.");
    const posLabel = classes.includes("Yes") ? "Yes" : (classes.includes("1") ? "1" : classes[classes.length - 1]);
    const negLabel = classes.find(c => c !== posLabel) || classes[0];

    const rand = seededRandom(42);
    const shuffled = validRows.slice();
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      const tmp = shuffled[i]; shuffled[i] = shuffled[j]; shuffled[j] = tmp;
    }
    const testN = Math.max(10, Math.round(shuffled.length * (opts.testSize || 0.2)));
    const testRows = shuffled.slice(0, testN);
    const trainRows = shuffled.slice(testN);

    const enc = fitEncoder(trainRows, featureCols, opts.scaler || "standard");
    const Xtr = enc.transformAll(trainRows);
    const ytr = trainRows.map(r => (String(r[targetCol]) === posLabel ? 1 : 0));
    const Xte = enc.transformAll(testRows);
    const yte = testRows.map(r => (String(r[targetCol]) === posLabel ? 1 : 0));

    const models = [
      { name: "Logistic Regression", fit: (X, y) => fitLogisticRegression(X, y) },
      { name: "Random Forest", fit: (X, y) => fitRandomForest(X, y, Math.min(30, Math.max(12, Math.round((opts.nEstimators || 80) / 3))), opts.maxDepth || 6, true) },
      { name: "Gradient Boosting", fit: (X, y) => fitGradientBoosting(X, y, Math.min(30, Math.max(14, Math.round((opts.nEstimators || 80) / 3))), Math.min(4, opts.maxDepth || 4), 0.14, true) }
    ];

    const metrics = [];
    const rocCurves = {};
    let bestModel = null, bestScore = -1, bestName = "", bestCM = null, bestImp = [];

    for (const m of models) {
      const fitted = m.fit(Xtr, ytr);
      const probs = Xte.map(x => fitted.predictProba(x));
      let tp = 0, fp = 0, tn = 0, fn = 0;
      for (let i = 0; i < yte.length; i++) {
        const pred = probs[i] >= 0.5 ? 1 : 0;
        if (pred === 1 && yte[i] === 1) tp++;
        else if (pred === 1 && yte[i] === 0) fp++;
        else if (pred === 0 && yte[i] === 0) tn++;
        else fn++;
      }
      const acc = (tp + tn) / yte.length;
      const prec = tp / Math.max(1, tp + fp);
      const rec = tp / Math.max(1, tp + fn);
      const f1 = (2 * prec * rec) / Math.max(1e-9, prec + rec);
      const roc = computeRocAuc(yte, probs);
      rocCurves[m.name] = roc;

      let cvStr = "—";
      if (opts.cvFolds && opts.cvFolds >= 3) {
        const folds = 3; // fast 3-fold in browser (~instant)
        const foldScores = [];
        const fSize = Math.floor(Xtr.length / folds);
        for (let f = 0; f < folds; f++) {
          const vStart = f * fSize, vEnd = vStart + fSize;
          const fx = [], fy = [], vx = [], vy = [];
          for (let i = 0; i < Xtr.length; i++) {
            if (i >= vStart && i < vEnd) { vx.push(Xtr[i]); vy.push(ytr[i]); }
            else { fx.push(Xtr[i]); fy.push(ytr[i]); }
          }
          const fm = m.fit(fx, fy);
          const vp = vx.map(x => fm.predictProba(x));
          foldScores.push(computeRocAuc(vy, vp).auc);
        }
        const cvMean = foldScores.reduce((a, b) => a + b, 0) / foldScores.length;
        const cvStd = Math.sqrt(foldScores.reduce((a, b) => a + (b - cvMean) ** 2, 0) / foldScores.length);
        cvStr = `${cvMean.toFixed(3)} ± ${cvStd.toFixed(3)}`;
      }

      metrics.push({
        Model: m.name,
        Accuracy: Number(acc.toFixed(4)),
        Precision: Number(prec.toFixed(4)),
        Recall: Number(rec.toFixed(4)),
        F1: Number(f1.toFixed(4)),
        "ROC-AUC": Number(roc.auc.toFixed(4)),
        "CV (K-Fold)": cvStr
      });

      if (roc.auc > bestScore) {
        bestScore = roc.auc;
        bestName = m.name;
        bestModel = fitted;
        bestCM = [[tn, fp], [fn, tp]];
        bestImp = aggregateImportances(fitted.importances, enc.colSpecs);
      }
    }

    metrics.sort((a, b) => b["ROC-AUC"] - a["ROC-AUC"]);
    return {
      task_type: "classification",
      target_col: targetCol,
      best_model_name: bestName,
      best_model: bestModel,
      encoder: enc,
      class_labels: [negLabel, posLabel],
      metrics_table: metrics,
      confusion: bestCM,
      roc_curves: rocCurves,
      feature_importances: bestImp,
      feature_meta: enc.meta,
      train_size: trainRows.length,
      test_size: testRows.length
    };
  }

  function runRegression(df, targetCol, featureCols, opts) {
    const validRows = df.rows.filter(r => typeof r[targetCol] === "number" && !Number.isNaN(r[targetCol]));
    if (validRows.length < 30) throw new Error("Regresyon için hedef sütun sayısal ve en az 30 satır olmalıdır.");

    const rand = seededRandom(42);
    const shuffled = validRows.slice();
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      const tmp = shuffled[i]; shuffled[i] = shuffled[j]; shuffled[j] = tmp;
    }
    const testN = Math.max(10, Math.round(shuffled.length * (opts.testSize || 0.2)));
    const testRows = shuffled.slice(0, testN);
    const trainRows = shuffled.slice(testN);

    const enc = fitEncoder(trainRows, featureCols, opts.scaler || "standard");
    const Xtr = enc.transformAll(trainRows);
    const ytr = trainRows.map(r => r[targetCol]);
    const Xte = enc.transformAll(testRows);
    const yte = testRows.map(r => r[targetCol]);
    const yMean = yte.reduce((a, b) => a + b, 0) / yte.length;
    const ssTot = yte.reduce((a, b) => a + (b - yMean) ** 2, 0) || 1;

    const models = [
      { name: "Linear Regression", fit: (X, y) => fitRidgeRegression(X, y, 1.0) },
      { name: "Random Forest", fit: (X, y) => fitRandomForest(X, y, 22, opts.maxDepth || 7, false) },
      { name: "Gradient Boosting", fit: (X, y) => fitGradientBoosting(X, y, 26, 4, 0.14, false) }
    ];

    const metrics = [];
    let bestModel = null, bestR2 = -Infinity, bestName = "", bestPreds = [], bestImp = [];

    for (const m of models) {
      const fitted = m.fit(Xtr, ytr);
      const preds = Xte.map(x => fitted.predict(x));
      let mae = 0, sse = 0;
      for (let i = 0; i < yte.length; i++) {
        const e = yte[i] - preds[i];
        mae += Math.abs(e);
        sse += e * e;
      }
      mae /= yte.length;
      const rmse = Math.sqrt(sse / yte.length);
      const r2 = 1 - sse / ssTot;

      let cvStr = "—";
      if (opts.cvFolds && opts.cvFolds >= 3) {
        const folds = 3, fSize = Math.floor(Xtr.length / folds), sc = [];
        for (let f = 0; f < folds; f++) {
          const vs = f * fSize, ve = vs + fSize;
          const fx = [], fy = [], vx = [], vy = [];
          for (let i = 0; i < Xtr.length; i++) {
            if (i >= vs && i < ve) { vx.push(Xtr[i]); vy.push(ytr[i]); }
            else { fx.push(Xtr[i]); fy.push(ytr[i]); }
          }
          const fm = m.fit(fx, fy);
          const vp = vx.map(x => fm.predict(x));
          const ym = vy.reduce((a, b) => a + b, 0) / vy.length;
          const st = vy.reduce((a, b) => a + (b - ym) ** 2, 0) || 1;
          const se = vy.reduce((a, b, idx) => a + (b - vp[idx]) ** 2, 0);
          sc.push(1 - se / st);
        }
        const cm = sc.reduce((a, b) => a + b, 0) / sc.length;
        const cs = Math.sqrt(sc.reduce((a, b) => a + (b - cm) ** 2, 0) / sc.length);
        cvStr = `${cm.toFixed(3)} ± ${cs.toFixed(3)}`;
      }

      metrics.push({
        Model: m.name,
        MAE: Number(mae.toFixed(2)),
        RMSE: Number(rmse.toFixed(2)),
        "R²": Number(r2.toFixed(4)),
        "CV (K-Fold)": cvStr
      });

      if (r2 > bestR2) {
        bestR2 = r2;
        bestName = m.name;
        bestModel = fitted;
        bestPreds = preds;
        bestImp = aggregateImportances(fitted.importances, enc.colSpecs);
      }
    }

    metrics.sort((a, b) => b["R²"] - a["R²"]);
    const sampleN = Math.min(400, yte.length);
    return {
      task_type: "regression",
      target_col: targetCol,
      best_model_name: bestName,
      best_model: bestModel,
      encoder: enc,
      metrics_table: metrics,
      y_test_sample: yte.slice(0, sampleN),
      y_pred_sample: bestPreds.slice(0, sampleN),
      feature_importances: bestImp,
      feature_meta: enc.meta,
      train_size: trainRows.length,
      test_size: testRows.length
    };
  }

  function kmeansRun(X, k, seed = 42) {
    const n = X.length, d = X[0].length;
    const rand = seededRandom(seed + k * 7);
    const centroids = [Float64Array.from(X[Math.floor(rand() * n)])];
    // K-Means++ init
    while (centroids.length < k) {
      const dists = new Float64Array(n);
      let sum = 0;
      for (let i = 0; i < n; i++) {
        let best = Infinity;
        for (const c of centroids) {
          let dd = 0;
          for (let j = 0; j < d; j++) dd += (X[i][j] - c[j]) ** 2;
          if (dd < best) best = dd;
        }
        dists[i] = best; sum += best;
      }
      let target = rand() * sum, pick = 0;
      for (let i = 0; i < n; i++) { target -= dists[i]; if (target <= 0) { pick = i; break; } }
      centroids.push(Float64Array.from(X[pick]));
    }

    const labels = new Int32Array(n);
    let inertia = 0;
    for (let it = 0; it < 25; it++) {
      let changed = false;
      inertia = 0;
      for (let i = 0; i < n; i++) {
        let bestK = 0, bestD = Infinity;
        for (let c = 0; c < k; c++) {
          let dd = 0;
          for (let j = 0; j < d; j++) dd += (X[i][j] - centroids[c][j]) ** 2;
          if (dd < bestD) { bestD = dd; bestK = c; }
        }
        if (labels[i] !== bestK) { labels[i] = bestK; changed = true; }
        inertia += bestD;
      }
      if (!changed) break;
      const sums = Array.from({ length: k }, () => new Float64Array(d));
      const cnts = new Int32Array(k);
      for (let i = 0; i < n; i++) {
        const c = labels[i]; cnts[c]++;
        for (let j = 0; j < d; j++) sums[c][j] += X[i][j];
      }
      for (let c = 0; c < k; c++) {
        if (cnts[c] > 0) for (let j = 0; j < d; j++) centroids[c][j] = sums[c][j] / cnts[c];
      }
    }

    // Silhouette score (sampled to max 350 points for speed)
    const step = Math.max(1, Math.floor(n / 350));
    const idxList = [];
    for (let i = 0; i < n; i += step) idxList.push(i);
    let silSum = 0;
    for (const i of idxList) {
      const ci = labels[i];
      const clusterSums = new Float64Array(k);
      const clusterCnts = new Int32Array(k);
      for (const j of idxList) {
        if (i === j) continue;
        let dd = 0;
        for (let f = 0; f < d; f++) dd += (X[i][f] - X[j][f]) ** 2;
        const dist = Math.sqrt(dd);
        clusterSums[labels[j]] += dist;
        clusterCnts[labels[j]]++;
      }
      const a = clusterCnts[ci] > 0 ? clusterSums[ci] / clusterCnts[ci] : 0;
      let b = Infinity;
      for (let c = 0; c < k; c++) {
        if (c === ci || clusterCnts[c] === 0) continue;
        const avg = clusterSums[c] / clusterCnts[c];
        if (avg < b) b = avg;
      }
      if (b === Infinity) b = 0;
      const s = Math.max(a, b) > 0 ? (b - a) / Math.max(a, b) : 0;
      silSum += s;
    }
    const silhouette = silSum / Math.max(1, idxList.length);

    // Davies-Bouldin
    const scatters = new Float64Array(k);
    const cnts = new Int32Array(k);
    for (let i = 0; i < n; i++) {
      const c = labels[i]; cnts[c]++;
      let dd = 0;
      for (let f = 0; f < d; f++) dd += (X[i][f] - centroids[c][f]) ** 2;
      scatters[c] += Math.sqrt(dd);
    }
    for (let c = 0; c < k; c++) scatters[c] = cnts[c] ? scatters[c] / cnts[c] : 0;
    let db = 0;
    for (let i = 0; i < k; i++) {
      let maxR = 0;
      for (let j = 0; j < k; j++) {
        if (i === j) continue;
        let dd = 0;
        for (let f = 0; f < d; f++) dd += (centroids[i][f] - centroids[j][f]) ** 2;
        const rij = (scatters[i] + scatters[j]) / Math.max(1e-9, Math.sqrt(dd));
        if (rij > maxR) maxR = rij;
      }
      db += maxR;
    }
    return { centroids, labels: Array.from(labels), inertia, silhouette, davies_bouldin: db / k };
  }

  function pca2D(X) {
    const n = X.length, d = X[0].length;
    const mean = new Float64Array(d);
    for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) mean[j] += X[i][j];
    for (let j = 0; j < d; j++) mean[j] /= n;
    const cov = Array.from({ length: d }, () => new Float64Array(d));
    for (let i = 0; i < n; i++) {
      for (let a = 0; a < d; a++) {
        const da = X[i][a] - mean[a];
        for (let b = a; b < d; b++) cov[a][b] += da * (X[i][b] - mean[b]);
      }
    }
    let trace = 0;
    for (let a = 0; a < d; a++) {
      for (let b = a; b < d; b++) { cov[a][b] /= n; cov[b][a] = cov[a][b]; }
      trace += cov[a][a];
    }

    function powerIter(M) {
      let v = new Float64Array(d).fill(1 / Math.sqrt(d));
      v[0] += 0.13;
      let eig = 0;
      for (let it = 0; it < 40; it++) {
        const nv = new Float64Array(d);
        for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) nv[a] += M[a][b] * v[b];
        let norm = Math.sqrt(nv.reduce((s, x) => s + x * x, 0)) || 1;
        eig = norm;
        for (let a = 0; a < d; a++) v[a] = nv[a] / norm;
      }
      return { vec: v, val: eig };
    }
    const p1 = powerIter(cov);
    const cov2 = cov.map((row, a) => row.map((val, b) => val - p1.val * p1.vec[a] * p1.vec[b]));
    const p2 = d > 1 ? powerIter(cov2) : { vec: new Float64Array(d), val: 0 };

    const coords = X.map(row => {
      let x = 0, y = 0;
      for (let j = 0; j < d; j++) {
        const c = row[j] - mean[j];
        x += c * p1.vec[j];
        y += c * p2.vec[j];
      }
      return [x, y];
    });
    return { coords, variance: [p1.val / (trace || 1), p2.val / (trace || 1)] };
  }

  function runClustering(df, featureCols, opts) {
    if (df.rows.length < 15) throw new Error("Kümeleme için en az 15 kayıt gerekir.");
    const enc = fitEncoder(df.rows, featureCols, opts.scaler || "standard");
    const X = enc.transformAll(df.rows);
    const kValues = [2, 3, 4, 5, 6, 7, 8].filter(k => k < df.rows.length);
    const inertias = [], silhouettes = [];
    const results = {};
    for (const kv of kValues) {
      const r = kmeansRun(X, kv);
      results[kv] = r;
      inertias.push(r.inertia);
      silhouettes.push(r.silhouette);
    }
    let chosenK = opts.clusterK;
    if (!chosenK || !results[chosenK]) {
      let bestSil = -2;
      chosenK = kValues[0];
      for (let i = 0; i < kValues.length; i++) {
        if (silhouettes[i] > bestSil) { bestSil = silhouettes[i]; chosenK = kValues[i]; }
      }
    }
    const chosen = results[chosenK];
    const pca = pca2D(X);

    // Cluster profile table
    const numFeats = enc.meta.filter(m => m.kind === "numeric").map(m => m.name);
    const profile = [];
    for (let c = 0; c < chosenK; c++) {
      const rowsC = df.rows.filter((_, idx) => chosen.labels[idx] === c);
      const item = { Küme: `Küme ${c}`, Kayıt: rowsC.length, "Oran (%)": Number(((100 * rowsC.length) / df.rows.length).toFixed(1)) };
      for (const nf of numFeats.slice(0, 5)) {
        const vals = rowsC.map(r => r[nf]).filter(v => typeof v === "number");
        item[`Ort. ${nf}`] = vals.length ? Number((vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(2)) : "—";
      }
      profile.push(item);
    }

    return {
      task_type: "clustering",
      chosen_k: chosenK,
      centroids: chosen.centroids,
      labels: chosen.labels,
      inertia: chosen.inertia,
      silhouette: chosen.silhouette,
      davies_bouldin: chosen.davies_bouldin,
      k_values: kValues,
      inertias,
      silhouettes,
      pca_coords: pca.coords,
      pca_variance: pca.variance,
      cluster_profile: profile,
      encoder: enc,
      feature_meta: enc.meta
    };
  }

  function predictSingle(mlResult, values) {
    const vec = mlResult.encoder.transformRow(values);
    if (mlResult.task_type === "classification") {
      const pPos = mlResult.best_model.predictProba(vec);
      const [negLbl, posLbl] = mlResult.class_labels;
      const label = pPos >= 0.5 ? posLbl : negLbl;
      return {
        task_type: "classification",
        label,
        probabilities: { [posLbl]: pPos * 100, [negLbl]: (1 - pPos) * 100 }
      };
    }
    if (mlResult.task_type === "regression") {
      return { task_type: "regression", value: mlResult.best_model.predict(vec) };
    }
    let bestC = 0, bestD = Infinity;
    for (let c = 0; c < mlResult.centroids.length; c++) {
      let dd = 0;
      for (let j = 0; j < vec.length; j++) dd += (vec[j] - mlResult.centroids[c][j]) ** 2;
      if (dd < bestD) { bestD = dd; bestC = c; }
    }
    return {
      task_type: "clustering",
      cluster_id: bestC,
      label: `Küme ${bestC}`,
      profile: mlResult.cluster_profile[bestC] || {}
    };
  }

  function buildHtmlReport({ datasetName, profile, preprocessReport, statSummary, mlResult, crispSteps, businessGoal }) {
    const esc = (s) => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
    const tbl = (arr) => {
      if (!arr || !arr.length) return "<p>Veri bulunmuyor.</p>";
      const cols = Object.keys(arr[0]);
      return `<table><thead><tr>${cols.map(c => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>` +
        arr.slice(0, 25).map(r => `<tr>${cols.map(c => `<td>${esc(r[c])}</td>`).join("")}</tr>`).join("") +
        "</tbody></table>";
    };
    const done = crispSteps.filter(s => s[1]).length;
    return `<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8"><title>VeriLab Studio — ${esc(datasetName)}</title>
<style>
body{margin:0;font-family:'Segoe UI',sans-serif;background:#e8edf3;color:#232d3f;line-height:1.5}
header{background:linear-gradient(135deg,#0f1626,#2b4c8c);color:#fff;padding:28px 36px;border-bottom:4px solid #e2b94b}
.wrap{max-width:1100px;margin:22px auto;padding:0 20px 40px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin-bottom:18px}
.kpi,.card{background:#f3f6f9;border:1px solid #cdd6e2;border-radius:12px;padding:18px;margin-bottom:16px}
.kpi{border-top:3px solid #3b6fd4;margin-bottom:0}.kpi b{font-size:24px;display:block;margin-top:4px}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:8px 10px;border-bottom:1px solid #cdd6e2;text-align:left}
th{background:#e3e8f0}
</style></head><body>
<header><div style="color:#e2b94b;font-size:11px;font-weight:800">TURKCELL GELECEĞİ YAZANLAR • CRISP-DM RAPORU</div>
<h1 style="margin:6px 0">VeriLab Studio — ${esc(datasetName)}</h1>
<p style="margin:0;opacity:.88">Oluşturma: ${new Date().toLocaleString("tr-TR")}</p></header>
<div class="wrap">
<div class="kpis">
  <div class="kpi">Satır Sayısı<b>${fmtInt(profile.rows)}</b></div>
  <div class="kpi">Sütun Sayısı<b>${profile.cols}</b></div>
  <div class="kpi">Eksik / Boşluk<b>${profile.missing_cells + profile.hidden_missing_cells}</b></div>
  <div class="kpi">Veri Kalitesi<b>${profile.quality_score}/100</b></div>
</div>
${businessGoal ? `<div class="card"><h2>1. İşi Anlama</h2><p>${esc(businessGoal)}</p></div>` : ""}
<div class="card"><h2>2. Veri Ön İşleme</h2>${preprocessReport ? `<ul>${preprocessReport.logs.map(l => `<li>${esc(l)}</li>`).join("")}</ul>` : "<p>Ham veri kullanıldı.</p>"}</div>
<div class="card"><h2>3. Betimsel İstatistikler</h2>${tbl(statSummary)}</div>
<div class="card"><h2>4. Makine Öğrenmesi</h2>${mlResult ? (mlResult.task_type === "clustering" ? `<p><b>K-Means (k=${mlResult.chosen_k}, Silhouette=${mlResult.silhouette.toFixed(3)})</b></p>${tbl(mlResult.cluster_profile)}` : `<p><b>En İyi Model: ${esc(mlResult.best_model_name)}</b></p>${tbl(mlResult.metrics_table)}`) : "<p>Henüz model eğitilmedi.</p>"}</div>
<div class="card"><h2>5. CRISP-DM İlerleme (${done}/${crispSteps.length})</h2><ul>${crispSteps.map(([t, ok]) => `<li><b>${ok ? "[OK]" : "[--]"}</b> ${esc(t)}</li>`).join("")}</ul></div>
</div></body></html>`;
  }

  global.VeriLabEngine = {
    BUILTIN_DATASETS,
    fmtInt,
    parseCSV,
    toCSV,
    splitColumns,
    detectIdColumns,
    effectiveMissingCounts,
    profileDataFrame,
    applyPreprocessing,
    descriptiveStats,
    correlationMatrix,
    normalityTest,
    twoGroupTest,
    anovaTest,
    chiSquareTest,
    correlationAnalysis,
    runClassification,
    runRegression,
    runClustering,
    predictSingle,
    buildHtmlReport
  };
})(window);
