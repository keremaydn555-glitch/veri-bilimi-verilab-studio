"""Descriptive statistics and hypothesis testing engine using SciPy."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import stats

from src.preprocessing import is_numeric_col


@dataclass
class StatTestResult:
    test_name: str
    statistic_label: str
    statistic: float
    p_value: float
    significant: bool
    secondary_info: str
    interpretation: str
    details: dict[str, object]


def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        if not is_numeric_col(df[col]):
            continue
        s = df[col].dropna().astype(float)
        if len(s) == 0:
            continue
        q1, med, q3 = float(s.quantile(0.25)), float(s.median()), float(s.quantile(0.75))
        iqr = q3 - q1
        outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
        rows.append(
            {
                "Sütun": str(col),
                "Adet": int(len(s)),
                "Ortalama": round(float(s.mean()), 3),
                "Medyan": round(med, 3),
                "Std. Sapma": round(float(s.std(ddof=1)) if len(s) > 1 else 0.0, 3),
                "Min": round(float(s.min()), 3),
                "Q1": round(q1, 3),
                "Q3": round(q3, 3),
                "Max": round(float(s.max()), 3),
                "Çarpıklık": round(float(stats.skew(s)) if len(s) > 2 else 0.0, 3),
                "Basıklık": round(float(stats.kurtosis(s)) if len(s) > 3 else 0.0, 3),
                "Aykırı (IQR)": outliers,
            }
        )
    return pd.DataFrame(rows)


def normality_test(series: pd.Series, col_name: str = "Değişken") -> StatTestResult:
    s = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    if len(s) < 8:
        raise ValueError("Normallik testi için en az 8 geçerli sayısal gözlem gerekir.")
    sampled = False
    sample = s
    if len(s) > 5000:
        sample = s.sample(n=5000, random_state=42)
        sampled = True
    sh_stat, sh_p = stats.shapiro(sample)
    da_stat, da_p = stats.normaltest(s)
    sig = bool(sh_p < 0.05)
    note = " (n > 5000 olduğu için Shapiro 5000 örnekle hesaplandı)" if sampled else ""
    if sig:
        interp = (
            f"p = {sh_p:.4g} < 0.05 olduğu için H₀ (normal dağılım) reddedilir. "
            f"'{col_name}' dağılımı normalden istatistiksel olarak anlamlı biçimde sapmaktadır; "
            f"parametrik olmayan testler (Mann-Whitney U, Spearman) tercih edilebilir.{note}"
        )
    else:
        interp = (
            f"p = {sh_p:.4g} ≥ 0.05 olduğu için H₀ reddedilemez. "
            f"'{col_name}' dağılımı normal dağılımla uyumlu görünmektedir.{note}"
        )
    return StatTestResult(
        test_name="Shapiro-Wilk & D'Agostino Normallik Testi",
        statistic_label="W (Shapiro)",
        statistic=round(float(sh_stat), 4),
        p_value=float(sh_p),
        significant=sig,
        secondary_info=f"D'Agostino K² = {float(da_stat):.3f} (p = {float(da_p):.4g})",
        interpretation=interp,
        details={"dagostino_stat": float(da_stat), "dagostino_p": float(da_p), "n": int(len(s))},
    )


def two_group_test(df: pd.DataFrame, numeric_col: str, group_col: str) -> StatTestResult:
    sub = df[[numeric_col, group_col]].dropna().copy()
    sub[numeric_col] = pd.to_numeric(sub[numeric_col], errors="coerce")
    sub = sub.dropna()
    top_groups = sub[group_col].astype(str).value_counts().index.tolist()[:2]
    if len(top_groups) < 2:
        raise ValueError(f"'{group_col}' sütununda karşılaştırma için en az 2 grup bulunmalıdır.")
    g1_label, g2_label = top_groups[0], top_groups[1]
    g1 = sub.loc[sub[group_col].astype(str) == g1_label, numeric_col].astype(float)
    g2 = sub.loc[sub[group_col].astype(str) == g2_label, numeric_col].astype(float)
    if len(g1) < 2 or len(g2) < 2:
        raise ValueError("Her iki grupta da en az 2 gözlem bulunmalıdır.")

    t_stat, t_p = stats.ttest_ind(g1, g2, equal_var=False)
    u_stat, u_p = stats.mannwhitneyu(g1, g2, alternative="two-sided")
    sig = bool(t_p < 0.05)
    summary = (
        f"{g1_label}: ort={g1.mean():.2f}, med={g1.median():.2f} (n={len(g1)})  |  "
        f"{g2_label}: ort={g2.mean():.2f}, med={g2.median():.2f} (n={len(g2)})  |  "
        f"Mann-Whitney U={u_stat:.1f} (p={u_p:.4g})"
    )
    if sig:
        interp = (
            f"Welch t-testi p = {t_p:.4g} < 0.05 olduğundan H₀ reddedilir. "
            f"'{g1_label}' ve '{g2_label}' gruplarının '{numeric_col}' ortalamaları arasında "
            f"istatistiksel olarak anlamlı bir fark vardır."
        )
    else:
        interp = (
            f"Welch t-testi p = {t_p:.4g} ≥ 0.05 olduğundan H₀ reddedilemez. "
            f"İki grubun '{numeric_col}' ortalamaları arasındaki fark rastlantısal dalgalanmayla uyumludur."
        )
    return StatTestResult(
        test_name="Bağımsız İki Örneklem Welch t-Testi & Mann-Whitney U",
        statistic_label="t",
        statistic=round(float(t_stat), 4),
        p_value=float(t_p),
        significant=sig,
        secondary_info=summary,
        interpretation=interp,
        details={"groups": [g1_label, g2_label], "u_stat": float(u_stat), "u_p": float(u_p)},
    )


def anova_test(df: pd.DataFrame, numeric_col: str, group_col: str) -> StatTestResult:
    sub = df[[numeric_col, group_col]].dropna().copy()
    sub[numeric_col] = pd.to_numeric(sub[numeric_col], errors="coerce")
    sub = sub.dropna()
    grouped = []
    group_labels = []
    for label, grp in sub.groupby(sub[group_col].astype(str)):
        vals = grp[numeric_col].astype(float)
        if len(vals) >= 2:
            grouped.append(vals.to_numpy())
            group_labels.append((label, float(vals.mean()), int(len(vals))))
    if len(grouped) < 2:
        raise ValueError("ANOVA için en az 2 gözlemli minimum 2 grup gerekir.")
    f_stat, p_val = stats.f_oneway(*grouped)
    sig = bool(p_val < 0.05)
    means_str = " | ".join(f"{lbl}: {avg:.2f} (n={cnt})" for lbl, avg, cnt in group_labels[:6])
    if sig:
        interp = (
            f"F = {f_stat:.3f}, p = {p_val:.4g} < 0.05. En az bir '{group_col}' grubunun "
            f"'{numeric_col}' ortalaması diğerlerinden istatistiksel olarak anlamlı biçimde farklıdır."
        )
    else:
        interp = (
            f"F = {f_stat:.3f}, p = {p_val:.4g} ≥ 0.05. Grupların '{numeric_col}' ortalamaları "
            f"arasında anlamlı bir farklılık saptanmamıştır."
        )
    return StatTestResult(
        test_name="Tek Yönlü Varyans Analizi (One-Way ANOVA)",
        statistic_label="F",
        statistic=round(float(f_stat), 4),
        p_value=float(p_val),
        significant=sig,
        secondary_info=means_str,
        interpretation=interp,
        details={"group_count": len(grouped)},
    )


def chi_square_test(df: pd.DataFrame, col_a: str, col_b: str) -> StatTestResult:
    sub = df[[col_a, col_b]].dropna().astype(str)
    if len(sub) < 5:
        raise ValueError("Ki-Kare testi için yeterli gözlem bulunamadı.")
    ct = pd.crosstab(sub[col_a], sub[col_b])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        raise ValueError("Ki-Kare testi için her iki değişkende de en az 2 kategori olmalıdır.")
    chi2, p_val, dof, _ = stats.chi2_contingency(ct)
    n = float(ct.to_numpy().sum())
    min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
    cramers_v = float(np.sqrt(chi2 / (n * min_dim))) if min_dim > 0 and n > 0 else 0.0
    sig = bool(p_val < 0.05)
    strength = "zayıf" if cramers_v < 0.1 else ("orta" if cramers_v < 0.3 else "güçlü")
    if sig:
        interp = (
            f"p = {p_val:.4g} < 0.05 olduğundan H₀ (bağımsızlık) reddedilir. "
            f"'{col_a}' ve '{col_b}' arasında anlamlı bir ilişki vardır "
            f"(Cramér's V = {cramers_v:.3f}, {strength} etki)."
        )
    else:
        interp = (
            f"p = {p_val:.4g} ≥ 0.05 olduğundan H₀ reddedilemez. "
            f"'{col_a}' ve '{col_b}' değişkenleri birbirinden bağımsız görünmektedir."
        )
    return StatTestResult(
        test_name="Ki-Kare Bağımsızlık Testi",
        statistic_label="χ²",
        statistic=round(float(chi2), 4),
        p_value=float(p_val),
        significant=sig,
        secondary_info=f"Serbestlik Derecesi (sd) = {int(dof)} | Cramér's V = {cramers_v:.3f} | Gözlem = {int(n)}",
        interpretation=interp,
        details={"dof": int(dof), "cramers_v": cramers_v},
    )


def correlation_analysis(df: pd.DataFrame, col_x: str, col_y: str) -> StatTestResult:
    sub = df[[col_x, col_y]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) < 5:
        raise ValueError("Korelasyon testi için en az 5 eşleşmiş sayısal gözlem gerekir.")
    pr, pp = stats.pearsonr(sub[col_x], sub[col_y])
    sr, sp = stats.spearmanr(sub[col_x], sub[col_y])
    sig = bool(pp < 0.05)
    abs_r = abs(float(pr))
    direction = "pozitif" if pr >= 0 else "negatif"
    strength = "çok zayıf" if abs_r < 0.2 else ("zayıf" if abs_r < 0.4 else ("orta" if abs_r < 0.7 else "güçlü"))
    if sig:
        interp = (
            f"'{col_x}' ile '{col_y}' arasında {strength} ve {direction} yönlü anlamlı doğrusal ilişki vardır "
            f"(Pearson r = {pr:.3f}, p = {pp:.4g})."
        )
    else:
        interp = (
            f"'{col_x}' ile '{col_y}' arasında istatistiksel olarak anlamlı bir doğrusal ilişki saptanmamıştır "
            f"(Pearson r = {pr:.3f}, p = {pp:.4g})."
        )
    return StatTestResult(
        test_name="Pearson & Spearman Korelasyon Analizi",
        statistic_label="Pearson r",
        statistic=round(float(pr), 4),
        p_value=float(pp),
        significant=sig,
        secondary_info=f"Spearman ρ = {float(sr):.3f} (p = {float(sp):.4g}) | n = {len(sub)}",
        interpretation=interp,
        details={"spearman_r": float(sr), "spearman_p": float(sp), "n": int(len(sub))},
    )


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] < 2:
        return pd.DataFrame()
    return num_df.corr(numeric_only=True)
