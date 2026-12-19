"""Data profiling and preprocessing utilities (Pandas 3.x safe)."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class PreprocessConfig:
    coerce_numeric_strings: bool = True
    drop_duplicates: bool = True
    missing_strategy: str = "median_mode"  # "median_mode" | "mean_mode" | "drop_rows"
    outlier_strategy: str = "none"  # "none" | "iqr_clip" | "iqr_drop"
    scaler: str = "standard"  # "standard" | "minmax" | "none"


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    kind: str  # "Sayısal" | "Kategorik"
    missing_count: int
    missing_pct: float
    unique_count: int
    summary: str


@dataclass
class DataProfile:
    rows: int
    cols: int
    missing_cells: int
    missing_pct: float
    duplicate_rows: int
    numeric_cols: list[str]
    categorical_cols: list[str]
    memory_kb: float
    columns: list[ColumnProfile]
    hidden_missing_cells: int = 0


@dataclass
class PreprocessReport:
    rows_before: int
    rows_after: int
    missing_before: int
    missing_after: int
    duplicates_removed: int = 0
    coerced_columns: list[str] = field(default_factory=list)
    outliers_affected: int = 0
    rows_dropped_missing: int = 0
    values_imputed: int = 0
    logs: list[str] = field(default_factory=list)
    effective_missing_before: int = 0


def is_numeric_col(series: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series))


def count_whitespace_missing(df: pd.DataFrame) -> pd.Series:
    """Count non-null string/object cells that contain only whitespace per column."""
    counts: dict[str, int] = {}
    for col in df.columns:
        s = df[col]
        if (
            not is_numeric_col(s)
            and not pd.api.types.is_bool_dtype(s)
            and (pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s))
        ):
            mask = s.notna() & (s.astype(str).str.strip() == "")
            counts[col] = int(mask.sum())
        else:
            counts[col] = 0
    return pd.Series(counts, dtype="int64")


def effective_missing_series(df: pd.DataFrame) -> pd.Series:
    """Per-column count of NaN plus whitespace-only hidden missing cells."""
    return df.isna().sum() + count_whitespace_missing(df)


def split_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric_cols = [c for c in df.columns if is_numeric_col(df[c])]
    categorical_cols = [c for c in df.columns if c not in numeric_cols]
    return numeric_cols, categorical_cols


def profile_dataframe(df: pd.DataFrame) -> DataProfile:
    rows, cols = df.shape
    total_cells = max(1, rows * cols)
    missing_cells = int(df.isna().sum().sum())
    hidden_missing_cells = int(count_whitespace_missing(df).sum())
    duplicate_rows = int(df.duplicated().sum())
    numeric_cols, categorical_cols = split_columns(df)
    memory_kb = float(df.memory_usage(deep=True).sum()) / 1024.0

    col_profiles: list[ColumnProfile] = []
    for col in df.columns:
        s = df[col]
        miss = int(s.isna().sum())
        miss_pct = (miss / max(1, rows)) * 100.0
        uniq = int(s.nunique(dropna=True))
        if col in numeric_cols:
            non_null = s.dropna()
            if len(non_null) > 0:
                summary = (
                    f"Ort: {non_null.mean():.2f} | Med: {non_null.median():.2f} | "
                    f"Aralık: [{non_null.min():.2f}, {non_null.max():.2f}]"
                )
            else:
                summary = "Tüm değerler eksik"
            kind = "Sayısal"
        else:
            vc = s.dropna().astype(str).value_counts()
            if len(vc) > 0:
                top_val = vc.index[0]
                if len(top_val) > 22:
                    top_val = top_val[:19] + "..."
                summary = f"Mod: {top_val} ({vc.iloc[0]} kayıt)"
            else:
                summary = "Tüm değerler eksik"
            kind = "Kategorik"
        col_profiles.append(
            ColumnProfile(
                name=str(col),
                dtype=str(s.dtype),
                kind=kind,
                missing_count=miss,
                missing_pct=round(miss_pct, 2),
                unique_count=uniq,
                summary=summary,
            )
        )

    return DataProfile(
        rows=rows,
        cols=cols,
        missing_cells=missing_cells,
        missing_pct=round((missing_cells / total_cells) * 100.0, 2),
        duplicate_rows=duplicate_rows,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        memory_kb=round(memory_kb, 1),
        columns=col_profiles,
        hidden_missing_cells=hidden_missing_cells,
    )


def coerce_numeric_string_columns(
    df: pd.DataFrame,
    exclude_cols: set[str] | None = None,
    min_success_ratio: float = 0.85,
) -> tuple[pd.DataFrame, list[str]]:
    """Convert string/object columns that are mostly numeric (e.g., Telco TotalCharges)."""
    exclude = exclude_cols or set()
    out = df.copy()
    coerced: list[str] = []
    for col in out.columns:
        if col in exclude or is_numeric_col(out[col]) or pd.api.types.is_bool_dtype(out[col]):
            continue
        s = out[col]
        if not (pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s)):
            continue
        stripped = s.dropna().astype(str).str.strip()
        non_empty = stripped[stripped != ""]
        if len(non_empty) == 0:
            continue
        converted = pd.to_numeric(non_empty, errors="coerce")
        ratio = float(converted.notna().mean())
        if ratio >= min_success_ratio:
            full_clean = s.where(s.isna(), s.astype(str).str.strip().replace("", np.nan))
            out[col] = pd.to_numeric(full_clean, errors="coerce")
            coerced.append(str(col))
    return out, coerced


def apply_preprocessing(
    df: pd.DataFrame,
    config: PreprocessConfig,
    exclude_cols: set[str] | None = None,
) -> tuple[pd.DataFrame, PreprocessReport]:
    exclude = set(exclude_cols or set())
    out = df.copy()
    rows_before = len(out)
    missing_before = int(out.isna().sum().sum())
    effective_missing_before = int(effective_missing_series(out).sum())
    report = PreprocessReport(
        rows_before=rows_before,
        rows_after=rows_before,
        missing_before=missing_before,
        missing_after=missing_before,
        effective_missing_before=effective_missing_before,
    )

    # 1. Replace whitespace-only strings with NaN in string/object columns
    whitespace_fixed = 0
    for col in out.columns:
        if not is_numeric_col(out[col]) and not pd.api.types.is_bool_dtype(out[col]):
            if pd.api.types.is_string_dtype(out[col]) or pd.api.types.is_object_dtype(out[col]):
                s = out[col]
                mask = s.notna() & (s.astype(str).str.strip() == "")
                cnt = int(mask.sum())
                if cnt > 0:
                    out.loc[mask, col] = np.nan
                    whitespace_fixed += cnt
    if whitespace_fixed > 0:
        report.logs.append(f"Boşluk karakterinden oluşan {whitespace_fixed} hücre eksik (NaN) olarak işaretlendi.")

    # 2. Numeric string coercion (e.g., TotalCharges)
    if config.coerce_numeric_strings:
        out, coerced = coerce_numeric_string_columns(out, exclude_cols=exclude)
        report.coerced_columns = coerced
        if coerced:
            report.logs.append(f"Sayısal tipe dönüştürülen sütunlar: {', '.join(coerced)}")
        else:
            report.logs.append("Sayısal tipe dönüştürülmesi gereken metin sütunu bulunmadı.")

    # 3. Duplicate rows
    if config.drop_duplicates:
        before = len(out)
        out = out.drop_duplicates().reset_index(drop=True)
        removed = before - len(out)
        report.duplicates_removed = removed
        report.logs.append(
            f"{removed} tekrarlanan (duplike) satır kaldırıldı."
            if removed > 0
            else "Tekrarlanan satır bulunmadı."
        )

    # 4. Outlier handling (IQR 1.5x)
    numeric_cols = [c for c in out.columns if is_numeric_col(out[c]) and c not in exclude]
    if config.outlier_strategy == "iqr_clip" and numeric_cols:
        affected = 0
        for col in numeric_cols:
            s = out[col].dropna()
            if s.nunique() <= 2 or len(s) < 10:
                continue
            q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
            iqr = q3 - q1
            if iqr <= 0:
                continue
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            mask = out[col].notna() & ((out[col] < low) | (out[col] > high))
            cnt = int(mask.sum())
            if cnt > 0:
                out[col] = out[col].clip(lower=low, upper=high)
                affected += cnt
        report.outliers_affected = affected
        report.logs.append(f"IQR yöntemiyle {affected} aykırı hücre sınır değerlere baskılandı (clip).")
    elif config.outlier_strategy == "iqr_drop" and numeric_cols:
        mask_drop = pd.Series(False, index=out.index)
        for col in numeric_cols:
            s = out[col].dropna()
            if s.nunique() <= 2 or len(s) < 10:
                continue
            q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
            iqr = q3 - q1
            if iqr <= 0:
                continue
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            mask_drop |= out[col].notna() & ((out[col] < low) | (out[col] > high))
        cnt = int(mask_drop.sum())
        if cnt > 0 and cnt < len(out):
            out = out.loc[~mask_drop].reset_index(drop=True)
            report.outliers_affected = cnt
            report.logs.append(f"IQR yöntemiyle {cnt} aykırı satır veri setinden çıkarıldı.")
        else:
            report.logs.append("IQR yöntemiyle çıkarılacak aykırı satır bulunmadı.")
    else:
        report.logs.append("Aykırı değerlere dokunulmadı.")

    # 5. Missing value handling
    if config.missing_strategy == "drop_rows":
        before = len(out)
        out = out.dropna().reset_index(drop=True)
        dropped = before - len(out)
        report.rows_dropped_missing = dropped
        report.logs.append(f"Eksik değer içeren {dropped} satır silindi.")
    elif config.missing_strategy in ("median_mode", "mean_mode"):
        imputed = 0
        use_median = config.missing_strategy == "median_mode"
        for col in out.columns:
            miss = int(out[col].isna().sum())
            if miss == 0:
                continue
            if is_numeric_col(out[col]):
                fill_val = out[col].median() if use_median else out[col].mean()
                if pd.notna(fill_val):
                    out[col] = out[col].fillna(float(fill_val))
                    imputed += miss
            else:
                modes = out[col].mode(dropna=True)
                if len(modes) > 0:
                    out[col] = out[col].fillna(modes.iloc[0])
                    imputed += miss
        report.values_imputed = imputed
        strat_label = "medyan/mod" if use_median else "ortalama/mod"
        report.logs.append(
            f"Eksik {imputed} hücre {strat_label} yöntemiyle dolduruldu."
            if imputed > 0
            else "Doldurulacak eksik hücre bulunmadı."
        )

    if config.scaler != "none":
        scaler_name = "StandardScaler (Z-skoru)" if config.scaler == "standard" else "MinMaxScaler [0, 1]"
        report.logs.append(f"Seçilen ölçekleyici ({scaler_name}) ML aşamasında veri sızıntısını önlemek için eğitim setine uygulanacaktır.")

    report.rows_after = len(out)
    report.missing_after = int(out.isna().sum().sum())
    return out, report
