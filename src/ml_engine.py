"""Machine Learning benchmark engine (Classification, Regression, Clustering)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.cluster import KMeans

from src.preprocessing import is_numeric_col


@dataclass
class FeatureMeta:
    name: str
    kind: str  # "numeric" | "categorical"
    default_value: object
    min_val: float | None = None
    max_val: float | None = None
    categories: list[str] = field(default_factory=list)


@dataclass
class MLResult:
    task_type: str  # "classification" | "regression"
    target_col: str
    feature_cols: list[str]
    best_model_name: str
    best_pipeline: Pipeline
    metrics_table: pd.DataFrame
    feature_importances: list[tuple[str, float]]
    feature_meta: list[FeatureMeta]
    # Classification specifics
    class_labels: list[str] = field(default_factory=list)
    label_encoder: LabelEncoder | None = None
    confusion: np.ndarray | None = None
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = field(default_factory=dict)
    # Regression specifics
    y_test_sample: np.ndarray | None = None
    y_pred_sample: np.ndarray | None = None
    train_size: int = 0
    test_size: int = 0


@dataclass
class ClusteringResult:
    task_type: str  # "clustering"
    feature_cols: list[str]
    chosen_k: int
    silhouette: float
    davies_bouldin: float
    inertia: float
    k_values: list[int]
    inertias: list[float]
    silhouettes: list[float]
    pca_coords: np.ndarray
    labels: np.ndarray
    pca_variance: tuple[float, float]
    cluster_profile: pd.DataFrame
    pipeline: Pipeline
    feature_meta: list[FeatureMeta]


def _extract_feature_meta(X: pd.DataFrame) -> tuple[list[FeatureMeta], list[str], list[str]]:
    numeric_cols = [c for c in X.columns if is_numeric_col(X[c])]
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    meta: list[FeatureMeta] = []
    for col in X.columns:
        if col in numeric_cols:
            s = pd.to_numeric(X[col], errors="coerce").dropna()
            med = float(s.median()) if len(s) > 0 else 0.0
            mn = float(s.min()) if len(s) > 0 else 0.0
            mx = float(s.max()) if len(s) > 0 else 1.0
            meta.append(
                FeatureMeta(
                    name=str(col),
                    kind="numeric",
                    default_value=round(med, 3),
                    min_val=mn,
                    max_val=mx,
                )
            )
        else:
            s = X[col].dropna().astype(str)
            cats = sorted(s.unique().tolist())[:100]
            mode = str(s.mode().iloc[0]) if len(s) > 0 else (cats[0] if cats else "")
            meta.append(
                FeatureMeta(
                    name=str(col),
                    kind="categorical",
                    default_value=mode,
                    categories=cats,
                )
            )
    return meta, numeric_cols, categorical_cols


def build_preprocessor(
    X: pd.DataFrame, scaler: str = "standard"
) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric_cols = [c for c in X.columns if is_numeric_col(X[c])]
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scaler == "standard":
        num_steps.append(("scaler", StandardScaler()))
    elif scaler == "minmax":
        num_steps.append(("scaler", MinMaxScaler()))

    transformers: list[tuple[str, object, list[str]]] = []
    if numeric_cols:
        transformers.append(("num", Pipeline(num_steps), numeric_cols))
    if categorical_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))
    if not transformers:
        raise ValueError("Model eğitimi için en az bir özellik sütunu seçilmelidir.")
    return ColumnTransformer(transformers=transformers, remainder="drop"), numeric_cols, categorical_cols


def _clean_feature_names(raw_names: list[str]) -> list[str]:
    cleaned = []
    for name in raw_names:
        if name.startswith("num__"):
            cleaned.append(name[5:])
        elif name.startswith("cat__"):
            cleaned.append(name[5:])
        else:
            cleaned.append(name)
    return cleaned


def _extract_importances(pipeline: Pipeline, top_n: int = 12) -> list[tuple[str, float]]:
    pre = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    try:
        names = _clean_feature_names(list(pre.get_feature_names_out()))
    except Exception:
        return []
    values = None
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        values = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
    if values is None or len(values) != len(names):
        return []
    total = float(values.sum())
    if total > 0:
        values = (values / total) * 100.0
    pairs = sorted(zip(names, values.tolist()), key=lambda p: p[1], reverse=True)
    return [(n, round(v, 2)) for n, v in pairs[:top_n]]


def run_classification(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    test_size: float = 0.2,
    scaler: str = "standard",
    random_state: int = 42,
    n_estimators: int = 80,
    max_depth: int = 12,
    cv_folds: int = 5,
) -> MLResult:
    if target_col not in df.columns:
        raise ValueError(f"Hedef sütun bulunamadı: {target_col}")
    valid_features = [c for c in feature_cols if c in df.columns and c != target_col]
    if not valid_features:
        raise ValueError("En az bir geçerli özellik sütunu seçilmelidir.")

    work = df[valid_features + [target_col]].dropna(subset=[target_col]).copy()
    if len(work) < 30:
        raise ValueError("Sınıflandırma için en az 30 geçerli satır gerekir.")
    y_raw = work[target_col].astype(str)
    vc = y_raw.value_counts()
    if len(vc) < 2:
        raise ValueError("Hedef sütunda en az 2 farklı sınıf bulunmalıdır.")
    if vc.min() < 2:
        keep = vc[vc >= 2].index
        work = work[y_raw.isin(keep)].copy()
        y_raw = work[target_col].astype(str)
        if y_raw.nunique() < 2:
            raise ValueError("Sınıflandırma için her sınıfta en az 2 kayıt bulunmalıdır.")

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    X = work[valid_features].copy()
    class_labels = [str(c) for c in le.classes_]
    is_binary = len(class_labels) == 2

    feature_meta, _, _ = _extract_feature_meta(X)
    stratify = y if pd.Series(y).value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    gb_depth = min(int(max_depth), 6)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=int(n_estimators),
            max_depth=int(max_depth),
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=int(n_estimators),
            max_depth=gb_depth,
            random_state=random_state,
        ),
    }

    avg = "binary" if is_binary else "weighted"
    cv_col_name = f"CV ({cv_folds}-Fold)"
    use_cv = cv_folds >= 2
    if use_cv:
        if len(X_train) > 4000:
            X_cv, _, y_cv, _ = train_test_split(
                X_train, y_train, train_size=4000, random_state=random_state, stratify=y_train if pd.Series(y_train).value_counts().min() >= 2 else None
            )
        else:
            X_cv, y_cv = X_train, y_train
        min_cls = int(pd.Series(y_cv).value_counts().min())
        actual_folds = min(int(cv_folds), min_cls)
        if actual_folds < 2:
            use_cv = False
        else:
            cv_col_name = f"CV ({actual_folds}-Fold)"
            cv_splitter = StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=random_state)
            cv_scoring = "roc_auc" if is_binary else "f1_weighted"

    rows = []
    fitted: dict[str, Pipeline] = {}
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    best_name = ""
    best_score = -1.0

    for name, est in models.items():
        pre, _, _ = build_preprocessor(X_train, scaler=scaler)
        pipe = Pipeline([("preprocessor", pre), ("model", est)])
        cv_text = "—"
        if use_cv:
            try:
                cv_scores = cross_val_score(pipe, X_cv, y_cv, cv=cv_splitter, scoring=cv_scoring, n_jobs=-1)
                cv_text = f"{float(np.mean(cv_scores)):.3f} ± {float(np.std(cv_scores)):.3f}"
            except Exception:
                cv_text = "—"
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        acc = float(accuracy_score(y_test, pred))
        prec = float(precision_score(y_test, pred, average=avg, zero_division=0))
        rec = float(recall_score(y_test, pred, average=avg, zero_division=0))
        f1 = float(f1_score(y_test, pred, average=avg, zero_division=0))

        auc_val = np.nan
        if hasattr(pipe, "predict_proba"):
            proba = pipe.predict_proba(X_test)
            try:
                if is_binary:
                    pos_proba = proba[:, 1]
                    auc_val = float(roc_auc_score(y_test, pos_proba))
                    fpr, tpr, _ = roc_curve(y_test, pos_proba)
                    roc_curves[name] = (fpr, tpr, auc_val)
                else:
                    auc_val = float(roc_auc_score(y_test, proba, multi_class="ovr", average="weighted"))
            except ValueError:
                auc_val = np.nan

        row_dict: dict[str, object] = {
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1": round(f1, 4),
            "ROC-AUC": round(auc_val, 4) if pd.notna(auc_val) else np.nan,
        }
        if use_cv:
            row_dict[cv_col_name] = cv_text
        rows.append(row_dict)
        fitted[name] = pipe
        select_metric = auc_val if (is_binary and pd.notna(auc_val)) else f1
        if select_metric > best_score:
            best_score = select_metric
            best_name = name

    metrics_df = pd.DataFrame(rows).sort_values(
        by="ROC-AUC" if is_binary else "F1", ascending=False
    ).reset_index(drop=True)
    best_pipe = fitted[best_name]
    best_pred = best_pipe.predict(X_test)
    cm = confusion_matrix(y_test, best_pred)
    importances = _extract_importances(best_pipe)

    return MLResult(
        task_type="classification",
        target_col=target_col,
        feature_cols=valid_features,
        best_model_name=best_name,
        best_pipeline=best_pipe,
        metrics_table=metrics_df,
        feature_importances=importances,
        feature_meta=feature_meta,
        class_labels=class_labels,
        label_encoder=le,
        confusion=cm,
        roc_curves=roc_curves,
        train_size=len(X_train),
        test_size=len(X_test),
    )


def run_regression(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    test_size: float = 0.2,
    scaler: str = "standard",
    random_state: int = 42,
    n_estimators: int = 80,
    max_depth: int = 12,
    cv_folds: int = 5,
) -> MLResult:
    if target_col not in df.columns:
        raise ValueError(f"Hedef sütun bulunamadı: {target_col}")
    valid_features = [c for c in feature_cols if c in df.columns and c != target_col]
    if not valid_features:
        raise ValueError("En az bir geçerli özellik sütunu seçilmelidir.")

    work = df[valid_features + [target_col]].copy()
    work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
    work = work.dropna(subset=[target_col])
    if len(work) < 30:
        raise ValueError("Regresyon için en az 30 geçerli satır gerekir.")

    X = work[valid_features].copy()
    y = work[target_col].to_numpy(dtype=float)
    feature_meta, _, _ = _extract_feature_meta(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    gb_depth = min(int(max_depth), 6)
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=int(n_estimators),
            max_depth=int(max_depth),
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=int(n_estimators),
            max_depth=gb_depth,
            random_state=random_state,
        ),
    }

    use_cv = cv_folds >= 2 and len(X_train) >= max(4, cv_folds)
    cv_col_name = f"CV ({cv_folds}-Fold)"
    if use_cv:
        if len(X_train) > 4000:
            X_cv, _, y_cv, _ = train_test_split(X_train, y_train, train_size=4000, random_state=random_state)
        else:
            X_cv, y_cv = X_train, y_train
        cv_splitter = KFold(n_splits=int(cv_folds), shuffle=True, random_state=random_state)

    rows = []
    fitted: dict[str, Pipeline] = {}
    preds: dict[str, np.ndarray] = {}
    best_name = ""
    best_r2 = -np.inf

    for name, est in models.items():
        pre, _, _ = build_preprocessor(X_train, scaler=scaler)
        pipe = Pipeline([("preprocessor", pre), ("model", est)])
        cv_text = "—"
        if use_cv:
            try:
                cv_scores = cross_val_score(pipe, X_cv, y_cv, cv=cv_splitter, scoring="r2", n_jobs=-1)
                cv_text = f"{float(np.mean(cv_scores)):.3f} ± {float(np.std(cv_scores)):.3f}"
            except Exception:
                cv_text = "—"
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        mae = float(mean_absolute_error(y_test, pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        r2 = float(r2_score(y_test, pred))
        row_dict: dict[str, object] = {
            "Model": name,
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2),
            "R2": round(r2, 4),
        }
        if use_cv:
            row_dict[cv_col_name] = cv_text
        rows.append(row_dict)
        fitted[name] = pipe
        preds[name] = pred
        if r2 > best_r2:
            best_r2 = r2
            best_name = name

    metrics_df = pd.DataFrame(rows).sort_values(by="R2", ascending=False).reset_index(drop=True)
    best_pipe = fitted[best_name]
    best_pred = preds[best_name]
    importances = _extract_importances(best_pipe)

    rng = np.random.default_rng(random_state)
    if len(y_test) > 1500:
        idx = rng.choice(len(y_test), size=1500, replace=False)
        y_true_s, y_pred_s = y_test[idx], best_pred[idx]
    else:
        y_true_s, y_pred_s = y_test, best_pred

    return MLResult(
        task_type="regression",
        target_col=target_col,
        feature_cols=valid_features,
        best_model_name=best_name,
        best_pipeline=best_pipe,
        metrics_table=metrics_df,
        feature_importances=importances,
        feature_meta=feature_meta,
        y_test_sample=y_true_s,
        y_pred_sample=y_pred_s,
        train_size=len(X_train),
        test_size=len(X_test),
    )


def run_clustering(
    df: pd.DataFrame,
    feature_cols: list[str],
    k: int | None = None,
    k_range: tuple[int, int] = (2, 8),
    scaler: str = "standard",
    random_state: int = 42,
) -> ClusteringResult:
    valid_features = [c for c in feature_cols if c in df.columns]
    if len(valid_features) < 2:
        raise ValueError("Kümeleme için en az 2 özellik sütunu seçilmelidir.")

    X = df[valid_features].copy()
    if len(X) < 10:
        raise ValueError("Kümeleme için en az 10 satır gerekir.")
    feature_meta, numeric_cols, _ = _extract_feature_meta(X)
    if not numeric_cols:
        raise ValueError("Kümeleme için en az 1 sayısal özellik sütunu seçilmelidir.")

    pre, _, _ = build_preprocessor(X, scaler=scaler if scaler != "none" else "standard")
    X_proc = pre.fit_transform(X)

    k_min = max(2, k_range[0])
    k_max = min(k_range[1], len(X) - 1)
    k_values = list(range(k_min, k_max + 1))

    rng = np.random.default_rng(random_state)
    sample_idx = (
        rng.choice(len(X_proc), size=2000, replace=False) if len(X_proc) > 2000 else np.arange(len(X_proc))
    )

    inertias: list[float] = []
    silhouettes: list[float] = []
    for kv in k_values:
        km = KMeans(n_clusters=kv, random_state=random_state, n_init=10)
        lbls = km.fit_predict(X_proc)
        inertias.append(float(km.inertia_))
        sil = float(silhouette_score(X_proc[sample_idx], lbls[sample_idx]))
        silhouettes.append(round(sil, 4))

    if k is None:
        best_idx = int(np.argmax(silhouettes))
        chosen_k = k_values[best_idx]
    else:
        chosen_k = max(2, min(int(k), len(X) - 1))

    final_km = KMeans(n_clusters=chosen_k, random_state=random_state, n_init=10)
    full_pipe = Pipeline([("preprocessor", pre), ("model", final_km)])
    labels = full_pipe.fit_predict(X)
    sil_final = float(silhouette_score(X_proc[sample_idx], labels[sample_idx]))
    db_final = float(davies_bouldin_score(X_proc[sample_idx], labels[sample_idx]))

    n_comp = min(2, X_proc.shape[1])
    pca = PCA(n_components=n_comp, random_state=random_state)
    coords = pca.fit_transform(X_proc)
    if coords.shape[1] == 1:
        coords = np.hstack([coords, np.zeros((coords.shape[0], 1))])
        var_ratio = (round(float(pca.explained_variance_ratio_[0]) * 100.0, 1), 0.0)
    else:
        var_ratio = (
            round(float(pca.explained_variance_ratio_[0]) * 100.0, 1),
            round(float(pca.explained_variance_ratio_[1]) * 100.0, 1),
        )

    # Subsample PCA display points for speed/clarity on huge datasets
    if len(coords) > 2500:
        plot_idx = rng.choice(len(coords), size=2500, replace=False)
        pca_coords_out = coords[plot_idx]
        labels_out = labels[plot_idx]
    else:
        pca_coords_out = coords
        labels_out = labels

    prof_df = X[numeric_cols].copy()
    prof_df["_cluster"] = labels
    total = len(prof_df)
    summary_rows = []
    for cid in sorted(np.unique(labels)):
        sub = prof_df[prof_df["_cluster"] == cid]
        row: dict[str, object] = {
            "Küme": f"Küme {int(cid)}",
            "Kayıt Sayısı": int(len(sub)),
            "Oran (%)": round(len(sub) / total * 100.0, 1),
        }
        for col in numeric_cols:
            row[f"Ort. {col}"] = round(float(pd.to_numeric(sub[col], errors="coerce").mean()), 2)
        summary_rows.append(row)

    return ClusteringResult(
        task_type="clustering",
        feature_cols=valid_features,
        chosen_k=chosen_k,
        silhouette=round(sil_final, 4),
        davies_bouldin=round(db_final, 4),
        inertia=round(float(final_km.inertia_), 2),
        k_values=k_values,
        inertias=inertias,
        silhouettes=silhouettes,
        pca_coords=pca_coords_out,
        labels=labels_out,
        pca_variance=var_ratio,
        cluster_profile=pd.DataFrame(summary_rows),
        pipeline=full_pipe,
        feature_meta=feature_meta,
    )


def predict_single(result: MLResult | ClusteringResult, input_dict: dict[str, object]) -> dict[str, object]:
    row = pd.DataFrame([input_dict])[result.feature_cols]
    for fm in result.feature_meta:
        if fm.kind == "numeric":
            row[fm.name] = pd.to_numeric(row[fm.name], errors="coerce")
        else:
            row[fm.name] = row[fm.name].astype(str)

    if isinstance(result, ClusteringResult):
        cid = int(result.pipeline.predict(row)[0])
        profile_row = result.cluster_profile[result.cluster_profile["Küme"] == f"Küme {cid}"]
        info = profile_row.iloc[0].to_dict() if not profile_row.empty else {}
        return {"task_type": "clustering", "cluster": cid, "label": f"Küme {cid}", "profile": info}

    if result.task_type == "classification":
        idx = int(result.best_pipeline.predict(row)[0])
        label = result.class_labels[idx] if result.class_labels else str(idx)
        probs: dict[str, float] = {}
        if hasattr(result.best_pipeline, "predict_proba"):
            arr = result.best_pipeline.predict_proba(row)[0]
            for cl, p in zip(result.class_labels, arr):
                probs[cl] = round(float(p) * 100.0, 2)
        return {"task_type": "classification", "label": label, "probabilities": probs}

    val = float(result.best_pipeline.predict(row)[0])
    return {"task_type": "regression", "value": round(val, 2)}


def export_model_bundle(result: MLResult | ClusteringResult, path: str | Path) -> Path:
    """Persist trained pipeline + metadata so it can be reloaded for live predictions."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(result, ClusteringResult):
        bundle = {
            "task_type": "clustering",
            "pipeline": result.pipeline,
            "feature_cols": result.feature_cols,
            "target_col": None,
            "class_labels": [],
            "best_model_name": f"K-Means (k={result.chosen_k})",
            "chosen_k": result.chosen_k,
            "silhouette": result.silhouette,
            "davies_bouldin": result.davies_bouldin,
            "inertia": result.inertia,
            "cluster_profile": result.cluster_profile,
            "feature_meta": result.feature_meta,
        }
    else:
        bundle = {
            "task_type": result.task_type,
            "pipeline": result.best_pipeline,
            "feature_cols": result.feature_cols,
            "target_col": result.target_col,
            "class_labels": result.class_labels,
            "best_model_name": result.best_model_name,
            "chosen_k": None,
            "metrics_table": result.metrics_table,
            "feature_importances": result.feature_importances,
            "feature_meta": result.feature_meta,
        }
    joblib.dump(bundle, out_path)
    return out_path


def load_model_bundle(path: str | Path) -> MLResult | ClusteringResult:
    """Load a previously exported VeriLab Studio .joblib model bundle."""
    bundle = joblib.load(Path(path))
    if not isinstance(bundle, dict) or "task_type" not in bundle or "pipeline" not in bundle:
        raise ValueError("Geçersiz model dosyası. VeriLab Studio ile kaydedilmiş .joblib dosyası seçin.")
    ttype = bundle["task_type"]
    if ttype == "clustering":
        return ClusteringResult(
            task_type="clustering",
            feature_cols=list(bundle["feature_cols"]),
            chosen_k=int(bundle["chosen_k"]),
            silhouette=float(bundle.get("silhouette", 0.0)),
            davies_bouldin=float(bundle.get("davies_bouldin", 0.0)),
            inertia=float(bundle.get("inertia", 0.0)),
            k_values=[],
            inertias=[],
            silhouettes=[],
            pca_coords=np.empty((0, 2)),
            labels=np.empty((0,), dtype=int),
            pca_variance=(0.0, 0.0),
            cluster_profile=bundle.get("cluster_profile", pd.DataFrame()),
            pipeline=bundle["pipeline"],
            feature_meta=list(bundle.get("feature_meta", [])),
        )
    return MLResult(
        task_type=ttype,
        target_col=str(bundle.get("target_col", "")),
        feature_cols=list(bundle["feature_cols"]),
        best_model_name=str(bundle.get("best_model_name", "Loaded Model")),
        best_pipeline=bundle["pipeline"],
        metrics_table=bundle.get("metrics_table", pd.DataFrame()),
        feature_importances=list(bundle.get("feature_importances", [])),
        feature_meta=list(bundle.get("feature_meta", [])),
        class_labels=list(bundle.get("class_labels", [])),
    )
