import tempfile
import unittest
from pathlib import Path

from src.datasets import get_dataset_spec, load_csv
from src.ml_engine import (
    export_model_bundle,
    load_model_bundle,
    predict_single,
    run_classification,
    run_clustering,
    run_regression,
)
from src.preprocessing import (
    PreprocessConfig,
    apply_preprocessing,
    effective_missing_series,
    profile_dataframe,
)
from src.report_exporter import export_crisp_dm_html
from src.statistics_engine import descriptive_stats


class ExportAndCVTests(unittest.TestCase):
    def test_effective_missing_detects_telco_whitespace(self):
        raw = load_csv(get_dataset_spec("telco_churn").path)
        prof = profile_dataframe(raw)
        self.assertEqual(prof.hidden_missing_cells, 11)
        eff = effective_missing_series(raw)
        self.assertEqual(int(eff["TotalCharges"]), 11)

        cleaned, report = apply_preprocessing(
            raw,
            PreprocessConfig(coerce_numeric_strings=True, missing_strategy="median_mode"),
            exclude_cols={"customerID"},
        )
        self.assertEqual(report.effective_missing_before, 11)
        self.assertEqual(int(effective_missing_series(cleaned).sum()), 0)

    def test_classification_cv_hyperparams_and_joblib_roundtrip(self):
        spec = get_dataset_spec("telco_churn")
        df, _ = apply_preprocessing(
            load_csv(spec.path),
            PreprocessConfig(coerce_numeric_strings=True, missing_strategy="median_mode"),
            exclude_cols={"customerID"},
        )
        res = run_classification(
            df.sample(n=1200, random_state=42),
            spec.default_target,
            list(spec.default_features),
            n_estimators=40,
            max_depth=8,
            cv_folds=5,
        )
        self.assertIn("CV (5-Fold)", res.metrics_table.columns)
        self.assertTrue(all("±" in str(v) for v in res.metrics_table["CV (5-Fold)"]))

        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "telco.joblib"
            export_model_bundle(res, model_path)
            self.assertTrue(model_path.is_file())
            loaded = load_model_bundle(model_path)
            sample = {fm.name: fm.default_value for fm in loaded.feature_meta}
            pred = predict_single(loaded, sample)
            self.assertEqual(pred["task_type"], "classification")
            self.assertIn(pred["label"], res.class_labels)

    def test_regression_cv_and_html_report(self):
        spec = get_dataset_spec("california_housing")
        raw = load_csv(spec.path)
        cleaned, report = apply_preprocessing(raw, PreprocessConfig(missing_strategy="median_mode"))
        sample = cleaned.sample(n=1000, random_state=42).reset_index(drop=True)
        res = run_regression(
            sample,
            spec.default_target,
            list(spec.default_features),
            n_estimators=30,
            max_depth=8,
            cv_folds=5,
        )
        self.assertIn("CV (5-Fold)", res.metrics_table.columns)

        with tempfile.TemporaryDirectory() as td:
            html_path = Path(td) / "rapor.html"
            export_crisp_dm_html(
                path=html_path,
                dataset_name=spec.title,
                df=cleaned,
                profile=profile_dataframe(cleaned),
                preprocess_report=report,
                stat_summary=descriptive_stats(cleaned),
                ml_result=res,
                crisp_steps=[("1. EDA", True), ("2. Modelleme", True)],
                charts_png_bytes=[],
            )
            content = html_path.read_text(encoding="utf-8")
            self.assertIn("VeriLab Studio", content)
            self.assertIn("CV (5-Fold)", content)
            self.assertIn(res.best_model_name, content)

    def test_clustering_joblib_roundtrip(self):
        spec = get_dataset_spec("mall_customers")
        df = load_csv(spec.path)
        res = run_clustering(df, list(spec.default_features), k=5, k_range=(2, 6))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mall.joblib"
            export_model_bundle(res, p)
            loaded = load_model_bundle(p)
            sample = {fm.name: fm.default_value for fm in loaded.feature_meta}
            pred = predict_single(loaded, sample)
            self.assertEqual(pred["task_type"], "clustering")
            self.assertTrue(0 <= pred["cluster"] < 5)


if __name__ == "__main__":
    unittest.main()
