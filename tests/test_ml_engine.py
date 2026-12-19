import unittest

from src.datasets import get_dataset_spec, load_csv
from src.ml_engine import predict_single, run_classification, run_clustering, run_regression
from src.preprocessing import PreprocessConfig, apply_preprocessing


class MLEngineTests(unittest.TestCase):
    def test_telco_classification_and_prediction(self):
        spec = get_dataset_spec("telco_churn")
        df, _ = apply_preprocessing(
            load_csv(spec.path),
            PreprocessConfig(coerce_numeric_strings=True, missing_strategy="median_mode"),
            exclude_cols={"customerID"},
        )
        res = run_classification(df, spec.default_target, list(spec.default_features), test_size=0.2)
        self.assertEqual(len(res.metrics_table), 3)
        self.assertEqual(res.confusion.shape, (2, 2))
        self.assertGreater(res.metrics_table["ROC-AUC"].max(), 0.78)
        self.assertTrue(len(res.feature_importances) > 0)

        sample_input = {fm.name: fm.default_value for fm in res.feature_meta}
        pred = predict_single(res, sample_input)
        self.assertEqual(pred["task_type"], "classification")
        self.assertIn(pred["label"], res.class_labels)
        self.assertAlmostEqual(sum(pred["probabilities"].values()), 100.0, delta=0.5)

    def test_housing_regression_and_prediction(self):
        spec = get_dataset_spec("california_housing")
        df, _ = apply_preprocessing(
            load_csv(spec.path),
            PreprocessConfig(missing_strategy="median_mode"),
        )
        sample_df = df.sample(n=2500, random_state=42).reset_index(drop=True)
        res = run_regression(sample_df, spec.default_target, list(spec.default_features), test_size=0.2)
        self.assertEqual(len(res.metrics_table), 3)
        self.assertGreater(res.metrics_table["R2"].max(), 0.70)

        sample_input = {fm.name: fm.default_value for fm in res.feature_meta}
        pred = predict_single(res, sample_input)
        self.assertEqual(pred["task_type"], "regression")
        self.assertGreater(pred["value"], 0)

    def test_mall_clustering_and_prediction(self):
        spec = get_dataset_spec("mall_customers")
        df = load_csv(spec.path)
        res = run_clustering(df, list(spec.default_features), k=None, k_range=(2, 7))
        self.assertGreaterEqual(res.chosen_k, 2)
        self.assertGreater(res.silhouette, 0.30)
        self.assertEqual(len(res.cluster_profile), res.chosen_k)

        sample_input = {fm.name: fm.default_value for fm in res.feature_meta}
        pred = predict_single(res, sample_input)
        self.assertEqual(pred["task_type"], "clustering")
        self.assertTrue(0 <= pred["cluster"] < res.chosen_k)


if __name__ == "__main__":
    unittest.main()
