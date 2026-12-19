import unittest

import pandas as pd

from src.datasets import detect_id_columns, get_dataset_spec, load_csv
from src.preprocessing import PreprocessConfig, apply_preprocessing, is_numeric_col, profile_dataframe


class PreprocessingTests(unittest.TestCase):
    def test_load_all_builtin_datasets(self):
        for key, min_rows in [
            ("telco_churn", 7000),
            ("california_housing", 20000),
            ("mall_customers", 200),
        ]:
            spec = get_dataset_spec(key)
            df = load_csv(spec.path)
            self.assertGreaterEqual(len(df), min_rows)
            profile = profile_dataframe(df)
            self.assertEqual(profile.rows, len(df))
            self.assertEqual(profile.cols, df.shape[1])

    def test_id_detection(self):
        telco = load_csv(get_dataset_spec("telco_churn").path)
        self.assertIn("customerID", detect_id_columns(telco))
        mall = load_csv(get_dataset_spec("mall_customers").path)
        self.assertIn("CustomerID", detect_id_columns(mall))

    def test_telco_total_charges_coercion_and_imputation(self):
        df = load_csv(get_dataset_spec("telco_churn").path)
        self.assertFalse(is_numeric_col(df["TotalCharges"]))
        cleaned, report = apply_preprocessing(
            df,
            PreprocessConfig(
                coerce_numeric_strings=True,
                drop_duplicates=True,
                missing_strategy="median_mode",
                outlier_strategy="none",
            ),
            exclude_cols={"customerID"},
        )
        self.assertIn("TotalCharges", report.coerced_columns)
        self.assertTrue(is_numeric_col(cleaned["TotalCharges"]))
        self.assertEqual(report.missing_after, 0)
        self.assertGreater(report.values_imputed, 0)

    def test_housing_missing_and_iqr_clip(self):
        df = load_csv(get_dataset_spec("california_housing").path)
        self.assertEqual(int(df["total_bedrooms"].isna().sum()), 207)
        cleaned, report = apply_preprocessing(
            df,
            PreprocessConfig(
                coerce_numeric_strings=True,
                drop_duplicates=True,
                missing_strategy="median_mode",
                outlier_strategy="iqr_clip",
            ),
        )
        self.assertEqual(report.missing_after, 0)
        self.assertGreater(report.outliers_affected, 0)
        self.assertEqual(len(cleaned), len(df))

    def test_drop_duplicates_and_missing_rows(self):
        raw = pd.DataFrame(
            {
                "a": [1.0, 1.0, 2.0, None],
                "b": ["x", "x", "y", "y"],
            }
        )
        cleaned, report = apply_preprocessing(
            raw,
            PreprocessConfig(drop_duplicates=True, missing_strategy="drop_rows"),
        )
        self.assertEqual(report.duplicates_removed, 1)
        self.assertEqual(report.rows_dropped_missing, 1)
        self.assertEqual(len(cleaned), 2)


if __name__ == "__main__":
    unittest.main()
