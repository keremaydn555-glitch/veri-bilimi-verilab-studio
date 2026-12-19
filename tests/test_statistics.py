import unittest

from src.datasets import get_dataset_spec, load_csv
from src.preprocessing import PreprocessConfig, apply_preprocessing
from src.statistics_engine import (
    anova_test,
    chi_square_test,
    correlation_analysis,
    correlation_matrix,
    descriptive_stats,
    normality_test,
    two_group_test,
)


class StatisticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw_telco = load_csv(get_dataset_spec("telco_churn").path)
        cls.telco, _ = apply_preprocessing(
            raw_telco,
            PreprocessConfig(coerce_numeric_strings=True, missing_strategy="median_mode"),
            exclude_cols={"customerID"},
        )
        raw_housing = load_csv(get_dataset_spec("california_housing").path)
        cls.housing, _ = apply_preprocessing(
            raw_housing,
            PreprocessConfig(missing_strategy="median_mode"),
        )

    def test_descriptive_stats(self):
        desc = descriptive_stats(self.telco)
        self.assertIn("MonthlyCharges", desc["Sütun"].tolist())
        self.assertIn("TotalCharges", desc["Sütun"].tolist())
        self.assertIn("Medyan", desc.columns)

    def test_normality_test(self):
        res = normality_test(self.telco["MonthlyCharges"], "MonthlyCharges")
        self.assertTrue(0.0 <= res.p_value <= 1.0)
        self.assertIn("Shapiro", res.test_name)

    def test_two_group_test(self):
        res = two_group_test(self.telco, "MonthlyCharges", "Churn")
        self.assertTrue(res.significant)
        self.assertLess(res.p_value, 0.05)

    def test_anova_test(self):
        res = anova_test(self.housing, "median_house_value", "ocean_proximity")
        self.assertTrue(res.significant)
        self.assertGreater(res.statistic, 1.0)

    def test_chi_square_test(self):
        res = chi_square_test(self.telco, "Contract", "Churn")
        self.assertTrue(res.significant)
        self.assertGreater(res.details["cramers_v"], 0.2)

    def test_correlation(self):
        res = correlation_analysis(self.housing, "median_income", "median_house_value")
        self.assertTrue(res.significant)
        self.assertGreater(res.statistic, 0.5)
        corr = correlation_matrix(self.housing)
        self.assertGreaterEqual(corr.shape[0], 5)


if __name__ == "__main__":
    unittest.main()
