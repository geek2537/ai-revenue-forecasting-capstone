"""Unit tests for country-level 30-day revenue models."""

import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cslib import fetch_ts
from model import model_load, model_predict, model_train


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        os.environ["AAVAIL_MODEL_DIR"] = os.path.join(cls.temp.name, "models")
        os.environ["AAVAIL_LOG_DIR"] = os.path.join(cls.temp.name, "logs")
        os.makedirs(os.environ["AAVAIL_MODEL_DIR"], exist_ok=True)
        os.makedirs(os.environ["AAVAIL_LOG_DIR"], exist_ok=True)
        cls.data_dir = os.path.join(ROOT, "cs-train")
        cls.results = model_train(cls.data_dir, test=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()
        os.environ.pop("AAVAIL_MODEL_DIR", None)
        os.environ.pop("AAVAIL_LOG_DIR", None)

    def test_train_creates_isolated_test_models(self):
        trained = {row["country"] for row in self.results}
        self.assertIn("all", trained)
        self.assertIn("united_kingdom", trained)
        files = os.listdir(os.environ["AAVAIL_MODEL_DIR"])
        self.assertTrue(any(name.startswith("test-all-") for name in files))
        self.assertFalse(any(name.startswith("sl-") for name in files))

    def test_predict_all_and_uk(self):
        all_data, all_models = model_load(prefix="test", data_dir=self.data_dir, training=False)
        combined = model_predict(
            "all", "2018", "01", "05", all_models=all_models, all_data=all_data, test=True
        )
        uk = model_predict(
            "united_kingdom",
            "2018",
            "01",
            "05",
            all_models=all_models,
            all_data=all_data,
            test=True,
        )
        self.assertGreater(combined["y_pred"][0], 0)
        self.assertGreater(uk["y_pred"][0], 0)
        self.assertNotEqual(combined["y_pred"][0], uk["y_pred"][0])

    def test_feature_matrix_has_expected_columns(self):
        series = fetch_ts(self.data_dir)
        from cslib import engineer_features

        X, y, dates = engineer_features(series["all"])
        self.assertGreater(len(X), 50)
        self.assertEqual(len(X), len(y))
        self.assertEqual(len(X), len(dates))
        for column in ("previous_7", "previous_28", "recent_views"):
            self.assertIn(column, X.columns)


if __name__ == "__main__":
    unittest.main()
