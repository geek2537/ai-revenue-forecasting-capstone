"""Unit tests for isolated train/predict logging."""

import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from logger import read_log, update_predict_log, update_train_log


class LoggerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.log_dir = self.temp.name

    def tearDown(self):
        self.temp.cleanup()

    def test_train_and_predict_write_test_logs_only(self):
        update_train_log(
            "all",
            ("2017-11-01", "2019-05-01"),
            {"rmse": 12.5},
            "000:00:01",
            "1.0",
            "unit-test",
            test=True,
            log_dir=self.log_dir,
        )
        update_predict_log(
            "united_kingdom",
            1234.5,
            None,
            "2018-01-05",
            "000:00:01",
            "1.0",
            test=True,
            log_dir=self.log_dir,
        )

        self.assertTrue(os.path.exists(os.path.join(self.log_dir, "train-test.log")))
        self.assertTrue(os.path.exists(os.path.join(self.log_dir, "predict-test.log")))
        self.assertFalse(os.path.exists(os.path.join(self.log_dir, "train-prod.log")))
        self.assertFalse(os.path.exists(os.path.join(self.log_dir, "predict-prod.log")))

        train_rows = read_log("train", test=True, log_dir=self.log_dir)
        predict_rows = read_log("predict", test=True, log_dir=self.log_dir)
        self.assertEqual(train_rows[0]["country"], "all")
        self.assertEqual(predict_rows[0]["target_date"], "2018-01-05")

    def test_production_logs_are_separate(self):
        update_predict_log(
            "all",
            99.0,
            None,
            "2018-02-01",
            "000:00:01",
            "1.0",
            test=False,
            log_dir=self.log_dir,
        )
        self.assertTrue(os.path.exists(os.path.join(self.log_dir, "predict-prod.log")))
        self.assertFalse(os.path.exists(os.path.join(self.log_dir, "predict-test.log")))


if __name__ == "__main__":
    unittest.main()
