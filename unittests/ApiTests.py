"""Unit tests for the Flask train/predict/log API."""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app import app
from model import model_train


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("AAVAIL_MODEL_DIR", os.path.join(ROOT, "models"))
        os.environ.setdefault("AAVAIL_LOG_DIR", os.path.join(ROOT, "logs"))
        model_train(os.path.join(ROOT, "cs-train"), test=True)
        cls.client = app.test_client()

    def test_predict_all_countries(self):
        response = self.client.post(
            "/predict",
            json={
                "query": {"country": "all", "year": "2018", "month": "01", "day": "05"},
                "type": "dict",
                "mode": "test",
            },
        )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["country"], "all")
        self.assertIn("y_pred", payload)
        self.assertGreater(payload["y_pred"][0], 0)

    def test_predict_specific_country(self):
        response = self.client.post(
            "/predict",
            json={
                "query": {
                    "country": "united_kingdom",
                    "year": "2018",
                    "month": "01",
                    "day": "05",
                },
                "mode": "test",
            },
        )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["country"], "united_kingdom")
        self.assertIn("y_pred", payload)

    def test_train_endpoint_test_mode(self):
        response = self.client.post("/train", json={"mode": "test"})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["trained"])

    def test_logs_endpoint(self):
        response = self.client.get("/logs/train-test.log")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.data)


if __name__ == "__main__":
    unittest.main()
