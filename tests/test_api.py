import unittest

import app as app_module


class FakeDetector:
    best_model_name = "TestModel"
    ensemble_model_names = ["TestModel"]
    suspicious_threshold = 0.15

    def predict_one(self, text):
        return app_module.load_detector("model.pkl").predict_one(text)


class StubPredictionResult:
    def __init__(self, label="REAL", confidence=88.5, explanation="Looks credible."):
        self.label = label
        self.confidence = confidence
        self.explanation = explanation
        self.positive_probability = 0.885
        self.margin = 0.77
        self.vote_margin = 1.0
        self.model_votes = [{"model": "TestModel", "label": label, "confidence": confidence}]


class StubDetector:
    best_model_name = "TestModel"
    ensemble_model_names = ["TestModel"]
    suspicious_threshold = 0.15

    def predict_one(self, _text):
        return StubPredictionResult()


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.original_detector = app_module.detector
        self.original_final_decision = app_module.final_decision
        app_module.detector = StubDetector()
        app_module.final_decision = lambda text, result: (
            result.label,
            result.confidence,
            result.explanation,
            None,
            0,
        )
        self.client = app_module.app.test_client()

    def tearDown(self):
        app_module.detector = self.original_detector
        app_module.final_decision = self.original_final_decision

    def test_health_endpoint_reports_model_status(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["status"], "ok")
        self.assertTrue(payload["model"]["loaded"])

    def test_predict_requires_text(self):
        response = self.client.post("/api/predict", json={"text": ""})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["error"], "Text is required.")

    def test_predict_returns_json_payload(self):
        response = self.client.post("/api/predict", json={"text": "Verified report from Reuters."})
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["prediction"], "REAL")
        self.assertEqual(payload["source"], "text")
        self.assertIn("confidence", payload)


if __name__ == "__main__":
    unittest.main()
