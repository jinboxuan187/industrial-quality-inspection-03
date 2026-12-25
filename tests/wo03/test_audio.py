import unittest, os, io
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from fastapi.testclient import TestClient
from backend.main import app
from algorithms.audio.features import *
from algorithms.audio.metrics import metrics, choose
from algorithms.audio.calibrate import validate_cohorts

client = TestClient(app)


def call(b, domain="D04"):
    return client.post(
        "/api/wo03/audio", files={"audio": ("test.wav", b, "audio/wav")}, data={"domain": domain}
    )


class AudioInputs(unittest.TestCase):
    def test_a08_empty(self):
        self.assertEqual(call(b"").status_code, 422)

    def test_a09_invalid(self):
        self.assertEqual(call(b"broken" * 12).json()["detail"]["code"], "INVALID_INPUT")

    def test_wrong_domain(self):
        self.assertEqual(call(b"broken", "D03").status_code, 422)

    def test_cost_and_threshold(self):
        self.assertEqual(choose([0, 1], [-0.2, 0.8])[1], 0)

    def test_confusion(self):
        self.assertEqual(
            metrics([0, 0, 1, 1], [-1, 1, 1, -1], 0.0)["confusion_matrix_tn_fp_fn_tp"], [1, 1, 1, 1]
        )

    def test_disjoint(self):
        if not (OUT / "audit_manifest.jsonl").exists():
            self.skipTest("local manifests")
        self.assertEqual(len(validate_cohorts()[1]), 96)


@unittest.skipUnless(os.environ.get("QC03_LOCAL") == "1", "需要本地录音与已训练模型")
class AudioGolden(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = rows(RUNS / "D04c/predictions.jsonl")

    def sample(self, y, s=6):
        return next(
            r for r in self.items if r["label"] == r["prediction"] == y and r["snr_db"] == s
        )

    def runfile(self, r, domain="D04"):
        b = (ROOT / r["input"]).read_bytes()
        res = call(b, domain)
        self.assertEqual(res.status_code, 200, res.text[:140])
        d = res.json()
        self.assertAlmostEqual(d["prediction"]["anomaly_score"], r["anomaly_score"], places=5)
        return d

    def test_a01_normal(self):
        d = self.runfile(self.sample(0))
        self.assertEqual(d["prediction"]["status"], "normal")
        self.assertEqual(set(d["images"]), {"stft", "waveform", "mel", "mfcc"})

    def test_a02_abnormal(self):
        d = self.runfile(self.sample(1))
        self.assertEqual(d["prediction"]["status"], "abnormal")
        self.assertEqual(len(d["segments"]), 5)
        self.assertNotEqual(d["prediction"]["anomaly_score"], d["prediction"]["confidence"])

    def test_a03_length(self):
        x, _ = load(ROOT / self.sample(0)["input"])
        z = [featurize(x[:n])[0].shape[1:] for n in (16000, 42000, 120000)]
        self.assertEqual(len(set(z)), 1)
        self.assertEqual(split(x[:45000])[-1][1], 45000)

    def test_a04_resample(self):
        x, _ = load(ROOT / self.sample(1)["input"])
        x = resample_poly(x, 3, 2)
        b = io.BytesIO()
        wavfile.write(b, 24000, np.column_stack([x, x]))
        res = call(b.getvalue())
        self.assertEqual(res.status_code, 200)
        f = res.json()["features"]
        self.assertTrue(res.json()["review_required"])
        self.assertEqual(
            (f["original_sample_rate"], f["sample_rate"], f["original_channels"]), (24000, 16000, 2)
        )

    def test_a05_intermediate(self):
        self.assertEqual(self.runfile(self.sample(1, 0))["prediction"]["status"], "abnormal")

    def test_a06_stress(self):
        self.runfile(self.sample(0, -6))
        self.assertEqual(sum(r["error"] == "FP" and r["snr_db"] == -6 for r in self.items), 10)

    def test_a07_domain(self):
        r = rows(RUNS / "D05c/predictions.jsonl")[0]
        self.assertTrue(self.runfile(r, "D05")["review_required"])
        self.assertEqual(len(read(RUNS / "D05c/run.json")["by_section"]["target"]), 3)

    def test_a10_repeat(self):
        q = self.sample(1)
        self.assertEqual(self.runfile(q)["prediction"], self.runfile(q)["prediction"])

    def test_aggregate(self):
        data = read(RUNS / "D04c/run.json")
        self.assertEqual(len(self.items), 384)
        for k in ["F1", "Recall", "AUROC", "AUPRC"]:
            self.assertGreater(data["metrics"][k], data["baseline"][k])

    def test_unknown_requires_review(self):
        self.assertTrue(self.runfile(self.sample(0), "unverified")["review_required"])


if __name__ == "__main__":
    unittest.main()
