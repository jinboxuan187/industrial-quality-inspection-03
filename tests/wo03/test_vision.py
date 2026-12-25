"""Offline work-order checks. Run with QC03_LOCAL=1 for model and camera verification."""

import unittest, os, json, tempfile, math
from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np, cv2
from algorithms.common import data_root, read, rows, RUNS, ROOT, sha
from algorithms.vision.measurement import (
    Camera,
    Specification,
    assess,
    repeat,
    locate,
    measure,
    calibrate,
)
from backend.main import app

client = TestClient(app)
LOCAL = os.environ.get("QC03_LOCAL") == "1"


def spec(**kw):
    data = dict(
        item="bore",
        nominal_mm=20.0,
        lower_mm=19.95,
        upper_mm=20.05,
        uncertainty_mm=0.01,
        document_id="DEMO-ONLY",
    )
    return Specification(**{**data, **kw})


class Boundaries(unittest.TestCase):
    def test_clear(self):
        self.assertEqual(assess(20.03, spec())["status"], "OK")

    def test_boundary(self):
        self.assertEqual(assess(20.045, spec())["status"], "REVIEW")

    def test_lower(self):
        self.assertEqual(assess(19.93, spec())["status"], "NG")

    def test_invalid_limits(self):
        self.assertRaises(ValueError, spec, lower_mm=21.0)

    def test_error_needs_reference(self):
        self.assertIsNone(assess(20.01, spec())["absolute_error_mm"])

    def test_repeat(self):
        self.assertAlmostEqual(repeat([20.0, 20.01, 19.99], 20.0)["sd_mm"], 0.01)

    def test_blank(self):
        self.assertRaises(ValueError, locate, np.zeros((400, 400), "u1"), [200, 200, 110])

    def test_repeat_insufficient(self):
        self.assertRaises(ValueError, repeat, [20], 20)

    def test_repeat_nonphysical(self):
        for bad in [[0.0, 2.0], [-2.0, 3.0], [[1, 2], [3, 4]]]:
            self.assertRaises(ValueError, repeat, bad, 2.0)

    def test_public_target(self):
        from algorithms.vision.fixture import sample

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "fixture.png"
            specimen = sample(p)
            r = client.post(
                "/api/wo03/measurement",
                data={"parameters": json.dumps(specimen)},
                files={"image": ("gauge.png", p.read_bytes())},
            )
            self.assertEqual(r.status_code, 200, r.text[:150])
            assert r.json()["source"]["kind"] == "synthetic"
            self.assertEqual(r.json()["inspection_result"]["status"], "OK")

    def test_calibration_count(self):
        self.assertRaises(ValueError, calibrate, [], None, 8, 6, 1, "demo", "id")

    def test_v12_corrupt(self):
        r = client.post(
            "/api/wo03/vision", data={"dataset": "D03"}, files={"image": ("bad.jpg", b"broken")}
        )
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["detail"]["code"], "INVALID_INPUT")

    def test_forbid_other_dataset(self):
        self.assertEqual(
            client.post(
                "/api/wo03/vision", data={"dataset": "D05"}, files={"image": ("bad.png", b"x")}
            ).status_code,
            422,
        )

    def test_invalid_spec_upload(self):
        self.assertEqual(
            client.post(
                "/api/wo03/measurement", data={"parameters": "{}"}, files={"image": ("f.png", b"x")}
            ).status_code,
            422,
        )


@unittest.skipUnless(LOCAL, "Requires private weights and licensed local data")
class VisionGolden(unittest.TestCase):
    def infer(self, ds, row, control=False):
        root = data_root(ds) / "screw" if ds == "D02" else data_root(ds)
        x = root / row["template" if control else "input"]
        files = {"image": (x.name, x.read_bytes())}
        if ds == "D01":
            files["template"] = ("tmpl.jpg", (root / row["template"]).read_bytes())
        r = client.post("/api/wo03/vision", data={"dataset": ds}, files=files)
        self.assertEqual(r.status_code, 200, r.text[:200])
        j = r.json()
        self.assertEqual(j["source"]["sha256"], sha(x))
        self.assertTrue(j["images"]["overlay"].startswith("data:image/jpeg"))
        return j

    def pick(self, ds, y):
        return next(
            v for v in rows(RUNS / ds / "predictions.jsonl") if v["label"] == v["prediction"] == y
        )

    def test_v01_pcb_classes(self):
        from src.d01.recompute_metrics import iou

        row = rows(RUNS / "D01/predictions.jsonl")[0]
        j = self.infer("D01", row)
        boxes = j["inspection_result"]["defects"]
        self.assertTrue(boxes)
        self.assertTrue(
            any(
                iou(b["bbox"], gt) >= 0.5
                for b in boxes
                for gt in row["gt"].get(b["class_name"], [])
            )
        )
        self.assertEqual(
            len(set(k for r in rows(RUNS / "D01/predictions.jsonl") for k in r["gt"])), 6
        )

    def test_v02_small(self):
        z = read(RUNS / "D01/run.json")["size_groups"]["small"]
        self.assertEqual(z["optimized"]["ground_truth"], 646)
        for m in ["recall", "mAP50"]:
            self.assertGreater(z["optimized"][m], z["baseline"][m])

    def test_v03_self_control(self):
        self.assertEqual(
            self.infer("D01", rows(RUNS / "D01/predictions.jsonl")[0], True)["inspection_result"][
                "defects"
            ],
            [],
        )
        controls = rows(RUNS / "D01/controls.jsonl")
        self.assertEqual((len(controls), sum(bool(r["defects"]) for r in controls)), (332, 0))

    def test_v04_normal(self):
        j = self.infer("D02", self.pick("D02", 0))
        self.assertEqual(j["inspection_result"]["status"], "OK")

    def test_v05_defect(self):
        j = self.infer("D02", self.pick("D02", 1))
        self.assertIn("heatmap", j["images"])
        self.assertEqual(j["inspection_result"]["status"], "NG")

    def test_vlm_and_cv_consistency(self):
        for ds in ("D01", "D02"):
            case = read(RUNS / "VLM" / (ds + ".json"))
            q = next(
                r for r in rows(RUNS / ds / "predictions.jsonl") if r["case_id"] == case["case"]
            )
            folder = data_root(ds) if ds == "D01" else data_root(ds) / "screw"
            files = {"image": ("inspect.png", (folder / q["input"]).read_bytes())}
            if ds == "D01":
                files["template"] = ("template.png", (folder / q["template"]).read_bytes())
            resp = client.post(
                "/api/wo03/vision",
                data={"dataset": ds, "product_model": "BENCH-" + ds, "with_description": "true"},
                files=files,
            )
            self.assertEqual(resp.status_code, 200, resp.text[:120])
            data = resp.json()
            self.assertEqual(data["inspection_result"]["status"], case["model_status"])
            self.assertEqual(data["vlm_observation"]["consistency"], case["vlm"]["consistency"])
            self.assertTrue(data["review_required"])

    def test_shadow_training(self):
        q = read(RUNS / "D03q/run.json")
        self.assertEqual(q["metrics"]["n"], 715)
        src = rows(RUNS / "D03/partitions.jsonl")
        retrained = rows(RUNS / "D03q/training/D03/partitions.jsonl")
        pairs = read(ROOT / "datasets/D03/near_pairs.json")
        self.assertEqual(
            [v for v in src if v["split"] == "test"], [v for v in retrained if v["split"] == "test"]
        )
        self.assertFalse(
            {r["train"] for r in pairs}
            & {q["input"] for q in retrained if q["split"] != "excluded"}
        )

    def test_v06_ok(self):
        self.assertEqual(
            self.infer("D03", self.pick("D03", 0))["inspection_result"]["status"], "OK"
        )

    def test_v07_ng(self):
        j = self.infer("D03", self.pick("D03", 1))
        self.assertIn("attention", j["images"])
        self.assertEqual(j["inspection_result"]["status"], "NG")
        self.assertFalse(j["inspection_result"]["defects"])

    def test_v08_plate(self):
        plate = read(RUNS / "PLATE/run.json")
        self.assertLess(plate["metrics"]["reprojection_rms_px"], 0.5)
        self.assertFalse(set(plate["splits"]["fit_images"]) & set(plate["splits"]["test_images"]))

    def test_v09_independent(self):
        seg = rows(RUNS / "CMM/segments.jsonl")
        self.assertEqual(len(seg), 2646)
        self.assertLess(np.mean([abs(r["measured_mm"] - r["cmm_reference_mm"]) for r in seg]), 0.1)
        self.assertLess(read(RUNS / "PLATE/run.json")["metrics"]["MAE_mm"], 0.1)

    def test_v10_outside_demo_band(self):
        r = read(RUNS / "PLATE/run.json")["measurements"][0]
        s = spec(nominal_mm=59, lower_mm=58.95, upper_mm=59.05, reference_mm=r["reference_mm"])
        self.assertEqual(assess(r["measured_mm"], s)["status"], "NG")

    def test_v11_reject_missing_markers(self):
        from algorithms.vision.plate import BASE, centers

        g = cv2.imdecode(np.fromfile(BASE / "cam5_7.png", dtype=np.uint8), 0)
        self.assertRaises(ValueError, centers, g)

    def test_template_required(self):
        p = data_root("D01") / rows(RUNS / "D01/predictions.jsonl")[0]["input"]
        r = client.post(
            "/api/wo03/vision", data={"dataset": "D01"}, files={"image": (p.name, p.read_bytes())}
        )
        self.assertEqual(r.status_code, 422)


class StandardSeries(unittest.TestCase):
    """Protocol fixtures only. Never stored in the real-pair catalog or acceptance evidence."""

    def setUp(self):
        from scripts.numerical_example import build
        from algorithms.common import write

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.files = build(self.base)
        self.cfg = read(self.base / "measurement.example.json")
        self.cfg["camera"].update(kind="calibrated", calibration_id="AUTOMATED-TEST-ONLY")
        self.cfg["spec"]["document_id"] = "AUTOMATED-TEST-ONLY"
        self.cfg["spec"]["reference_mm"] = 20.03
        (self.base / "verification.txt").write_text("TEST-ONLY: simulated instrument fixture")
        (self.base / "specification.txt").write_text("TEST-ONLY: synthetic specification")
        self.data = dict(
            series_id="PROTOCOL-TEST",
            standard_id="NUMERIC-ONLY",
            station_id="DEMO-S20",
            instrument_id="TEST-ONLY",
            verification_record="verification.txt",
            verification_sha256=sha(self.base / "verification.txt"),
            specification_record="specification.txt",
            specification_sha256=sha(self.base / "specification.txt"),
            measurement="config.json",
            maximum_mae_mm=0.1,
            maximum_sd_mm=0.05,
            exposures=[
                dict(capture_id=f"SIM-{i}", file=r["input"], sha256=sha(self.base / r["input"]))
                for i, r in enumerate(self.files)
            ],
        )

    def evaluate(self):
        from scripts.verify_station import verify
        from algorithms.common import write

        write(self.base / "config.json", self.cfg)
        self.data["measurement_sha256"] = sha(self.base / "config.json")
        write(self.base / "series.json", self.data)
        return verify(self.base / "series.json")

    def test_three_numeric_targets(self):
        self.assertEqual([r["status"] for r in self.files], ["OK", "REVIEW", "NG"])
        result = self.evaluate()
        self.assertEqual(result["metrics"]["n"], 3)
        self.assertTrue(result["within_declared_error_limits"])
        self.assertFalse(result["production_release"])

    def test_demo_ids_refused_for_station(self):
        self.cfg["camera"]["calibration_id"] = "NUMERIC-ONLY-03"
        self.assertRaises(ValueError, self.evaluate)
        self.cfg["camera"]["calibration_id"] = "AUTOMATED-TEST-ONLY"
        self.cfg["spec"]["document_id"] = "WO01-TC-12-DEMO"
        self.assertRaises(ValueError, self.evaluate)

    def test_station_form(self):
        from scripts.field_pack import station
        from algorithms.common import write

        write(self.base / "config.json", self.cfg)
        record = {k: v for k, v in self.data.items() if not k.endswith("sha256")}
        record["exposures"] = [
            dict(capture_id=e["capture_id"], file=e["file"]) for e in self.data["exposures"]
        ]
        form = self.base / "form.json"
        write(form, record)
        before = sha(form)
        out, result = station(form)
        self.assertEqual(sha(form), before)
        self.assertEqual(sha(out), result["manifest_sha256"])
        self.assertFalse(result["production_release"])
        self.assertRaises(FileExistsError, station, form)

    def test_stricter_limits(self):
        self.data["maximum_sd_mm"] = 0.0001
        self.assertFalse(self.evaluate()["within_declared_error_limits"])

    def test_repeat_file(self):
        self.data["exposures"][2] = self.data["exposures"][0]
        self.assertRaises(ValueError, self.evaluate)

    def test_station_mismatch(self):
        self.data["station_id"] = "OTHER"
        self.assertRaises(ValueError, self.evaluate)

    def test_unsigned_configuration(self):
        self.cfg["camera"]["kind"] = "synthetic"
        self.assertRaises(ValueError, self.evaluate)

    def test_reference_required(self):
        self.cfg["spec"]["reference_mm"] = None
        self.assertRaises(ValueError, self.evaluate)

    def test_modified_evidence(self):
        (self.base / "specification.txt").write_text("changed")
        self.assertRaises(ValueError, self.evaluate)

    def test_two_holes(self):
        from algorithms.vision.fixture import definition

        g = np.full((768, 1024), 220, dtype=np.uint8)
        for x in (250, 750):
            cv2.circle(g, (x, 375), 80, 32, -1, lineType=cv2.LINE_AA)
        path = self.base / "double.png"
        path.write_bytes(cv2.imencode(".png", g)[1].tobytes())
        result, _ = measure(
            path,
            Camera(**definition()["camera"]),
            spec(reference_mm=20.0),
            [[250, 375, 80], [750, 375, 80]],
        )
        row = result["inspection_result"]["measurements"][0]
        self.assertEqual(row["method"], "center_distance")
        self.assertAlmostEqual(row["measured_mm"], 20.0, places=4)


if __name__ == "__main__":
    unittest.main()
