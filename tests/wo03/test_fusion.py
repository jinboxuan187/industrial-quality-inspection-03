import unittest, tempfile, os, json
from pathlib import Path
from fastapi.testclient import TestClient
from algorithms.fusion.schema import *
from algorithms.fusion.rules import fuse
from algorithms.fusion.registry import verify, by_id, RealRecord
from algorithms.common import ROOT, RUNS, read, rows, sha, write
from backend.main import app
from backend.ledger import Ledger, Review
from unittest.mock import patch

client = TestClient(app)


def fixture(visual="OK", audio="OK", dim="OK", vc=0.99, ac=0.99, **kwargs):
    identity = dict(
        inspection_id="INS-SIM-001",
        batch_id="B1",
        product_id="P1",
        timestamp="2026-12-24T01:00:00+00:00",
    )

    def result(k, s, c, mark):
        if s is None:
            return None
        vals = dict(
            **identity,
            result_id=k,
            model_version="fixture",
            sha256=mark * 64,
            status=s,
            confidence=c,
        )
        if k == "A":
            vals.update(abnormal_score=1.2 if s == "NG" else -1.0, threshold=0.0)
        return vals

    return dict(
        **identity,
        pairing_type="synthetic",
        visual=result("V", visual, vc, "a"),
        measurement=result("M", dim, None, "b"),
        audio=result("A", audio, ac, "c"),
    )


def runrule(self, row):
    item = fixture(**row)
    res = client.post("/api/wo03/fusion", json=item)
    self.assertEqual(res.status_code, 200, res.text[:200])
    d = res.json()
    self.assertEqual((d["quality_status"], d["review_required"]), (row["expected"], row["review"]))
    self.assertFalse(d["equipment_release"])
    self.assertEqual(d["association"]["visual"] is None, row["visual"] is None)


class Rules(unittest.TestCase):
    def test_m01_record_required(self):
        x = fixture()
        x["pairing_type"] = "real"
        self.assertRaises(ValueError, Association.model_validate, x)
        x["record_id"] = "UNKNOWN"
        self.assertRaises(
            ValueError, verify, Association.model_validate(x), Path("missing_fixture_root")
        )

    def test_m08_identifiers(self):
        for k in ["product_id", "inspection_id", "batch_id"]:
            r = fixture()
            r["audio"][k] = "other"
            self.assertEqual(client.post("/api/wo03/fusion", json=r).status_code, 422)

    def test_m09_no_claim(self):
        row = Association.model_validate(fixture())
        self.assertEqual(fuse(row).pairing_type, "synthetic")
        self.assertIsNone(read(ROOT / "datasets/real_pairs/summary.json")["real_metrics"])

    def test_m10_repeated(self):
        p = Association.model_validate(fixture())
        self.assertEqual(fuse(p), fuse(p))

    def test_time_window(self):
        r = fixture()
        r["measurement"]["timestamp"] = "2026-12-24T01:05:00Z"
        self.assertRaises(ValueError, Association.model_validate, r)

    def test_invented_score(self):
        r = fixture()
        r["audio"]["abnormal_score"] = 0.4
        self.assertRaises(ValueError, Association.model_validate, r)

    def test_feature_cannot_release(self):
        p = Association.model_validate(fixture(dim="NG"))
        self.assertEqual(
            fuse(p, dict(status="OK", training_pairs="synthetic")).quality_status, "NG"
        )

    def test_feature_disagrees(self):
        p = Association.model_validate(fixture())
        self.assertTrue(fuse(p, dict(status="NG", training_pairs="synthetic")).review_required)

    def test_review_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Ledger(tmp)
            p = Association.model_validate(fixture(audio="NG"))
            payload = {"fusion_result": fuse(p).model_dump(mode="json")}
            key = db.save(payload)
            self.assertEqual(db.save(payload), key)
            with patch("backend.fusion.ledger", db):
                entry = dict(
                    reviewer="TEST-OPERATOR",
                    action="HOLD",
                    note="自动测试，不是人工签字",
                    previous_sequence=0,
                )
                uri = "/api/wo03/events/" + key + "/review"
                self.assertEqual(client.post(uri, json=entry).status_code, 200)
                self.assertEqual(client.post(uri, json=entry).status_code, 422)
                self.assertEqual(
                    client.post(
                        uri, json=dict(entry, action="CONFIRM_OK", previous_sequence=1)
                    ).status_code,
                    422,
                )
                self.assertEqual(len(client.get("/api/wo03/events?conflicts=true").json()), 1)
                self.assertEqual(len(db.get(key)["review_history"]), 1)

    def test_contract_with_local_fixtures(self):
        # Simulate the registry protocol with non-image fixture bytes. Never publish as physical pairing.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            r = fixture()
            identity = {k: r[k] for k in ("timestamp", "product_id", "batch_id", "inspection_id")}
            record = dict(
                **identity,
                record_id="TEST",
                pairing_type="real",
                verified_by="TEST-ONLY",
                measurement_config_sha256="f" * 64,
            )
            log = dict(identity)
            for k in ["visual", "measurement", "audio"]:
                p = root / (k + ".txt")
                p.write_text("protocol-fixture-" + k)
                record[k] = dict(
                    **identity, file=p.name, sha256=sha(p), station_id="LAB", device_id=k
                )
                r[k]["sha256"] = sha(p)
                log[k + "_sha256"] = sha(p)
            f = root / "events.log"
            write(f, log)
            record.update(acquisition_log=f.name, acquisition_sha256=sha(f))
            write(root / "TEST.json", record)
            r.update(pairing_type="real", record_id="TEST")
            pair = Association.model_validate(r)
            verify(pair, root)
            self.assertRaises(
                ValueError, fuse, pair, dict(status="OK", training_pairs="synthetic"), root
            )
            f.write_text("changed")
            self.assertRaises(ValueError, verify, pair, root)

    @unittest.skipUnless(os.environ.get("QC03_LOCAL") == "1", "需要本地融合报告")
    def test_reencoded_benchmark(self):
        from algorithms.fusion.registry import gray_digest, benchmark_hashes
        from algorithms.common import data_root
        from algorithms.vision.casting import gray
        import cv2

        r = rows(RUNS / "D03/partitions.jsonl")[0]
        original = data_root("D03") / r["input"]
        with tempfile.TemporaryDirectory() as folder:
            png = Path(folder) / "repack.png"
            png.write_bytes(cv2.imencode(".png", gray(original))[1].tobytes())
            self.assertNotEqual(sha(png), sha(original))
            self.assertIn(sha(original), benchmark_hashes())
            self.assertIn(gray_digest(png), benchmark_hashes())

    def test_independent_hash_list(self):
        from algorithms.fusion.registry import benchmark_hashes

        self.assertGreaterEqual(len(benchmark_hashes()), 7284)

    @unittest.skipUnless(os.environ.get("QC03_LOCAL") == "1", "需要本地融合报告")
    def test_same_frozen_pairs(self):
        a = rows(ROOT / "datasets/synthetic_pairs/manifest.jsonl")
        b = rows(RUNS / "FUSION/predictions.jsonl")
        self.assertEqual(
            {r["inspection_id"] for r in a if r["split"] == "test"}, {r["inspection_id"] for r in b}
        )
        self.assertEqual(len(b), 128)


class CaseIntake(unittest.TestCase):
    """Temporary generated files only. This does not demonstrate a real M01 pairing."""

    def setUp(self):
        import cv2, numpy as np
        from scipy.io import wavfile
        from algorithms.vision.fixture import sample
        from scripts.field_pack import event

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        d = self.root / "cases/TECHNICAL-TEST"
        d.mkdir(parents=True)
        cfg = sample(d / "geometry.png", 20.02)
        cfg["camera"].update(kind="calibrated", calibration_id="TEST-FIXTURE-ONLY")
        cfg["spec"]["document_id"] = "TEST-FIXTURE-ONLY"
        write(d / "measurement.json", cfg)
        (d / "sample.png").write_bytes(
            cv2.imencode(".png", np.full((160, 160), 144, np.uint8))[1].tobytes()
        )
        t = np.arange(16000) / 16000
        wavfile.write(
            d / "sample.wav", 16000, (np.sin(2 * np.pi * 400 * t) * 10000).astype("int16")
        )
        form = read(ROOT / "docs/wo03/templates/event-form.json")
        form.update(
            record_id=d.name,
            verified_by="TEST-FIXTURE",
            visual="sample.png",
            measurement="geometry.png",
            audio="sample.wav",
            acquisition_log="device.json",
        )
        self.src = d / "event-form.json"
        write(self.src, form)
        base = fixture()
        log = {k: base[k] for k in ("product_id", "inspection_id", "timestamp", "batch_id")}
        for k in ("visual", "measurement", "audio"):
            log[k + "_sha256"] = sha(d / form[k])
            log[k] = dict(
                timestamp=base["timestamp"],
                station_id=cfg["camera"]["station"],
                device_id="TEST-" + k,
            )
        self.log = log
        self.path = d / "device.json"
        write(self.path, log)
        self.invoke = lambda: event(self.src)

    def test_only_stage_a_candidate(self):
        from algorithms.fusion.registry import catalog

        before = sha(self.path)
        p = self.invoke()
        self.assertEqual(sha(self.path), before)
        self.assertEqual(([], []), catalog(self.root))
        self.assertRaises(FileExistsError, self.invoke)
        r = read(p)
        write(self.root / (r["record_id"] + ".json"), r)
        self.assertEqual(len(catalog(self.root)[0]), 1)
        r["audio"]["device_id"] = "OTHER"
        write(self.root / (r["record_id"] + ".json"), r)
        self.assertEqual(len(catalog(self.root)[1]), 1)

    def test_wrong_machine_log(self):
        self.log["audio"]["product_id"] = "OTHER"
        write(self.path, self.log)
        self.assertRaises(ValueError, self.invoke)
        self.assertFalse((self.path.parent / "record.pending.local.json").exists())

    def test_wrong_digest(self):
        self.log["measurement_sha256"] = "a" * 64
        write(self.path, self.log)
        self.assertRaises(ValueError, self.invoke)

    def test_no_capture_timestamp(self):
        del self.log["visual"]["timestamp"]
        write(self.path, self.log)
        self.assertRaises(ValueError, self.invoke)

    def test_reject_renamed_demo(self):
        config = self.path.parent / "measurement.json"
        cfg = read(config)
        cfg["camera"]["calibration_id"] = "NUMERIC-ONLY-03"
        write(config, cfg)
        self.assertRaises(ValueError, self.invoke)

    def test_recording_required(self):
        f = self.path.parent / "sample.wav"
        f.write_bytes(b"invalid fixture")
        self.log["audio_sha256"] = sha(f)
        write(self.path, self.log)
        self.assertRaises(ValueError, self.invoke)


for item in read(Path(__file__).parent / "golden/fusion.json"):
    setattr(Rules, "test_" + item["id"].lower(), lambda self, item=item: runrule(self, item))
if __name__ == "__main__":
    unittest.main()
