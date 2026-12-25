from pathlib import Path
import json, unittest, os, tempfile
from unittest.mock import patch
from fastapi.testclient import TestClient
from algorithms.diagnosis.evaluate import task, case, security, TEST
from algorithms.diagnosis.workflow import run, WORKFLOW
from algorithms.diagnosis.vlm import parse, compare
from algorithms.diagnosis.schema import Diagnosis
from algorithms.diagnosis.report import render
from algorithms.diagnosis.rag import answer, grounded
from algorithms.common import read, ROOT, RUNS, TMP, write, rows
from backend.main import app
from backend.ledger import Ledger

client = TestClient(app)


def evaluate_case(self, r):
    result = case(r)
    self.assertEqual(result["nodes"], WORKFLOW["nodes"])
    self.assertTrue(result["success"] and result["report_complete"] and result["traceable"], r)


class DiagnosisChecks(unittest.TestCase):
    def test_validation_calibration(self):
        from algorithms.diagnosis.calibrate_gate import calibrate

        pairs, summary = calibrate()
        self.assertEqual(set(q["pairing_type"] for q in pairs), {"synthetic"})
        self.assertEqual(summary["groups"], dict(V0A0=32, V0A1=32, V1A0=32, V1A1=32))
        self.assertEqual(summary["selected"], summary["configured"])
        self.assertEqual(summary["candidate_results"][0]["below_forced_threshold"], 0)
        self.assertFalse(
            {x["visual"] for x in pairs}
            & {v["input"] for v in rows(RUNS / "D03/predictions.jsonl")}
        )

    def test_isolated_comments(self):
        result = security()
        self.assertGreaterEqual(len(result), 5)
        self.assertTrue(all(k["passed"] for k in result))

    def test_unknown_standard(self):
        self.assertEqual(answer("客户正式图纸规定的孔径公差", "keyword")["status"], "insufficient")

    def test_vlm_inconsistent(self):
        q = parse('{"visible":"clear","location":"中央","description":"可见圆孔"}')
        self.assertEqual(compare(q, "NG"), "conflict")

    def test_vlm_no_authority(self):
        self.assertRaises(
            ValueError, parse, '{"visible":"clear","location":"中心","description":"整机合格放行"}'
        )

    def test_unusable_vlm(self):
        self.assertRaises(ValueError, parse, "unstructured report")

    def test_kb_missing(self):
        with patch("algorithms.diagnosis.workflow.retrieve", side_effect=FileNotFoundError()):
            data = run(task({"id": "RAG-UNAVAILABLE"}))
            self.assertEqual(data["diagnosis"]["quality_level"], "REVIEW")
            self.assertEqual(data["audit"][6]["exception"], "FileNotFoundError")

    def test_template_escape(self):
        payload = run(task({"id": "TXT"}))
        payload["review_history"] = [
            dict(n=1, operator="Operator", note="1 < 2 & 3 > 1", action="HOLD", created="test")
        ]
        self.assertIn("1 &lt; 2 &amp; 3 &gt; 1", render(payload))

    def test_unknown_standard_code(self):
        for q in [
            "请按GB/T 99999查泵孔径公差",
            "ISO 12345 水泵公差是多少",
            "按企业标准确认合格吗",
            "请按国标判断声学异常",
        ]:
            with self.subTest(q=q):
                self.assertEqual(answer(q, "keyword")["status"], "insufficient")

    def test_measurement_interval(self):
        d = run(task({"id": "MEASURE"}))["diagnosis"]
        d["measurement_findings"][0]["inspection_result"]["measurements"][0]["measured_mm"] = 22.0
        self.assertRaises(ValueError, Diagnosis.model_validate, d)

    def test_fictitious_error(self):
        d = run(task({"id": "REF"}))["diagnosis"]
        d["measurement_findings"][0]["inspection_result"]["measurements"][0][
            "absolute_error_mm"
        ] = 0
        self.assertRaises(ValueError, Diagnosis.model_validate, d)

    def test_invalid_source_text(self):
        p = run(task({"id": "CITE"}))
        p["diagnosis"]["evidence_sources"][0]["suggestion"] = "错误的处置建议"
        self.assertRaises(ValueError, render, p)

    def test_ledger_mismatch(self):
        p = run(task({"id": "LEDGER"}))
        p["fusion_result"]["confidence_score"] = 0.9
        with tempfile.TemporaryDirectory() as tmp:
            self.assertRaises(ValueError, Ledger(tmp).save, p)
        self.assertRaises(ValueError, render, p)

    def test_threshold_consistency(self):
        d = run(task({"id": "THRESHOLD"}))["diagnosis"]
        d["audio_findings"][0]["prediction"]["threshold"] = 0.97
        self.assertRaises(ValueError, Diagnosis.model_validate, d)

    def test_no_foreign_source(self):
        d = run(task({"id": "MISSING", "a": None}))["diagnosis"]
        d["source_ids"]["audio"] = "f" * 64
        self.assertRaises(ValueError, Diagnosis.model_validate, d)

    def test_replay_measurement_and_score(self):
        d = json.loads(
            (ROOT / "frontend/evidence.js").read_text("utf-8-sig").strip().split("=", 1)[1][:-1]
        )["cases"]["normal"]["diagnosis"]
        for key in ("visual", "audio", "measurement"):
            with self.subTest(modality=key):
                rec = json.loads(json.dumps(d))
                entry = rec[key + "_findings"][0]
                if key == "visual":
                    entry["inspection_result"]["ng_probability"] = 0.8
                elif key == "measurement":
                    entry["inspection_result"]["measurements"][0]["geometry"][0]["radius_mm"] += 0.1
                else:
                    entry["segments"][0]["anomaly_score"] += 0.3
                self.assertRaises(ValueError, Diagnosis.model_validate, rec)

    def test_mismatched_record(self):
        item = run(task({"id": "G12A"}))["diagnosis"]
        item["audio_findings"][0]["prediction"]["anomaly_score"] = 5.0
        self.assertRaises(ValueError, Diagnosis.model_validate, item)

    def test_kb_link(self):
        d = client.get("/api/wo03/knowledge/WO01-TC-12")
        self.assertEqual(d.status_code, 200)
        self.assertIn("20.045", d.json()["body"])
        self.assertTrue(grounded(d.json()))

    def test_kb_http(self):
        r = client.post(
            "/api/wo03/knowledge/search", json={"query": "模态冲突怎么办", "mode": "keyword"}
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["citations"][0]["id"], "WO01-TC-06")

    def test_failure_no_promotion(self):
        d = run(task({"id": "UNKNOWN", "m": "NG", "confidence": 0.2}))["diagnosis"]
        self.assertEqual(d["quality_level"], "NG")
        self.assertTrue(d["review_required"])
        self.assertFalse(d["possible_causes"])

    def test_reject_inconsistent_weighted_score(self):
        d = run(task({"id": "SCORE"}))["diagnosis"]
        d["confidence_score"] = d["fusion_result"]["confidence_score"] = 0.93
        self.assertRaises(ValueError, Diagnosis.model_validate, d)

    def test_reject_missing_conflict(self):
        d = run(task({"id": "CONFLICT", "a": "NG"}))["diagnosis"]
        d["fusion_result"]["conflict_detected"] = False
        self.assertRaises(ValueError, Diagnosis.model_validate, d)

    def test_reject_changed_pairing(self):
        d = run(task({"id": "PAIR"}))["diagnosis"]
        d["fusion_result"]["pairing_type"] = "real"
        self.assertRaises(ValueError, Diagnosis.model_validate, d)

    def test_reference_version_guard(self):
        from algorithms import resources

        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            file = p / "artifact.txt"
            file.write_text("first")
            manifest = p / "metadata.json"
            from algorithms.common import sha

            write(manifest, {"groups": {"test": {file.name: {"bytes": 5, "sha256": sha(file)}}}})
            with patch.object(resources, "ROOT", p), patch.object(resources, "MANIFEST", manifest):
                resources.require("test")
                file.write_text("moved")
                resources.fingerprint.cache_clear()
                self.assertRaises(ValueError, resources.require, "test")

    def test_vlm_invalid_report(self):
        d = run(task({"id": "G13B", "vlm": "conflict"}))["diagnosis"]
        self.assertTrue(d["review_required"])

    def test_unknown_dataset(self):
        self.assertFalse(client.get("/api/wo03/health").json()["equipment_release"])

    @unittest.skipUnless(os.getenv("QC03_LOCAL") == "1", "requires local models")
    def test_e2e_and_reviewer(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Ledger(tmp)
            with patch("backend.diagnosis.ledger", db), patch("backend.fusion.ledger", db):
                for scenario, expected in [
                    ("normal", "OK"),
                    ("conflict", "REVIEW"),
                    ("border", "REVIEW"),
                    ("oversize", "NG"),
                    ("missing", "REVIEW"),
                    ("reject", "NG"),
                ]:
                    response = client.post("/api/wo03/demo/" + scenario)
                    self.assertEqual(response.status_code, 200, response.text[:180])
                    d = response.json()
                    self.assertEqual(d["quality_level"], expected)
                    doc = client.get(d["result"]).json()
                    self.assertEqual(len(doc["audit"]), 9)
                    self.assertEqual(doc["diagnosis"]["product_info"]["pairing_type"], "synthetic")
                    self.assertFalse(any(k["exception"] for k in doc["audit"]))
                    self.assertIn(d["inspection_id"], client.get(d["report"]).text)
                    if scenario == "conflict":
                        x = client.post(
                            d["result"] + "/review",
                            json=dict(
                                reviewer="QA-TEST",
                                action="RETEST",
                                note="接口测试记录，仅保存在临时库",
                                previous_sequence=0,
                            ),
                        )
                        self.assertEqual(x.status_code, 200)
                        self.assertIn("接口测试记录", client.get(d["report"]).text)
                        self.assertIn(
                            "attachment",
                            client.get(d["result"] + "/json").headers["content-disposition"],
                        )

    @unittest.skipUnless(os.getenv("QC03_LOCAL") == "1", "requires local BGE")
    def test_dense_rag(self):
        result = answer("水泵声音异常时如何处理？")
        self.assertTrue(result["citations"])
        self.assertIsInstance(result["citations"][0]["cosine"], float)


for row in read(TEST / "golden/diagnosis.json"):
    setattr(
        DiagnosisChecks, "test_" + row["id"].lower(), lambda self, row=row: evaluate_case(self, row)
    )
if __name__ == "__main__":
    unittest.main()
