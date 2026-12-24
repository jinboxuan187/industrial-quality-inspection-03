"""Run an unadapted D04 model on MIMII DUE Pump or independently re-score saved predictions."""

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
import wave
import zlib

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    recall_score,
    precision_score,
)
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/d05"
sys.path.insert(0, str(ROOT))
from src.d05.fetch import DOI, MEMBER, VERSION


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def read_rows(p):
    return [
        json.loads(line) for line in p.read_text(encoding="utf-8-sig").splitlines() if line.strip()
    ]


def write_rows(p, rows):
    p.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf8"
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pcm(p):
    with wave.open(str(p), "rb") as f:
        if (
            f.getframerate(),
            f.getsampwidth(),
            f.getnchannels(),
            f.getnframes(),
            f.getcomptype(),
        ) != (16000, 2, 1, 160000, "NONE"):
            raise ValueError(f"Unexpected PCM format for {p}")
        return digest(f.readframes(f.getnframes()))


def inspect_rows(rows):
    counts = Counter()
    train = [
        x
        for x in read_rows(ROOT / "datasets/D04_MIMII_Pump/manifest.jsonl")
        if x["split"] == "train"
    ]
    if not train:
        raise ValueError("No reference D04 training manifest")
    reference = {pcm(ROOT / x["input_path"]) for x in train}
    for x in rows:
        p = ROOT / x["input_path"]
        data = p.read_bytes()
        dom, section, label, seq = MEMBER.fullmatch(x["source_path"]).groups()
        if (
            p != ROOT / "datasets/D05/processed" / x["source_path"]
            or x["section"] != section
            or x["domain"] != dom
            or x["split"] != dom + "_test"
            or x["label"] != int(label == "anomaly")
            or x["case_id"] != f"D05_{section}_{dom}_{label}_{seq}"
            or x["source_label"] != label
            or digest(data) != x["source_sha256"]
            or f"{zlib.crc32(data):08x}" != x["source_zip_crc32"]
            or pcm(p) != x["pcm_sha256"]
            or x["pcm_sha256"] in reference
        ):
            raise ValueError("Manifest mismatch or training duplicate " + str(p))
        counts[f"{dom}/{section}/{label}"] += 1
    if len(counts) != 12 or len(set(counts.values())) != 1:
        raise ValueError("Expected equal samples in each test stratum")
    for key in ("pcm_sha256", "source_sha256", "case_id"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError("Duplicate " + key)
    return dict(
        dataset_id="D05",
        dataset_version=VERSION,
        source_doi=DOI,
        n=len(rows),
        verified_against_zip_crc_and_manifest_sha256=len(rows),
        strata=dict(counts),
        repeated_pcm=0,
        d04_train_pcm_reference_n=len(reference),
        d04_train_exact_pcm_match=0,
        labels_unmatched=0,
        sample_rate_hz=16000,
        duration_seconds=10,
        sample_width_bits=16,
        channels=1,
        independent_human_review="pending",
        source="Hitachi, Ltd. MIMII DUE dev_data_pump.zip",
        license="CC BY-NC-SA 4.0",
        inspected_at_utc=utcnow(),
    )


def score(rows):
    y = [r["label"] for r in rows]
    s = [r["anomaly_score"] for r in rows]
    p = [r["prediction"] for r in rows]
    if any(not (0 <= q <= 1) or z != int(q >= 0.5) for q, z in zip(s, p)):
        raise ValueError("Invalid score or decision")
    tn, fp, fn, tp = map(int, confusion_matrix(y, p, labels=[0, 1]).ravel())
    return dict(
        n=len(rows),
        AUROC=float(roc_auc_score(y, s)),
        AUPRC=float(average_precision_score(y, s)),
        F1=float(f1_score(y, p, zero_division=0)),
        Recall=float(recall_score(y, p, zero_division=0)),
        Precision=float(precision_score(y, p, zero_division=0)),
        TN=tn,
        FP=fp,
        FN=fn,
        TP=tp,
    )


def grouped(rows):
    sections = sorted({x["section"] for x in rows})
    domains = sorted({x["domain"] for x in rows})
    by_domain = {d: score([x for x in rows if x["domain"] == d]) for d in domains}
    by_section = {s: score([x for x in rows if x["section"] == s]) for s in sections}
    by_domain_section = {
        f"{d}/{s}": score([x for x in rows if x["domain"] == d and x["section"] == s])
        for d in domains
        for s in sections
    }
    delta = {
        k: by_domain["target"][k] - by_domain["source"][k]
        for k in ("AUROC", "AUPRC", "F1", "Precision", "Recall")
    }
    return {
        **score(rows),
        "by_domain": by_domain,
        "by_section": by_section,
        "by_domain_section": by_domain_section,
        "target_minus_source": delta,
    }


def verify():
    rows = read_rows(OUT / "predictions.jsonl")
    manifest = read_rows(OUT / "manifest.jsonl")
    saved = json.loads((OUT / "metrics.json").read_text(encoding="utf8"))
    if len(manifest) != len(rows) or any(
        any(a[k] != b[k] for k in a) for a, b in zip(manifest, rows)
    ):
        raise ValueError("Prediction input/label order disagrees with the frozen source manifest")
    checks = grouped(rows)
    if (
        any(saved[k] != v for k, v in checks.items())
        or digest((OUT / "predictions.jsonl").read_bytes()) != saved["predictions_sha256"]
    ):
        raise ValueError("Mismatch between raw predictions and reported metrics")
    summary = {
        "test_id": "TC17",
        "status": "PASS",
        "checked_at_utc": utcnow(),
        "rows": len(rows),
        "domains": len(checks["by_domain"]),
        "sections": len(checks["by_section"]),
        "domain_section_strata": len(checks["by_domain_section"]),
        "maximum_metric_delta": 0.0,
        "real_prediction_file": "experiments/d05/predictions.jsonl",
        "criterion": "Recalculate all per-domain, per-section and domain x section scores from held-out WAV predictions.",
    }
    (OUT / "recompute.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary))


def evaluate():
    from src.d04.train_eval import load_model, predict_one, WEIGHTS
    import sklearn, torch

    started = utcnow()
    manifest = read_rows(OUT / "manifest.jsonl")
    audit = inspect_rows(manifest)
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf8")
    weights = digest(WEIGHTS.read_bytes())
    model = load_model(WEIGHTS)
    preds = []
    for x in manifest:
        p = predict_one(ROOT / x["input_path"], model)
        value = p["anomaly_score"]
        preds.append(
            dict(
                **x,
                prediction=int(value >= 0.5),
                predicted_label=p["predicted_label"],
                anomaly_score=value,
                model_version=p["model_version"],
                threshold=0.5,
                model_sha256=weights,
                inference_utc=utcnow(),
                test_set_used_for_training=False,
            )
        )
    write_rows(OUT / "predictions.jsonl", preds)
    metrics = grouped(preds)
    metrics.update(
        dataset_id="D05",
        dataset_version=VERSION,
        source_doi=DOI,
        source="https://zenodo.org/records/4740355",
        model_version=preds[0]["model_version"],
        weights_sha256=weights,
        model="fixed D04 CNN / STFT + log-Mel",
        n_fft=1024,
        hop_length=256,
        n_mels=64,
        feature_shape=[1, 64, 64],
        device="CPU",
        torch=torch.__version__,
        sklearn=sklearn.__version__,
        threshold=0.5,
        AUPRC_method="average_precision_score, anomaly=1",
        adaptation=False,
        predictions_sha256=digest((OUT / "predictions.jsonl").read_bytes()),
        started_at_utc=started,
        completed_at_utc=utcnow(),
    )
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf8")
    with (OUT / "groups.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        cols = list(score(preds))
        w.writerow(["group"] + cols)
        for k in ["by_domain", "by_section", "by_domain_section"]:
            for key, row in metrics[k].items():
                w.writerow([key] + [row[col] for col in cols])
    failures = []
    for r in preds:
        if r["prediction"] != r["label"]:
            issue = "false_positive" if r["prediction"] else "false_negative"
            failures.append(
                dict(
                    badcase_id="BC_" + r["case_id"],
                    dataset_id="D05",
                    case_id=r["case_id"],
                    problem_type=issue,
                    input_sample=r["input_path"],
                    domain=r["domain"],
                    section=r["section"],
                    source_sha256=r["source_sha256"],
                    source_path=r["source_path"],
                    model_version=r["model_version"],
                    model_sha256=weights,
                    created_at=r["inference_utc"],
                    ground_truth=r["source_label"],
                    expected_output=r["label"],
                    actual_output={
                        "anomaly_score": r["anomaly_score"],
                        "prediction": r["prediction"],
                        "threshold": 0.5,
                    },
                    log="experiments/d05/predictions.jsonl",
                    review_status="pending_human_review",
                    root_cause="标签与固定阈值判断不符。原模型跨数据集后分数分布可能改变，具体机制尚待复核。",
                    improvement_direction="在独立验证集检查各分区的分数分布并校准阈值。保持这批测试样本冻结。",
                )
            )
    write_rows(OUT / "badcases.jsonl", failures)
    print(json.dumps(metrics, indent=2))
    verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recompute", action="store_true", help="Only check and score existing predictions"
    )
    if parser.parse_args().recompute:
        verify()
    else:
        evaluate()
