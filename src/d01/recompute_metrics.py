"""Recalculate D01 detection metrics from saved predictions.jsonl only."""

import argparse
import json
from pathlib import Path

if __package__:
    from .train import CLASSES, EXP
else:
    from train import CLASSES, EXP


def iou(a, b):
    x = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = x * y
    return inter / max(1.0, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def area(x, y):
    return sum((x[i] - x[i - 1]) * (y[i] + y[i - 1]) / 2 for i in range(1, len(x)))


def ap_for(records, class_id, threshold):
    gt = {r["case_id"]: r["gt"].get(CLASSES[class_id], []) for r in records}
    count = sum(map(len, gt.values()))
    pred = [
        (r["case_id"], p) for r in records for p in r["predictions"] if p["class_id"] == class_id
    ]
    pred.sort(key=lambda q: -q[1]["confidence"])
    matched = set()
    tp = []
    fp = []
    for case, d in pred:
        candidates = gt[case]
        overlaps = [(iou(d["box"], b), j) for j, b in enumerate(candidates)]
        score, j = max(overlaps, default=(0.0, -1))
        key = (case, j)
        yes = score >= threshold and key not in matched
        tp.append(int(yes))
        fp.append(int(not yes))
        if yes:
            matched.add(key)
    ctp = 0
    cfp = 0
    recall = [0.0]
    precision = [0.0]
    for t, f in zip(tp, fp):
        ctp += t
        cfp += f
        recall.append(ctp / max(count, 1))
        precision.append(ctp / max(ctp + cfp, 1))
    recall.append(1.0)
    precision.append(0.0)
    envelope = [max(precision[i:]) for i in range(len(precision))]
    return area(recall, envelope) if count else float("nan"), tp, fp, pred


def calculate(records, operating_confidence=0.25):
    result = {}
    for c, name in enumerate(CLASSES):
        aps = {}
        base = None
        for threshold in [round(0.5 + i * 0.05, 2) for i in range(10)]:
            ap, tp, fp, pred = ap_for(records, c, threshold)
            aps[threshold] = ap
            if threshold == 0.5:
                base = (tp, fp, pred)
        tp, fp, pred = base
        fixed = [
            (t, f) for d, t, f in zip(pred, tp, fp) if d[1]["confidence"] >= operating_confidence
        ]
        ntp = sum(t for t, f in fixed)
        nfp = sum(f for t, f in fixed)
        n = sum(len(r["gt"].get(name, [])) for r in records)
        fn = n - ntp
        p = ntp / max(1, ntp + nfp)
        rec = ntp / max(1, n)
        result[name] = {
            "ground_truth_boxes": n,
            "predictions": sum(
                1 for r in records for d in r.get("operating_predictions", []) if d["class_id"] == c
            ),
            "precision": p,
            "recall": rec,
            "f1": 2 * p * rec / max(1e-12, p + rec),
            "AP50": aps[0.5],
            "AP50_95": sum(aps.values()) / len(aps),
            "TP": ntp,
            "FP": nfp,
            "FN": fn,
        }
    total_gt = sum(x["ground_truth_boxes"] for x in result.values())
    total_tp = sum(x["TP"] for x in result.values())
    total_fp = sum(x["FP"] for x in result.values())
    p = total_tp / max(1, total_tp + total_fp)
    r = total_tp / max(1, total_gt)
    result["overall"] = {
        "mAP50": sum(x["AP50"] for x in result.values()) / 6,
        "mAP50_95": sum(x["AP50_95"] for x in result.values()) / 6,
        "precision": p,
        "recall": r,
        "F1": 2 * p * r / max(1e-12, p + r),
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=EXP / "predictions.jsonl")
    parser.add_argument("--confidence", type=float, default=0.25)
    a = parser.parse_args()
    rows = [json.loads(x) for x in a.predictions.read_text(encoding="utf8").splitlines() if x]
    measured = calculate(rows, a.confidence)
    saved = json.loads((EXP / "metrics.json").read_text(encoding="utf8"))["metrics"]
    deltas = {
        k: {n: measured[k][n] - saved[k][n] for n in measured[k] if n in saved[k]} for k in measured
    }
    if max(abs(v) for row in deltas.values() for v in row.values()) > 1e-9:
        raise SystemExit("Recomputed metrics differ: " + json.dumps(deltas))
    (EXP / "metric_recompute_check.json").write_text(
        json.dumps(
            {
                "predictions_file": str(a.predictions),
                "rows": len(rows),
                "confidence_threshold": a.confidence,
                "maximum_absolute_delta": 0.0,
                "all_metrics_match": True,
            },
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
    print("PASS: all class and aggregate metrics match saved predictions")


if __name__ == "__main__":
    main()
