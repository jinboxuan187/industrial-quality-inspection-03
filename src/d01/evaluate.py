"""Run inference on the immutable source test partition and recompute class-wise AP."""

from pathlib import Path
import argparse, csv, json, time, hashlib
import os
from collections import defaultdict
import cv2
import numpy as np
import torch
from sklearn.metrics import precision_recall_curve, auc

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parents[2] / "experiments/D01/runtime/ultralytics"),
)
from ultralytics import YOLO
from train import ROOT, DATA, MODEL, EXP, decode, encode_pair, CLASSES
from recompute_metrics import calculate as recalculate_saved_predictions


def ap_one(gt, pred, thr=0.5):
    """Greedy confidence-ranked same-class IoU matching; return AP, TP/FN/FP lists."""
    n_gt = sum(len(x) for x in gt.values())
    preds = sorted(pred, key=lambda x: -x["confidence"])
    matched = {k: set() for k in gt}
    tp = []
    fp = []
    for d in preds:
        boxes = gt.get(d["class_id"], [])
        if boxes:
            ious = []
            for j, g in enumerate(boxes):
                x = max(0, min(d["box"][2], g[2]) - max(d["box"][0], g[0]))
                y = max(0, min(d["box"][3], g[3]) - max(d["box"][1], g[1]))
                inter = x * y
                union = max(
                    1,
                    (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])
                    + (g[2] - g[0]) * (g[3] - g[1])
                    - inter,
                )
                ious.append((inter / union, j))
            value, j = max(ious, default=(0, -1))
        else:
            value, j = 0, -1
        ok = value >= thr and j not in matched.get(d["class_id"], set())
        tp.append(int(ok))
        fp.append(int(not ok))
        if ok:
            matched[d["class_id"]].add(j)
    ctp = np.cumsum(tp)
    cfp = np.cumsum(fp)
    rec = ctp / max(n_gt, 1)
    prec = ctp / np.maximum(ctp + cfp, 1)
    return (
        auc(np.r_[0, rec, 1], np.r_[0, np.maximum.accumulate(prec[::-1])[::-1], 0]) if n_gt else 0,
        sum(tp),
        sum(fp),
        n_gt - sum(tp),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path.home() / "Desktop/DeepPCB-master/PCBData")
    p.add_argument("--weights", type=Path, default=MODEL / "best.pt")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.7)
    a = p.parse_args()
    records = []
    for line in (a.source / "test.txt").read_text().splitlines():
        if line.strip():
            im, ann = line.split()
            records.append((im, ann))
    dev = {
        x.split("/")[0]
        for line in (a.source / "trainval.txt").read_text().splitlines()
        if line.strip()
        for x in [line.split()[0]]
    }
    records = [r for r in records if r[0].split("/")[0] not in dev]
    model = YOLO(str(a.weights))
    model_digest = hashlib.sha256(a.weights.read_bytes()).hexdigest()
    allpred = []
    allgt = []
    cases = []
    images = []
    start = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    gt_count = defaultdict(int)
    pred_count = defaultdict(int)
    for idx, (im, ann) in enumerate(records, 1):
        ip = a.source / Path(im).with_name(Path(im).stem + "_test.jpg")
        apth = a.source / ann
        test = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
        ref = cv2.imread(str(ip.with_name(Path(im).stem + "_temp.jpg")), cv2.IMREAD_GRAYSCALE)
        if test is None or ref is None:
            raise ValueError(f"missing source image {im}")
        source_boxes = [
            list(map(int, x.split())) for x in apth.read_text().splitlines() if x.strip()
        ]
        truth = defaultdict(list)
        for x, y, xx, yy, c in source_boxes:
            truth[c - 1].append([x, y, xx, yy])
            gt_count[c - 1] += 1
        # Keep a low-confidence floor for the precision-recall curve. The
        # operating point is filtered separately at the deployment threshold.
        device = 0 if torch.cuda.is_available() else "cpu"
        result = model.predict(
            source=encode_pair(test, ref),
            imgsz=448,
            conf=0.001,
            iou=a.iou,
            verbose=False,
            device=device,
        )[0]
        pr_all = []
        if result.boxes is not None:
            for b in result.boxes.cpu().numpy():
                c = int(b.cls)
                d = dict(
                    class_id=c,
                    class_name=CLASSES[c],
                    confidence=float(b.conf),
                    box=[round(float(x), 2) for x in b.xyxy[0]],
                )
                pr_all.append(d)
                pred_count[c] += 1
        pr = [d for d in pr_all if d["confidence"] >= a.conf]
        for d in pr_all:
            d.update(case_id=Path(im).stem, group=im.split("/")[0])
        allpred.extend(pr)
        allgt.append((Path(im).stem, truth, pr_all, pr))
        target = truth
        best = []
        # False positives plus missed ground truth boxes
        pairs = []
        for d in pr:
            c = d["class_id"]
            gt = target.get(c, [])
            ov = []
            for j, g in enumerate(gt):
                x = max(0, min(d["box"][2], g[2]) - max(d["box"][0], g[0]))
                y = max(0, min(d["box"][3], g[3]) - max(d["box"][1], g[1]))
                inter = x * y
                union = max(
                    1,
                    (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])
                    + (g[2] - g[0]) * (g[3] - g[1])
                    - inter,
                )
                ov.append((inter / union, j))
            v, j = max(ov, default=(0, -1))
            pairs.append((v >= 0.5, j, d, v))
        used = set()
        for ok, j, d, v in sorted(pairs, key=lambda z: -z[2]["confidence"]):
            ok = ok and (d["class_id"], j) not in used
            if ok:
                used.add((d["class_id"], j))
            else:
                cases.append(
                    dict(
                        case_id=Path(im).stem,
                        kind="false_positive",
                        class_name=d["class_name"],
                        confidence=d["confidence"],
                        predicted_box=d["box"],
                        best_iou=round(v, 4),
                        source_image=str(ip),
                        annotation=str(apth),
                        reason="预测框无同类GT达到IoU 0.50，或该GT已匹配",
                        model="D01 YOLOv8n fine-tuned",
                    )
                )
        for c, boxes in truth.items():
            for j, g in enumerate(boxes):
                if (c, j) not in used:
                    cases.append(
                        dict(
                            case_id=Path(im).stem,
                            kind="missed_gt",
                            class_name=CLASSES[c],
                            ground_truth_box=g,
                            source_image=str(ip),
                            annotation=str(apth),
                            reason="无同类预测框达到IoU 0.50",
                            model="D01 YOLOv8n fine-tuned",
                        )
                    )
    metrics = {}
    for c, name in enumerate(CLASSES):
        rows = [(i, g, p, op) for i, g, p, op in allgt]
        n = sum(len(g.get(c, [])) for _, g, _, _ in rows)
        pred = [d for _, _, ds, _ in rows for d in ds if d["class_id"] == c]
        pred.sort(key=lambda x: -x["confidence"])
        used = set()
        tp = []
        fp = []
        for d in pred:
            image_gt = next(g for i, g, ds, op in rows if i == d["case_id"])
            boxes = image_gt.get(c, [])
            vals = []
            for j, g in enumerate(boxes):
                x = max(0, min(d["box"][2], g[2]) - max(d["box"][0], g[0]))
                y = max(0, min(d["box"][3], g[3]) - max(d["box"][1], g[1]))
                it = x * y
                un = max(
                    1,
                    (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])
                    + (g[2] - g[0]) * (g[3] - g[1])
                    - it,
                )
                vals.append((it / un, j))
            ov, j = max(vals, default=(0, -1))
            key = (d["case_id"], j)
            yes = ov >= 0.5 and key not in used
            tp.append(int(yes))
            fp.append(int(not yes))
            if yes:
                used.add(key)
        ctp = np.cumsum(tp)
        cfp = np.cumsum(fp)
        recall = ctp / max(n, 1)
        precision = ctp / np.maximum(ctp + cfp, 1)
        ap50 = (
            auc(np.r_[0, recall, 1], np.r_[0, np.maximum.accumulate(precision[::-1])[::-1], 0])
            if n
            else float("nan")
        )
        # COCO-style 0.50:0.95, same greedy confidence ranking
        aps = []
        for threshold in np.arange(0.5, 0.951, 0.05):
            used = set()
            ts = []
            fs = []
            for d in pred:
                g = next(g for i, g, ds, op in rows if i == d["case_id"]).get(c, [])
                vals = []
                for j, q in enumerate(g):
                    x = max(0, min(d["box"][2], q[2]) - max(d["box"][0], q[0]))
                    y = max(0, min(d["box"][3], q[3]) - max(d["box"][1], q[1]))
                    it = x * y
                    un = max(
                        1,
                        (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])
                        + (q[2] - q[0]) * (q[3] - q[1])
                        - it,
                    )
                    vals.append((it / un, j))
                ov, j = max(vals, default=(0, -1))
                key = (d["case_id"], j)
                yes = ov >= threshold and key not in used
                ts.append(int(yes))
                fs.append(int(not yes))
                if yes:
                    used.add(key)
            rr = np.cumsum(ts) / max(n, 1)
            qq = np.cumsum(ts) / np.maximum(np.cumsum(ts) + np.cumsum(fs), 1)
            aps.append(
                auc(np.r_[0, rr, 1], np.r_[0, np.maximum.accumulate(qq[::-1])[::-1], 0])
                if n
                else float("nan")
            )
        operating = [(d, t, f) for d, t, f in zip(pred, tp, fp) if d["confidence"] >= a.conf]
        total_tp = int(sum(t for _, t, _ in operating))
        total_fp = int(sum(f for _, _, f in operating))
        total_fn = n - total_tp
        prc = total_tp / max(1, total_tp + total_fp)
        rec = total_tp / max(1, n)
        metrics[name] = dict(
            ground_truth_boxes=n,
            predictions=len(operating),
            precision=prc,
            recall=rec,
            f1=2 * prc * rec / max(1e-12, prc + rec),
            AP50=ap50,
            AP50_95=float(np.nanmean(aps)),
            TP=total_tp,
            FP=total_fp,
            FN=total_fn,
        )
    metrics["overall"] = dict(
        mAP50=float(np.mean([metrics[c]["AP50"] for c in CLASSES])),
        mAP50_95=float(np.mean([metrics[c]["AP50_95"] for c in CLASSES])),
        precision=sum(x["TP"] for x in metrics.values() if isinstance(x, dict) and "TP" in x)
        / max(
            1, sum(x["TP"] + x["FP"] for x in metrics.values() if isinstance(x, dict) and "TP" in x)
        ),
        recall=sum(x["TP"] for x in metrics.values() if isinstance(x, dict) and "TP" in x)
        / max(
            1,
            sum(
                x["ground_truth_boxes"]
                for x in metrics.values()
                if isinstance(x, dict) and "TP" in x
            ),
        ),
    )
    pr = metrics["overall"]
    pr["F1"] = 2 * pr["precision"] * pr["recall"] / max(1e-12, pr["precision"] + pr["recall"])
    EXP.mkdir(parents=True, exist_ok=True)
    meta = (
        json.loads((EXP / "train_meta.json").read_text())
        if (EXP / "train_meta.json").exists()
        else {}
    )
    with (EXP / "predictions.jsonl").open("w", encoding="utf8") as f:
        for img, g, ds, op in allgt:
            f.write(
                json.dumps(
                    dict(
                        case_id=img,
                        gt={CLASSES[k]: v for k, v in g.items()},
                        predictions=ds,
                        operating_predictions=op,
                        source_image=str(
                            next(
                                a.source / Path(x).with_name(Path(x).stem + "_test.jpg")
                                for x, y in records
                                if Path(x).stem == img
                            )
                        ),
                    ),
                    ensure_ascii=False,
                )
                + "\n"
            )
    # Canonical metrics are computed from the just-written file so that the
    # independent recompute command follows the exact same code path.
    metrics = recalculate_saved_predictions(
        [
            json.loads(line)
            for line in (EXP / "predictions.jsonl").read_text(encoding="utf8").splitlines()
        ]
    )
    (EXP / "metrics.json").write_text(
        json.dumps(
            dict(
                dataset_version="DeepPCB-local-1500-v1",
                model="YOLOv8n fine-tuned",
                weights_sha256=model_digest,
                source_groups=sorted({x[0].split("/")[0] for x in records}),
                test_images=len(records),
                metrics=metrics,
                thresholds=dict(confidence=a.conf, iou_nms=a.iou, match_iou=0.5),
                test_device=device,
                training=meta,
                start=start,
                end=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
    by_case = {i: g for i, g, ds, op in allgt}
    for ix, case in enumerate(cases, 1):
        relevant = by_case[case["case_id"]]
        class_id = CLASSES.index(case["class_name"])
        case["badcase_id"] = f"D01_BC_{ix:04d}"
        case["dataset_version"] = "DeepPCB-local-1500-v1"
        case["model_version"] = "YOLOv8n-DeepPCB-12e-" + model_digest[:12]
        case["model_sha256"] = model_digest
        case["test_parameters"] = {
            "image_size": 448,
            "confidence": a.conf,
            "nms_iou": a.iou,
            "match_iou": 0.5,
        }
        case["ground_truth"] = relevant.get(class_id, [])
        case["expected_output"] = {
            "must_detect": True,
            "class_name": case["class_name"],
            "class_boxes": relevant.get(class_id, []),
        }
        case["actual_output"] = [
            d
            for d in next(op for i, g, ds, op in allgt if i == case["case_id"])
            if d["class_id"] == class_id
        ]
        case["ai_analysis_status"] = "draft_needs_human_review"
        case["root_cause"] = "verified observation only: " + (
            "no qualifying same-class prediction at IoU 0.50"
            if case["kind"] == "missed_gt"
            else "same-class IoU below 0.50 or GT was assigned to a higher-confidence detection"
        )
        case["root_cause_hypotheses"] = (
            "unverified: small target, local texture similarity, category confusion, or box regression error; inspect crop and patch-level predictions before concluding"
        )
    (EXP / "badcases.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in cases), encoding="utf8"
    )
    print(json.dumps(metrics["overall"], indent=2))
    print("predictions", len(allpred), "cases", len(cases), flush=True)


if __name__ == "__main__":
    main()
