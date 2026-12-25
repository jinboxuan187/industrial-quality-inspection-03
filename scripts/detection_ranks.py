"""Reproduce the original trapezoid AP without distributing DeepPCB boxes.

Only aggregate denominators and ordered match flags leave the local workspace.
To verify IoU matching against licensed annotations, use --local in verify_evidence.
"""

from __future__ import annotations
import numpy as np
from algorithms.common import ROOT, RUNS, read, rows, write

OUT = RUNS / "D01"
RANKS = OUT / "ranked-matches.json"


def summarize(records, classes, ap_for):
    summary = {}
    for idx, name in enumerate(classes):
        n = sum(len(i["gt"].get(name, [])) for i in records)
        bits = []
        for t in range(10):
            _, tp, _, ordered = ap_for(records, idx, round(0.5 + t * 0.05, 2))
            bits.append("".join(str(int(x)) for x in tp))
        summary[name] = dict(
            ground_truth=n, at_cut=sum(p["confidence"] >= 0.25 for _, p in ordered), matches=bits
        )
    return summary


def local_data():
    from algorithms.vision.pcb import subset
    from src.d01.recompute_metrics import CLASSES, ap_for

    original = rows(ROOT / "experiments/D01/predictions.jsonl")
    current = rows(OUT / "predictions.jsonl")
    gt = lambda rec: {x["case_id"]: x["gt"] for x in rec}
    if not (
        len(current) == len(original) == len(gt(current)) == 332 and gt(current) == gt(original)
    ):
        raise ValueError("D01 identifiers or ground truth changed")
    out = {}
    for model, rec in [("optimized", current), ("baseline", original)]:
        out[model] = {}
        for key, part in [
            ("all", rec),
            ("small", subset(rec, 1024, True)),
            ("other", subset(rec, 1024, False)),
        ]:
            out[model][key] = summarize(part, CLASSES, ap_for)
    return out


def aggregate(summary):
    stats = {}
    for name, item in summary.items():
        n = item["ground_truth"]
        idx = item["at_cut"]
        matches = item["matches"]
        if (
            len(matches) != 10
            or len(set(map(len, matches))) != 1
            or not (0 <= idx <= len(matches[0]))
        ):
            raise ValueError("D01 rank dimensions")
        aps = []
        for bits in matches:
            if set(bits) - set("01") or bits.count("1") > n:
                raise ValueError("D01 matches")
            hits = np.fromiter((int(b) for b in bits), dtype=int)
            c = np.cumsum(hits)
            recall = np.r_[0, c / max(n, 1), 1]
            precision = np.r_[0, c / np.arange(1, len(c) + 1), 0]
            envelope = np.maximum.accumulate(precision[::-1])[::-1]
            aps.append(float(np.sum(np.diff(recall) * (envelope[1:] + envelope[:-1]) / 2)))
        tp = matches[0][:idx].count("1")
        p = tp / max(idx, 1)
        r = tp / max(n, 1)
        stats[name] = dict(
            ground_truth_boxes=n,
            predictions=idx,
            precision=p,
            recall=r,
            f1=2 * p * r / max(p + r, 1e-12),
            AP50=aps[0] if n else None,
            AP50_95=float(np.mean(aps)) if n else None,
            TP=tp,
            FP=idx - tp,
            FN=n - tp,
        )
    total = lambda k: sum(m[k] for m in stats.values())
    avg = lambda k: float(np.mean([m[k] for m in stats.values() if m[k] is not None]))
    n = total("ground_truth_boxes")
    p = total("TP") / max(total("predictions"), 1)
    r = total("TP") / n
    return (
        stats,
        dict(
            mAP50=avg("AP50"),
            mAP50_95=avg("AP50_95"),
            precision=p,
            recall=r,
            F1=2 * p * r / max(p + r, 1e-12),
        ),
        n,
    )


if __name__ == "__main__":
    write(RANKS, local_data())
    print("Saved aggregate counts and ranked matches only")
