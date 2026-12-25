"""Validation-only calibration of the review policy on explicitly simulated associations."""

from __future__ import annotations
from collections import Counter
import math, random
from algorithms.common import CONFIG, RUNS, ROOT, sha, read, rows, write, utc, revision

TARGET = RUNS / "GATE"
PATHS = {
    "vision": RUNS / "D03/validation.jsonl",
    "vision_split": RUNS / "D03/partitions.jsonl",
    "casting_cut": RUNS / "D03/selection.json",
    "audio": RUNS / "D04c/calibration_scores.jsonl",
    "audio_manifest": RUNS / "D04/calibration_manifest.jsonl",
    "audio_cut": RUNS / "D04c/calibration.json",
    "fusion": CONFIG / "fusion.json",
    "diagnosis": CONFIG / "diagnosis.json",
}


def validation_pairs():
    cfg = read(PATHS["fusion"])
    cal = read(PATHS["audio_cut"])["params"]
    vis = read(PATHS["casting_cut"])["threshold"]
    aud = {r["case_id"]: r for r in rows(PATHS["audio_manifest"])}
    partition = {r["input"]: r for r in rows(PATHS["vision_split"]) if r["split"] == "validation"}
    images = sorted(rows(PATHS["vision"]), key=lambda r: r["input"])
    if (
        len(partition) != len(images)
        or {x["input"] for x in images} != set(partition)
        or any(partition[i["input"]]["label"] != i["label"] for i in images)
    ):
        raise ValueError("D03 validation rows do not match frozen membership")
    # Use exactly one +6dB observation of each distinct calibration recording.
    audio = sorted(
        [r for r in rows(PATHS["audio"]) if aud[r["id"]]["snr_db"] == 6], key=lambda r: r["id"]
    )
    if (
        len(audio) != 128
        or len({aud[r["id"]]["source_path"] for r in audio}) != 128
        or any(aud[r["id"]]["label"] != r["label"] for r in audio)
    ):
        raise ValueError("D04 calibration sources must be unique and match labels")
    rng = random.Random(cfg["seed"])
    images_by_label = {i: [r for r in images if r["label"] == i] for i in [0, 1]}
    for group in images_by_label.values():
        rng.shuffle(group)
    pairs = []
    for a in [0, 1]:
        group = [r for r in audio if r["label"] == a]
        rng.shuffle(group)
        for i, z in enumerate(group):
            v = i % 2
            pic = images_by_label[v].pop()
            vp = pic["probability"]
            ap = 1 / (1 + math.exp(-z["score"] * cal["coef"] - cal["bias"]))
            vng = int(vp >= vis)
            ang = int(z["score"] >= cal["threshold"])
            vc = vp if vng else 1 - vp
            ac = ap if ang else 1 - ap
            pairs.append(
                dict(
                    pairing_type="synthetic",
                    split="validation",
                    visual=pic["input"],
                    audio=z["id"],
                    visual_truth=v,
                    audio_truth=a,
                    visual_ng=vng,
                    audio_ng=ang,
                    visual_confidence=vc,
                    audio_confidence=ac,
                    combined=round(vc * cfg["visual_weight"] + ac * cfg["audio_weight"], 8),
                )
            )
    return pairs


def describe(pairs, t, low):
    # Screen unanimous ratings only. A conflicting, incomplete or low-confidence observation always needs review.
    allowed = [
        r
        for r in pairs
        if r["visual_ng"] == r["audio_ng"]
        and min(r["visual_confidence"], r["audio_confidence"], r["combined"]) >= t
    ]
    false_ok = sum(
        not r["visual_ng"] and bool(r["visual_truth"] or r["audio_truth"]) for r in allowed
    )
    false_ng = sum(r["visual_ng"] and not (r["visual_truth"] or r["audio_truth"]) for r in allowed)
    return dict(
        min_confidence=t,
        eligible=len(allowed),
        review=len(pairs) - len(allowed),
        incorrect_ok=false_ok,
        incorrect_ng=false_ng,
        below_forced_threshold=sum(x["combined"] < low for x in pairs),
    )


def calibrate():
    pairs = validation_pairs()
    cfg = read(PATHS["diagnosis"])
    threshold = cfg["min_confidence"]
    low = cfg["force_review_below"]
    if not 0 <= low < threshold <= 1 or threshold != read(PATHS["fusion"])["min_confidence"]:
        raise ValueError("Review thresholds are inconsistent")
    checks = [
        describe(pairs, t, low) for t in sorted({threshold, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99})
    ]
    accepted = [
        q for q in checks if q["incorrect_ok"] == 0 and q["incorrect_ng"] == 0 and q["eligible"]
    ]
    selected = (
        min(accepted, key=lambda q: (-q["eligible"], q["min_confidence"]))["min_confidence"]
        if accepted
        else None
    )
    return pairs, dict(
        work_order="03",
        subtask="03-4",
        experiment_id="GATE-wo03-v1",
        pairing_type="synthetic",
        split="validation",
        sources={p.relative_to(ROOT).as_posix(): sha(p) for p in PATHS.values()},
        groups=dict(Counter("V%dA%d" % (r["visual_truth"], r["audio_truth"]) for r in pairs)),
        n=len(pairs),
        rule="At or above 0.80, maximize eligible unanimous recommendations with zero observed mistakes. Prefer lower thresholds on ties.",
        candidate_results=checks,
        selected=selected,
        configured=threshold,
        forced_review_below=low,
        production_release=False,
        scope="模拟验证关联。来自单模态验证和校准集，用于复核规则校准，不作为独立测试。固定下限 0.60 为建议保护值。工位标定、误判成本和人工复核仍待客户确认。",
    )


if __name__ == "__main__":
    pairs, result = calibrate()
    write(TARGET / "validation.jsonl", pairs)
    write(TARGET / "summary.json", dict(result, git=revision(), utc=utc()))
    print(result["candidate_results"])
    print("selected", result["selected"])
