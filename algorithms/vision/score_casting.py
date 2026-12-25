"""Release evaluation for casting. Calibrate solely on WO03 validation, then freeze."""

import os
from algorithms.vision.casting import *
from algorithms.common import rows, write, RUNS, sha, record, revision
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)

OUT = RUNS / "D03"


def metrics(y, p, threshold):
    scores = np.asarray(p)
    labels = np.asarray(y)
    pred = (scores >= threshold).astype(int)
    return dict(
        n=len(y),
        accuracy=float(accuracy_score(labels, pred)),
        precision_NG=float(precision_score(labels, pred, zero_division=0)),
        recall_NG=float(recall_score(labels, pred)),
        f1_NG=float(f1_score(labels, pred)),
        macro_f1=float(f1_score(labels, pred, average="macro")),
        roc_auc_NG=float(roc_auc_score(labels, scores)),
        confusion_matrix_true_OK_NG=confusion_matrix(labels, pred, labels=[0, 1]).tolist(),
        threshold=float(threshold),
    )


def validation():
    splits = partition()
    x, y = load_data(splits["validation"])
    pred = np.concatenate([infer_batch(b)[0] for b in x.split(16)])
    t = y.numpy()
    # Cost of a missed nonconformity is twice that of a false alarm. Prefer 0.5 when tied.
    candidates = [0.50, 0.40, 0.30, 0.20, 0.10, 0.05, 0.02]
    records = [metrics(t, pred, c) for c in candidates]

    def objective(r):
        a, b = r["confusion_matrix_true_OK_NG"]
        return 2 * b[0] + a[1]

    choice = min(records, key=objective)
    write(
        OUT / "selection.json",
        {
            "split": "validation",
            "git": revision(),
            "threshold": choice["threshold"],
            "candidates": records,
            "objective": "min(2*FN+FP), closest to 0.5 on ties",
            "sha": [sha(WEIGHTS / (name + "-casting.pt")) for name in CFG["architectures"]],
        },
    )
    write(
        OUT / "validation.jsonl",
        [
            dict(input=r["input"], label=int(r["label"]), probability=float(s))
            for r, s in zip(splits["validation"], pred)
        ],
    )
    print("validation", choice, flush=True)


def test():
    sel = read(OUT / "selection.json")
    thr = sel["threshold"]
    assert sel["sha"] == [sha(WEIGHTS / (name + "-casting.pt")) for name in CFG["architectures"]]
    sample = partition()["test"]
    x, y = load_data(sample)
    scores = np.concatenate([infer_batch(b)[0] for b in x.split(16)])
    predictions = [
        dict(
            case_id=Path(r["input"]).stem,
            **r,
            ng_probability=float(p),
            prediction=int(p >= thr),
            model_version=CFG["model_version"],
        )
        for r, p in zip(sample, scores)
    ]
    write(OUT / "predictions.jsonl", predictions)
    recompute()


def recompute():
    records = rows(OUT / "predictions.jsonl")
    baseline = rows(ROOT / "experiments/d03/predictions.jsonl")
    assert len(records) == 715 and {(r["case_id"], r["label"]) for r in records} == {
        (r["case_id"], r["ground_truth"]) for r in baseline
    }
    threshold = read(OUT / "selection.json")["threshold"]
    stats = metrics(
        [r["label"] for r in records], [r["ng_probability"] for r in records], threshold
    )
    base = metrics(
        [r["ground_truth"] for r in baseline], [r["ng_probability"] for r in baseline], 0.5
    )
    bad = []
    for cohort, data in [("WO02", baseline), ("WO03", records)]:
        for r in data:
            val = r.get("ground_truth", r.get("label"))
            if r["prediction"] != val:
                bad.append(
                    dict(
                        stage=cohort,
                        case_id=r["case_id"],
                        error="FN" if val else "FP",
                        label=val,
                        ng_probability=r["ng_probability"],
                        reason="只有图级标签。核对边缘对比度、遮挡和局部纹理，需人工确认物理原因。",
                    )
                )
    write(OUT / "badcases.jsonl", bad)
    record(
        "D03",
        "03-1",
        CFG,
        read(OUT / "fit.json")["splits"],
        [WEIGHTS / (n + "-casting.pt") for n in CFG["architectures"]],
        stats,
        dict(
            baseline=base,
            selection=read(OUT / "selection.json"),
            badcase_count=len([b for b in bad if b["stage"] == "WO03"]),
            near_duplicates_pending=read(ROOT / "experiments/d03/audit.json")[
                "near_duplicate_candidates_phash_hamming_le_2"
            ],
        ),
    )
    print("Test", stats, flush=True)


if __name__ == "__main__":
    validation()
    test()
