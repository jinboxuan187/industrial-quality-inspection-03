"""Keep the exact WO02 screw masks, interpolation, pixel resolution and AUPRO procedure."""

from algorithms.vision.anomaly import *
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    recall_score,
    confusion_matrix,
    precision_score,
)
from src.d02 import au_pro

BASE = data_root("D02") / "screw"


def mask(p):
    if p.parent.name == "good":
        return np.zeros((224, 224), np.uint8)
    q = BASE / "ground_truth" / p.parent.name / (p.stem + "_mask.png")
    g = cv2.imdecode(np.frombuffer(q.read_bytes(), np.uint8), 0)
    return cv2.resize((g > 0).astype(np.uint8), (224, 224), interpolation=cv2.INTER_NEAREST)


def test():
    ck = read(OUT / "fit.json")
    assert ck["weight"] == sha(BANK) and ck["backbone"] == sha(BACKBONE)
    paths = sorted((BASE / "test").glob("*/*.png"))
    assert len(paths) == 160
    bank, threshold = memory()
    records = []
    maps = []
    (OUT / "maps").mkdir(exist_ok=True)
    for batch, x in batches(paths):
        grids, scores = distances(extract(x), bank)
        for p, grid, s in zip(batch, grids, scores):
            case = "screw_test_" + p.parent.name + "_" + p.stem
            heat = map_at(grid, 224)
            maps.append(heat)
            y, x = np.unravel_index(heat.argmax(), heat.shape)
            m = mask(p)
            loc = bool(m[y, x]) if m.max() else None
            records.append(
                dict(
                    case_id=case,
                    input=p.relative_to(BASE).as_posix(),
                    label=int(p.parent.name != "good"),
                    anomaly_score=float(s),
                    prediction=int(s >= threshold),
                    threshold=threshold,
                    peak_xy=[int(x), int(y)],
                    peak_inside_mask=loc,
                    model_version=CFG["model_version"],
                )
            )
            display = cv2.applyColorMap(
                np.clip(heat / max(threshold, 1e-6) * 230, 0, 255).astype("uint8"),
                cv2.COLORMAP_TURBO,
            )
            (OUT / "maps" / (case + ".png")).write_bytes(cv2.imencode(".png", display)[1].tobytes())
    np.savez_compressed(OUT / "maps.npz", maps=np.array(maps))
    write(OUT / "predictions.jsonl", records)
    recompute()


def recompute():
    records = rows(OUT / "predictions.jsonl")
    base = rows(ROOT / "experiments/d02/predictions.jsonl")
    assert len(records) == 160 and {(r["case_id"], r["label"]) for r in records} == {
        (x["case_id"], x["ground_truth"]) for x in base
    }
    masks = [mask(BASE / r["input"]) for r in records]
    heat = np.load(OUT / "maps.npz")["maps"]
    assert heat.shape == (160, 224, 224)
    y = np.array([r["label"] for r in records])
    p = np.array([r["prediction"] for r in records])
    s = np.array([r["anomaly_score"] for r in records])
    px = np.asarray(masks).ravel()
    stats = dict(
        n_test=len(y),
        image_AUROC=float(roc_auc_score(y, s)),
        image_AUPRC=float(average_precision_score(y, s)),
        image_recall=float(recall_score(y, p)),
        image_precision=float(precision_score(y, p, zero_division=0)),
        image_f1=float(f1_score(y, p)),
        confusion=confusion_matrix(y, p).tolist(),
        pixel_AUROC=float(roc_auc_score(px, heat.ravel())),
        pixel_AUPRC=float(average_precision_score(px, heat.ravel())),
        peak_hit=float(np.mean([r["peak_inside_mask"] for r in records if r["label"]])),
    )
    print("scored", stats, flush=True)
    stats["AUPRO@FPR0.3"] = au_pro(heat, masks)
    bad = []
    for r in records:
        fail = r["prediction"] != r["label"]
        miss = r["peak_inside_mask"] is False
        if fail or miss:
            bad.append(
                dict(
                    case_id=r["case_id"],
                    error=("FN" if r["label"] else "FP") if fail else "localization",
                    peak_off_target=miss,
                    score=r["anomaly_score"],
                    analysis="复查螺纹边缘、反光与表面细微异常的响应，峰值落点对照像素标注，不能把热力图当作 GT。",
                )
            )
    write(OUT / "badcases.jsonl", bad)
    baseline = read(ROOT / "experiments/d02/metrics.json")
    fit = read(OUT / "fit.json")
    record(
        "D02",
        "03-1",
        CFG,
        fit["split"],
        [BACKBONE, BANK],
        stats,
        dict(
            threshold=fit["threshold"],
            badcase_count=len(bad),
            baseline={
                k: baseline[k]
                for k in (
                    "image_AUROC",
                    "pixel_AUROC",
                    "image_AUPRC",
                    "pixel_AUPRC",
                    "AUPRO@FPR0.3",
                )
            },
            maps_sha=sha(OUT / "maps.npz"),
        ),
    )
    print(stats, flush=True)


if __name__ == "__main__":
    test()
