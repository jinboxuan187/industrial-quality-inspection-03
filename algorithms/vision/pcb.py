"""Validation-only selection between single-scale and multi-view PCB detectors."""

from __future__ import annotations
from functools import lru_cache
from collections import defaultdict
import os, cv2, torch, numpy as np
from algorithms.common import (
    ROOT,
    WEIGHTS,
    RUNS,
    CONFIG,
    TMP,
    read,
    rows,
    write,
    data_root,
    sha,
    record,
    revision,
)
from src.d01.train import CLASSES, encode_pair, decode
from src.d01.recompute_metrics import calculate, iou

CFG = read(CONFIG / "D01.json")
OUT = RUNS / "D01"
PAR = CFG["inference"]


@lru_cache(maxsize=2)
def detect_model(which):
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(TMP / "yolo"))
    from ultralytics import YOLO

    return YOLO(str(WEIGHTS / "pcb.pt" if which == "ms" else ROOT / "models/D01/best.pt"))


def raw_predictions(images, which, size, flip):
    preds = detect_model(which).predict(
        source=[np.ascontiguousarray(im[:, ::-1] if flip else im) for im in images],
        imgsz=size,
        conf=PAR["floor"],
        iou=PAR["iou"],
        verbose=False,
        device=0 if torch.cuda.is_available() else "cpu",
    )
    result = []
    for pred in preds:
        item = []
        for x1, y1, x2, y2, conf, c in pred.boxes.data.cpu().tolist():
            if flip:
                x1, x2 = 640 - x2, 640 - x1
            item.append((int(c), conf, [x1, y1, x2, y2]))
        result.append(item)
    return result


def consensus(predictions):
    # Cluster predictions only within class. One vote per transformed view and per object.
    grouped = defaultdict(list)
    for i, items in enumerate(predictions):
        for c, s, b in items:
            grouped[c].append((s, i, b))
    result = []
    for c, boxes in grouped.items():
        clusters = []
        for s, k, b in sorted(boxes, reverse=True):
            overlap, index = max(
                ((iou(cluster[0], b), j) for j, cluster in enumerate(clusters)), default=(0, -1)
            )
            if overlap < 0.5:
                clusters.append([list(b), s, {k}])
                continue
            box, score, seen = clusters[index]
            if k in seen:
                continue
            seen.add(k)
            clusters[index] = [
                [(a * score + y * s) / (score + s) for a, y in zip(box, b)],
                score + s,
                seen,
            ]
        for box, score, seen in clusters:
            conf = score / (0.75 * len(predictions) + 0.25 * len(seen))
            if conf >= PAR["floor"]:
                result.append(
                    dict(
                        class_id=c,
                        class_name=CLASSES[c],
                        confidence=float(conf),
                        box=[round(x, 2) for x in box],
                    )
                )
    return sorted(result, key=lambda r: -r["confidence"])


VIEWS = [
    ("ms", 608, False),
    ("ms", 608, True),
    ("ms", 512, False),
    ("ms", 512, True),
    ("base", 448, False),
    ("base", 448, True),
]


def predict(pairs, views=None):
    if views is None:
        views = read(OUT / "selection.json")["views"]
    images = [encode_pair(a, b) for a, b in pairs]
    packs = [raw_predictions(images, *v) for v in views]
    return [consensus(q) for q in zip(*packs)]


def read_pair(row):
    root = data_root("D01")
    for key, h in [
        ("input", "test_sha256"),
        ("template", "template_sha256"),
        ("annotation", "annotation_sha256"),
    ]:
        if sha(root / row[key]) != row[h]:
            raise ValueError("Source mismatch " + row["id"])
    return tuple(decode((root / row[k]).read_bytes()) for k in ("input", "template"))


def as_row(row, det):
    gt = defaultdict(list)
    for *b, c in row["boxes"]:
        gt[CLASSES[c - 1]].append(b)
    return dict(
        case_id=row["id"],
        input=row["input"],
        template=row["template"],
        gt=gt,
        predictions=det,
        operating_predictions=[d for d in det if d["confidence"] >= PAR["confidence"]],
    )


def subset(records, max_area, small):
    def keep(b):
        return ((b[2] - b[0]) * (b[3] - b[1]) < max_area) == small

    return [
        dict(
            case_id=r["case_id"],
            gt={k: [b for b in v if keep(b)] for k, v in r["gt"].items()},
            **{
                k: [b for b in r[k] if keep(b["box"])]
                for k in ["predictions", "operating_predictions"]
            },
        )
        for r in records
    ]


def select():
    inv = [r for r in rows(ROOT / "datasets/D01/inventory.jsonl") if r["split"] == "val"]
    assert len(inv) == 100
    groups = {
        "single": [0],
        "flip": [0, 1],
        "ms": [0, 1, 2, 3],
        "ensemble": [0, 1, 2, 3, 4, 5],
        "stack": [0, 1, 4, 5],
    }
    cases = {key: [] for key in groups}
    for off in range(0, len(inv), 8):
        batch = inv[off : off + 8]
        images = [encode_pair(*read_pair(r)) for r in batch]
        allviews = [raw_predictions(images, *v) for v in VIEWS]
        for k, ids in groups.items():
            cases[k].extend(
                as_row(r, consensus(d)) for r, d in zip(batch, zip(*(allviews[i] for i in ids)))
            )
    scores = {}
    for k, items in cases.items():
        z = calculate(items)["overall"]
        z["objective"] = 0.5 * z["mAP50"] + 0.2 * z["mAP50_95"] + 0.2 * z["recall"] + 0.1 * z["F1"]
        scores[k] = z
        print(k, z, flush=True)
    key = max(scores, key=lambda x: scores[x]["objective"])
    write(
        OUT / "selection.json",
        dict(
            validation_group="group77000",
            n=len(inv),
            scores=scores,
            selected=key,
            views=[VIEWS[i] for i in groups[key]],
            threshold=PAR["confidence"],
            git=revision(),
            checkpoint=sha(WEIGHTS / "pcb.pt"),
        ),
    )


if __name__ == "__main__":
    select()
