"""D01 preparation and training. All source files remain read-only."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import shutil
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/D01"
MODEL = ROOT / "models/D01"
EXP = ROOT / "experiments/D01"
CFG = ROOT / "configs/D01.json"
CLASSES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]


def encode_pair(tested, reference):
    """BGR channels are binary test, missing foreground, excess foreground."""
    a = (tested >= 128).astype("uint8") * 255
    b = (reference >= 128).astype("uint8") * 255
    return cv2.merge((a, cv2.subtract(b, a), cv2.subtract(a, b)))


def decode(buf):
    a = cv2.imdecode(np.frombuffer(buf, dtype="uint8"), cv2.IMREAD_GRAYSCALE)
    if a is None or a.shape != (640, 640):
        raise ValueError("not a readable 640x640 image")
    return a


def digest(b):
    return hashlib.sha256(b).hexdigest()


def prepare(root, temp):
    import yaml

    dev_groups = {
        s.split("/")[0] for s in (root / "trainval.txt").read_text().splitlines() if s.strip()
    }
    todo = []
    for source in ("trainval", "test"):
        for line in (root / f"{source}.txt").read_text().splitlines():
            if not line.strip():
                continue
            p, ann = line.split()
            g = p.split("/")[0]
            if source == "trainval":
                split = "val" if g == "group77000" else "train"
            else:
                split = "quarantine" if g in dev_groups else "test"
            todo.append((source, g, Path(p), Path(ann), split))
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            (temp / kind / split).mkdir(parents=True, exist_ok=True)

    def worker(row):
        source, g, img, ann, split = row
        if img.stem != ann.stem or img.parts[0] != ann.parts[0]:
            raise ValueError("annotation mismatch: " + str(ann))
        a, b = [img.with_name(img.stem + suffix + ".jpg") for suffix in ("_test", "_temp")]
        test, ref, txt = [(root / q).read_bytes() for q in (a, b, ann)]
        test_im, ref_im = decode(test), decode(ref)
        boxes = [
            list(map(int, l.split())) for l in txt.decode("utf-8-sig").splitlines() if l.strip()
        ]
        if not boxes or len({tuple(q) for q in boxes}) != len(boxes):
            raise ValueError("empty/duplicate boxes: " + str(ann))
        labels = []
        for x, y, xx, yy, c in boxes:
            if not (0 <= x < xx <= 640 and 0 <= y < yy <= 640 and 1 <= c <= 6):
                raise ValueError("bad box: " + str(ann))
            labels.append(f"{c-1} {(x+xx)/1280} {(y+yy)/1280} {(xx-x)/640} {(yy-y)/640}")
        if split in {"train", "val"}:
            feat = encode_pair(test_im, ref_im)
            (temp / "images" / split / (img.stem + ".png")).write_bytes(
                cv2.imencode(".png", feat)[1].tobytes()
            )
            (temp / "labels" / split / (img.stem + ".txt")).write_text(
                "\n".join(labels) + "\n", encoding="utf8"
            )
        return dict(
            id=img.stem,
            source=source,
            group=g,
            split=split,
            input=a.as_posix(),
            template=b.as_posix(),
            annotation=ann.as_posix(),
            test_sha256=digest(test),
            template_sha256=digest(ref),
            annotation_sha256=digest(txt),
            box_count=len(boxes),
            boxes=boxes,
        )

    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(worker, todo))
    if len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("duplicate pair id")
    splits = Counter(r["split"] for r in rows)
    stats = {
        s: dict(
            groups=sorted({r["group"] for r in rows if r["split"] == s}),
            pairs=n,
            boxes=Counter(CLASSES[b[4] - 1] for r in rows if r["split"] == s for b in r["boxes"]),
        )
        for s, n in splits.items()
    }
    check = {}
    for key in ("test_sha256", "template_sha256", "group"):
        ids = {s: {r[key] for r in rows if r["split"] == s} for s in ("train", "val", "test")}
        overlap = (
            (ids["train"] & ids["val"]) | (ids["train"] & ids["test"]) | (ids["val"] & ids["test"])
        )
        check[key] = dict(
            duplicates=len(rows) - len({r[key] for r in rows}), cross_split=len(overlap)
        )
        if overlap:
            raise ValueError("cross-split overlap in " + key)
    DATA.mkdir(exist_ok=True, parents=True)
    (DATA / "inventory.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf8"
    )
    (DATA / "audit.json").write_text(
        json.dumps(
            dict(
                pairs=len(rows),
                shape=[640, 640],
                splits=stats,
                checked_images=len(rows) * 2,
                checked_labels=len(rows),
                invalid=0,
                checks=check,
            ),
            indent=2,
        ),
        encoding="utf8",
    )
    spec = dict(path=temp.as_posix(), train="images/train", val="images/val", names=CLASSES)
    (temp / "pcb.yaml").write_text(yaml.safe_dump(spec), encoding="utf8")
    print(splits, check, flush=True)


def train(temp, init):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(temp / "ul"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    from ultralytics import YOLO
    import torch

    cfg = json.loads(CFG.read_text(encoding="utf8"))
    if digest(init.read_bytes()) != cfg["pretrained_sha256"]:
        raise ValueError(
            "Please supply the authorized yolov8n.pt with SHA256 " + cfg["pretrained_sha256"]
        )
    MODEL.mkdir(parents=True, exist_ok=True)
    EXP.mkdir(parents=True, exist_ok=True)
    start = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    model = YOLO(str(init))
    model.train(
        data=str(temp / "pcb.yaml"),
        project=str(temp),
        name="train_yolo",
        device=0 if torch.cuda.is_available() else "cpu",
        plots=False,
        workers=0,
        cache="ram",
        exist_ok=True,
        verbose=False,
        amp=False,
        **cfg["train_kwargs"],
    )
    base = model.trainer.save_dir
    shutil.copy2(base / "weights/best.pt", MODEL / "best.pt")
    shutil.copy2(base / "results.csv", EXP / "epochs.csv")
    train_meta = dict(
        start=start,
        end=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        weights_sha256=digest((MODEL / "best.pt").read_bytes()),
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        torch=torch.__version__,
        training=cfg["train_kwargs"],
        pretrained_sha256=cfg["pretrained_sha256"],
    )
    (EXP / "train_meta.json").write_text(json.dumps(train_meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=Path.home() / "Desktop/DeepPCB-master/PCBData")
    ap.add_argument("--temp", type=Path, default=DATA / "processed")
    ap.add_argument("--weights", type=Path, default=MODEL / "initial-yolov8n.pt")
    ap.add_argument("--only", choices=("train", "prepare"))
    args = ap.parse_args()
    if args.only != "train":
        prepare(args.source.resolve(), args.temp.resolve())
    if args.only != "prepare":
        train(args.temp.resolve(), args.weights.resolve())
