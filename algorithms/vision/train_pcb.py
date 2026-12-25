"""Fine tune the actual WO02 PCB checkpoint on the frozen training groups only."""

import os, shutil
from collections import Counter
import cv2, yaml, torch
from algorithms.common import (
    ROOT,
    WEIGHTS,
    RUNS,
    CONFIG,
    TMP,
    sha,
    data_root,
    read,
    rows,
    write,
    revision,
    utc,
)
from src.d01.train import encode_pair, decode, CLASSES


def prepare(work):
    data = data_root("D01")
    inventory = rows(ROOT / "datasets/D01/inventory.jsonl")
    groups = {
        s: {r["group"] for r in inventory if r["split"] == s} for s in ["train", "val", "test"]
    }
    if any(
        groups[x] & groups[y] for x, y in [("train", "val"), ("train", "test"), ("val", "test")]
    ):
        raise ValueError("分组泄漏")
    sizes = Counter(r["split"] for r in inventory)
    if sizes != dict(train=900, val=100, test=332, quarantine=168):
        raise ValueError(sizes)
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (work / kind / split).mkdir(parents=True, exist_ok=True)
    for r in inventory:
        s = r["split"]
        if s not in ("train", "val"):
            continue
        for field, h in [
            ("input", "test_sha256"),
            ("template", "template_sha256"),
            ("annotation", "annotation_sha256"),
        ]:
            if sha(data / r[field]) != r[h]:
                raise ValueError(r["id"] + " source changed")
        pair = encode_pair(*(decode((data / r[k]).read_bytes()) for k in ("input", "template")))
        (work / "images" / s / (r["id"] + ".png")).write_bytes(
            cv2.imencode(".png", pair)[1].tobytes()
        )
        labels = [
            f"{c-1} {(x+xx)/1280} {(y+yy)/1280} {(xx-x)/640} {(yy-y)/640}"
            for x, y, xx, yy, c in r["boxes"]
        ]
        (work / "labels" / s / (r["id"] + ".txt")).write_text("\n".join(labels) + "\n")
    spec = dict(path=work.as_posix(), train="images/train", val="images/val", names=CLASSES)
    (work / "pcb.yaml").write_text(yaml.safe_dump(spec), encoding="utf8")
    return dict(counts=sizes, groups={k: sorted(v) for k, v in groups.items()})


def train():
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(TMP / "yolo"))
    from ultralytics import YOLO

    cfg = read(CONFIG / "D01.json")
    initial = ROOT / cfg["initial_weights"]
    work = TMP / "pcb"
    out = RUNS / "D01"
    out.mkdir(exist_ok=True)
    if sha(initial) != read(ROOT / "experiments/D01/metrics.json")["weights_sha256"]:
        raise ValueError("基线权重与工单02不一致")
    start = utc()
    git = revision()
    splits = prepare(work)
    print(splits, flush=True)
    model = YOLO(str(initial))
    model.train(
        data=str(work / "pcb.yaml"),
        project=str(work),
        name="tune",
        device=0 if torch.cuda.is_available() else "cpu",
        verbose=False,
        workers=0,
        cache="ram",
        plots=False,
        exist_ok=True,
        **cfg["training"],
    )
    base = model.trainer.save_dir
    target = WEIGHTS / "pcb.pt"
    shutil.copy2(base / "weights/best.pt", target)
    shutil.copy2(base / "results.csv", out / "epochs.csv")
    write(
        out / "fit.json",
        dict(
            started=start,
            finished=utc(),
            git=git,
            config=cfg,
            initial=sha(initial),
            final=sha(target),
            splits=splits,
            selection="validation fitness only",
        ),
    )


if __name__ == "__main__":
    train()
