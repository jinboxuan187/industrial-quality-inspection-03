"""Casting source partition, preprocessing, full-image TTA and explanatory Grad-CAM."""

from __future__ import annotations
import csv, hashlib
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2, torch
from torch import nn
from torchvision import models
from algorithms.common import ROOT, WEIGHTS, CONFIG, read, data_root

CFG = read(CONFIG / "D03.json")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def partition():
    from algorithms.common import rows

    source = rows(ROOT / "datasets/D03/splits.jsonl")
    test_keys = {row["sha256"] for row in source if row["split"] == "test"}
    split = {"train": [], "validation": [], "test": [], "excluded": []}
    for r in source:
        key = r["sha256"]
        part = r["split"]
        rel = "/".join(r["path"].replace("\\", "/").split("/")[-3:])
        if part == "train":
            if key in test_keys:
                part = "excluded"
            elif int(key[:12], 16) % CFG["val_modulo"] == 0:
                part = "validation"
        split[part].append(dict(input=rel, label=int(r["label"]), sha256=key))
    if (
        len(split["test"]),
        len(split["excluded"]),
        len(split["train"]) + len(split["validation"]),
    ) != (715, 64, 6569):
        raise ValueError("D03 split mismatch")
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        if {r["sha256"] for r in split[a]} & {r["sha256"] for r in split[b]}:
            raise ValueError("D03 overlap")
    return split


def gray(path):
    v = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if v is None:
        raise ValueError("铸件图无法解码")
    return v


def load_data(records):
    root = data_root("D03")

    def one(r):
        a = gray(root / r["input"])
        if a.shape != (300, 300) or hashlib.sha256(a.tobytes()).hexdigest() != r["sha256"]:
            raise ValueError("D03 changed " + r["input"])
        return a

    with ThreadPoolExecutor(6) as pool:
        a = np.stack(list(pool.map(one, records)))
    return torch.from_numpy(a[:, None]), torch.tensor([r["label"] for r in records])


def network(name, initial=None):
    net = getattr(models, name)(weights=None)
    if initial:
        net.load_state_dict(torch.load(initial, weights_only=True, map_location="cpu"))
    net.fc = nn.Linear(net.fc.in_features, 2)
    return net.to(DEVICE)


def norm(inp, size):
    x = torch.nn.functional.interpolate(
        inp.float().to(DEVICE) / 255.0,
        size=(size, size),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    return ((x - 0.485) / 0.229).expand(-1, 3, -1, -1).contiguous()


def views(x):
    return [torch.rot90(q, r, (2, 3)) for q in [x, x.flip(3)] for r in range(4)]


@lru_cache(maxsize=1)
def ensemble():
    result = []
    for name, size in zip(CFG["architectures"], CFG["sizes"]):
        ck = torch.load(WEIGHTS / (name + "-casting.pt"), map_location="cpu", weights_only=True)
        net = network(name)
        net.load_state_dict(ck["state_dict"])
        net.eval()
        result.append((net, size))
    return result


def features(net, x):
    m = net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x)))))
    m = net.layer4(net.layer3(net.layer2(m)))
    vec = net.avgpool(m).flatten(1)
    return net.fc(vec), vec, m


@torch.no_grad()
def infer_batch(raw, with_features=False):
    scores = []
    vectors = []
    for net, size in ensemble():
        x = norm(raw, size)
        values = []
        for i, t in enumerate(views(x)):
            if with_features and i == 0:
                z, vec, _ = features(net, t)
                vectors.append(vec.cpu())
            else:
                z = net(t)
            values.append(z[:, 1] - z[:, 0])
        scores.append(torch.stack(values).mean(0))
    score = torch.stack(scores).mean(0).sigmoid().cpu().numpy()
    return score, (torch.cat(vectors, 1).numpy() if with_features else None)


def explain(raw, target):
    # Gradients back-propagate only to the final activation map. No parameter mutation.
    net, size = ensemble()[-1]
    with torch.enable_grad():
        z, _, m = features(net, norm(raw, size))
        g = torch.autograd.grad(z[0, target], m)[0]
        cam = torch.relu((m * g.mean((2, 3), keepdim=True)).sum(1))[0].detach().cpu().numpy()
    return cv2.resize(
        cam / (float(cam.max()) + 1e-12),
        (raw.shape[3], raw.shape[2]),
        interpolation=cv2.INTER_CUBIC,
    ).clip(0, 1)
