"""Normal-only patch memory with stratified farthest sampling and independent calibration."""

from __future__ import annotations
import shutil, torch, cv2, numpy as np
from torch import nn
import torch.nn.functional as F
from functools import lru_cache
from pathlib import Path
from torchvision.models import wide_resnet50_2
from torchvision import transforms
from PIL import Image
from algorithms.common import *

CFG = read(CONFIG / "D02.json")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = RUNS / "D02"
BACKBONE = WEIGHTS / CFG["backbone"]
BANK = WEIGHTS / "screw-bank.pt"
TF = transforms.Compose(
    [
        transforms.Resize((CFG["image_size"],) * 2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def image(path):
    with Image.open(path) as im:
        return TF(im.convert("RGB"))


@lru_cache(maxsize=1)
def network():
    if not BACKBONE.exists():
        src = Path(torch.hub.get_dir()) / "checkpoints" / BACKBONE.name
        if not src.exists() or not sha(src).startswith("95faca4d"):
            raise ValueError("需本地 WRN50 ImageNet V1 权重")
        shutil.copyfile(src, BACKBONE)
    if not sha(BACKBONE).startswith("95faca4d"):
        raise ValueError("WRN50 checksum mismatch")
    net = wide_resnet50_2(weights=None)
    net.load_state_dict(torch.load(BACKBONE, map_location="cpu", weights_only=True))
    return nn.Sequential(*list(net.children())[:7]).eval().to(DEVICE)


@torch.inference_mode()
def extract(x):
    net = network()
    x = x.to(DEVICE)
    with torch.cuda.amp.autocast(enabled=DEVICE == "cuda"):
        for layer in net[:6]:
            x = layer(x)
        y = net[6](x)

    def pool(z):
        z = F.avg_pool2d(z.float(), CFG["pool"], stride=1, padding=1)
        n, c, h, w = z.shape
        z = z.reshape(n, c // 4, 4, h, w).mean(2)
        return z

    z = torch.cat(
        (pool(x), F.interpolate(pool(y), x.shape[2:], mode="bilinear", align_corners=False)), dim=1
    )
    return z.permute(0, 2, 3, 1).contiguous()


@torch.inference_mode()
def sample(z, projector):
    n, h, w, c = z.shape
    z = z.view(n, h * w, c)
    p = z @ projector
    # Cover both low-contrast flat background and highly textured thread edges.
    ids = (p - p.mean(1, keepdim=True)).square().sum(-1).argmax(1)
    dist = torch.full((n, h * w), float("inf"), device=z.device)
    batch = torch.arange(n, device=z.device)
    chosen = []
    for _ in range(CFG["bank_per_image"]):
        chosen.append(ids)
        d = (p - p[batch, ids][:, None]).square().sum(-1)
        dist = torch.minimum(dist, d)
        ids = dist.argmax(1)
    return z[batch[:, None], torch.stack(chosen, 1)].reshape(-1, c)


@torch.inference_mode()
def distances(z, bank):
    n, h, w, c = z.shape
    flat = z.view(-1, c)
    qnorm = bank.square().sum(1)
    parts = []
    for q in flat.split(768):
        d = torch.addmm(qnorm.unsqueeze(0), q, bank.T, alpha=-2.0)
        d += q.square().sum(1, keepdim=True)
        parts.append(d.min(1).values.clamp_min(0).sqrt())
    grid = torch.cat(parts).reshape(n, h, w)
    scores = grid.flatten(1).topk(CFG["score_top_k"]).values.mean(1)
    return grid.cpu().numpy(), scores.cpu().numpy()


def map_at(grid, size):
    z = cv2.resize(grid, (size, size), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(z, (0, 0), CFG["sigma_pixels"] * size / CFG["image_size"])


def batches(paths, size=6):
    for i in range(0, len(paths), size):
        chunk = paths[i : i + size]
        yield chunk, torch.stack([image(p) for p in chunk])


@lru_cache(maxsize=1)
def memory():
    m = torch.load(BANK, map_location="cpu", weights_only=True)
    return m["bank"].float().to(DEVICE), m["threshold"]


def single(path):
    bank, threshold = memory()
    grid, score = distances(extract(image(path)[None]), bank)
    return float(score[0]), float(threshold), map_at(grid[0], CFG["map_size"])


@torch.inference_mode()
def train():
    start = utc()
    git = revision()
    base = data_root("D02") / "screw"
    good = sorted((base / "train/good").glob("*.png"))
    if len(good) != 320:
        raise ValueError("Expected WO02 screw train/good 320 samples")
    cal = good[:: CFG["calibration_stride"]]
    train = [p for p in good if p not in cal]
    assert not set(train) & set(cal)
    write(
        OUT / "normals.jsonl",
        [
            dict(
                input=p.relative_to(base).as_posix(),
                sha256=sha(p),
                split="calibration" if p in cal else "memory",
            )
            for p in good
        ],
    )
    torch.manual_seed(CFG["seed"])
    projector = torch.randn(CFG["embedding_channels"], 48, device=DEVICE) / (48**0.5)
    blocks = []
    for i, (batch, x) in enumerate(batches(train)):
        blocks.append(sample(extract(x), projector).half().cpu())
        if i % 10 == 0:
            print("memory batches", i, flush=True)
    bank = torch.cat(blocks)
    gpu = bank.float().to(DEVICE)
    scores = []
    for batch, x in batches(cal):
        scores.extend(distances(extract(x), gpu)[1].tolist())
    threshold = float(np.quantile(scores, CFG["threshold_quantile"]))
    torch.save(dict(bank=bank, threshold=threshold, version=CFG["model_version"]), BANK)
    write(
        OUT / "fit.json",
        dict(
            started=start,
            finished=utc(),
            git=git,
            backbone=sha(BACKBONE),
            weight=sha(BANK),
            config=CFG,
            memory_shape=list(bank.shape),
            split=dict(bank=len(train), calibration=len(cal), test=160),
            calibration_scores=scores,
            threshold=threshold,
        ),
    )
    print("calibrated", bank.shape, threshold, flush=True)


if __name__ == "__main__":
    train()
