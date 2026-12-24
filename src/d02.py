"""D02 MVTec AD all-category integrity audit and screw PatchCore baseline.
The memory bank uses only official train/good images. Test labels are never used for fitting or threshold selection.
"""

import argparse, csv, hashlib, json, random, time
from collections import Counter
from pathlib import Path
import cv2, numpy as np, torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
    accuracy_score,
    confusion_matrix,
)
from scipy.ndimage import gaussian_filter, label as cc_label

DATA = Path.home() / "Desktop/mvtec_anomaly_detection"
local_config = Path(__file__).resolve().parents[1] / "configs/datasets.local.json"
if local_config.exists():
    DATA = Path(json.loads(local_config.read_text(encoding="utf-8-sig")).get("D02", DATA)).expanduser()
ART = Path(__file__).resolve().parents[1]
OUT = ART / "experiments/d02"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 20261223
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
TF = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def audit_all():
    cats = sorted(p for p in DATA.iterdir() if p.is_dir())
    rows = []
    issues = []
    for c in cats:
        train = c / "train" / "good"
        tests = c / "test"
        masks = c / "ground_truth"
        good = sorted(train.glob("*.png")) if train.exists() else []
        for q in sorted(tests.iterdir()) if tests.exists() else []:
            if not q.is_dir():
                continue
            ims = sorted(q.glob("*.png"))
            for im in ims:
                gt = None if q.name == "good" else masks / q.name / (im.stem + "_mask.png")
                err = ""
                try:
                    x = cv2.imread(str(im), cv2.IMREAD_UNCHANGED)
                    if x is None:
                        raise ValueError("decode failed")
                    if x.ndim == 2:
                        h, w = x.shape
                    else:
                        h, w = x.shape[:2]
                    md5 = hashlib.sha256(im.read_bytes()).hexdigest()
                    if gt:
                        g = cv2.imread(str(gt), cv2.IMREAD_GRAYSCALE)
                        if g is None:
                            err = "missing_or_invalid_mask"
                        elif g.shape[:2] != (h, w):
                            err = "mask_size_mismatch"
                        elif not (g > 0).any():
                            err = "empty_anomaly_mask"
                    else:
                        g = None
                    rows.append(
                        {
                            "category": c.name,
                            "split": "test",
                            "path": str(im),
                            "label": int(q.name != "good"),
                            "width": w,
                            "height": h,
                            "mask_path": str(gt) if gt else "",
                            "mask_pixels": int((g > 0).sum()) if g is not None else 0,
                            "sha256": md5,
                            "error": err,
                        }
                    )
                    if err:
                        issues.append({"path": str(im), "error": err})
                except Exception as e:
                    issues.append({"path": str(im), "error": str(e)})
        for im in good:
            x = cv2.imread(str(im), cv2.IMREAD_UNCHANGED)
            rows.append(
                {
                    "category": c.name,
                    "split": "train",
                    "path": str(im),
                    "label": 0,
                    "width": int(x.shape[1]) if x is not None else 0,
                    "height": int(x.shape[0]) if x is not None else 0,
                    "mask_path": "",
                    "mask_pixels": 0,
                    "sha256": hashlib.sha256(im.read_bytes()).hexdigest() if x is not None else "",
                    "error": "" if x is not None else "decode failed",
                }
            )
    fields = [
        "category",
        "split",
        "path",
        "label",
        "width",
        "height",
        "mask_path",
        "mask_pixels",
        "sha256",
        "error",
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "all_15_categories_manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    summary = {
        "dataset": "MVTec AD",
        "categories": len(cats),
        "categories_detail": {},
        "images": len(rows),
        "errors": issues,
        "rule": "official train/good vs official test/*; anomaly ground truth masks paired by stem",
        "data_root": str(DATA),
        "sha256_manifest": hashlib.sha256(
            "\n".join(r["sha256"] for r in rows if r["sha256"]).encode()
        ).hexdigest(),
    }
    for c in cats:
        rr = [r for r in rows if r["category"] == c.name]
        summary["categories_detail"][c.name] = {
            "train_good": sum(r["split"] == "train" for r in rr),
            "test_good": sum(r["split"] == "test" and r["label"] == 0 for r in rr),
            "test_anomaly": sum(r["split"] == "test" and r["label"] == 1 for r in rr),
            "masks_missing_or_bad": sum(bool(r["error"]) for r in rr),
        }
    (OUT / "all_15_categories_audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


class Images(Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image

        p = self.paths[i]
        x = TF(Image.open(p).convert("RGB"))
        return x, str(p)


class FeatureNet(nn.Module):
    def __init__(self):
        super().__init__()
        weights = ART / "models/resnet18-f37072fd.pth"
        m = models.resnet18(weights=None if weights.is_file() else models.ResNet18_Weights.DEFAULT)
        if weights.is_file():
            m.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.conv1 = m.conv1
        self.bn1 = m.bn1
        self.relu = m.relu
        self.maxpool = m.maxpool
        self.layer1 = m.layer1
        self.layer2 = m.layer2
        self.layer3 = m.layer3
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        a = self.layer2(x)
        b = self.layer3(a)
        b = F.interpolate(b, size=a.shape[-2:], mode="bilinear", align_corners=False)
        # spatially normalized pretrained feature descriptor
        v = torch.cat([F.normalize(a, dim=1), F.normalize(b, dim=1)], 1)
        return F.normalize(v, dim=1)


def model_path():
    return ART / "models/d02_patchcore_screw_v1.pt"


@torch.inference_mode()
def extract(net, paths, batch=12):
    dl = DataLoader(
        Images(paths), batch_size=batch, shuffle=False, num_workers=0, pin_memory=DEVICE == "cuda"
    )
    out = []
    names = []
    for x, p in dl:
        z = net(x.to(DEVICE))
        out.append(z.permute(0, 2, 3, 1).reshape(-1, z.shape[1]).cpu())
        names.extend(p)
    return torch.cat(out), names


@torch.inference_mode()
def train(memory_size=3000):
    (ART / "models").mkdir(parents=True, exist_ok=True)
    started = time.time()
    a = audit_all()
    cat = DATA / "screw"
    train = sorted((cat / "train/good").glob("*.png"))
    # D02 fixed screw baseline. All normal training samples form bank source.
    net = FeatureNet().to(DEVICE).eval()
    feat, names = extract(net, train)
    gen = torch.Generator().manual_seed(SEED)
    ix = torch.randperm(len(feat), generator=gen)[: min(memory_size, len(feat))]
    bank = feat[ix].to(DEVICE)
    mdl = {
        "bank": bank.cpu(),
        "train_paths": list(map(str, train)),
        "sampled_training_image_patch_count": len(feat),
        "memory_bank_size": len(bank),
        "memory_seed": SEED,
        "input_size": 224,
        "architecture": "ImageNet ResNet18 layer2+layer3 nearest-neighbor PatchCore",
        "version": "d02-patchcore-screw-v1",
        "source_categories": a["categories"],
    }
    torch.save(mdl, model_path())
    print({"bank": len(bank), "extracted_normal_patches": len(feat), "device": DEVICE}, flush=True)
    return evaluate()


@torch.inference_mode()
def load():
    ck = torch.load(model_path(), map_location=DEVICE, weights_only=True)
    net = FeatureNet().to(DEVICE).eval()
    return net, ck


@torch.inference_mode()
def score(paths, net, bank, batch=4):
    dl = DataLoader(
        Images(paths), batch_size=batch, shuffle=False, num_workers=0, pin_memory=DEVICE == "cuda"
    )
    maps = []
    rows = []
    for ii, (x, pp) in enumerate(dl):
        z = net(x.to(DEVICE))
        b, c, h, w = z.shape
        q = z.permute(0, 2, 3, 1).reshape(-1, c)
        # squared Euclidean NN distance, computed in low-memory chunks
        ds = []
        for j in range(0, len(q), 1024):
            d = torch.cdist(q[j : j + 1024].float(), bank.float(), p=2).min(dim=1).values
            ds.append(d.cpu())
        m = torch.cat(ds).reshape(b, h, w).numpy()
        for k, path in enumerate(pp):
            sm = gaussian_filter(m[k], sigma=1.2)
            sm = np.maximum(sm, 0)
            maps.append(sm)
            rows.append(
                {
                    "input_path": path,
                    "patchcore_image_score": float(sm.max()),
                    "heatmap_grid_shape": [h, w],
                }
            )
        if ii % 10 == 0:
            print(f"scored {min((ii+1)*batch,len(paths))}/{len(paths)}", flush=True)
    return maps, rows


def au_pro(maps, gts, steps=120, max_fpr=0.3):
    # Connected-component region overlap integrated over pixel false-positive rate [0,max_fpr]
    flat = np.concatenate([x.ravel() for x in maps])
    ths = np.quantile(flat, np.linspace(1, 0, steps))
    meta = []
    nregs = 0
    neg = 0
    for g in gts:
        cc, n = cc_label(g.astype(bool))
        areas = np.bincount(cc.ravel(), minlength=n + 1)[1:]
        meta.append((cc, n, areas))
        nregs += n
        neg += int((~g.astype(bool)).sum())
    fprs = []
    pros = []
    for t in ths:
        fp = hits_total = 0
        for m, g, (cc, n, areas) in zip(maps, gts, meta):
            pp = m >= t
            fp += int((pp & ~g.astype(bool)).sum())
            if n:
                hits = np.bincount(cc.ravel(), weights=pp.ravel().astype(np.float32), minlength=n + 1)[
                    1:
                ]
                hits_total += float(np.sum(hits / np.maximum(areas, 1)))
        fprs.append(fp / max(neg, 1))
        pros.append(hits_total / max(nregs, 1))
    order = np.argsort(fprs)
    f = np.asarray(fprs)[order]
    p = np.asarray(pros)[order]
    keep = f <= max_fpr
    return (
        float(np.trapz(p[keep], f[keep]) / max_fpr)
        if keep.sum() > 1
        else float(np.trapz(p, f) / max_fpr)
    )


def evaluate():
    net, ck = load()
    cat = DATA / "screw"
    paths = sorted(p for d in (cat / "test").iterdir() if d.is_dir() for p in d.glob("*.png"))
    masks = []
    labels = []
    for p in paths:
        anomaly = p.parent.name != "good"
        labels.append(int(anomaly))
        if anomaly:
            q = cat / "ground_truth" / p.parent.name / (p.stem + "_mask.png")
            g = cv2.imread(str(q), 0)
            if g is None:
                raise ValueError("missing GT " + str(q))
            g = cv2.resize((g > 0).astype(np.uint8), (224, 224), interpolation=cv2.INTER_NEAREST)
        else:
            g = np.zeros((224, 224), np.uint8)
        masks.append(g)
    maps, rows = score(paths, net, ck["bank"])
    maps = [cv2.resize(m, (224, 224), interpolation=cv2.INTER_LINEAR) for m in maps]
    scores = np.array([r["patchcore_image_score"] for r in rows])
    y = np.array(labels)
    pixel = np.concatenate([m.ravel() for m in maps])
    py = np.concatenate([g.ravel() for g in masks])
    # Derive image decision threshold only from train-good image maxima
    train_paths = [
        cat / "train/good" / str(p).replace(chr(92), "/").split("/")[-1] for p in ck["train_paths"]
    ]
    if set(train_paths) != set((cat / "train/good").glob("*.png")):
        raise ValueError("Normal calibration set differs from the training index")
    normal_maps, _ = score([Path(p) for p in train_paths], net, ck["bank"])
    threshold = float(np.quantile([m.max() for m in normal_maps], 0.995))
    ck["image_threshold"] = threshold
    ck["bank"] = ck["bank"].detach().cpu()
    torch.save(ck, model_path())
    ck["bank"] = ck["bank"].to(DEVICE)
    pred = (scores >= threshold).astype(int)
    pr, re, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    metrics = {
        "dataset": "D02 MVTec AD / screw",
        "n_test": len(y),
        "normal_test": int((y == 0).sum()),
        "anomaly_test": int(y.sum()),
        "image_AUROC": roc_auc_score(y, scores),
        "image_AUPRC": average_precision_score(y, scores),
        "image_threshold": threshold,
        "threshold_source": "99.5th percentile of official screw train/good image max anomaly score; no test labels used",
        "image_precision_anomaly": pr,
        "image_recall_anomaly": re,
        "image_f1_anomaly": f1,
        "image_accuracy": accuracy_score(y, pred),
        "image_confusion_matrix_true_normal_anomaly": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "pixel_AUROC": roc_auc_score(py, pixel),
        "pixel_AUPRC": average_precision_score(py, pixel),
        "AUPRO@FPR0.3": au_pro(maps, masks),
        "architecture": "frozen ImageNet-pretrained ResNet18 layers 2+3, random 3000-patch memory bank (seeded), nearest neighbor distances",
        "patch_memory": ck["memory_bank_size"],
        "test_split": "official screw/test all categories",
        "model_version": ck["version"],
        "device": DEVICE,
        "limitations": "small public-domain teaching baseline; threshold calibrated on train/good image scores; pixel threshold not independently calibrated; not production certified",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    with (OUT / "predictions.jsonl").open("w", encoding="utf8") as f:
        for r, y0, p0, pth in zip(rows, y, pred, paths):
            gtpath = (cat / "ground_truth" / pth.parent.name / (pth.stem + "_mask.png")) if y0 else None
            r.update(
                {
                    "dataset_id": "D02",
                    "case_id": f"screw_test_{Path(r['input_path']).parent.name}_{Path(r['input_path']).stem}",
                    "ground_truth": int(y0),
                    "ground_truth_mask_path": str(gtpath) if gtpath else None,
                    "prediction": int(p0),
                    "predicted_label": "anomaly" if p0 else "normal",
                    "expected_output": "anomaly" if y0 else "normal",
                    "threshold": threshold,
                    "model_version": ck["version"],
                }
            )
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT / "badcases.csv").open("w", newline="", encoding="utf-8-sig") as f:
        import csv

        fields = [
            "dataset_id",
            "case_id",
            "input_path",
            "ground_truth_mask_path",
            "ground_truth",
            "prediction",
            "predicted_label",
            "patchcore_image_score",
            "threshold",
            "model_version",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r, y0, p0 in zip(rows, y, pred):
            if int(y0) != int(p0):
                w.writerow({k: r.get(k) for k in fields})
    # Store individual heatmap predictions only plus montage on representative per-category error/edge cases.
    np.savez_compressed(
        OUT / "screw_test_heatmaps.npz",
        scores=np.stack(maps).astype("float32"),
        masks=np.stack(masks),
        paths=np.asarray([str(p) for p in paths]),
    )
    from PIL import Image

    vis = OUT / "visual_evidence"
    vis.mkdir(exist_ok=True)
    for idx in sorted(
        set(
            [
                0,
                next((i for i, v in enumerate(y) if v and not pred[i]), 0),
                next((i for i, v in enumerate(y) if not v and pred[i]), 0),
                int(np.argmax(scores)),
            ]
        )
    ):
        p = paths[idx]
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        hm = cv2.resize(maps[idx], (im.shape[1], im.shape[0]))
        hm = (255 * (hm - hm.min()) / (hm.max() - hm.min() + 1e-8)).astype(np.uint8)
        color = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
        color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(im, 0.6, color, 0.4, 0)
        gt = (
            cv2.imread(str(cat / "ground_truth" / p.parent.name / (p.stem + "_mask.png")), 0)
            if y[idx]
            else np.zeros(im.shape[:2], np.uint8)
        )
        gt = cv2.resize(gt, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
        canvas = np.hstack([im, overlay, cv2.cvtColor(gt, cv2.COLOR_GRAY2RGB)])
        cv2.imwrite(
            str(vis / (p.stem + "_input_heatmap_gt.png")), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
        )
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    print(json.dumps(metrics, indent=2))
    return metrics


def predict(image_path):
    net, ck = load()
    maps, rows = score([Path(image_path)], net, ck["bank"])
    maps[0] = cv2.resize(maps[0], (224, 224), interpolation=cv2.INTER_LINEAR)
    r = rows[0]
    r.update(
        {
            "dataset_id": "D02",
            "case_id": f"screw_{Path(image_path).parent.name}_{Path(image_path).stem}",
            "model_version": ck["version"],
            "image_threshold": ck.get("image_threshold"),
            "prediction": (
                "anomaly"
                if r["patchcore_image_score"] >= ck.get("image_threshold", float("inf"))
                else "normal"
            ),
            "ground_truth": None,
            "heatmap": maps[0].tolist(),
        }
    )
    return r


def main():
    a = argparse.ArgumentParser()
    a.add_argument("command", choices=["audit", "train", "eval", "predict"])
    a.add_argument("--image")
    x = a.parse_args()
    if x.command == "audit":
        audit_all()
    elif x.command == "train":
        train()
    elif x.command == "eval":
        evaluate()
    else:
        print(json.dumps(predict(x.image)))


if __name__ == "__main__":
    main()
