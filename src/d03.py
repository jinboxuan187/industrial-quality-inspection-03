"""D03 Casting v2 audit, grouped de-duplication, ResNet18 training and inference."""

from __future__ import annotations
import argparse, csv, hashlib, json, random, time
from collections import Counter, defaultdict
from pathlib import Path
import cv2, numpy as np, torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

DATA = Path.home() / "Desktop/archive/casting_data/casting_data"
local_config = Path(__file__).resolve().parents[1] / "configs/datasets.local.json"
if local_config.exists():
    DATA = Path(
        json.loads(local_config.read_text(encoding="utf-8-sig")).get("D03", DATA)
    ).expanduser()
ART = Path(__file__).resolve().parents[1]
OUT = ART / "experiments/d03"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 20261223
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


def label(p):
    return 0 if p.parent.name == "ok_front" else 1


def files(split):
    return sorted((DATA / split).glob("*/*.jpeg"))


def digest(p):
    x = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if x is None:
        raise ValueError("decode failed")
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest(), x


def audit():
    OUT.mkdir(parents=True, exist_ok=True)
    tr, te = files("train"), files("test")
    seen = defaultdict(list)
    bad = []
    rows = []
    for part, fs in [("train", tr), ("test", te)]:
        for p in fs:
            try:
                h, x = digest(p)
                rows.append(
                    dict(
                        split=part,
                        path=str(p),
                        label=label(p),
                        width=x.shape[1],
                        height=x.shape[0],
                        sha256=h,
                    )
                )
                seen[h].append((part, p, label(p)))
            except Exception as e:
                bad.append({"path": str(p), "error": str(e)})
    exact = [v for v in seen.values() if len(v) > 1]
    cross = [v for v in exact if {x[0] for x in v} == {"train", "test"}]
    removed = {p for g in cross for part, p, y in g if part == "train"}
    # 64 train copies excluded, canonical test retained. Identify near duplicates by 64-bit perceptual hash distance <=2 against test.
    testph = {}
    for p in te:
        x = cv2.imread(str(p), 0)
        if x is not None:
            h = cv2.img_hash.PHash_create().compute(x) if hasattr(cv2, "img_hash") else None
            if h is None:
                s = cv2.resize(x, (32, 32), interpolation=cv2.INTER_AREA)
                d = cv2.dct(np.float32(s))
                bits = (d[:8, :8] > np.median(d[1:8, 1:8])).ravel()
                h = bits
            testph[p] = h
    near = []
    # hash normalized RGB decoded pixels after exact removals; reserve candidates for later review via pHash distance
    for p in tr:
        if p in removed:
            continue
        x = cv2.imread(str(p), 0)
        if x is None:
            continue
        h = cv2.img_hash.PHash_create().compute(x) if hasattr(cv2, "img_hash") else None
        if h is None:
            d = cv2.dct(np.float32(cv2.resize(x, (32, 32), interpolation=cv2.INTER_AREA)))
            h = (d[:8, :8] > np.median(d[1:8, 1:8])).ravel()
            dist = min(int(np.count_nonzero(h != q)) for q in testph.values()) if testph else 64
        else:
            dist = (
                min(int(cv2.norm(h, q, cv2.NORM_HAMMING)) for q in testph.values())
                if testph
                else 64
            )
        if dist <= 2:
            near.append(
                {
                    "train_path": str(p),
                    "nearest_test_phash_distance": dist,
                    "action": "retained_pending_visual_review",
                }
            )
    fields = list(rows[0]) if rows else ["split", "path", "label", "width", "height", "sha256"]
    with (OUT / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with (OUT / "exact_duplicates.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["sha256", "split", "path", "label"])
        for g in exact:
            for part, p, y in g:
                w.writerow([digest(p)[0], part, p, y])
    with (OUT / "near_duplicates_pending_review.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        w = csv.DictWriter(f, fieldnames=["train_path", "nearest_test_phash_distance", "action"])
        w.writeheader()
        w.writerows(near)
    summary = {
        "dataset": "D03 Casting v2",
        "source": str(DATA),
        "source_integrity": "read-only; original data unchanged",
        "counts": {
            "train_raw": len(tr),
            "train_after_exact_cross_split_exclusion": len(tr) - len(removed),
            "test": len(te),
            "train_label_counts": dict(Counter(label(x) for x in tr if x not in removed)),
            "test_label_counts": dict(Counter(label(x) for x in te)),
        },
        "decode_errors": bad,
        "exact_duplicate_groups": len(exact),
        "cross_split_exact_groups": len(cross),
        "train_exact_duplicates_excluded": len(removed),
        "near_duplicate_candidates_phash_hamming_le_2": len(near),
        "near_duplicates": "candidates listed, not excluded until human visual review; perceptual hashing is a triage heuristic",
        "split_policy": "official train/test; only byte-identical decoded grayscale train copies of held-out test removed",
        "test_manifest_sha256": hashlib.sha256(
            "\n".join(sorted(r["sha256"] for r in rows if r["split"] == "test")).encode()
        ).hexdigest(),
        "label_mapping": {"ok_front": 0, "def_front": 1},
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (OUT / "audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return removed


class Cast(Dataset):
    def __init__(self, paths, train=False):
        self.paths = list(paths)
        self.train = train
        self.tf = transforms.Compose(
            (
                [
                    transforms.Resize((192, 192)),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomRotation(8),
                ]
                if train
                else [transforms.Resize((192, 192))]
            )
            + [
                transforms.Grayscale(3),
                transforms.ToTensor(),
                transforms.Normalize([0.485] * 3, [0.229] * 3),
            ]
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image

        p = self.paths[i]
        return self.tf(Image.open(p).convert("L")), label(p), str(p)


def model_load(pretrained=True):
    weights = ART / "models/resnet18-f37072fd.pth"
    m = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT if pretrained and not weights.is_file() else None
    )
    if pretrained and weights.is_file():
        m.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m


def train(epochs=8):
    OUT.mkdir(parents=True, exist_ok=True)
    removed = audit()
    tr = [p for p in files("train") if p not in removed]
    te = files("test")
    ds = Cast(tr, True)
    dl = DataLoader(ds, batch_size=48, shuffle=True, num_workers=0, pin_memory=DEVICE == "cuda")
    m = model_load().to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    hist = []
    start = time.time()
    for ep in range(epochs):
        m.train()
        losses = []
        correct = total = 0
        for x, y, _ in dl:
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            z = m(x)
            loss = crit(z, y)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
            correct += (z.argmax(1) == y).sum().item()
            total += len(y)
        row = {
            "epoch": ep + 1,
            "train_loss": float(np.mean(losses)),
            "train_accuracy": correct / total,
        }
        hist.append(row)
        print(row, flush=True)
    torch.save(
        {
            "state_dict": m.cpu().state_dict(),
            "classes": ["OK", "NG"],
            "input_size": 192,
            "seed": SEED,
            "epochs": epochs,
            "training_images": len(tr),
            "excluded_exact_duplicates": len(removed),
            "architecture": "torchvision ResNet18; ImageNet pretrained; fine-tuned all layers; single-channel replicated to RGB",
            "version": "d03-resnet18-v1",
        },
        ART / "models/d03_resnet18_v1.pt",
    )
    (OUT / "training.json").write_text(
        json.dumps({"device": DEVICE, "seconds": time.time() - start, "history": hist}, indent=2),
        encoding="utf8",
    )
    return infer(te)


def load_model(path=None):
    ck = torch.load(
        path or ART / "models/d03_resnet18_v1.pt", map_location=DEVICE, weights_only=False
    )
    m = model_load(False)
    m.load_state_dict(ck["state_dict"])
    m.to(DEVICE).eval()
    return m, ck


@torch.inference_mode()
def infer(paths=None):
    paths = list(paths or files("test"))
    m, ck = load_model()
    dl = DataLoader(Cast(paths), batch_size=48, shuffle=False, num_workers=0)
    rows = []
    ys = []
    ps = []
    scores = []
    for x, y, pp in dl:
        z = m(x.to(DEVICE))
        prob = z.softmax(1)[:, 1].cpu().numpy()
        pred = z.argmax(1).cpu().numpy()
        for path, gt, pr, sc in zip(pp, y.numpy(), pred, prob):
            rows.append(
                {
                    "dataset_id": "D03",
                    "case_id": Path(path).stem,
                    "input_path": path,
                    "ground_truth": int(gt),
                    "ground_truth_label": "NG" if gt else "OK",
                    "prediction": int(pr),
                    "predicted_label": "NG" if pr else "OK",
                    "confidence_predicted_class": float(max(sc, 1 - sc)),
                    "ng_probability": float(sc),
                    "model_version": ck.get("version", "d03-resnet18-v1"),
                    "split": "official_test",
                }
            )
            ys.append(int(gt))
            ps.append(int(pr))
            scores.append(float(sc))
    save_eval(rows, ys, ps, scores)
    return rows


def save_eval(rows, y, p, s):
    ys = np.asarray(y)
    pred = np.asarray(p)
    s = np.asarray(s)
    pr, re, f1, _ = precision_recall_fscore_support(ys, pred, average="binary", zero_division=0)
    macro_pr, macro_re, macro_f1, _ = precision_recall_fscore_support(
        ys, pred, average="macro", zero_division=0
    )
    class_pr, class_re, class_f1, class_sup = precision_recall_fscore_support(
        ys, pred, average=None, labels=[0, 1], zero_division=0
    )
    try:
        auc = roc_auc_score(ys, s)
    except:
        auc = None
    metrics = {
        "n": len(y),
        "accuracy": accuracy_score(ys, pred),
        "precision_NG": pr,
        "recall_NG": re,
        "f1_NG": f1,
        "macro_precision": macro_pr,
        "macro_recall": macro_re,
        "macro_f1": macro_f1,
        "per_class": {
            "OK": {
                "precision": class_pr[0],
                "recall": class_re[0],
                "f1": class_f1[0],
                "support": int(class_sup[0]),
            },
            "NG": {
                "precision": class_pr[1],
                "recall": class_re[1],
                "f1": class_f1[1],
                "support": int(class_sup[1]),
            },
        },
        "roc_auc_NG": auc,
        "confusion_matrix_true_OK_NG": confusion_matrix(ys, pred, labels=[0, 1]).tolist(),
        "threshold": 0.5,
        "threshold_source": "fixed argmax at 0.5; no test-set calibration",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "predictions.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8"
    )
    with (OUT / "badcases.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = list(rows[0]) + ["error_type"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            if r["ground_truth"] != r["prediction"]:
                rr = dict(r)
                rr["error_type"] = "NG漏检" if r["ground_truth"] == 1 else "OK误报"
                w.writerow(rr)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    print(json.dumps(metrics, indent=2))


@torch.inference_mode()
def predict(image_path):
    path = Path(image_path)
    m, ck = load_model()
    x, _, _ = Cast([path])[0]
    z = m(x.unsqueeze(0).to(DEVICE))
    prob = float(z.softmax(1)[0, 1].cpu())
    pred = int(prob >= 0.5)
    return {
        "dataset_id": "D03",
        "case_id": path.stem,
        "input_path": str(path),
        "prediction": pred,
        "predicted_label": "NG" if pred else "OK",
        "ng_probability": prob,
        "confidence_predicted_class": max(prob, 1 - prob),
        "model_version": ck.get("version", "d03-resnet18-v1"),
        "split": "single_sample_inference",
        "ground_truth": None,
    }


def main():
    a = argparse.ArgumentParser()
    a.add_argument("command", choices=["audit", "train", "eval", "predict"])
    a.add_argument("--epochs", type=int, default=8)
    a.add_argument("--image")
    x = a.parse_args()
    if x.command == "audit":
        audit()
    elif x.command == "train":
        train(x.epochs)
    elif x.command == "eval":
        infer()
    else:
        print(json.dumps(predict(x.image), indent=2))


if __name__ == "__main__":
    main()
