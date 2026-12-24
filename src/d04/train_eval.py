from __future__ import annotations
import argparse, csv, hashlib, json, random, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import stft
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    recall_score,
    confusion_matrix,
    precision_score,
)

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "datasets/D04_MIMII_Pump/processed"
MANIFEST = PROJECT / "datasets/D04_MIMII_Pump/manifest.jsonl"
OUT = PROJECT / "reports/d04/experiments"
WEIGHTS = PROJECT / "models/d04/cnn_stftmel_1.0.pth"
SEED = 20261223
DEVICE = torch.device("cpu")


def mel_filterbank(sr=16000, nfft=1024, nmel=64):
    def hz2mel(h):
        return 2595 * np.log10(1 + h / 700)

    def mel2hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    points = mel2hz(np.linspace(hz2mel(20), hz2mel(sr / 2), nmel + 2))
    bins = np.floor((nfft + 1) * points / sr).astype(int)
    bank = np.zeros((nmel, nfft // 2 + 1), np.float32)
    for i in range(nmel):
        left, center, right = bins[i : i + 3]
        if center > left:
            bank[i, left:center] = np.arange(left, center) - left
            bank[i, left:center] /= center - left
        if right > center:
            bank[i, center:right] = right - np.arange(center, right)
            bank[i, center:right] /= right - center
    return bank


BANK = mel_filterbank()


def features(path):
    sr, x = wavfile.read(path)
    if x.ndim == 2 and x.shape[1] == 8:
        x = x[:, 0].copy()
    if sr != 16000 or x.ndim != 1 or x.dtype != np.int16 or not 2 * sr <= len(x) <= 60 * sr:
        raise ValueError(
            f"Expected 16 kHz 16-bit PCM mono or eight-channel WAV, 2-60 s. Got {sr} {x.shape} {x.dtype}"
        )
    x = x.astype(np.float32) / 32768.0
    _, _, z = stft(x, fs=sr, nperseg=1024, noverlap=768, boundary=None)
    power = np.abs(z).astype(np.float32) ** 2
    mel = BANK @ power
    db = 10 * np.log10(np.maximum(mel, 1e-10))
    db = np.clip(db, -80, 0)
    # Fixed 64-frame equal-duration bins keep inference shape invariant.
    chunks = np.array_split(db, 64, axis=1)
    out = np.stack([c.mean(axis=1) for c in chunks], axis=1)
    return ((out + 80) / 80).astype(np.float32)


class CNNSTFTMel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(1, 8, 3, padding=1),
            torch.nn.BatchNorm2d(8),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(8, 16, 3, padding=1),
            torch.nn.BatchNorm2d(16),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.AdaptiveAvgPool2d((4, 4)),
            torch.nn.Flatten(),
            torch.nn.Linear(256, 32),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.15),
            torch.nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def predict_one(path, model):
    a = features(path)
    with torch.inference_mode():
        logit = float(model(torch.from_numpy(a)[None, None].to(DEVICE)).item())
    prob = 1 / (1 + np.exp(-np.clip(logit, -40, 40)))
    return {
        "anomaly_score": float(prob),
        "predicted_label": "abnormal" if prob >= 0.5 else "normal",
        "threshold": 0.5,
        "sample_rate_hz": 16000,
        "channels_used": 1,
        "feature": "log-mel/STFT",
        "model_name": "CNN_STFTMel",
        "model_version": "d04-cnn-stftmel-1.0",
        "input_channel": "channel_1",
    }


def load_model(path=WEIGHTS):
    torch.set_num_threads(2)
    model = CNNSTFTMel().to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=["train_eval", "eval", "train"],
        nargs="?",
        default="eval",
        help="Evaluate fixed weights by default. To refit explicitly, use train_eval.",
    )
    args = parser.parse_args()
    started = datetime.now(timezone.utc).isoformat()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    records = [json.loads(x) for x in MANIFEST.read_text(encoding="utf8").splitlines()]
    feats = []
    kept = []
    for r in records:
        if (
            r["split"] == "train"
            or r["split"] == "test"
            or r["split"] in ("noise_stress_test", "stress_diagnostic_train_pair")
        ):
            p = PROJECT / r["input_path"]
            feats.append(features(p))
            kept.append(r)
    X = torch.from_numpy(np.stack(feats)[:, None]).float()
    y = torch.tensor([r["label"] for r in kept], dtype=torch.float32)
    train = np.array([i for i, r in enumerate(kept) if r["split"] == "train"])
    test = np.array([i for i, r in enumerate(kept) if r["split"] == "test"])
    stress = np.array([i for i, r in enumerate(kept) if r["split"] == "noise_stress_test"])
    stress_diagnostic = np.array(
        [i for i, r in enumerate(kept) if r["split"] == "stress_diagnostic_train_pair"]
    )

    def keys(index):
        return {kept[i]["source_path"] for i in index}

    if (len(train), len(test), len(stress), len(stress_diagnostic)) != (80, 128, 128, 80):
        raise ValueError("run prepare_data.py with the complete v1.1 sample list first")
    if (
        keys(train) & keys(test)
        or keys(test) != keys(stress)
        or keys(train) != keys(stress_diagnostic)
    ):
        raise ValueError("source overlap or incomplete test pairing")
    if args.command == "eval":
        model = load_model()
    else:
        model = CNNSTFTMel().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        for epoch in range(35):
            model.train()
            order = torch.randperm(len(train))
            for ids in order.split(16):
                ix = torch.from_numpy(train)[ids]
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(X[ix]), y[ix])
                loss.backward()
                opt.step()
        WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), WEIGHTS)
    model.eval()

    def scores(ix):
        with torch.inference_mode():
            return torch.sigmoid(model(X[torch.from_numpy(ix)])).cpu().numpy()

    run = OUT / "d04-cnn-stftmel-1.0"
    run.mkdir(parents=True, exist_ok=True)
    predictions = []
    for i, r in enumerate(kept):
        s = float(scores(np.array([i]))[0])
        predictions.append(
            {
                **r,
                "model_name": "CNN_STFTMel",
                "model_version": "d04-cnn-stftmel-1.0",
                "threshold": 0.5,
                "anomaly_score": s,
                "predicted_label": "abnormal" if s >= 0.5 else "normal",
                "model_input_channels": 1,
                "test_set_used_for_training": False,
            }
        )
    for name, ix in [
        ("train", train),
        ("test", test),
        ("noise_stress_test", stress),
        ("noise_stress_diagnostic_train_pairs", stress_diagnostic),
    ]:
        out = run / f"predictions_{name}.csv"
        keys = list(predictions[0])
        with out.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows([predictions[i] for i in ix])
    # Measure exactly the scalar values written in the raw prediction CSV.
    clean_score = np.array([predictions[i]["anomaly_score"] for i in test])
    noisy_score = np.array([predictions[i]["anomaly_score"] for i in stress])
    all_stress_score = np.r_[
        noisy_score, [predictions[i]["anomaly_score"] for i in stress_diagnostic]
    ]

    def metrics(ys, ss):
        pred = (ss >= 0.5).astype(int)
        return {
            "n": len(ys),
            "positive": int(ys.sum()),
            "threshold": 0.5,
            "AUROC": float(roc_auc_score(ys, ss)),
            "AUPRC": float(average_precision_score(ys, ss)),
            "F1": float(f1_score(ys, pred, zero_division=0)),
            "Recall": float(recall_score(ys, pred, zero_division=0)),
            "Precision": float(precision_score(ys, pred, zero_division=0)),
            "confusion_matrix_tn_fp_fn_tp": confusion_matrix(ys, pred, labels=[0, 1])
            .ravel()
            .tolist(),
        }

    ytest = y[test].numpy().astype(int)
    ystress = y[stress].numpy().astype(int)

    def grouped(ix):
        return {
            mid: metrics(
                np.array(
                    [predictions[i]["label"] for i in ix if predictions[i]["machine_id"] == mid]
                ),
                np.array(
                    [
                        predictions[i]["anomaly_score"]
                        for i in ix
                        if predictions[i]["machine_id"] == mid
                    ]
                ),
            )
            for mid in ("00", "02")
        }

    result = {
        "run_id": "d04-paired-holdout-v1.1",
        "command": args.command,
        "model_version": "d04-cnn-stftmel-1.0",
        "by_machine": {"plus6dB": grouped(test), "minus6dB": grouped(stress)},
        "experiment_id": "d04-cnn-stftmel-1.0",
        "dataset_id": "D04",
        "dataset_version": "v1.1-paired-128",
        "source_doi": "10.5281/zenodo.3384388",
        "model": "compact 2D CNN over fixed log-Mel/STFT features",
        "parameters": {
            "seed": SEED,
            "device": "CPU",
            "sample_rate_hz": 16000,
            "input_channels": "first of source 8 channels",
            "n_fft": 1024,
            "hop_length": 256,
            "n_mels": 64,
            "input_shape": [1, 64, 64],
            "train_count": len(train),
            "test_count": len(test),
            "paired_noise_test_count": len(stress),
            "snr_test": "6 dB",
            "stress_test_snr": "-6 dB paired mixture of the same 128 held-out originals; model has not trained on these originals",
            "epochs": 35,
            "batch_size": 16,
            "threshold": 0.5,
            "optimiser": "AdamW lr=.002 weight_decay=.001",
        },
        "started_at_utc": started,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "metrics_test_6dB": metrics(ytest, clean_score),
        "metrics_paired_noise_stress_minus6dB_on_independent_holdout": metrics(
            ystress, noisy_score
        ),
        "metrics_all_paired_stress_descriptive_includes_train_source_pairs_NOT_independent": metrics(
            np.concatenate([ytest, y[stress_diagnostic].numpy().astype(int)]), all_stress_score
        ),
        "weights_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
        "prediction_files": [
            "predictions_train.csv",
            "predictions_test.csv",
            "predictions_noise_stress_test.csv",
            "predictions_noise_stress_diagnostic_train_pairs.csv",
        ],
        "recalculation": "python src/d04/recalculate.py reports/d04/experiments/d04-cnn-stftmel-1.0/predictions_test.csv",
        "caveats": [
            "controlled course baseline with a stratified subset of two source machine IDs (00,02), 80 train and 128 holdout.",
            "Ground truth is the official folder label and remains pending independent human review.",
            "The 128 -6 dB headline stress samples pair with the 128 held-out +6 dB test recordings. Training-source noise pairs are reported separately as a diagnostic and excluded from the test headline.",
            "128 held-out original recording IDs. Paired SNR views count as one source.",
            "This experiment does not establish factory performance or generalisation to all machine IDs.",
        ],
    }
    (run / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
