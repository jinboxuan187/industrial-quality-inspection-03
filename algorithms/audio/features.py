"""Channel, duration, calibration and time-frequency features shared by train and serve."""

from __future__ import annotations
from pathlib import Path
import math, warnings
import numpy as np
from scipy.io import wavfile
from scipy.fft import dct
from scipy.signal import resample_poly, stft
from src.d04.train_eval import mel_filterbank
from algorithms.common import CONFIG, read, WEIGHTS, RUNS, ROOT, sha, rows

CFG = read(CONFIG / "D04.json")
SR = CFG["sample_rate"]
LENGTH = SR * CFG["segment_seconds"]
NFFT = CFG["frame"]
HOP = CFG["hop"]
MEL = mel_filterbank(SR, NFFT, CFG["mel_bins"])
OUT = RUNS / "D04"
WEIGHT = WEIGHTS / "pump-cnn.pt"


def load(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    if path.stat().st_size > 32 * 1024**2 or path.stat().st_size < 44:
        raise ValueError("WAV 文件为空、超出上限或头部不完整")
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*Reached EOF.*")
            sr, x = wavfile.read(path)
    except Exception as e:
        raise ValueError("无法解析 WAV 文件或数据不完整") from e
    channels = 1 if x.ndim == 1 else x.shape[1]
    if not 8000 <= sr <= 96000 or x.ndim not in [1, 2] or not 1 <= channels <= 8:
        raise ValueError("支持 8 至 96 kHz、1 至 8 声道的 WAV")
    if x.ndim == 2:
        x = x[:, 0]
    seconds = len(x) / sr
    if not CFG["min_seconds"] <= seconds <= CFG["max_seconds"]:
        raise ValueError("音频时长应在 0.5 至 60 秒内")
    if x.dtype.kind == "i":
        x = x.astype("f") / float(2 ** (x.dtype.itemsize * 8 - 1))
    elif x.dtype == np.uint8:
        x = (x.astype("f") - 128) / 128
    elif x.dtype.kind == "f":
        x = x.astype("f")
    else:
        raise ValueError("不支持的音频编码")
    if not np.isfinite(x).all() or np.max(abs(x)) > 1.001:
        raise ValueError("音频幅值无效")
    clipped = float(np.mean(np.abs(x) >= 0.999))
    if sr != SR:
        g = math.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype("f")
    x = x - x.mean()
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < 1e-5:
        raise ValueError("静音或有效泵声不足，需重新录制")
    return x, dict(
        sample_rate=SR,
        original_sample_rate=sr,
        original_channels=channels,
        channel_used=1,
        duration_seconds=seconds,
        rms_dbfs=20 * math.log10(rms),
        clipped_fraction=clipped,
        segment_seconds=CFG["segment_seconds"],
    )


def split(x):
    if len(x) < LENGTH:
        return [(0, len(x), np.pad(x, (0, LENGTH - len(x)), mode="reflect"))]
    starts = list(range(0, len(x) - LENGTH + 1, LENGTH))
    if starts[-1] + LENGTH < len(x):
        starts.append(len(x) - LENGTH)
    return [(i, i + LENGTH, x[i : i + LENGTH]) for i in starts]


def spectrogram(x):
    _, _, z = stft(x, fs=SR, nperseg=NFFT, noverlap=NFFT - HOP, boundary=None, padded=True)
    power = np.abs(z) ** 2
    db = 10 * np.log10(np.maximum(power, 1e-12))
    mel = 10 * np.log10(np.maximum(MEL @ power, 1e-12))
    mfcc = dct(mel, axis=0, norm="ortho")[: CFG["mfcc"]]
    return db, mel, mfcc


def descriptor(x):
    db, m, c = spectrogram(x)
    avg = db.mean(1)
    v = np.concatenate(
        [
            avg,
            db.std(1),
            m.mean(1),
            m.std(1),
            np.abs(np.diff(m, axis=1)).mean(1),
            c.mean(1),
            c.std(1),
        ]
    )
    return m.astype("f"), v.astype("f")


def featurize(x):
    segments = split(x)
    a, v = zip(*(descriptor(q) for _, _, q in segments))
    return np.stack(a), np.stack(v), [(start / SR, end / SR) for start, end, _ in segments]


def check_source(row):
    p = ROOT / row["input_path"]
    key = row.get("processed_sha256") or row.get("pcm_sha256")
    if row["dataset_id"] == "D04" and sha(p) != key:
        raise ValueError("D04 清单摘要不一致")
    if row["dataset_id"] == "D05" and sha(p) != row["source_sha256"] and sha(p) != key:
        import hashlib

        if hashlib.sha256(wavfile.read(p)[1].tobytes()).hexdigest() != key:
            raise ValueError("D05 清单摘要不一致")
    return p


def inventory():
    data = rows(ROOT / "datasets/D04_MIMII_Pump/manifest.jsonl")
    grouped = {
        s: sorted([r for r in data if r["split"] == s], key=lambda r: r["source_path"])
        for s in ("train", "stress_diagnostic_train_pair", "test", "noise_stress_test")
    }
    train, aug, test, stress = grouped.values()
    source = lambda a: [(r["source_path"], r["label"]) for r in a]
    if (
        len(train) != 80
        or len(test) != 128
        or source(train) != source(aug)
        or source(test) != source(stress)
        or len({r["source_path"] for r in train + test}) != 208
    ):
        raise ValueError("录音同源泄漏或配对不完整")
    return train, aug, test, stress
