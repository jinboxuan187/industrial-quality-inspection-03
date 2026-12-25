"""Online WAV inspection. Margins are not probabilities. Signal clips are never synthesized."""

from __future__ import annotations
import time, numpy as np, cv2
from .features import *
from .models import score, classify, pretrained
from algorithms.common import utc, sha
from src.runner import _jpeg
from functools import lru_cache


@lru_cache(1)
def calibration():
    cfg = read(RUNS / "D04c/calibration.json")
    if sha(WEIGHT) != cfg["weight"]:
        raise ValueError("模型和校准参数不匹配")
    return cfg


def views(x):
    spec, mel, cep = spectrogram(x)
    images = {}
    points = np.array_split(x, 720)
    wave = np.array([[v.min(), v.max()] for v in points])
    g = np.full((180, 720, 3), (41, 32, 23), dtype="u1")
    h = max(np.max(abs(wave)), 1e-6)
    for i, (lo, hi) in enumerate((89 - wave * 82 / h).astype(int)):
        cv2.line(g, (i, lo), (i, hi), (175, 212, 51), 1)
    images["waveform"] = _jpeg(g)
    for k, a in [("stft", spec), ("mel", mel), ("mfcc", cep)]:
        if k == "mfcc":
            a = (a - a.mean(1, keepdims=True)) / np.maximum(a.std(1, keepdims=True), 0.01)
        lo, hi = np.percentile(a, [2, 99])
        z = np.clip((a - lo) / max(hi - lo, 0.01), 0, 1)
        pixels = cv2.resize(z[::-1].copy(), (720, 220), interpolation=cv2.INTER_AREA)
        images[k] = _jpeg(cv2.applyColorMap((pixels * 255).astype("u1"), cv2.COLORMAP_VIRIDIS))
    return images


@lru_cache(1)
def known_sources():
    known = {d["processed_sha256"] for g in inventory() for d in g}
    for name in ["zero_manifest", "calibration_manifest", "audit_manifest"]:
        known.update(d["processed_sha256"] for d in rows(OUT / (name + ".jsonl")))
    return frozenset(known)


def inspect_audio(path, domain="unverified", render=True):
    if domain not in ("D04", "D05", "unverified"):
        raise ValueError("工况无效")
    start = time.perf_counter()
    key = sha(path)
    x, meta = load(path)
    from algorithms.resources import require

    require("pump")
    m, v, times = featurize(x)
    state, modules = pretrained()
    cfg = calibration()
    raw, f = score(state, m, v, modules)
    pred, s = classify(raw, cfg["params"])
    segments = []
    for i, (a, b) in enumerate(times):
        freq = np.fft.rfftfreq(NFFT, 1 / SR)
        peak_db = np.mean(v[i, : len(freq)].reshape(-1, 1), 1)
        idx = int(peak_db[1:].argmax()) + 1
        segments.append(
            dict(
                start_s=a,
                end_s=b,
                anomaly_score=float(s[i]),
                above_file_threshold=bool(s[i] >= pred["threshold"]),
                dominant_hz=float(freq[idx]),
            )
        )
    meta.update(
        stft_frame=NFFT,
        hop=HOP,
        mel_bins=CFG["mel_bins"],
        mfcc=CFG["mfcc"],
        segment_count=len(times),
        domain=domain,
    )
    flags = []
    if domain == "D04":
        if key not in known_sources():
            flags.append("未登记的声音来源，按未验证工况处理")
    if domain != "D04":
        flags.append("未通过该工况的现场验证")
    if meta["clipped_fraction"] > 0.001 or meta["duration_seconds"] < 2:
        flags.append("录音削波或有效时长不足")
    if pred["confidence"] < 0.8:
        flags.append("声学分类把握不足")
    result = dict(
        sample_id="AUD-" + key[:16],
        dataset_id=domain,
        task_type="audio_anomaly_detection",
        model_version=cfg["model_version"],
        source={"sha256": key},
        created_at=utc(),
        prediction=pred,
        features=meta,
        segments=segments,
        peak_segment=segments[int(s.argmax())],
        review_reasons=flags,
        review_required=bool(flags),
        inference_time_ms=round(1000 * (time.perf_counter() - start), 2),
    )
    return result, views(x) if render else {}, f.mean(0)
