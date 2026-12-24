"""Local, synchronous inference shared by single uploads and batch workers.

Call predict("D01", tested, template) for a registered PCB pair or predict(ds,
path) for D02-D04. Pass render=False for metrics-only loops. The result has no
dependency on ground truth, saved test predictions or filenames.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import tempfile
import threading
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PIL.Image import open as _open_image


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
_LOCK = threading.RLock()
_DEFAULT = {"D01": 0.25, "D02": None, "D03": 0.5, "D04": 0.5}


def _required(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到文件 {path.name}")
    return path


def _image(path, pcb=False):
    # Check dimensions before decompression. The file extension is not trusted.
    try:
        with _open_image(path, formats=["JPEG", "PNG", "BMP", "WEBP"]) as im:
            if im.width * im.height > 24000000 or min(im.size) < 32:
                raise ValueError("图像大小应在 32 × 32 至 2400 万像素之间")
            if pcb:
                if im.size != (640, 640):
                    raise ValueError("D01 需要两张对齐的 640 × 640 图像")
                im.verify()
            else:
                return im.convert("RGB")
        # D01 was trained with OpenCV grayscale decode, including for JPEG.
        data = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if data is None or data.shape != (640, 640):
            raise ValueError("D01 图像解码失败")
        return data
    except (OSError, SyntaxError, ImportError, cv2.error, Image.DecompressionBombError) as exc:
        raise ValueError(f"图像损坏或格式不支持，文件 {path.name}") from exc


def _wave(path):
    # SciPy supports the WAVE_FORMAT_EXTENSIBLE PCM header on the original
    # eight-channel MIMII WAVs. Python 3.9's wave reader does not.
    from scipy.io import wavfile

    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("WAV 超过 16 MiB，请使用 60 秒以内的录音")
    try:
        with path.open("rb") as f:
            header = f.read(12)
            if (
                header[:4] != b"RIFF"
                or header[8:12] != b"WAVE"
                or int.from_bytes(header[4:8], "little") + 8 > path.stat().st_size
            ):
                raise ValueError("WAV 数据不完整")
        rate, data = wavfile.read(path)
    except (EOFError, OSError, ValueError, TypeError, IndexError) as exc:
        raise ValueError(f"WAV 损坏或格式不支持，文件 {path.name}") from exc
    channels = data.shape[1] if data.ndim == 2 else 1
    if rate != 16000 or channels not in (1, 8) or data.dtype != np.int16:
        raise ValueError("D04 仅接受 16 kHz、16 位 PCM、单声道或八声道 WAV")
    if not 2 * rate <= len(data) <= 60 * rate:
        raise ValueError("D04 录音须为 2 至 60 秒，基线时长为 10 秒")
    return (data[:, 0].copy() if data.ndim == 2 else data), channels


@lru_cache(maxsize=4)
def _model(ds):
    """Load trusted project weights once per worker, without online downloads."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if ds == "D01":
        os.environ.setdefault("YOLO_OFFLINE", "true")
        os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())
        from ultralytics import YOLO

        config = json.loads((ROOT / "configs/D01.json").read_text(encoding="utf-8-sig"))
        model = YOLO(str(_required(ROOT / config["final_weights"])))
        return model, config["training"], device
    if ds == "D02":
        from . import d02
        from torchvision.models import resnet18

        filename = "resnet18-f37072fd.pth"
        weights = MODELS / filename
        if not weights.exists():
            weights = Path(torch.hub.get_dir()) / "checkpoints" / filename
        backbone = resnet18(weights=None)
        backbone.load_state_dict(torch.load(_required(weights), map_location="cpu", weights_only=True))

        class OfflineFeatures(d02.FeatureNet):
            # Reuse the exact feature extractor's forward pass; bypass the
            # torchvision constructor that would fetch a missing backbone.
            def __init__(self):
                torch.nn.Module.__init__(self)
                for key in ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3"):
                    setattr(self, key, getattr(backbone, key))

        ck = torch.load(_required(d02.model_path()), map_location="cpu", weights_only=True)
        return (
            OfflineFeatures().eval().to(device),
            ck["bank"].to(device),
            float(ck["image_threshold"]),
            d02.TF,
            device,
        )
    if ds == "D03":
        from . import d03

        ck = torch.load(_required(MODELS / "d03_resnet18_v1.pt"), map_location="cpu", weights_only=True)
        model = d03.model_load(pretrained=False)
        model.load_state_dict(ck["state_dict"])
        return model.eval().to(device), d03.Cast([]).tf, device
    from .d04 import train_eval as d04

    return d04.load_model(_required(d04.WEIGHTS)), d04.features


def _pcb_overlay(gray, boxes):
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    colors = [
        (26, 124, 255),
        (239, 131, 45),
        (170, 59, 227),
        (58, 190, 44),
        (36, 205, 248),
        (209, 194, 15),
    ]
    for item in boxes:
        x1, y1, x2, y2 = map(round, item["box"])
        ink = colors[item["class_id"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), ink, 2)
        text = "{} {:.0%}".format(item["class_name"], item["confidence"])
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        left, bottom = min(x1, 634 - tw), max(y1 - 3, th + 7)
        cv2.rectangle(out, (left, bottom - th - 6), (left + tw + 5, bottom + 2), (28, 32, 40), -1)
        cv2.putText(
            out,
            text,
            (left + 2, bottom - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (250, 250, 250),
            1,
            cv2.LINE_AA,
        )
    return out


def _heat_overlay(image, patch):
    source = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    grid = cv2.resize(patch, (224, 224), interpolation=cv2.INTER_LINEAR)
    # Contrast is local to the sample, and never used in the threshold decision.
    strength = (grid - grid.min()) / max(float(np.ptp(grid)), 1e-8)
    strength = cv2.resize(strength, image.size)
    colors = cv2.applyColorMap((255 * strength).astype(np.uint8), cv2.COLORMAP_TURBO)
    return cv2.addWeighted(source, 0.57, colors, 0.43, 0)


def _spectrogram(samples):
    """Calibrated time and frequency axes, waveform extrema and STFT magnitude."""
    from scipy.signal import stft

    signal = samples.astype("float32") / 32768.0
    seconds = len(signal) / 16000
    _, times, spectrum = stft(signal, fs=16000, nperseg=1024, noverlap=768, boundary=None)
    db = 20 * np.log10(np.maximum(np.abs(spectrum), 1e-6))
    colors = cv2.applyColorMap(
        np.clip((db[::-1] + 100) * 2.55, 0, 255).astype("uint8"), cv2.COLORMAP_MAGMA
    )
    x0, width = 84, 916
    canvas = np.full((550, 1040, 3), (249, 247, 245), dtype="uint8")

    def text(s, x, y, size=0.52):
        cv2.putText(canvas, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (83, 61, 35), 1, cv2.LINE_AA)

    peak = max(float(np.max(np.abs(signal))), 0.001)
    text(f"WAVEFORM   /   CH 1    16 kHz    {seconds:.2f} s", x0, 28, 0.62)
    for i in (1, 0, -1):
        y = 126 - i * 73
        cv2.line(canvas, (x0, y), (x0 + width, y), (222, 216, 206))
        text(f"{i * peak:+.3f}", 9, y + 4)
    # Bin extrema instead of subsampling to preserve short transients.
    edges = np.linspace(0, len(signal), width + 1, dtype=int)
    low = np.minimum.reduceat(signal, edges[:-1]) / peak
    high = np.maximum.reduceat(signal, edges[:-1]) / peak
    for i in range(width):
        cv2.line(
            canvas,
            (x0 + i, 126 - round(float(low[i]) * 73)),
            (x0 + i, 126 - round(float(high[i]) * 73)),
            (204, 112, 39),
        )
    text("STFT   /   1024 samples    hop 256", x0, 246, 0.62)
    text("-100", 681, 245)
    ramp = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[None], cv2.COLORMAP_MAGMA)
    canvas[232:246, 729:919] = cv2.resize(ramp, (190, 14))
    text("0 dB", 931, 245)
    for k in (0, 2, 4, 6, 8):
        text(f"{k} kHz", 17, 498 - 28 * k)
    left = round(times[0] / seconds * width)
    right = round(times[-1] / seconds * width)
    canvas[270:494, x0 + left : x0 + right] = cv2.resize(colors, (right - left, 224))
    for i in range(6):
        x = x0 + round(width * i / 5)
        text(f"{seconds * i / 5:g} s", x - 16, 526)
    return canvas


def _jpeg(image):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 93])
    if not ok:
        raise ValueError("检测图编码失败")
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def predict(ds, path, template=None, threshold=None, render=True, capture=False, cross_domain=False):
    """Run one model on one input. No GT or reference predictions are read.

    D01: score is the maximum confidence among retained boxes, or zero.
    D02: score is a maximum patch distance, not a calibrated probability.
    D03: score is P(NG). D04: score is P(abnormal).
    """
    if ds not in _DEFAULT:
        raise ValueError("仅支持 D01、D02、D03 和 D04")
    limit = 2 if ds == "D02" else 1
    if threshold is not None:
        threshold = float(threshold)
        if not 0 <= threshold <= limit:
            raise ValueError(f"{ds} 阈值范围为 0 至 {limit}")
    else:
        threshold = _DEFAULT[ds]
    path = _required(path)
    if ds == "D01":
        if not template:
            raise ValueError("D01 需要待检图与同一电路板的配准模板图")
        tested = _image(path, pcb=True)
        reference = _image(_required(template), pcb=True)
    elif ds == "D04":
        samples, channels = _wave(path)
    else:
        source = _image(path)

    import torch

    boxes, extra = [], {}
    # The Ultralytics predictor mutates its per-call state. A worker owns one
    # model for each task and does not change its settings concurrently.
    with _LOCK, torch.inference_mode():
        if ds == "D01":
            from .d01.train import CLASSES, encode_pair

            model, config, device = _model(ds)
            output = model.predict(
                source=encode_pair(tested, reference),
                imgsz=config["image_size"],
                iou=config["nms_iou"],
                conf=0.001,
                device=device,
                verbose=False,
            )[0]
            if capture:
                extra["proposals"] = []
            for row in output.boxes.data.cpu().tolist():
                x1, y1, x2, y2, confidence, cls = row
                if capture:
                    extra["proposals"].append(
                        dict(
                            class_id=int(cls),
                            class_name=CLASSES[int(cls)],
                            confidence=confidence,
                            box=[round(v, 2) for v in [x1, y1, x2, y2]],
                        )
                    )
                if confidence >= threshold:
                    boxes.append(
                        dict(
                            class_id=int(cls),
                            class_name=CLASSES[int(cls)],
                            confidence=confidence,
                            box=[x1, y1, x2, y2],
                        )
                    )
            score = max((item["confidence"] for item in boxes), default=0.0)
            label = "检出缺陷" if boxes else "未检出缺陷"
            extra["nms_confidence_floor"] = 0.001
        elif ds == "D02":
            from scipy.ndimage import gaussian_filter

            model, bank, calibrated, transform, device = _model(ds)
            if threshold is None:
                threshold = calibrated
            features = model(transform(source)[None].to(device))[0]
            c, h, w = features.shape
            descriptors = features.permute(1, 2, 0).reshape(-1, c)
            distances = torch.cdist(descriptors, bank).amin(dim=1)
            patch = gaussian_filter(distances.view(h, w).cpu().numpy(), sigma=1.2)
            if capture:
                extra["heatmap"] = cv2.resize(patch, (224, 224), interpolation=cv2.INTER_LINEAR)
            score = float(patch.max())
            label = "异常" if score >= threshold else "正常"
            extra["peak_grid_yx"] = list(map(int, np.unravel_index(patch.argmax(), patch.shape)))
            extra["grid_shape"] = [h, w]
        elif ds == "D03":
            model, transform, device = _model(ds)
            logits = model(transform(source.convert("L"))[None].to(device))
            score = float(logits.softmax(1)[0, 1].cpu())
            label = "NG" if score >= threshold else "OK"
            extra["confidence"] = score if label == "NG" else 1 - score
        else:
            from scipy.io import wavfile

            model, features = _model(ds)
            mono = io.BytesIO()
            wavfile.write(mono, 16000, samples)
            mono.seek(0)
            x = torch.from_numpy(features(mono))[None, None]
            logit = model(x)
            # D05 was scored by d04.predict_one (NumPy float64). Rounded float32
            # probabilities near 1 create ranking ties in this saturated test.
            score = (
                float(1 / (1 + np.exp(-np.clip(float(logit.item()), -40, 40))))
                if cross_domain
                else float(logit.sigmoid().item())
            )
            label = "异常" if score >= threshold else "正常"
            extra.update(
                channels=channels,
                input_channel=1,
                sample_rate_hz=16000,
                duration_seconds=len(samples) / 16000,
            )
    if not math.isfinite(score):
        raise ValueError(f"{ds} 推理分数无效，请核查输入与模型")

    image = None
    if render:
        if ds == "D01":
            frame = _pcb_overlay(tested, boxes)
        elif ds == "D02":
            frame = _heat_overlay(source, patch)
        elif ds == "D03":
            frame = cv2.cvtColor(np.asarray(source), cv2.COLOR_RGB2BGR)
        else:
            frame = _spectrogram(samples)
        image = _jpeg(frame)
    return dict(label=label, score=score, threshold=threshold, boxes=boxes, image=image, **extra)
