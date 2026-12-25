"""A real event must be imported locally, with immutable source files and a joined acquisition record."""

from typing import Literal, Optional
from pathlib import Path
import json
from .schema import Identifier, Identity, Model, Digest, Association, CFG
from algorithms.common import ROOT, read, sha, rows, write, RUNS
from pydantic import Field, model_validator
from functools import lru_cache

PRIVATE = ROOT / "datasets/real_pairs/private"


class Capture(Identity):
    file: str = Field(min_length=1, max_length=240)
    sha256: Digest
    station_id: Identifier
    device_id: Identifier


class RealRecord(Identity):
    record_id: Identifier
    pairing_type: Literal["real"]
    visual: Capture
    audio: Capture
    measurement: Capture
    acquisition_log: str = Field(min_length=1, max_length=240)
    acquisition_sha256: Digest
    verified_by: Identifier
    measurement_config_sha256: Digest
    split: Optional[Literal["train", "validation", "test"]] = None
    ground_truth: Optional[Literal["OK", "NG"]] = None

    @model_validator(mode="after")
    def match(self):
        captures = [self.visual, self.audio, self.measurement]
        ts = [self.timestamp] + [q.timestamp for q in captures]
        if any(
            (x.product_id, x.inspection_id, x.batch_id)
            != (self.product_id, self.inspection_id, self.batch_id)
            for x in captures
        ):
            raise ValueError("采集对象不一致")
        if (max(ts) - min(ts)).total_seconds() > CFG["max_span_seconds"]:
            raise ValueError("采集窗口不一致")
        if len({c.sha256 for c in captures}) != 3:
            raise ValueError("采集文件不能跨模态复用")
        if self.split and not self.ground_truth:
            raise ValueError("真实评测集必须提供人工真值")
        return self


def resolve(root, name):
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("路径须相对现场档案目录")
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("现场证据文件不可用")
    return path


def by_id(root, identifier):
    if not identifier or Path(identifier).name != identifier or identifier in (".", ".."):
        raise ValueError("记录编号无效")
    p = resolve(root, identifier + ".json")
    r = RealRecord.model_validate(read(p))
    if r.record_id != identifier:
        raise ValueError("关联记录与文件不匹配")
    log = resolve(root, r.acquisition_log)
    if sha(log) != r.acquisition_sha256:
        raise ValueError("采集记录摘要失配")
    obj = read(log)
    if not isinstance(obj, dict):
        raise ValueError("采集日志必须是一个对象")
    if "timestamp" in obj:
        if (
            Identity.model_validate({k: obj.get(k) for k in Identity.model_fields}).timestamp
            != r.timestamp
        ):
            raise ValueError("日志事件时间与登记信息不一致")
    for key in ["product_id", "inspection_id", "batch_id"]:
        if obj.get(key) != getattr(r, key):
            raise ValueError("采集日志缺少一致的产品关联证据")
    for k in ["visual", "audio", "measurement"]:
        cap = getattr(r, k)
        if k in obj:
            meta = obj[k]
            if not isinstance(meta, dict) or not {"station_id", "device_id", "timestamp"}.issubset(
                meta
            ):
                raise ValueError("单项采集日志元数据不完整")
            expected = cap.model_dump(mode="json")
            logged = Capture.model_validate(
                {key: meta.get(key, value) for key, value in expected.items()}
            )
            if logged.model_dump(exclude={"file"}) != cap.model_dump(exclude={"file"}):
                raise ValueError("工位、设备、时间或关联信息与单项日志不符")
        if sha(resolve(root, cap.file)) != cap.sha256 or obj.get(k + "_sha256") != cap.sha256:
            raise ValueError("原始证据与日志不符")
    deny = benchmark_hashes()
    if any(c.sha256 in deny for c in (r.visual, r.audio, r.measurement)):
        raise ValueError("基准样本不可登记为现场真实配对")
    # Repacked PNGs with identical gray pixels have a different encoded file digest.
    if gray_digest(resolve(root, r.visual.file)) in deny:
        raise ValueError("图像像素与公开基准样本一致，须核实来源")
    return r


def gray_digest(path):
    from PIL import Image
    import cv2, numpy as np, hashlib

    try:
        with Image.open(path) as image:
            if image.size != (300, 300):
                return None
    except (OSError, Image.DecompressionBombError):
        return None
    raw = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    return None if raw is None else hashlib.sha256(raw.tobytes()).hexdigest()


@lru_cache(1)
def benchmark_hashes():
    catalog = read(RUNS / "D03/file-hashes.json")
    if catalog["source"] != sha(RUNS / "D03/partitions.jsonl") or catalog["unique"] != len(
        set(catalog["file_sha256"])
    ):
        raise ValueError("基准图像清单版本不符")
    keys = set(catalog["file_sha256"])
    for f in (
        ROOT / "datasets/D04_MIMII_Pump/manifest.jsonl",
        RUNS / "D04/zero_manifest.jsonl",
        RUNS / "D04/calibration_manifest.jsonl",
        RUNS / "D04/audit_manifest.jsonl",
        RUNS / "D05c/predictions.jsonl",
        RUNS / "D03/partitions.jsonl",
        ROOT / "datasets/synthetic_pairs/manifest.jsonl",
    ):
        for item in rows(f):
            keys.update(
                item[k]
                for k in [
                    "source_sha256",
                    "processed_sha256",
                    "sha256",
                    "image_sha256",
                    "audio_sha256",
                ]
                if k in item
            )
    return keys


def verify(pair: Association, root=PRIVATE):
    if pair.pairing_type == "synthetic":
        return
    r = by_id(root, pair.record_id)
    if (r.product_id, r.inspection_id, r.batch_id, r.timestamp) != (
        pair.product_id,
        pair.inspection_id,
        pair.batch_id,
        pair.timestamp,
    ):
        raise ValueError("当前任务不属于该采集记录")
    for k in ["visual", "audio", "measurement"]:
        q = getattr(pair, k)
        cap = getattr(r, k)
        if q and (q.sha256 != cap.sha256 or q.timestamp != cap.timestamp):
            raise ValueError("输入与登记的原始数据不匹配")


def catalog(root=PRIVATE):
    records = []
    invalid = []
    seen = set()
    groups = {}
    products = {}
    for f in sorted(root.glob("*.json")):
        try:
            rec = by_id(root, f.stem)
            if rec.inspection_id in seen:
                raise ValueError("检测编号重复")
            from backend.vision import MeasureRequest

            cfg = resolve(root, "cases/" + rec.record_id + "/measurement.json")
            if sha(cfg) != rec.measurement_config_sha256:
                raise ValueError("标定文件摘要不一致")
            params = MeasureRequest.model_validate_json(cfg.read_bytes())
            params.require_station(rec.measurement.station_id)
            seen.add(rec.inspection_id)
            if rec.split:
                if products.setdefault(rec.product_id, rec.split) != rec.split:
                    raise ValueError("同产品跨集合")
                pix = gray_digest(resolve(root, rec.visual.file))
                if pix is not None and groups.setdefault(pix, rec.split) != rec.split:
                    raise ValueError("同一灰度图跨集合")
                for cap in (rec.visual, rec.audio, rec.measurement):
                    if groups.setdefault(cap.sha256, rec.split) != rec.split:
                        raise ValueError("同源数据跨集合")
            records.append(rec)
        except (OSError, ValueError, TypeError) as e:
            invalid.append({"record": f.name, "error": type(e).__name__})
    return records, invalid


if __name__ == "__main__":
    valid, invalid = catalog()
    write(
        ROOT / "runtime/real-pairs-audit.local.json",
        dict(valid=[r.model_dump(mode="json") for r in valid], invalid=invalid),
    )
    print("有效", len(valid), "隔离", len(invalid))
