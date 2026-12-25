"""Prepare local station and same-event manifests from operator-supplied, original evidence."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from algorithms.common import read, sha
from hashlib import sha256
from algorithms.fusion.registry import RealRecord, resolve, benchmark_hashes, gray_digest
from scripts.verify_station import Series, verify_series
from backend.vision import MeasureRequest

KINDS = ("visual", "measurement", "audio")


def serialize(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def save_new(output, value):
    text = serialize(value)
    with output.open("x", encoding="utf-8", newline="\n") as target:
        target.write(text)


def exact(d, keys, name):
    if not isinstance(d, dict) or set(d) != set(keys):
        raise ValueError(name + " 字段不符，应包含 " + ", ".join(sorted(keys)))


def required_file(directory, name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("缺少相对文件名")
    p = resolve(directory, name)
    if not p.stat().st_size:
        raise ValueError("不接受空文件")
    return p


def station(manifest):
    manifest = Path(manifest).resolve()
    base = manifest.parent
    src = read(manifest)
    exact(
        src,
        set(Series.model_fields)
        - {"verification_sha256", "specification_sha256", "measurement_sha256"},
        "计量采集表",
    )
    for field, out in [
        ("verification_record", "verification_sha256"),
        ("specification_record", "specification_sha256"),
        ("measurement", "measurement_sha256"),
    ]:
        src[out] = sha(required_file(base, src[field]))
    if not isinstance(src["exposures"], list):
        raise ValueError("需要独立曝光列表")
    for r in src["exposures"]:
        exact(r, ["capture_id", "file"], "独立曝光")
        r["sha256"] = sha(required_file(base, r["file"]))
    data = Series.model_validate(src)
    out = base / "series.local.json"
    # A pending series is never a certificate. Keep the source manifest unchanged.
    value = data.model_dump(mode="json")
    result = verify_series(data, base, sha256(serialize(value).encode("utf-8")).hexdigest())
    save_new(out, value)
    return out, result


def event(manifest):
    """Use an existing acquisition-system log. Never infer identity or timestamps from filenames."""
    from algorithms.audio.features import load
    from algorithms.vision.measurement import gray, measure

    manifest = Path(manifest).resolve()
    folder = manifest.parent
    entry = read(manifest)
    exact(
        entry,
        ["record_id", "verified_by", "split", "ground_truth", "acquisition_log", *KINDS],
        "检测登记表",
    )
    if folder.parent.name != "cases" or folder.name != entry["record_id"]:
        raise ValueError("目录应为 cases/记录编号，且与登记表一致")
    root = folder.parent.parent
    log_file = required_file(folder, entry["acquisition_log"])
    log = read(log_file)
    common = ["product_id", "inspection_id", "batch_id"]
    required = {*common, "timestamp", *(k + "_sha256" for k in KINDS), *KINDS}
    if not isinstance(log, dict) or not required.issubset(log):
        raise ValueError("原始采集日志缺关联字段、采集信息或原始摘要")
    cfg_file = required_file(folder, "measurement.json")
    cfg = MeasureRequest.model_validate(read(cfg_file))
    data = {key: log[key] for key in common + ["timestamp"]}
    data.update({k: entry[k] for k in ["record_id", "verified_by", "split", "ground_truth"]})
    data.update(
        pairing_type="real",
        acquisition_log=log_file.relative_to(root).as_posix(),
        acquisition_sha256=sha(log_file),
        measurement_config_sha256=sha(cfg_file),
    )
    files = {}
    for k in KINDS:
        file = files[k] = required_file(folder, entry[k])
        meta = log[k]
        if not isinstance(meta, dict) or not {"timestamp", "station_id", "device_id"}.issubset(
            meta
        ):
            raise ValueError("采集日志缺少时间、工位或设备编号 " + k)
        digest = sha(file)
        if log[k + "_sha256"] != digest:
            raise ValueError("原文件与采集日志摘要不符 " + k)
        if "sha256" in meta and meta["sha256"] != digest:
            raise ValueError("单项文件摘要不一致 " + k)
        for key in common:
            if key in meta and meta[key] != log[key]:
                raise ValueError("单项产品、事件或批次不符 " + k)
        cap = {key: log[key] for key in common}
        cap.update({key: meta[key] for key in ["timestamp", "station_id", "device_id"]})
        cap.update(file=file.relative_to(root).as_posix(), sha256=digest)
        data[k] = cap
    record = RealRecord.model_validate(data)
    if record.record_id != folder.name:
        raise ValueError("核对去除首尾空格后的记录编号")
    cfg.require_station(record.measurement.station_id)
    deny = benchmark_hashes()
    if (
        any(getattr(record, k).sha256 in deny for k in KINDS)
        or gray_digest(files["visual"]) in deny
    ):
        raise ValueError("基准样本不能作为现场证据")
    gray(files["visual"])
    load(files["audio"])
    measure(files["measurement"], cfg.camera, cfg.spec, cfg.rois)
    # Keep the candidate inside the case. The registry reads only files at the private root.
    out = folder / "record.pending.local.json"
    if (root / (record.record_id + ".json")).exists():
        raise FileExistsError("正式登记已经存在，请先比对原记录")
    save_new(out, record.model_dump(mode="json"))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["station", "event"])
    parser.add_argument("manifest", type=Path)
    a = parser.parse_args()
    try:
        if a.mode == "station":
            out, result = station(a.manifest)
            print(out.name, result["metrics"], "仅核验申报误差，人工审核待完成")
            if not result["within_declared_error_limits"]:
                raise SystemExit(2)
        else:
            print(
                event(a.manifest).name, "现场候选已生成，尚未入库。身份与原始采集真实性待人工核对。"
            )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
