"""Verify a stationary gauge series with metrology evidence, without altering the inputs."""

from __future__ import annotations
import argparse, hashlib
from pathlib import Path
from typing import Literal
from pydantic import Field, model_validator
from algorithms.common import read, sha, write, utc, TMP
from algorithms.fusion.registry import resolve
from algorithms.fusion.schema import Model, Identifier, Digest
from algorithms.vision.measurement import measure, repeat, gray
from backend.vision import MeasureRequest


class Exposure(Model):
    capture_id: Identifier
    file: str = Field(min_length=1, max_length=240)
    sha256: Digest


class Series(Model):
    series_id: Identifier
    standard_id: Identifier
    station_id: Identifier
    instrument_id: Identifier
    verification_record: str = Field(min_length=1, max_length=240)
    verification_sha256: Digest
    specification_record: str = Field(min_length=1, max_length=240)
    specification_sha256: Digest
    measurement: str = Field(min_length=1, max_length=240)
    measurement_sha256: Digest
    maximum_mae_mm: float = Field(gt=0)
    maximum_sd_mm: float = Field(gt=0)
    exposures: list[Exposure] = Field(min_length=2)

    @model_validator(mode="after")
    def distinct(self):
        for key in ("capture_id", "file", "sha256"):
            if len({getattr(item, key) for item in self.exposures}) != len(self.exposures):
                raise ValueError("需要独立采集，拒绝重复编号、原图或文件摘要")
        return self


def verify(manifest):
    source = Path(manifest).resolve()
    base = source.parent
    return verify_series(Series.model_validate(read(source)), base, sha(source))


def verify_series(series, base, manifest_sha256):

    def evidence(file, digest):
        f = resolve(base, file)
        if f.stat().st_size == 0 or sha(f) != digest:
            raise ValueError("来源证据缺失或文件已变化")
        return f

    evidence(series.verification_record, series.verification_sha256)
    evidence(series.specification_record, series.specification_sha256)
    cfg = MeasureRequest.model_validate(
        read(evidence(series.measurement, series.measurement_sha256))
    )
    cfg.require_station(series.station_id)
    if cfg.spec.reference_mm is None:
        raise ValueError("需同工位标定和计量参考真值，演示配置不适用")
    pixels = set()
    results = []
    for item in series.exposures:
        path = evidence(item.file, item.sha256)
        digest = hashlib.sha256(gray(path).tobytes()).hexdigest()
        if digest in pixels:
            raise ValueError("相同图像像素不能计为多次独立曝光")
        pixels.add(digest)
        result, _ = measure(path, cfg.camera, cfg.spec, cfg.rois)
        row = result["inspection_result"]["measurements"][0]
        results.append(dict(capture_id=item.capture_id, sha256=item.sha256, **row))
    summary = repeat([r["measured_mm"] for r in results], cfg.spec.reference_mm)
    meets = (
        summary["mae_mm"] <= series.maximum_mae_mm
        and summary["sd_mm"] <= series.maximum_sd_mm
        and all("warning" not in r for r in results)
    )
    return dict(
        series_id=series.series_id,
        station_id=series.station_id,
        standard_id=series.standard_id,
        instrument_id=series.instrument_id,
        manifest_sha256=manifest_sha256,
        measurement_sha256=series.measurement_sha256,
        verification_sha256=series.verification_sha256,
        specification_sha256=series.specification_sha256,
        utc=utc(),
        reference_mm=cfg.spec.reference_mm,
        maximum_mae_mm=series.maximum_mae_mm,
        maximum_sd_mm=series.maximum_sd_mm,
        metrics=summary,
        readings=results,
        within_declared_error_limits=meets,
        human_review="pending",
        production_release=False,
        scope="仅核对申报文件、固定工位读数和误差。计量证书、公差批准与独立采集真实性需由质量人员审核。",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    data = verify(args.manifest)
    target = TMP / "wo03/station" / ("series-" + data["manifest_sha256"][:20] + ".local.json")
    write(target, data)
    print(
        target.name,
        data["metrics"],
        "within_declared_error_limits",
        data["within_declared_error_limits"],
    )
    if not data["within_declared_error_limits"]:
        raise SystemExit(2)
