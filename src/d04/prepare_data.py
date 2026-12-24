from pathlib import Path
import argparse, csv, hashlib, json, struct, zlib
import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "../../work/audio"
SRC = SRC.resolve()
OUT = ROOT / "datasets/D04_MIMII_Pump/processed"
MAN = ROOT / "datasets/D04_MIMII_Pump/manifest.jsonl"


def iter_entries():
    for snr in [6, -6]:
        source = SRC / f"{snr}_dB_pump/pump"
        for machine_id in ("00", "02"):
            for label in ("normal", "abnormal"):
                for idx in (*range(26), *range(58, 84)):
                    yield snr, machine_id, label, idx, source / f"id_{machine_id}" / label / f"{idx:08d}.wav"


def main():
    parser = argparse.ArgumentParser(
        description="Validate official MIMII sources and prepare first-channel WAV files"
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=SRC,
        help="work/audio containing the range-extracted +6_dB_pump and -6_dB_pump folders",
    )
    args = parser.parse_args()
    source_root = args.source.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for snr, machine, label, idx, src in iter_entries():
        src = source_root / f"{snr}_dB_pump" / "pump" / f"id_{machine}" / label / f"{idx:08d}.wav"
        sr, x = wavfile.read(src)
        if sr != 16000 or x.shape != (160000, 8) or x.dtype != np.int16:
            raise ValueError(f"Unexpected source format {src}: {sr}, {x.shape}")
        mono = x[:, 0].astype(np.int16, copy=True)
        target = OUT / f"{snr:+03d}dB" / f"id_{machine}" / label / f"{idx:08d}.wav"
        target.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(target, sr, mono)
        raw = src.read_bytes()
        processed_hash = hashlib.sha256(target.read_bytes()).hexdigest()
        records.append(
            dict(
                case_id=f"D04_ID{machine}_{label.upper()}_{idx:04d}_{snr:+03d}DB",
                dataset_id="D04",
                dataset_version="v1.1-paired-128",
                task_type="audio_anomaly_detection",
                input_path=target.relative_to(ROOT).as_posix(),
                source_archive=f"{snr}_dB_pump.zip",
                source_path=f"pump/id_{machine}/{label}/{idx:08d}.wav",
                source_sha256=hashlib.sha256(raw).hexdigest(),
                source_zip_crc32=f"{zlib.crc32(raw):08x}",
                processed_sha256=processed_hash,
                source_bytes=len(raw),
                sample_width_bits=int(x.dtype.itemsize * 8),
                sample_rate_hz=sr,
                channels_original=8,
                channels_submitted=1,
                duration_seconds=len(mono) / sr,
                label=1 if label == "abnormal" else 0,
                folder_label=label,
                machine_id=machine,
                snr_db=snr,
                original_index=idx,
                split=(
                    "train"
                    if snr == 6 and idx < 20
                    else (
                        "test"
                        if snr == 6
                        else ("stress_diagnostic_train_pair" if idx < 20 else "noise_stress_test")
                    )
                ),
                ground_truth_source="official Zenodo MIMII Pump directory label",
                review_status="dataset-provided label, pending independent human review",
                license="CC BY-SA 4.0",
                source_doi="10.5281/zenodo.3384388",
            )
        )
    with MAN.open("w", encoding="utf8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + chr(10))
    print(
        f"{len(records)} mono samples, 208 original recordings with paired SNR variants. train=80 test=128 stress=128 paired training diagnostic=80"
    )
    print("manifest", MAN)


if __name__ == "__main__":
    main()
