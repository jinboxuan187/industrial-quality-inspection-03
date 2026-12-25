"""External calibration / audit cohorts. Fixed before fetching any new signal."""

from algorithms.common import *
from .features import inventory, OUT
from src.d04 import fetch
from scipy.io import wavfile
import sys, zlib
from concurrent.futures import ThreadPoolExecutor


def cohorts():
    # Independent calibration, not used to train either feature extractor. Never change original WO02 holdout.
    for split, start, end, snrs in [("calibration", 26, 58, [6, -6]), ("audit", 84, 108, [6])]:
        for snr in snrs:
            for pump in ["00", "02"]:
                for label in ["normal", "abnormal"]:
                    for i in range(start, end, 7):
                        yield split, snr, [
                            f"pump/id_{pump}/{label}/{a:08d}.wav" for a in range(i, min(end, i + 7))
                        ]


def prepare(root):
    root.mkdir(exist_ok=True, parents=True)
    meta = {snr: fetch.catalog(root, snr) for snr in [6, -6]}
    sources = {r["source_path"] for g in inventory() for r in g}
    jobs = list(cohorts())
    assert not sources & {k for _, _, group in jobs for k in group}
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda j: fetch.get_group(root, meta, j[1], j[2]), jobs))
    items = []
    for split, snr, group in jobs:
        for k in group:
            f = root / f"{snr}_dB_pump" / k
            checksum = zlib.crc32(f.read_bytes())
            assert checksum == meta[snr][k][0].CRC
            sr, x = wavfile.read(f)
            assert sr == 16000 and x.shape == (160000, 8)
            p = ROOT / "datasets/D04_MIMII_Pump/processed" / f"{snr:+03d}dB" / k.split("/", 1)[1]
            p.parent.mkdir(parents=True, exist_ok=True)
            wavfile.write(p, sr, x[:, 0].copy())
            _, pump, label, wav = k.split("/")
            ident = pump[3:]
            items.append(
                dict(
                    dataset_id="D04",
                    split=split,
                    source_path=k,
                    input_path=p.relative_to(ROOT).as_posix(),
                    case_id=f"D04_ID{ident}_{label.upper()}_{int(f.stem):04d}_{snr:+03d}DB",
                    source_sha256=sha(f),
                    processed_sha256=sha(p),
                    snr_db=snr,
                    machine_id=ident,
                    label=int(label == "abnormal"),
                    crc32=f"{checksum:08x}",
                    doi="10.5281/zenodo.3384388",
                )
            )
    for split, n in [("calibration", 256), ("audit", 96)]:
        group = [r for r in items if r["split"] == split]
        assert len(group) == n
        write(OUT / (split + "_manifest.jsonl"), group)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]) if len(sys.argv) > 1 else TMP / "zenodo")
