"""Fetch same-source 0 dB public benchmark signals only for held-out evaluation."""

from algorithms.common import *
from src.d04 import fetch
from scipy.io import wavfile
import zlib, sys
from concurrent.futures import ThreadPoolExecutor


def collect(root):
    root.mkdir(exist_ok=True, parents=True)
    fetch.SIZES[0] = 7869431302
    meta = {0: fetch.catalog(root, 0)}
    samples = [
        r for r in rows(ROOT / "datasets/D04_MIMII_Pump/manifest.jsonl") if r["split"] == "test"
    ]
    assert len(samples) == len({r["source_path"] for r in samples}) == 128
    wanted = {r["source_path"] for r in samples}
    jobs = []
    for s, group in fetch.plan():
        q = [p for p in group if p in wanted]
        if s == 6 and q:
            jobs.append(q)
    assert sum(map(len, jobs)) == 128
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda g: fetch.get_group(root, meta, 0, g), jobs))
    out = []
    for r in samples:
        p = root / "0_dB_pump" / r["source_path"]
        checksum = zlib.crc32(p.read_bytes())
        assert checksum == meta[0][r["source_path"]][0].CRC
        sr, x = wavfile.read(p)
        assert sr == 16000 and x.shape == (160000, 8)
        path = ROOT / r["input_path"].replace("+06dB", "+00dB")
        path.parent.mkdir(exist_ok=True, parents=True)
        wavfile.write(path, sr, x[:, 0].copy())
        out.append(
            dict(
                r,
                case_id=r["case_id"].replace("+06DB", "+00DB"),
                snr_db=0,
                source_archive="0_dB_pump.zip",
                source_sha256=sha(p),
                source_zip_crc32=f"{checksum:08x}",
                input_path=path.relative_to(ROOT).as_posix(),
                processed_sha256=sha(path),
                split="paired_zero_test",
            )
        )
    write(RUNS / "D04/zero_manifest.jsonl", out)
    print("0 dB verified", len(out))


if __name__ == "__main__":
    collect(Path(sys.argv[1]) if len(sys.argv) > 1 else TMP / "zenodo")
