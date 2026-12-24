"""Range-download selected MIMII Pump files directly from Zenodo and verify each entry."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import io
import struct
import time
import zipfile
import zlib

import requests


SIZES = {6: 7659077508, -6: 8236951723}
LENGTH = 800000


def url(snr, alternate=False):
    prefix = "https://zenodo.org"
    name = f"{snr}_dB_pump.zip"
    if alternate:
        return f"{prefix}/records/3384388/files/{name}?download=1"
    return f"{prefix}/api/records/3384388/files/{name}/content"


def fetch(snr, lo, hi):
    """Fetch only the requested byte range, never the full multi-GB archive."""
    for retry in range(9):
        try:
            with requests.get(
                url(snr, retry % 2),
                headers={"Range": f"bytes={lo}-{hi}"},
                stream=True,
                timeout=(12, 65),
            ) as r:
                if (
                    r.status_code != 206
                    or r.headers.get("Content-Range") != f"bytes {lo}-{hi}/{SIZES[snr]}"
                ):
                    raise IOError(str((r.status_code, r.headers.get("Content-Range"))))
                data = r.content
                if len(data) != hi - lo + 1:
                    raise IOError("incomplete range")
                return data
        except (requests.RequestException, IOError) as exc:
            print("retry", snr, lo, str(exc)[:200], flush=True)
            if retry == 8:
                raise
            time.sleep(min(2**retry, 45))


def plan():
    # The original 0-25 files plus the held-out extension 58-83.
    for start, count, snrs in [(0, 26, [6, -6]), (58, 26, [6, -6])]:
        for offset in range(start, start + count, 7):
            for snr in snrs:
                for machine_id in ["00", "02"]:
                    for label in ["normal", "abnormal"]:
                        members = [
                            f"pump/id_{machine_id}/{label}/{i:08d}.wav"
                            for i in range(offset, min(offset + 7, start + count))
                        ]
                        yield snr, members


def catalog(root, snr):
    tail = root / f"{snr}.tail"
    if not tail.exists():
        tail.write_bytes(fetch(snr, SIZES[snr] - LENGTH, SIZES[snr] - 1))
    with zipfile.ZipFile(io.BytesIO(tail.read_bytes())) as z:
        info = z.infolist()
        for i in info:
            i.header_offset += SIZES[snr] - LENGTH
        return {i.filename: (i, j.header_offset) for i, j in zip(info, info[1:])}


def get_group(root, meta, snr, members):
    folder = root / f"{snr}_dB_pump"
    table = meta[snr]
    if all(
        (folder / f).exists() and zlib.crc32((folder / f).read_bytes()) == table[f][0].CRC
        for f in members
    ):
        return
    first = table[members[0]][0].header_offset
    last = table[members[-1]][1] - 1
    t = time.time()
    body = fetch(snr, first, last)
    for f in members:
        zi, end = table[f]
        chunk = body[zi.header_offset - first : end - first]
        h = struct.unpack("<4s5H3I2H", chunk[:30])
        if h[0] != b"PK\x03\x04" or chunk[30 : 30 + h[-2]].decode() != f or h[3] != 8:
            raise ValueError("ZIP header mismatch")
        start = 30 + h[-2] + h[-1]
        data = zlib.decompress(chunk[start : start + zi.compress_size], -15)
        if zi.file_size != len(data) or zlib.crc32(data) != zi.CRC:
            raise IOError("CRC mismatch " + f)
        path = folder / f
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    print("ok", snr, members[0], len(members), round(time.time() - t, 1), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    meta = {s: catalog(args.root, s) for s in SIZES}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(get_group, args.root, meta, s, f) for s, f in plan()]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
