"""Fetch the official MIMII DUE Pump development TEST partition, verifying member CRCs.

Run python src/d05/fetch.py to fetch both domains with no reference to model scores.
Existing WAVs are retained byte for byte if they match the official member metadata.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import collections
import hashlib
import io
import json
import re
import struct
import time
import wave
import zipfile
import zlib

import requests

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/D05/processed"
OUT = ROOT / "experiments/d05"
DOI = "10.5281/zenodo.4740355"
ARCHIVE = "dev_data_pump.zip"
SIZE = 1077021452
TAIL = 1250000
VERSION = "MIMII-DUE-4740355-dev-pump-v1"
MEMBER = re.compile(
    r"pump/(source|target)_test/section_(00|01|02)_\1_test_(normal|anomaly)_(\d{4})\.wav"
)
URLS = [
    "https://zenodo.org/api/records/4740355/files/dev_data_pump.zip/content",
    "https://zenodo.org/records/4740355/files/dev_data_pump.zip?download=1",
]


def pull(start, end):
    expected = f"bytes {start}-{end}/{SIZE}"
    for attempt in range(6):
        try:
            with requests.get(
                URLS[attempt % 2],
                headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                stream=True,
                timeout=(15, 80),
            ) as res:
                if res.status_code != 206 or res.headers.get("Content-Range") != expected:
                    raise IOError((res.status_code, res.headers.get("Content-Range"), expected))
                body = res.content
                if len(body) != end - start + 1:
                    raise IOError("truncated byte range")
                return body
        except (IOError, requests.RequestException) as err:
            print("retrying", start, str(err), flush=True)
            if attempt == 5:
                raise
            time.sleep(2**attempt)


def catalog():
    base = SIZE - TAIL
    with zipfile.ZipFile(io.BytesIO(pull(base, SIZE - 1))) as archive:
        groups = collections.defaultdict(list)
        for zi in archive.infolist():
            m = MEMBER.fullmatch(zi.filename)
            if m:
                zi.header_offset += base  # zipfile maps absolute offsets to tail offsets
                groups[m.groups()[:3]].append(zi)
            elif zi.filename.endswith(".wav") and not zi.filename.startswith("pump/train/"):
                raise ValueError("Unexpected file outside training set " + zi.filename)
    if len(groups) != 12 or {len(g) for g in groups.values()} != {100}:
        raise ValueError("Official development test membership has changed")
    return groups


def local(zi):
    if not MEMBER.fullmatch(zi.filename):
        raise ValueError("Unrecognised test path")
    return DATA / zi.filename


def crc_ok(zi):
    p = local(zi)
    return p.is_file() and p.stat().st_size == zi.file_size and zlib.crc32(p.read_bytes()) == zi.CRC


def get_block(entries):
    needed = [zi for zi in entries if not crc_ok(zi)]
    if not needed:
        return
    first, last = needed[0], needed[-1]
    start = first.header_offset
    end = (
        last.header_offset
        + 30
        + len(last.filename.encode())
        + len(last.extra)
        + last.compress_size
        + 255
    )
    blob = pull(start, end)
    for zi in needed:
        pos = zi.header_offset - start
        hdr = struct.unpack_from("<4s5H3I2H", blob, pos)
        name = blob[pos + 30 : pos + 30 + hdr[9]].decode()
        if (
            hdr[0] != b"PK\x03\x04"
            or hdr[3] != 8
            or name != zi.filename
            or zi.compress_type != zipfile.ZIP_DEFLATED
            or zi.file_size != 320044
        ):
            raise ValueError("ZIP entry mismatch: " + zi.filename)
        offset = pos + 30 + hdr[9] + hdr[10]
        raw = zlib.decompress(blob[offset : offset + zi.compress_size], -15)
        if len(raw) != zi.file_size or zlib.crc32(raw) != zi.CRC:
            raise IOError("Size or CRC mismatch: " + name)
        p = local(zi)
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes(raw)
    print("OK", len(needed), first.filename, flush=True)


def metadata(zi):
    p = local(zi)
    if not crc_ok(zi):
        raise IOError("Missing or invalid file " + str(p))
    dom, section, label, ident = MEMBER.fullmatch(zi.filename).groups()
    with wave.open(str(p), "rb") as f:
        if (
            f.getframerate(),
            f.getsampwidth(),
            f.getnchannels(),
            f.getnframes(),
            f.getcomptype(),
        ) != (16000, 2, 1, 160000, "NONE"):
            raise ValueError("Expected 16 kHz 16-bit, 10-second mono PCM")
        audio = f.readframes(f.getnframes())
    return dict(
        case_id=f"D05_{section}_{dom}_{label}_{ident}",
        dataset_id="D05",
        dataset_version=VERSION,
        task_type="audio_cross_domain",
        split=f"{dom}_test",
        source_path=zi.filename,
        input_path=p.relative_to(ROOT).as_posix(),
        source_doi=DOI,
        source_archive=ARCHIVE,
        source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        source_zip_crc32=f"{zi.CRC:08x}",
        source_byte_count=zi.file_size,
        pcm_sha256=hashlib.sha256(audio).hexdigest(),
        sample_rate_hz=16000,
        channels=1,
        sample_width_bits=16,
        duration_seconds=10,
        section=section,
        domain=dom,
        label=int(label == "anomaly"),
        source_label=label,
        review_status="pending_human_review",
        license="CC BY-NC-SA 4.0",
    )


def run(per_class, workers):
    sections = catalog()
    blocks, selected = [], []
    for key, series in sorted(sections.items()):
        ordered = sorted(series, key=lambda zi: zi.filename)
        # Deterministic allocation before model execution. Preserve both labels in each domain/section.
        subset = sorted(ordered[:per_class], key=lambda z: z.header_offset)
        selected.extend(subset)
        for off in range(0, len(subset), 25):
            blocks.append(subset[off : off + 25])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(get_block, blocks))
    manifest = [metadata(zi) for zi in selected]
    for key in ["case_id", "source_path", "source_sha256", "pcm_sha256"]:
        if len(set(x[key] for x in manifest)) != len(manifest):
            raise ValueError(f"Duplicate {key} detected")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in manifest), encoding="utf8"
    )
    print("Verified", len(manifest), "distinct source and target test WAVs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-class", type=int, default=10, choices=range(1, 101), metavar="1..100")
    ap.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    args = ap.parse_args()
    run(args.per_class, args.workers)
