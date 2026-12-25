"""Runtime resources are versioned as a set. Training jobs are separate from serving."""

from __future__ import annotations
import argparse
from functools import lru_cache
from pathlib import Path
from algorithms.common import ROOT, CONFIG, read, sha

MANIFEST = CONFIG / "resources.json"


@lru_cache(160)
def fingerprint(path, mtime_ns, ctime_ns, size):
    return sha(path)


def status(check=False, subset=None):
    catalog = read(MANIFEST)
    out = {}
    for group, items in catalog["groups"].items():
        if subset and group not in subset:
            continue
        absent = []
        changed = []
        for name, expected in items.items():
            path = ROOT / name
            if not path.is_file():
                absent.append(name)
                continue
            stat = path.stat()
            if (
                stat.st_size != expected["bytes"]
                or check
                and fingerprint(path, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
                != expected["sha256"]
            ):
                changed.append(name)
        out[group] = dict(
            ready=not (absent or changed), missing=absent, mismatch=changed, files=len(items)
        )
    return out


def require(group):
    info = status(True, [group])[group]
    if info["missing"]:
        raise FileNotFoundError(group + " resources missing")
    if info["mismatch"]:
        raise ValueError("资源与登记版本不一致，需核对权重和配置后重启服务")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-all", action="store_true", help="Exit 2 for any missing group")
    args = parser.parse_args()
    report = status(True)
    for key, info in report.items():
        print(key, info["files"], "OK" if info["ready"] else "INCOMPLETE")
        for kind in ("missing", "mismatch"):
            for file in info[kind]:
                print(" ", kind, file)
    if any(r["mismatch"] or (args.require_all and r["missing"]) for r in report.values()):
        raise SystemExit(2)
