"""Work order 03 uses the frozen WO02 inventory and project-relative evidence."""

from __future__ import annotations
import hashlib, json, os, subprocess, time, sys
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/wo03"
RUNS = ROOT / "experiments/wo03"
CONFIG = ROOT / "configs/wo03"
TMP = ROOT / "runtime"
for folder in [WEIGHTS, RUNS, TMP]:
    folder.mkdir(parents=True, exist_ok=True)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def rows(p):
    with Path(p).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(p, data):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    text = (
        "".join(json.dumps(v, ensure_ascii=False, allow_nan=False) + "\n" for v in data)
        if p.suffix == ".jsonl"
        else json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf8")
    tmp.replace(p)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def data_root(ds):
    defaults = read(ROOT / "configs/datasets.local.example.json")
    defaults.update(D04="datasets/D04_MIMII_Pump/processed", D05="datasets/D05/processed/pump")
    local = ROOT / "configs/datasets.local.json"
    if local.exists():
        defaults.update(read(local))
    p = Path(defaults[ds]).expanduser()
    return p if p.is_absolute() else ROOT / p


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "source-export"


def record(ds, task, config, splits, weights, metrics, extra=None):
    data = dict(
        work_order="03",
        subtask=task,
        experiment_id=ds + "-wo03-v2",
        timestamp=utc(),
        git=revision(),
        parameters=config,
        splits=splits,
        weights={Path(f).relative_to(ROOT).as_posix(): sha(f) for f in weights},
        metrics=metrics,
        python=sys.version.split()[0],
        ai_log="docs/wo03/AI记录.md",
        human_review="pending",
    )
    if extra:
        data.update(extra)
    write(RUNS / ds / "run.json", data)
    return data
