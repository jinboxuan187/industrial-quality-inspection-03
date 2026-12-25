"""Controlled factorial scenarios. Only training-side inputs fit projections and classifier."""

import collections, random
from algorithms.common import ROOT, rows, write, RUNS, data_root, sha
from algorithms.audio.features import inventory, check_source
from .schema import CFG

MANIFEST = ROOT / "datasets/synthetic_pairs/manifest.jsonl"


def prepare():
    train, _, test, _ = inventory()
    casting = rows(RUNS / "D03/partitions.jsonl")
    output = []
    rng = random.Random(CFG["seed"])
    for split, sounds in [("train", train), ("test", test)]:
        groups = {
            i: [q for q in casting if q["split"] == split and q["label"] == i] for i in [0, 1]
        }
        for pool in groups.values():
            rng.shuffle(pool)
        counters = collections.Counter()
        for i, a in enumerate(sounds):
            k = (a["machine_id"], a["label"])
            visual_label = counters[k] % 2
            counters[k] += 1
            v = groups[visual_label].pop()
            p = data_root("D03") / v["input"]
            wav = check_source(a)
            number = f"SIM-{split.upper()}-{i+1:04d}"
            output.append(
                dict(
                    inspection_id=number,
                    product_id="VIRTUAL-" + number,
                    batch_id="SIM-03-" + split,
                    pairing_type="synthetic",
                    version="balanced-2x2-v1",
                    split=split,
                    image=v["input"],
                    visual_id=p.stem,
                    image_sha256=sha(p),
                    audio=a["input_path"],
                    audio_id=a["case_id"],
                    audio_sha256=sha(wav),
                    audio_source=a["source_path"],
                    machine_id=a["machine_id"],
                    visual_label=visual_label,
                    audio_label=a["label"],
                    scenario=f"V{visual_label}A{a['label']}",
                    target=int(visual_label or a["label"]),
                )
            )
    for k in ["audio_source", "image_sha256", "audio_sha256", "inspection_id"]:
        if len(set(q[k] for q in output)) != len(output):
            raise ValueError("模拟数据重复 " + k)
    write(MANIFEST, output)
    print(collections.Counter((r["split"], r["scenario"]) for r in output))


if __name__ == "__main__":
    prepare()
