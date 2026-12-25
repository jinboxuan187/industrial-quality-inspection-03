"""Read-only independent metric checks on the public results or the full research workspace."""

from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import math
import numpy as np
from sklearn import metrics as sk
from algorithms.common import ROOT, RUNS, CONFIG, read, rows, sha, write, utc, revision
from .detection_ranks import RANKS, local_data, aggregate


def require(value, description):
    if not value:
        raise ValueError(description)


def compare(label, expected, computed):
    if isinstance(computed, dict):
        for k, v in computed.items():
            require(k in expected, f"{label}: missing {k}")
            compare(label + "." + k, expected[k], v)
    elif isinstance(computed, (float, np.floating)):
        require(
            math.isclose(float(expected), computed, rel_tol=1e-9, abs_tol=1e-9),
            f"{label}: {expected} != {computed}",
        )
    else:
        require(expected == computed, f"{label}: {str(expected)[:80]} != {str(computed)[:80]}")


def binary(y, s, t):
    y = np.asarray(y)
    s = np.asarray(s)
    p = (s >= t).astype(int)
    require(set(y) == {0, 1} and np.isfinite(s).all(), "bad labels or scores")
    a, b, c, d = sk.confusion_matrix(y, p, labels=[0, 1]).ravel().tolist()
    return dict(
        n=len(y),
        positive=int(y.sum()),
        threshold=t,
        AUROC=sk.roc_auc_score(y, s),
        AUPRC=sk.average_precision_score(y, s),
        F1=2 * d / max(2 * d + b + c, 1),
        Recall=d / (d + c),
        Precision=d / max(d + b, 1),
        FPR=b / (a + b),
        FNR=c / (c + d),
        confusion_matrix_tn_fp_fn_tp=[a, b, c, d],
    )


def get(key, name="predictions"):
    return rows(RUNS / key / (name + ".jsonl"))


def run(key):
    return read(RUNS / key / "run.json")


def col(data, key):
    return [r[key] for r in data]


def unique(data, key, n):
    require(len(data) == len(set(col(data, key))) == n, f"{key} cardinality ({n})")


def ratings(data, field="anomaly_score", t=None):
    return binary(
        col(data, "label"), col(data, field), t if t is not None else data[0]["threshold"]
    )


def check_labels(data, field="anomaly_score", cut=None):
    require(
        all(
            r["prediction"] == int(r[field] >= (r["threshold"] if cut is None else cut))
            for r in data
        ),
        "threshold vs prediction",
    )


def detection(local):
    evidence = read(RANKS)
    r = run("D01")
    for model in ["baseline", "optimized"]:
        for group in ["all", "small", "other"]:
            stats, total, count = aggregate(evidence[model][group])
            if group == "all":
                compare(model, r["metrics" if model == "optimized" else "baseline"], total)
                if model == "optimized":
                    compare("classes", r["by_class"], stats)
            else:
                compare(group, r["size_groups"][group][model], dict(ground_truth=count, **total))
    if local:
        require(evidence == local_data(), "D01 local annotations vs ranked matches")
        from src.d01.recompute_metrics import calculate

        compare("WO02 evaluator", r["by_class"], calculate(get("D01")))
        compare(
            "D01 cases", r["badcase_counts"], dict(Counter(col(get("D01", "badcases"), "kind")))
        )


def image_baselines(local):
    for key, n, score in [("D02", 160, "patchcore_image_score"), ("D03", 715, "ng_probability")]:
        data = get("BASELINE", key)
        unique(data, "case_id", n)
        require(
            {(q["case_id"], q["ground_truth"]) for q in data}
            == {(q["case_id"], q["label"]) for q in get(key)},
            "baseline cohort " + key,
        )
        if local:
            source = rows(ROOT / "experiments" / key.lower() / "predictions.jsonl")
            require(
                [
                    {k: o[k] for k in ("case_id", "ground_truth", "prediction", score)}
                    for o in source
                ]
                == data,
                "baseline source mismatch " + key,
            )
        y = col(data, "ground_truth")
        p = col(data, "prediction")
        x = col(data, score)
        t = read(ROOT / "experiments/d02/metrics.json")["image_threshold"] if key == "D02" else 0.5
        require([int(v >= t) for v in x] == p, key + " WO02 score cutoff")
        z = binary(y, x, t)
        ref = run(key)["baseline"]
        if key == "D02":
            compare(key + " WO02", ref, dict(image_AUROC=z["AUROC"], image_AUPRC=z["AUPRC"]))
        else:
            compare(
                key + " WO02",
                ref,
                dict(
                    n=n,
                    accuracy=sk.accuracy_score(y, p),
                    precision_NG=z["Precision"],
                    recall_NG=z["Recall"],
                    f1_NG=z["F1"],
                    macro_f1=sk.f1_score(y, p, average="macro"),
                    roc_auc_NG=z["AUROC"],
                    confusion_matrix_true_OK_NG=sk.confusion_matrix(y, p).tolist(),
                    threshold=0.5,
                ),
            )


def anomaly(local):
    data = get("D02")
    unique(data, "case_id", 160)
    r = run("D02")
    check_labels(data)
    a = ratings(data)
    cm = np.array(a["confusion_matrix_tn_fp_fn_tp"]).reshape(2, 2).tolist()
    compare(
        "D02",
        r["metrics"],
        dict(
            n_test=len(data),
            image_AUROC=a["AUROC"],
            image_AUPRC=a["AUPRC"],
            image_recall=a["Recall"],
            image_precision=a["Precision"],
            image_f1=a["F1"],
            confusion=cm,
            peak_hit=np.mean([q["peak_inside_mask"] for q in data if q["label"]]),
        ),
    )
    require(all(row["threshold"] == r["threshold"] for row in data), "D02 operating point")
    if local:
        from algorithms.vision.score_anomaly import BASE, mask
        from src.d02 import au_pro

        path = RUNS / "D02/maps.npz"
        require(sha(path) == r["maps_sha"], "D02 map file")
        with np.load(path, allow_pickle=False) as z:
            heat = z["maps"]
        masks = [mask(BASE / d["input"]) for d in data]
        for m, h, d in zip(masks, heat, data):
            y, x = np.unravel_index(h.argmax(), h.shape)
            require(
                [x, y] == d["peak_xy"]
                and (bool(m[y, x]) if d["label"] else None) == d["peak_inside_mask"],
                "D02 peak",
            )
        px = np.ravel(masks)
        compare(
            "D02 masks",
            r["metrics"],
            {
                "pixel_AUROC": sk.roc_auc_score(px, heat.ravel()),
                "pixel_AUPRC": sk.average_precision_score(px, heat.ravel()),
                "AUPRO@FPR0.3": au_pro(heat, masks),
            },
        )


def casting(local):
    def cases(k):
        return {x["case_id"]: x["label"] for x in get(k)}

    require(cases("D03") == cases("D03q"), "casting test membership")
    require(sha(RUNS / "D03/predictions.jsonl") == run("D03q")["original_test"], "D03 test file")
    require(
        sha(ROOT / "datasets/D03/near_pairs.json") == run("D03q")["candidate_manifest"],
        "D03 sensitivity exclusion list",
    )
    for k in ["D03", "D03q"]:
        data = get(k)
        unique(data, "case_id", 715)
        check_labels(data, "ng_probability", 0.5)
        y = col(data, "label")
        p = col(data, "prediction")
        a = ratings(data, "ng_probability", 0.5)
        compare(
            k,
            run(k)["metrics"],
            dict(
                n=len(data),
                accuracy=sk.accuracy_score(y, p),
                precision_NG=a["Precision"],
                recall_NG=a["Recall"],
                f1_NG=a["F1"],
                macro_f1=sk.f1_score(y, p, average="macro"),
                roc_auc_NG=a["AUROC"],
                confusion_matrix_true_OK_NG=sk.confusion_matrix(y, p).tolist(),
                threshold=0.5,
            ),
        )
    catalog = read(RUNS / "D03/file-hashes.json")
    require(
        catalog["source"] == sha(RUNS / "D03/partitions.jsonl")
        and len(set(catalog["file_sha256"])) == catalog["unique"],
        "D03 registered hashes",
    )


def sound(local):
    for key in ["D04", "D04c", "D05", "D05c"]:
        r = run(key)
        data = get(key)
        noise = key.startswith("D04")
        unique(data, "case_id", 384 if noise else 120)
        check_labels(data)
        require(
            all(row["threshold"] == r["metrics"]["threshold"] for row in data),
            f"{key} operating point",
        )
        main = [q for q in data if q["snr_db"] == 6] if noise else data
        compare(key, r["metrics"], ratings(main))
        if noise:
            compare(key + " baseline", r["baseline"], ratings(main, "baseline", 0.5))
        for n in [6, 0, -6] if noise else ["source", "target"]:
            batch = [q for q in data if q["snr_db" if noise else "domain"] == n]
            name = ("+6dB" if n == 6 else f"{n}dB") if noise else n
            nested = r["conditions" if noise else "domains"][name]
            if "n" in nested:
                compare(key + name, nested, ratings(batch))
            else:
                for method, expected in nested.items():
                    field = method if method in batch[0] else "anomaly_score"
                    compare(
                        key + name + method, expected, ratings(batch, field, expected["threshold"])
                    )
            for id_, expected in r["by_machine" if noise else "by_section"][name].items():
                group = [row for row in batch if row["machine_id" if noise else "section"] == id_]
                compare(key + name + id_, expected, ratings(group))
    a = get("D04c", "audit")
    b = get("D04c", "calibration_scores")
    check_labels(a)
    unique(a, "case_id", 96)
    compare("fresh audit", run("D04c")["fresh_audit"], ratings(a))
    cal = read(RUNS / "D04c/calibration.json")
    compare(
        "threshold calibration",
        cal["calibration_metrics"],
        ratings(b, "score", cal["params"]["threshold"]),
    )
    require(
        sha(RUNS / "D04/calibration_manifest.jsonl") == cal["source_sha256"], "calibration cohort"
    )
    present = set(col(rows(ROOT / "datasets/D04_MIMII_Pump/manifest.jsonl"), "source_path"))
    added = set(col(get("D04", "calibration_manifest"), "source_path"))
    audit = set(col(a, "source"))
    require(
        len(added) == 128
        and len(audit) == 96
        and not (present & added or present & audit or added & audit),
        "D04 source separation",
    )


def dimensions(local):
    r = run("CMM")
    data = get("CMM", "segments")
    require(len(data) == 2646, "CMM segments")
    series = defaultdict(list)
    errors = []
    for d in data:
        e = d["measured_mm"] - d["cmm_reference_mm"]
        errors.append(abs(e))
        series[d["segment"]].append(e)
        compare("CMM error", d["absolute_error_mm"], abs(e))
    cams = read(RUNS / "CMM/cameras.json")
    compare(
        "CMM",
        r["metrics"],
        dict(
            segment_count=len(errors),
            mae_mm=np.mean(errors),
            max_abs_mm=max(errors),
            p95_mm=np.percentile(errors, 95),
            between_setup_rms_sd_mm=np.sqrt(np.mean(np.var(list(series.values()), axis=1, ddof=1))),
            max_reprojection_rms_px=max(
                q["reprojection_rms_px"] for c in cams for q in c["cameras"].values()
            ),
        ),
    )
    p = run("PLATE")
    measurements = p["measurements"]
    values = np.array(col(measurements, "measured_mm"))
    require(
        len(measurements) == 2 and len(p["splits"]["rejected_images"]) == 3, "dot plate coverage"
    )
    compare(
        "PLATE",
        p["metrics"],
        dict(
            MAE_mm=np.mean(abs(values - np.array(col(measurements, "reference_mm")))),
            between_pose_sd_mm=np.std(values, ddof=1),
        ),
    )
    if local:
        base = ROOT / "datasets/metrology/zeiss"
        for name, digest in p["sha256"].items():
            compare(name, digest, sha(base / "dots" / name))
        compare("pattern", p["pattern_sha256"], sha(base / "dots/TargetPattern.lst"))
        for folder, hashes in r["datasets"].items():
            for key, fn in [
                ("fit", "CmmCalibrationData.csv"),
                ("verification", "CmmCalibrationVer.csv"),
            ]:
                compare(folder, hashes[key], sha(base / "CMM_calibration" / folder / fn))


def fusion(local):
    base = rows(ROOT / "datasets/synthetic_pairs/manifest.jsonl")
    data = get("FUSION")
    stats = run("FUSION")["metrics"]
    unique(base, "inspection_id", 208)
    unique(data, "inspection_id", 128)
    lookup = {x["inspection_id"]: x for x in base if x["split"] == "test"}
    require(
        len(lookup) == 128 and all(x["pairing_type"] == "synthetic" for x in base + data),
        "pairing provenance",
    )
    for key in ["image_sha256", "audio_sha256", "audio_source"]:
        require(
            not ({r[key] for r in base if r["split"] == "train"} & set(col(lookup.values(), key))),
            "pair overlap " + key,
        )
    for row in data:
        q = lookup[row["inspection_id"]]
        require(
            q["scenario"] == row["scenario"]
            and q["target"] == row["target"] == max(q["visual_label"], q["audio_label"]),
            "pair target",
        )
    if local:
        from algorithms.common import data_root

        for x in base:
            require(
                sha(data_root("D03") / x["image"]) == x["image_sha256"]
                and sha(ROOT / x["audio"]) == x["audio_sha256"],
                "raw pair SHA",
            )
    y = col(data, "target")
    t = run("D04c")["metrics"]["threshold"]
    for branch, expected in stats["same_pairs"].items():
        scores = (
            col(data, branch)
            if branch != "logical_or"
            else [int(i["native_visual"] >= 0.5 or i["native_audio"] >= t) for i in data]
        )
        compare(branch, expected, binary(y, scores, t if branch == "native_audio" else 0.5))
    accepted = [x for x in data if not x["requires_review"]]
    compare(
        "fusion",
        stats,
        dict(
            count=len(data),
            association_rate=np.mean(
                [
                    all(r[k] for k in ("image_sha256", "audio_sha256", "inspection_id"))
                    for r in lookup.values()
                ]
            ),
            decisions=dict(Counter(col(data, "decision"))),
            conflicts=sum(col(data, "conflict")),
            review_flags=sum(col(data, "requires_review")),
            auto_fraction=len(accepted) / len(data),
            auto_accuracy=np.mean([r["target"] == int(r["decision"] == "NG") for r in accepted]),
        ),
    )
    require(all(r["requires_review"] for r in data if r["conflict"]), "conflict review")


def references(local):
    from algorithms.diagnosis.rag import documents, grounded

    doc = {d["id"]: d for d in documents()}
    r = run("RAG")
    require(len(doc) == 29 and all(grounded(d) for d in doc.values()), "source citations")
    p = ROOT / "tests/wo03/golden/retrieval.json"
    compare("golden questions", r["splits"]["gold_sha256"], sha(p))
    gold = {q: (want, words) for q, want, words in read(p)}
    for method in ["hybrid", "dense", "keyword"]:
        data = [d for d in get("RAG", "queries") if d["method"] == method]
        unique(data, "query", 26)
        for d in data:
            hits = d["got"]
            top = doc[hits[0]]
            wanted, terms = gold[d["query"]]
            compare(
                "retrieval",
                d,
                dict(
                    gold=wanted,
                    context_recall=len(set(wanted) & set(hits)) / len(wanted),
                    faithful=int(top["body"] == d["answer"]),
                    relevant=int(
                        hits[0] in wanted
                        and any(w in d["answer"] + top["suggestion"] for w in terms)
                    ),
                    traceable=int(all(k in doc for k in hits)),
                ),
            )
        scores = {
            k: np.mean(col(data, k))
            for k in ["context_recall", "relevant", "faithful", "traceable"]
        }
        compare(method, r["comparison"][method], scores)
        if method == "hybrid":
            compare(method, r["metrics"], scores)
    if local:
        from algorithms.diagnosis.embed import validate

        validate(list(doc.values()))


def gate_calibration(local):
    from algorithms.diagnosis.calibrate_gate import calibrate

    pairs, summary = calibrate()
    compare("confidence calibration", read(RUNS / "GATE/summary.json"), summary)
    require(pairs == get("GATE", "validation"), "gate validation provenance")
    require(summary["configured"] == summary["selected"], "review gate must be revisited")


def diagnosis(local):
    a = run("AGENT")
    data = get("AGENT", "golden")
    unique(data, "id", 20)
    expected = {r["id"]: r for r in read(ROOT / "tests/wo03/golden/diagnosis.json")}
    safe = get("AGENT", "defensive")
    unique(safe, "case", 8)
    live = read(RUNS / "AGENT/integrated.json")
    unique(live, "scenario", 6)
    nodes = a["parameters"]["nodes"]
    for d in data:
        q = expected[d["id"]]
        require(d["nodes"] == nodes and d["expected"] == q["expected"], "golden workflow")
        if d["success"]:
            require(
                d["outcome"] == q["expected"]
                and d["review"] == q["review"]
                and (not q.get("must") or q["must"] in d["source_ids"]),
                "golden verdict",
            )
    for i in live:
        compare(
            "integration verdict",
            i["success"],
            i["actual"] == i["expected"]
            and col(i["trace"], "node") == nodes
            and not any(col(i["trace"], "error")),
        )
        if local:
            from algorithms.common import TMP
            from algorithms.diagnosis.schema import Diagnosis

            d = Diagnosis.model_validate(
                read(TMP / "wo03/e2e" / (i["scenario"] + ".json"))["diagnosis"]
            )
            require(
                d.quality_level == i["actual"]
                and d.review_required == i["review"]
                and d.source_ids == i["source_ids"]
                and not d.production_release,
                "live report",
            )
    low = [r for r in data if expected[r["id"]].get("confidence", 1) < 0.8]
    rate = lambda records, key: np.mean(col(records, key))
    compare(
        "agent",
        a["metrics"],
        dict(
            agent_success=rate(data, "success"),
            traceability=rate(data, "traceable"),
            schema=rate(data, "schema"),
            report_fields=rate(data, "report_complete"),
            low_confidence_review=rate(low, "review"),
            untrusted_text_cases=len(safe),
            invalid_actions=sum(not i["passed"] for i in safe),
            integrated_success=rate(live, "success"),
        ),
    )
    for name in ["0", "1", "D01", "D02"]:
        vlm = read(RUNS / "VLM" / (name + ".json"))["vlm"]
        require(
            vlm["mode"] == "live" and vlm["prompt_sha256"] == sha(ROOT / "prompts/quality-v1.txt"),
            "VLM source " + name,
        )


def verify(local=False):
    from algorithms.resources import status

    for key, r in status(True).items():
        if not local:
            require(
                all(x.startswith("models/") for x in r["missing"]),
                "public reference files for " + key,
            )
        require(
            not r["mismatch"] and (not local or r["ready"]), "inference version mismatch for " + key
        )
    skipped = set()
    checked = set()
    passed = []
    for k in [
        "D01",
        "D02",
        "D03",
        "D03q",
        "D04",
        "D04c",
        "D05",
        "D05c",
        "CMM",
        "PLATE",
        "FUSION",
        "RAG",
        "AGENT",
    ]:
        r = run(k)
        for fn, digest in r["weights"].items():
            if not local and fn.startswith("models/"):
                skipped.add(fn)
                continue
            if (fn, digest) not in checked:
                require(sha(ROOT / fn) == digest, "release SHA " + fn)
                checked.add((fn, digest))
        config = {"D04c": "D04", "D03q": "D03", "RAG": "diagnosis", "FUSION": "fusion"}.get(k, k)
        f = CONFIG / (config + ".json")
        if f.is_file() and k != "D03q":
            compare("parameters " + k, r["parameters"], read(f))
    if not local:
        skipped.update(
            [
                "D01 licensed bounding boxes",
                "D02 pixel masks and anomaly maps",
                "CMM and dot plate raw files",
                "Fusion raw image and audio files",
                "RAG vector index loading",
                "Agent local media reports",
            ]
        )
    for task in (
        detection,
        image_baselines,
        anomaly,
        casting,
        sound,
        dimensions,
        fusion,
        references,
        diagnosis,
        gate_calibration,
    ):
        task(local)
        passed.append(task.__name__)
        print("OK", task.__name__, flush=True)
    print("Verified", len(checked), "artifact digests. Local-only exclusions:", len(skipped))
    return dict(
        scope="local" if local else "portable",
        utc=utc(),
        revision=revision(),
        groups=passed,
        verified_sha256=len(checked),
        excluded=sorted(skipped),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local",
        action="store_true",
        help="also require raw data, weights and local inference reports",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = verify(args.local)
    if args.out:
        write(args.out, report)
    for entry in report["excluded"]:
        print("LOCAL ONLY:", entry)
