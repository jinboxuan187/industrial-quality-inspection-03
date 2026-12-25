"""Holdout-only D04 comparison, including matched 0 dB and -6 dB observations."""

from __future__ import annotations
from .features import *
from .models import score, pretrained, classify
from .metrics import metrics, curves
from algorithms.common import write, record, utc, sha
from src.d04 import train_eval as original
from scipy.special import expit


def predict_rows(samples):
    state, modules = pretrained()
    params = state["params"]
    base = original.load_model()
    result = []
    for r in samples:
        p = check_source(r)
        x, meta = load(p)
        m, v, spans = featurize(x)
        raw, _ = score(state, m, v, modules)
        a, s = classify(raw, params)
        y = r["label"]
        # Match the original Torch float32 sigmoid including upper-tail ties.
        with original.torch.inference_mode():
            f = float(
                original.torch.sigmoid(
                    base(original.torch.from_numpy(original.features(p))[None, None])
                )[0]
            )
        pred = int(a["status"] == "abnormal")
        peak = int(s.argmax())
        top_band = int(m[peak].mean(1).argmax())
        result.append(
            dict(
                case_id=r["case_id"],
                source=r["source_path"],
                input=r["input_path"],
                sha256=sha(p),
                label=int(y),
                prediction=pred,
                error=("FP" if pred else "FN") if y != pred else None,
                **a,
                baseline=f,
                cnn=float(raw[:, 0].mean()),
                svm=float(raw[:, 1].mean()),
                ae=float(raw[:, 2].mean()),
                domain=r.get("domain"),
                section=r.get("section"),
                machine_id=r.get("machine_id"),
                snr_db=r.get("snr_db"),
                peak_time=spans[peak],
                peak_energy_mel_bin=top_band,
                segment_margins=s.tolist(),
                model_version=CFG["model_version"],
            )
        )
    return result


def compare(items):
    p = pretrained()[0]["params"]
    y = [r["label"] for r in items]
    return {
        k: metrics(y, [r[k] for r in items], v)
        for k, v in [
            ("baseline", 0.5),
            ("cnn", p["cnn_cut"]),
            ("svm", p["svc_cut"]),
            ("ae", p["ae_cut"]),
            ("anomaly_score", p["threshold"]),
        ]
    }


def mistakes(items):
    return [
        dict(
            r,
            observation=(
                "正常录音在本条件越过阈值，检查背景设备和主频重叠。"
                if r["prediction"]
                else "异常录音在本条件未越过阈值，对照峰值段与同源其他噪声版本。"
            ),
            cause_status="unconfirmed",
        )
        for r in items
        if r["error"]
    ]


def evaluate():
    _, _, test, stress = inventory()
    zero = sorted(rows(OUT / "zero_manifest.jsonl"), key=lambda r: r["source_path"])
    assert [(r["source_path"], r["label"]) for r in zero] == [
        (r["source_path"], r["label"]) for r in test
    ]
    fit = read(OUT / "fit.json")
    assert sha(WEIGHT) == fit["weight"]
    p = fit["params"]
    saved = read(ROOT / "reports/d04/experiments/d04-cnn-stftmel-1.0/metrics.json")
    allrows = []
    stats = {}
    machines = {}
    traces = {}
    cutoffs = {}
    for tag, group in [("+6dB", test), ("0dB", zero), ("-6dB", stress)]:
        items = predict_rows(group)
        allrows.extend(items)
        stats[tag] = compare(items)
        machines[tag] = {
            k: compare([r for r in items if r["machine_id"] == k])["anomaly_score"]
            for k in ("00", "02")
        }
        y = [r["label"] for r in items]
        s = [r["anomaly_score"] for r in items]
        traces[tag] = curves(y, s)
        cutoffs[tag] = [
            metrics(y, s, p["threshold"] + offset) for offset in [-0.3, -0.15, 0, 0.15, 0.3]
        ]
        print(tag, stats[tag]["anomaly_score"], flush=True)
    for k, z in [
        ("+6dB", "metrics_test_6dB"),
        ("-6dB", "metrics_paired_noise_stress_minus6dB_on_independent_holdout"),
    ]:
        for metric in ("AUROC", "AUPRC", "F1", "Recall"):
            if abs(stats[k]["baseline"][metric] - saved[z][metric]) > 1e-6:
                raise ValueError(
                    f'未复现基线 {k} {metric} {stats[k]["baseline"][metric]} {saved[z][metric]}'
                )
    write(OUT / "predictions.jsonl", allrows)
    write(OUT / "badcases.jsonl", mistakes(allrows))
    write(OUT / "curves.json", traces)
    write(OUT / "threshold_sensitivity.json", cutoffs)
    record(
        "D04",
        "03-2",
        dict(**CFG, selected=p),
        dict(
            train_originals=80,
            paired_augmentations=80,
            validation="grouped 4 folds on train",
            test_originals=128,
            conditions_db=[6, 0, -6],
        ),
        [WEIGHT, original.WEIGHTS],
        stats["+6dB"]["anomaly_score"],
        dict(
            baseline=stats["+6dB"]["baseline"],
            conditions=stats,
            by_machine=machines,
            baseline_reproduced=True,
            scope="仅同设备两台水泵的公开样本。同源三种噪声版本各 128 条，共 128 个独立原录音。使用原数据集已混合的背景噪声。",
        ),
    )


if __name__ == "__main__":
    evaluate()
