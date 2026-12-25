"""Recalibrate frozen scores using a disjoint, pre-registered cohort. No holdout thresholds."""

from .features import *
from .evaluate import predict_rows, mistakes
from .metrics import metrics, choose, curves
from algorithms.common import record, write
from sklearn.linear_model import LogisticRegression
from scipy.special import expit

NEW = RUNS / "D04c"
VERSION = "pump-cnn-kernel-v2.2"


def validate_cohorts():
    cal = rows(OUT / "calibration_manifest.jsonl")
    audit = rows(OUT / "audit_manifest.jsonl")
    existing = {r["source_path"] for part in inventory() for r in part}
    ck = {r["source_path"] for r in cal}
    ak = {r["source_path"] for r in audit}
    assert not (ck & ak or existing & ck or existing & ak) and (
        len(cal),
        len(ck),
        len(audit),
        len(ak),
    ) == (256, 128, 96, 96)
    assert all(26 <= int(Path(r["source_path"]).stem) < 58 for r in cal) and all(
        84 <= int(Path(r["source_path"]).stem) < 108 for r in audit
    )
    return cal, audit


def calibrate():
    cal, _ = validate_cohorts()
    items = predict_rows(cal)
    x = np.array([r["anomaly_score"] for r in items])
    y = np.array([r["label"] for r in items])
    lr = LogisticRegression(C=1.0).fit(x[:, None], y)
    t, cost = choose(y, x)
    assert lr.coef_[0, 0] > 0
    params = dict(
        read(OUT / "fit.json")["params"],
        threshold=t,
        coef=float(lr.coef_[0, 0]),
        bias=float(lr.intercept_[0]),
    )
    write(
        NEW / "calibration.json",
        dict(
            model_version=VERSION,
            params=params,
            calibration_metrics=metrics(y, x, t),
            source_sha256=sha(OUT / "calibration_manifest.jsonl"),
            weight=sha(WEIGHT),
            cost=cost,
        ),
    )
    write(
        NEW / "calibration_scores.jsonl",
        [dict(id=r["case_id"], score=r["anomaly_score"], label=r["label"]) for r in items],
    )
    print("calibration", params, flush=True)


def apply(items, params):
    out = []
    for r in items:
        s = r["anomaly_score"]
        v = int(s >= params["threshold"])
        p = float(expit(s * params["coef"] + params["bias"]))
        e = ("FP" if v else "FN") if v != r["label"] else None
        out.append(
            dict(
                r,
                threshold=params["threshold"],
                confidence=p if v else 1 - p,
                calibrated_abnormal_probability=p,
                prediction=v,
                error=e,
                model_version=VERSION,
                status="abnormal" if v else "normal",
            )
        )
    return out


def test():
    _, audit = validate_cohorts()
    cfg = read(NEW / "calibration.json")
    assert cfg["weight"] == sha(WEIGHT)
    p = cfg["params"]
    t = p["threshold"]

    def summary(items):
        return metrics([r["label"] for r in items], [r["anomaly_score"] for r in items], t)

    items = apply(rows(OUT / "predictions.jsonl"), p)
    external = apply(predict_rows(audit), p)
    conds = {}
    machines = {}
    sensitivity = {}
    for q in [6, 0, -6]:
        tag = f"{q:+d}dB" if q else "0dB"
        group = [r for r in items if r["snr_db"] == q]
        assert len(group) == 128
        conds[tag] = summary(group)
        machines[tag] = {
            k: summary([r for r in group if r["machine_id"] == k]) for k in ["00", "02"]
        }
        print(tag, conds[tag], flush=True)
        sensitivity[tag] = [
            metrics([r["label"] for r in group], [r["anomaly_score"] for r in group], t + offset)
            for offset in [-0.3, -0.15, 0, 0.15, 0.3]
        ]
    write(NEW / "predictions.jsonl", items)
    write(NEW / "badcases.jsonl", mistakes(items))
    write(NEW / "sensitivity.json", sensitivity)
    write(NEW / "audit.jsonl", external)
    print("audit", summary(external), flush=True)
    record(
        "D04c",
        "03-2",
        dict(**CFG, selected=p, calibrated_version=VERSION),
        dict(
            train_originals=80,
            paired_augmentations=80,
            additional_calibration_originals=128,
            wo02_test_originals=128,
            independent_audit=96,
        ),
        [WEIGHT, NEW / "calibration.json"],
        conds["+6dB"],
        dict(
            baseline=read(OUT / "run.json")["baseline"],
            conditions=conds,
            by_machine=machines,
            fresh_audit=summary(external),
            scope="原始测试已观察。增加 128 个独立录音校准决策，另用未参与开发的 96 个录音复验。设备 ID 相同。",
        ),
    )
    ds = RUNS / "D05"
    q = apply(rows(ds / "predictions.jsonl"), p)
    domains = {}
    sections = {}
    for d in ["source", "target"]:
        z = [r for r in q if r["domain"] == d]
        domains[d] = summary(z)
        sections[d] = {s: summary([r for r in z if r["section"] == s]) for s in ("00", "01", "02")}
        print(d, domains[d], flush=True)
    write(RUNS / "D05c/predictions.jsonl", q)
    write(RUNS / "D05c/badcases.jsonl", mistakes(q))
    record(
        "D05c",
        "03-2",
        dict(model_version=VERSION, dataset="MIMII DUE Pump 4740355", selected=p),
        dict(source_test=60, target_test=60),
        [WEIGHT, NEW / "calibration.json"],
        summary(q),
        dict(domains=domains, by_section=sections, scope="仅外测，禁止将 D05 用于阈值再选择。"),
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["test"]:
        test()
    else:
        calibrate()
