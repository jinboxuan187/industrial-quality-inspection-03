"""Identical WO02 AP definition, fixed thresholds, size diagnostics and no-defect controls."""

from collections import Counter
from algorithms.vision.pcb import *


def evaluate():
    selection = read(OUT / "selection.json")
    if selection["checkpoint"] != sha(WEIGHTS / "pcb.pt"):
        raise ValueError("模型选择记录与当前权重不一致")
    inv = [r for r in rows(ROOT / "datasets/D01/inventory.jsonl") if r["split"] == "test"]
    baseline = rows(ROOT / "experiments/D01/predictions.jsonl")
    assert {r["case_id"] for r in baseline} == {r["id"] for r in inv} and len(inv) == len(
        baseline
    ) == 332
    items = []
    controls = []
    for off in range(0, len(inv), 8):
        batch = inv[off : off + 8]
        pairs = [read_pair(r) for r in batch]
        items.extend(as_row(r, det) for r, det in zip(batch, predict(pairs)))
        ctrls = predict([(b, b) for a, b in pairs])
        controls.extend(
            {"id": r["id"], "defects": [x for x in det if x["confidence"] >= PAR["confidence"]]}
            for r, det in zip(batch, ctrls)
        )
        if off % 64 == 0:
            print("PCB", off, flush=True)
    write(OUT / "predictions.jsonl", items)
    write(OUT / "controls.jsonl", controls)
    recompute()


def recompute():
    items = rows(OUT / "predictions.jsonl")
    controls = rows(OUT / "controls.jsonl")
    baseline = rows(ROOT / "experiments/D01/predictions.jsonl")
    truth = {r["case_id"]: r["gt"] for r in baseline}
    assert len(items) == len(truth) == 332 and all(r["gt"] == truth[r["case_id"]] for r in items)
    all_metrics = calculate(items)
    errors = []
    for r in items:
        used = set()
        for p in r["operating_predictions"]:
            name = p["class_name"]
            score, j = max(
                ((iou(p["box"], b), i) for i, b in enumerate(r["gt"].get(name, []))),
                default=(0, -1),
            )
            if score < 0.5 or (name, j) in used:
                errors.append(
                    dict(
                        case_id=r["case_id"],
                        kind="FP",
                        box=p["box"],
                        name=name,
                        best_iou=score,
                        reason="同类匹配不足或重复框，须复查相邻线路与配准",
                    )
                )
            else:
                used.add((name, j))
        for name, boxes in r["gt"].items():
            for j, b in enumerate(boxes):
                if (name, j) not in used:
                    errors.append(
                        dict(
                            case_id=r["case_id"],
                            kind="FN",
                            box=b,
                            name=name,
                            reason="同类候选未满足部署阈值和 IoU，检查微小缺口及近似类别",
                        )
                    )
    write(OUT / "badcases.jsonl", errors)
    groups = {}
    for label, flag in [("small", True), ("other", False)]:
        groups[label] = {}
        for key, data in [("baseline", baseline), ("optimized", items)]:
            sub = subset(data, PAR["size_area_px"], flag)
            vals = calculate(sub)
            vals["overall"]["mAP50"] = float(np.nanmean([vals[k]["AP50"] for k in CLASSES]))
            vals["overall"]["mAP50_95"] = float(np.nanmean([vals[k]["AP50_95"] for k in CLASSES]))
            groups[label][key] = dict(
                ground_truth=sum(vals[k]["ground_truth_boxes"] for k in CLASSES), **vals["overall"]
            )
    ctrls = sum(bool(r["defects"]) for r in controls)
    extra = dict(
        baseline=read(ROOT / "experiments/D01/metrics.json")["metrics"]["overall"],
        by_class=all_metrics,
        size_groups=groups,
        method="按原图像素面积 1024 划分 GT 与预测框，各组内同类 IoU 匹配，跨界预测会受罚。",
        selection=read(OUT / "selection.json"),
        controls={
            "description": "干净模板与自身配对的对照实验，不计入独立测试成绩",
            "n": len(controls),
            "false_positive_images": ctrls,
            "rate": ctrls / len(controls),
        },
        badcase_counts=Counter(r["kind"] for r in errors),
    )
    record(
        "D01",
        "03-1",
        CFG,
        read(OUT / "fit.json")["splits"],
        [WEIGHTS / "pcb.pt", ROOT / "models/D01/best.pt"],
        all_metrics["overall"],
        extra,
    )
    print(all_metrics["overall"], groups, ctrls, flush=True)


if __name__ == "__main__":
    evaluate()
