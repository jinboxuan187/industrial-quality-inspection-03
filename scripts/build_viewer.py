"""Package only derived numeric results and reviewed source excerpts for the standalone viewer."""

from pathlib import Path
import json, sys, re

ROOT = Path(__file__).resolve().parents[1]
FRONT = ROOT / "frontend"
PUBLIC = FRONT / "evidence.js"


def build():
    from algorithms.common import RUNS, read, rows, TMP, CONFIG
    from algorithms.diagnosis.schema import Diagnosis
    from algorithms.diagnosis.report import render
    from algorithms.diagnosis.demo import SCENARIOS

    out = {}
    for key in SCENARIOS:
        d = read(TMP / "wo03/e2e" / (key + ".json"))
        q = Diagnosis.model_validate(d["diagnosis"])
        assert q.product_info.pairing_type == "synthetic"
        # Preserve text evidence, hashes and numerical predictions only. No media or raw files.
        case = dict(d, images={}, review_history=[])
        for v in case["diagnosis"]["visual_findings"]:
            v["source"].pop("input_name", None)
        out[key] = case
    aggregates = {}
    for key in [
        "D01",
        "D02",
        "D03",
        "D03q",
        "D04",
        "D04c",
        "D05c",
        "CMM",
        "PLATE",
        "FUSION",
        "RAG",
        "AGENT",
    ]:
        r = read(RUNS / key / "run.json")
        aggregates[key] = {
            k: r[k]
            for k in [
                "metrics",
                "baseline",
                "size_groups",
                "conditions",
                "domains",
                "fresh_audit",
                "by_class",
                "scope",
                "experiment_id",
                "timestamp",
                "splits",
                "by_section",
                "by_machine",
            ]
            if k in r
        }
    tests = {
        k: read(RUNS / "tests" / (k + ".json"))["count"]
        for k in ["vision", "audio", "fusion", "diagnosis"]
    }
    data = dict(
        gate=read(RUNS / "GATE/summary.json"),
        cases=out,
        runs=aggregates,
        tests=tests,
        kb=rows(ROOT / "knowledge_base/chunks.jsonl"),
        policy=read(CONFIG / "fusion.json"),
        example=read(CONFIG / "measurement.example.json"),
        reportCSS=(ROOT / "algorithms/diagnosis/report.css").read_text("utf-8-sig"),
    )
    # Reuse the same validated report renderer, without local pictures or runtime logs.
    for key, item in out.items():
        html = render(dict(item, audit=[]))
        item["report"] = re.sub(r"<style>.*?</style>|<details>.*?</details>", "", html, flags=re.S)
    txt = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    assert not re.search(r"(?i)base64,|[A-Z]:[\\/]|/Users/|/home/", txt)
    PUBLIC.write_text("window.QC_DATA=" + txt.replace("</", "<\\/") + ";\n", encoding="utf8")


def standalone(dest):
    page = (FRONT / "index.html").read_text("utf-8-sig")
    css = (FRONT / "app.css").read_text("utf-8-sig")
    page = page.replace('<link rel="stylesheet" href="app.css">', "<style>" + css + "</style>")
    for name in ["evidence", "app"]:
        src = (FRONT / f"{name}.js").read_text("utf-8-sig")
        page = page.replace(f'<script src="{name}.js"></script>', f"<script>{src}</script>")
    assert "<script src=" not in page and '<link rel="stylesheet"' not in page
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(page, "utf8")
    print(dest.name, dest.stat().st_size)


if __name__ == "__main__":
    if "--refresh" in sys.argv:
        build()
    if "--out" in sys.argv:
        standalone(sys.argv[sys.argv.index("--out") + 1])
