"""Validate provenance and render the supplementary text-model review without loading a model."""

from __future__ import annotations
import argparse
from collections import Counter
from hashlib import sha256
from algorithms.common import ROOT, RUNS, read, rows, sha
from scripts.check_explanations import FORMAT, PROMPTS

FOLDER = RUNS / "EXPLANATIONS"
TARGET = ROOT / "docs/wo03/AI记录.md"


def verify():
    questions = read(PROMPTS)
    raw = rows(FOLDER / "results.jsonl")
    checks = read(FOLDER / "checks.json")
    if (
        len(raw) != len(questions)
        or len(raw) != len(checks)
        or len(set(r["id"] for r in raw)) != 12
    ):
        raise ValueError("辅助解读数量或编号不符")
    if Counter(q["module"] for q in questions) != {"03-" + str(i): 3 for i in range(1, 5)}:
        raise ValueError("每个子模块需要三条独立问题")
    for q, r, c in zip(questions, raw, checks):
        conditions = [
            q["id"] == r["id"] == c["id"],
            q["module"] == r["module"],
            q["source"] == r["source"],
            r["source_sha256"] == sha(RUNS / q["source"]),
            r["prompt"] == q["prompt"] + "\n" + FORMAT,
            r["prompt_sha256"] == sha(PROMPTS),
            r["output"].strip(),
            r["model"] == "Qwen3-VL-2B-Instruct",
            r["missing_terms"]
            == [t for t in q["expected"] if t.lower() not in r["output"].lower()],
            sha256(r["output"].encode("utf8")).hexdigest() == c["answer_sha256"],
            c["human_review"] == r["human_review"] == "pending",
            (ROOT / c["related"]).is_file(),
            c["finding"].strip(),
            c["corrected"].strip(),
        ]
        if not all(conditions):
            raise ValueError("题面、回答或来源不一致 " + q["id"])
    return list(zip(raw, checks))


def render():
    items = verify()
    parts = [
        """# AI 辅助研发与复查记录

## 工具及范围

Codex 参与四个模块的代码、接口、测试、诊断约束、错误复算与说明。实际更改及验证用例见[代码复核](代码复核.md)。开发过程中没有独立人工评审记录，已留出待审项。原始研发对话没有在此重建。

2026 年 12 月 25 日（UTC），在冻结的实验记录上新增 12 条辅助解释实验，每个模块 3 条。使用本地 Qwen3-VL-2B-Instruct 文本模式、CUDA、关闭随机采样、最多输出 156 个 token。原始提示和完整回答逐条保留。下面的修订由 Codex 依据计数、规则和实验记录作出，属于 AI 自查。没有以任何人的名义签字。所有回答均与生产判定逻辑隔离。

- [题面与预期关键词](../../prompts/analysis-checks-v1.json) · [原始回答、实验时间、模型、输入摘要和源提交](../../experiments/wo03/EXPLANATIONS/results.jsonl) · [逐条核对](../../experiments/wo03/EXPLANATIONS/checks.json)
- `python -m scripts.review_explanations` 检查题面、关联文件、回答、修订对应关系和本文一致性。核对摘要只能验证留档内容，不能验证每句话的推理。重跑生成实验请在另一个实验副本执行 `python -m scripts.check_explanations`，新回答须独立复查。
- 人工审核请核对原始证据、误报与漏报方向、结论适用范围和改写，另行记录审核人、时间、结论与修改。原始回答为实验材料，不能直接用作质量诊断。"""
    ]
    for index, (r, c) in enumerate(items):
        if index % 3 == 0:
            parts.append(
                "## "
                + r["module"]
                + " "
                + ["视觉与计量", "泵声异常", "模态关联与融合", "质量诊断"][index // 3]
            )
        parts.append(
            f"""### {r['id']} · {c['disposition']}

[实验来源](../../experiments/wo03/{r['source']}) · [对应实现或验证](../../{c['related']}) · 独立人工审核待完成

**原始提示**

```text
{r['prompt']}
```

**模型原答**

```text
{r['output']}
```

**核对**　{c['finding']}

**修订后供复核**　{c['corrected']}"""
        )
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Render Markdown after validating all input digests"
    )
    args = parser.parse_args()
    text = render()
    if args.write:
        TARGET.write_bytes(text.encode("utf-8"))
    elif TARGET.read_text("utf-8") != text:
        raise ValueError("说明与留档回答不符")
    print(
        "OK: 12 prompts, outputs, source hashes and dispositions. Independent human review pending."
    )
