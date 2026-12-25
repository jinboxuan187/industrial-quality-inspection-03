"""Optional local text-only model experiment on saved quality findings. Does not update the decision pipeline."""

from __future__ import annotations
import re
from algorithms.common import ROOT, WEIGHTS, RUNS, read, write, sha, utc, revision
from algorithms.resources import require

PROMPTS = ROOT / "prompts/analysis-checks-v1.json"
FORMAT = "只输出简短中文回答，控制在 80 字以内。数量使用阿拉伯数字，保留英文标签。"


def evaluate():
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    require("vlm")
    model = WEIGHTS / "Qwen3-VL-2B-Instruct"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(model, local_files_only=True)
    net = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            model,
            local_files_only=True,
            dtype=torch.float16 if device == "cuda" else torch.float32,
            attn_implementation="sdpa",
        )
        .eval()
        .to(device)
    )
    results = []
    for request in read(PROMPTS):
        text = request["prompt"] + "\n" + FORMAT
        message = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        x = processor.apply_chat_template(
            message,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            tokens = net.generate(**x, max_new_tokens=156, do_sample=False)
        answer = processor.batch_decode(
            tokens[:, x.input_ids.shape[1] :], skip_special_tokens=True
        )[0].strip()
        missed = [term for term in request["expected"] if term.lower() not in answer.lower()]
        row = dict(
            id=request["id"],
            module=request["module"],
            prompt=text,
            model=model.name,
            device=device,
            output=answer,
            missing_terms=missed,
            source=request["source"],
            source_sha256=sha(RUNS / request["source"]),
            prompt_sha256=sha(PROMPTS),
            human_review="pending",
            utc=utc(),
            commit=revision(),
        )
        results.append(row)
        print(row["id"], answer, missed, flush=True)
    write(RUNS / "EXPLANATIONS/results.jsonl", results)


if __name__ == "__main__":
    evaluate()
