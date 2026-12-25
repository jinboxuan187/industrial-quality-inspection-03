"""Local-only Qwen3-VL worker. A separate Python environment keeps detector dependencies intact."""

from pathlib import Path
import json, sys, os


def run(request_path):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from PIL import Image
    from algorithms.common import ROOT, WEIGHTS, CONFIG, read, write, sha

    cfg = read(CONFIG / "diagnosis.json")
    model = WEIGHTS / cfg["vlm"]
    request = read(request_path)
    prompt = (ROOT / "prompts" / cfg["vlm_prompt"]).read_text("utf-8-sig").strip()
    device = "cuda:0" if torch.cuda.is_available() and os.getenv("QC03_VLM_CPU") != "1" else "cpu"
    proc = AutoProcessor.from_pretrained(model, local_files_only=True)
    net = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            model,
            local_files_only=True,
            dtype=torch.float16 if device != "cpu" else torch.float32,
            attn_implementation="sdpa",
        )
        .eval()
        .to(device)
    )
    for req in request:
        content = []
        for image in req["images"]:
            with Image.open(image) as im:
                if im.width * im.height > 24000000:
                    raise ValueError("图像太大")
                rgb = im.convert("RGB")
                rgb.thumbnail((672, 672))
                content.append({"type": "image", "image": rgb})
        content.append(
            {
                "type": "text",
                "text": prompt
                + "\n任务信息仅供核对："
                + json.dumps(req["context"], ensure_ascii=False),
            }
        )
        x = proc.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            tokens = net.generate(**x, max_new_tokens=cfg["vlm_max_new_tokens"], do_sample=False)
        text = proc.batch_decode(tokens[:, x.input_ids.shape[1] :], skip_special_tokens=True)[0]
        write(
            Path(req["out"]),
            dict(
                text=text,
                model=cfg["vlm"],
                device=device,
                prompt_sha256=sha(ROOT / "prompts" / cfg["vlm_prompt"]),
                generated_tokens=int(tokens.shape[1] - x.input_ids.shape[1]),
            ),
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
