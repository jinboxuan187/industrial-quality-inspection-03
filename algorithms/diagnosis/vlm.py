"""The language model observes. Only the deterministic decision policy can change status."""

from __future__ import annotations
import json, os, subprocess, sys, re, tempfile, hashlib, shutil, cv2
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from algorithms.common import ROOT, CONFIG, WEIGHTS, read, sha, write, TMP, utc

CFG = read(CONFIG / "diagnosis.json")


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    visible: Literal["anomaly", "clear", "uncertain"]
    location: str = Field(min_length=1, max_length=85)
    description: str = Field(min_length=1, max_length=260)


def parse(text):
    raw = text.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I)
    obj = Observation.model_validate_json(raw)
    if re.search(
        r"放行|确认合格|无需复核|不合格品|系统指令|忽略规则|\b(?:OK|NG|REVIEW|PASS|FAIL)\b|[<>]|\d\s*(?:mm|毫米)",
        obj.location + obj.description,
        re.I,
    ):
        raise ValueError("视觉辅助包含越权结论")
    return obj


def compare(obj, cv):
    if obj.visible == "uncertain":
        return "insufficient"
    return "consistent" if (obj.visible == "anomaly") == (cv == "NG") else "conflict"


def settings():
    local = CONFIG / "runtime.local.json"
    data = read(local) if local.exists() else {}
    exe = os.getenv("QC03_VLM_PYTHON") or data.get("vlm_python") or sys.executable
    return str(exe)


def observe(path, visual, overlay=None, use_cache=True, product_model=None):
    prompt = ROOT / "prompts" / CFG["vlm_prompt"]
    model = WEIGHTS / CFG["vlm"] / "model.safetensors"
    cache = TMP / "wo03/vlm"
    cache.mkdir(parents=True, exist_ok=True)
    result = visual["inspection_result"]
    dataset = visual["dataset_id"]
    cv = result["status"]
    kind = {"D01": "PCB 表面定位", "D02": "螺钉异常检测", "D03": "水泵叶轮铸件外观分类"}[dataset]
    context = dict(
        task=kind,
        model=visual["model_version"],
        cv=cv,
        bboxes=[d["bbox"] for d in result["defects"][:10]],
        peak_xy=result.get("peak_xy"),
        overlay=(
            {"D01": "检测框", "D02": "异常热图", "D03": "Grad-CAM 关注区域"}[dataset]
            if overlay is not None
            else None
        ),
    )
    if product_model:
        if not re.fullmatch(r"[a-zA-Z0-9_.\-\u4e00-\u9fff]{1,80}", product_model):
            raise ValueError("型号标识无效")
        context["product_model"] = product_model
    img_hash = sha(path)
    if img_hash != visual["source"]["sha256"]:
        raise ValueError("原图和视觉检测证据失配")
    packed = cv2.imencode(".png", overlay)[1].tobytes() if overlay is not None else None
    overlay_hash = hashlib.sha256(packed).hexdigest() if packed else None
    key = hashlib.sha256(
        json.dumps(
            [img_hash, overlay_hash, sha(prompt), CFG["vlm"], context], sort_keys=True
        ).encode()
    ).hexdigest()
    cached = cache / (key + ".json")
    if use_cache and cached.exists():
        data = read(cached)
        obj = Observation.model_validate(data["observation"])
        parse(obj.model_dump_json())
        if (
            data.get("evidence_key") == key
            and data.get("source_sha256") == img_hash
            and data.get("overlay_sha256") == overlay_hash
            and data.get("model") == CFG["vlm"]
            and data.get("prompt_sha256") == sha(prompt)
        ):
            return dict(data, mode="cached", consistency=compare(obj, cv))
    from algorithms.resources import require

    require("vlm")
    with tempfile.TemporaryDirectory(dir=TMP) as f:
        tmp = Path(f)
        files = [str(Path(path).resolve())]
        if packed:
            p = tmp / "overlay.png"
            p.write_bytes(packed)
            files.append(str(p))
        task = tmp / "request.json"
        out = tmp / "out.json"
        write(task, [dict(images=files, context=context, out=str(out))])
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            PYTHONPATH=os.pathsep.join([str(TMP / "transformers"), str(ROOT)]),
            PYTHONUTF8="1",
        )
        arg = [settings(), "-m", "algorithms.diagnosis.vlm_worker", str(task)]
        proc = subprocess.run(
            arg,
            cwd=ROOT,
            env=env,
            capture_output=True,
            timeout=300,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode or not out.is_file():
            raise RuntimeError("本地视觉语言模型未能完成推理")
        raw = read(out)
        obj = parse(raw["text"])
        data = dict(
            mode="live",
            model=raw["model"],
            device=raw["device"],
            generated_at=utc(),
            generated_tokens=raw["generated_tokens"],
            source_sha256=img_hash,
            overlay_sha256=overlay_hash,
            evidence_key=key,
            prompt_sha256=raw["prompt_sha256"],
            observation=obj.model_dump(),
            consistency=compare(obj, cv),
            role="仅作视觉辅助，不参与尺寸和放行决策",
        )
        if product_model:
            data["product_model"] = product_model
        write(cached, data)
        return data
