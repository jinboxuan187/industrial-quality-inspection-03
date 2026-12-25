"""Standalone escaped HTML report. No external assets, network access or executable data."""

from __future__ import annotations
from html import escape
import json, re, base64
from pathlib import Path
from .schema import Diagnosis
from algorithms.common import ROOT

LABEL = {"OK": "合格建议", "NG": "不合格", "REVIEW": "待复核", "normal": "正常", "abnormal": "异常"}


def esc(x):
    return escape(str(x), quote=True)


def pct(x):
    if x is None:
        return "未计算"
    return ">99.99%" if 0.9999 < x < 1 else f"{100*x:.2f}%"


def tag(x):
    return f'<span class="badge {esc(x)}">{esc(LABEL.get(x,x))}</span>'


def media(url, alt):
    if not isinstance(url, str) or not re.fullmatch(
        r"data:image/(?:jpeg|png);base64,[A-Za-z0-9+/=]+", url
    ):
        return ""
    return f'<img src="{url}" alt="{esc(alt)}">'


def render(payload):
    d = Diagnosis.model_validate(payload["diagnosis"])
    info = d.product_info
    f = d.fusion_result
    level = d.quality_level
    images = payload.get("images", {})
    css = Path(__file__).with_name("report.css").read_text("utf-8-sig")
    history = payload.get("review_history", [])
    if payload.get("fusion_result") is not None and payload["fusion_result"] != f.model_dump(
        mode="json"
    ):
        raise ValueError("事件和报告的融合证据不一致")
    from .rag import grounded

    if any(not grounded(source.model_dump()) for source in d.evidence_sources):
        raise ValueError("引用来源已变化，须核对原始版本")
    out = [
        f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{esc(d.inspection_id)} · 水泵质量检测报告</title><style>{css}</style></head><body><main>'
    ]

    def put(s):
        out.append(s)

    pairing = "模拟配对 · 仅限验证" if info.pairing_type == "synthetic" else "现场关联 · 待正式验收"
    put(
        f'<header><div class="top"><div class="brand"><i class="cross"></i> 工业质检　/　03</div><span class="pill">{pairing}</span><button onclick="window.print()">打印或保存 PDF</button></div><h1>工业水泵质量检测报告</h1><div class="stamp">'
    )
    for k, v in [
        ("检测编号", d.inspection_id),
        ("产品编号", info.product_id),
        ("批次", info.batch_id),
        (
            "检测时间（UTC）",
            d.timestamp.astimezone(__import__("datetime").timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
        ),
    ]:
        put(f"<div><b>{k}</b>{esc(v)}</div>")
    reason = " · ".join(d.review_reasons) or "；".join(f.reasons)
    put(
        f'</div></header><div class="body"><div class="hero {level}"><div class="status">{LABEL[level]}<small>{level}</small></div><div><strong>{esc(reason)}</strong><p>{esc(d.inspection_summary)}</p></div></div>'
    )
    put(
        f'<p class="hint">{pairing}。报告只记录检测和复核建议，未授权生产放行。</p><h2><span>01</span>单项检测证据</h2><div class="grid">'
    )
    for key, title, items in [
        ("visual", "叶轮外观", d.visual_findings),
        ("measurement", "关键尺寸", d.measurement_findings),
        ("audio", "泵声检测", d.audio_findings),
    ]:
        put('<section class="tile">')
        if not items:
            put(f"<h3>{title}</h3><strong>暂缺</strong><p>未取得有效输入，需要补检。</p></section>")
            continue
        x = items[0]
        r = x.get("inspection_result") or x.get("prediction")
        status = {"normal": "OK", "abnormal": "NG"}.get(r["status"], r["status"])
        pics = images.get(key, {})
        put(f'<div class="split"><h3>{title}</h3>{tag(status)}</div>')
        if key == "visual":
            primary = pct(r.get("confidence"))
            caption = "分类置信度"
            art = media(pics.get("original"), "铸件原图") + media(
                pics.get("overlay"), "模型关注区域"
            )
            cls = "pair" if pics.get("original") else ""
            text = [
                "原图与 Grad-CAM 关注图" if pics.get("original") else "模型输出为图级分类",
                "关注区域不能用作真实缺陷边界。",
            ]
        elif key == "measurement":
            m = r["measurements"][0]
            primary = f"{m['measured_mm']:.4f} mm"
            caption = (
                m["item"]
                + " · "
                + ("数值测试靶" if x["source"]["kind"] == "synthetic" else "现场测量")
            )
            art = media(pics.get("overlay"), "亚像素边缘拟合")
            cls = ""
            text = [
                f"公差 {m['lower_mm']:.3f} – {m['upper_mm']:.3f} mm",
                f"不确定度 ±{m['uncertainty_mm']:.3f} mm",
                f"区间 {m['interval_mm'][0]:.4f} – {m['interval_mm'][1]:.4f} mm",
                "依据 " + m["document_id"],
                "标定 " + x["source"]["calibration_id"],
            ]
            if m.get("reference_mm") is not None:
                text += [
                    f"标准件 {m['reference_mm']:.4f} mm，绝对误差 {m['absolute_error_mm']:.4f} mm，相对误差 {100*m['relative_error']:.4f}%"
                ]
        else:
            primary = f"{r['anomaly_score']:.4f}"
            caption = "异常分数 · 阈值 " + f"{r['threshold']:.4f}"
            art = media(pics.get("waveform"), "运行声音波形") + media(pics.get("mel"), "Mel 频谱")
            cls = "acoust"
            peak = x["peak_segment"]
            text = [
                f"录音时长 {x['features']['duration_seconds']:g} 秒",
                "分类置信度 " + pct(r.get("confidence")),
                f"峰值段 {peak['start_s']:g} – {peak['end_s']:g} 秒",
                f"该段主频 {peak['dominant_hz']:.1f} Hz",
            ]
        put(f"<strong>{esc(primary)}</strong><small>{esc(caption)}</small>")
        if art:
            put(f'<div class="media {cls}">{art}</div>')
        else:
            put('<p class="weak">本次导出未附原始媒体</p>')
        for t in text:
            put(f'<div class="line">{esc(t)}</div>')
        put("</section>")
    put('</div><h2><span>02</span>综合判定与处置</h2><div class="decision">')
    put(
        f'<p><b>融合规则　</b>{esc("，".join(f.reasons))}。证据加权分 {esc(pct(f.confidence_score))}，不表示整机合格概率。</p>'
    )
    if f.feature_model:
        put(
            f'<p><b>特征融合　</b>模拟模型判断 {esc(f.feature_model["status"])}，异常分 {float(f.feature_model["ng_score"]):.4f}。冲突与硬性拒收规则优先。</p>'
        )
    obs = d.vlm_observation
    desc = obs.get("observation", {})
    cons = {
        "consistent": "与视觉分类一致",
        "conflict": "与视觉分类冲突",
        "insufficient": "依据不足",
    }.get(obs.get("consistency"), "不可用")
    mode = {"live": "实时推理", "cached": "已核对的本地缓存"}.get(obs.get("mode"), "未完成")
    put(
        f'<p><b>视觉辅助　</b>{esc(desc.get("description","未取得有效视觉描述。"))}（{cons}，{mode}）</p>'
    )
    for h in d.possible_causes:
        put(
            f'<p><b>待查因素　</b>{esc(h.hypothesis)} <code>{esc(", ".join(h.evidence_ids))}</code></p>'
        )
    put(f"<p><b>处置建议　</b>{esc(d.handling_suggestion)}</p></div>")
    put('<section class="section2"><h2><span>03</span>质量依据与出处</h2><div class="list">')
    for h in d.evidence_sources:
        put(
            f'<article><div class="mono">{esc(h.id)}</div><h3>{esc(h.title)}</h3><p>{esc(h.body)}</p><div class="weak">{esc(h.document)} · {esc(h.location)} · {esc(h.version)} · {esc(h.scope)}</div></article>'
        )
    put("</div>" if d.evidence_sources else "<p>没有可核实的质量条款，须人工补齐。</p></div>")
    put("<h2><span>04</span>复核与留痕</h2>")
    if not history:
        put(
            "<p>"
            + (
                "等待质量人员复查，尚无人工复核意见。"
                if d.review_required
                else "本次未触发强制复核，尚无人工签署。"
            )
            + "</p>"
        )
    for r in history:
        put(
            f'<article><b>第 {int(r["n"])} 次 · {esc(r["operator"])} · {esc(r["action"])}</b><p>{esc(r["note"])}</p><div class="weak">{esc(r["created"])}</div></article>'
        )
    put(
        "<h2><span>05</span>版本与证据核验</h2><table><thead><tr><th>检测项</th><th>模型或规则版本</th><th>原始文件 SHA-256</th></tr></thead><tbody>"
    )
    for k, v in d.versions.items():
        put(
            f'<tr><td>{esc(dict(visual="外观",measurement="尺寸",audio="声音",fusion="融合",knowledge="知识库",workflow="工作流",vlm="视觉辅助").get(k,k))}</td><td><code>{esc(v)}</code></td><td><code>{esc(d.source_ids.get(k,"—"))}</code></td></tr>'
        )
    put(
        "</tbody></table><details><summary>展开查看九个节点的运行记录</summary><pre>"
        + esc(json.dumps(payload.get("audit", []), ensure_ascii=False, indent=2))
        + "</pre></details>"
    )
    put(
        f"<footer>工业产品智能质检 · {esc(d.report_version)}　｜　{pairing}　｜　{esc(d.inspection_id)}<br>模型判断仅限已说明的数据、采集和版本范围。现场使用前须取得适用授权，并完成规范、工装和实物验收。</footer></section></div></main></body></html>"
    )
    return "".join(out)
