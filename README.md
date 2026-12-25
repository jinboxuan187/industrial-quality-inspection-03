# 工业产品多模态智能质检与未知缺陷诊断

[打开在线工作台](https://jinboxuan187.github.io/industrial-quality-inspection-03/) · [下载客户评审包](https://github.com/jinboxuan187/industrial-quality-inspection-03/releases/tag/v2.0.0-rc.1) · [16 项交付与 44 条用例](docs/wo03/验收矩阵.md) · [运行与复现](docs/wo03/运行与复现.md)

一台水泵的外观看起来合格，运行声却异常，该怎么处理？打开工作台的 **模态冲突** 场景，可查看外观、尺寸与声音的原始判定、冲突依据和复核建议，还能导出该次检测的 HTML 报告和 JSON 记录。

![模拟水泵事件的工作台，外观合格、声音异常，系统建议人工复核](docs/wo03/assets/workbench.png)

> **工程验证版 · v2.0.0-rc.1**　在线及单文件工作台回放六次模拟联调。图像、声音来自独立实验，尺寸为数值靶，关联标记为 `synthetic`。真实同泵同事件样本为 0 组。系统未获生产验收，不能控制设备放行。

## 从工单 02 到工单 03

沿用工单 02 的工程和基准测试分区。03-0 定义总流程和验收标准，四个子模块共享产品、批次、事件、采集时间、证据摘要和版本信息。

| 子工单 | 实现 | 核对结果 |
|---|---|---|
| [03-1 视觉与计量](algorithms/vision) | 六类 PCB 框、螺钉热图、铸件分类与关注图、亚像素圆测量 | PCB 小目标召回率从 65.48% 提至 83.44%。螺钉图像 AUROC 从 0.5700 提至 0.9639。铸件 NG 召回从 451/453 提至 453/453。 |
| [03-2 泵声](algorithms/audio) | 频谱、Log-Mel、MFCC、CNN 与核分类器、噪声和跨域试验 | +6 dB 同组 F1 从 0.9333 提至 0.9421。−6 dB 时 64 条正常录音中 10 条误报。 |
| [03-3 融合](algorithms/fusion) | 关联校验、特征拼接、规则判定和冲突复核 | 在 128 组模拟事件上，拼接 F1 为 0.9514，逻辑或为 0.9787。现场效果尚无数据。 |
| [03-4 诊断](algorithms/diagnosis) | 视觉语言辅助说明、混合检索、九节点工作流和结构化报告 | 26 道内部检索题、20 条诊断回归、8 条备注隔离测试。4 张视觉语言样本有 3 次分歧，保留原判并提示复核。 |

[实测与误差分析](docs/wo03/实测与误差分析.md)列出各项分母、退步指标和失败实验。公开计量验证使用 2,646 段参考距离，平均绝对误差 0.01135 mm，不能替代客户工位验收。选做的 D05 目标域正常样本误报率为 73.33%，新工况须人工复核。

## 选择运行方式

**直接查看**　在线工作台、下载包的单文件 HTML，或从仓库下载解压后打开 `frontend/index.html`。无需安装 Python。静态页面不向服务器上传质检材料。要从源码合并为单文件，只需 Python 标准库。

```bash
python -m scripts.build_viewer --out workbench.html
```

**核对实验和接口**　以下命令在仓库根目录、已激活的独立 Python 3.9 环境中执行。Windows 可用 `start-03.cmd` 启动本机服务。默认仅监听本机回环地址，接口文档位于 `/docs`。

```bash
python -m pip install -r requirements-wo03.txt
python -m scripts.verify_evidence
python -m scripts.review_explanations
python -m scripts.numerical_example
python -m unittest discover -s tests/wo03 -p "test_*.py" -v
python -m scripts.launch03 --check
python -m scripts.launch03
```

**使用自有资料复验**　按[运行与复现](docs/wo03/运行与复现.md)准备授权数据、工单 02 基线、对应权重和可选视觉语言环境。公开仓库不含训练图片、录音、原始 PCB 标注、模型权重或客户档案。未安装对应资源时，测试会明确列出跳过项。离线回放和统计复算不代表重新推理。

## 审核入口

- [现场核验与采集](docs/wo03/现场核验清单.md) · [字段定义](schemas/wo03) · [模型登记](configs/wo03/resources.json) · [人工复核及规则变更](docs/wo03/fusion.md)
- [测试留档](experiments/wo03/tests) · [音频校准记录](docs/wo03/audio-calibration.md) · [AI 辅助与纠正](docs/wo03/AI记录.md) · [代码复核及版本记录](docs/wo03/代码复核.md) · [讲解提纲](docs/wo03/演示与答辩.md)
- [数据与许可](docs/wo03/数据与许可.md) · [源代码许可 AGPL-3.0](LICENSE)。上游数据、模型、依赖和知识文档分别适用其许可。商业部署前须核实授权并完成独立现场验证。

公开历史按文件白名单从原工程导出，提交中的 `Filtered-from` 指向原提交。实验中的原始 Git 版本号保持不变。独立人工评审与客户签核状态为待完成。
