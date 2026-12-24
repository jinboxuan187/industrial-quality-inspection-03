# 03-3 关联与判定变更说明

本文件是本地变更说明和评审材料。PR 链接、评审人和签字以真实平台记录为准。

## 如何判断一条记录能否参加融合

`POST /api/wo03/fusion` 接收 `schemas/wo03/Association.json`。外观、尺寸和录音保留独立结果编号、文件 SHA-256、模型版本、带时区采集时间和状态。产品、批次、事件须一致。首末时间跨度至多 120 秒，为项目配置值。关联失败返回 422。少一项时禁止给出合格判定。无模型调用的规则预演请求不写入正式历史。

`synthetic` 仅作联调。`datasets/synthetic_pairs/manifest.jsonl` 为 80 个训练组合和 128 个测试组合，按视觉与声音 2×2 平衡，训练、测试不重用原录音或图像。演示目标由两个异常标签的逻辑或生成。单项头和拼接头使用相同事件测试，维度为视觉 1024、听觉 96，各自只在训练集拟合 24 维 PCA。学习模型不能解除质量约束。实际结果见 `experiments/wo03/FUSION/run.json`。

## 现场采集流程

1. 在本机 `datasets/real_pairs/private/` 根目录放入以 `<record_id>.json` 命名的关联清单。对应结构见 `schemas/wo03/RealRecord.json`。采集日志、图片和录音放在 `cases/<record_id>/` 子目录。清单路径相对于 private。禁止以现场产品重新登记公开基准样本。
2. 采集日志须来自采集系统，含 `inspection_id`、`batch_id`、`product_id` 和三项 `visual_sha256`、`measurement_sha256`、`audio_sha256`。负责人员核对时钟、工位、设备、文件摘要、质量真值和检测事件。`verified_by` 仅记录申报人，现场需另行验证身份、工装及签署权限。摘要校验不能证明采集真实性。
3. 将工位参数和公差按 `schemas/wo03/MeasureRequest.json` 保存到 `cases/<record_id>/measurement.json`。图像须为固定平面的同一工位。执行 `python -m algorithms.fusion.registry` 检查隔离目录，输出在 `runtime/real-pairs-audit.local.json`。完成审核后执行 `python -m algorithms.fusion.real`。真实结果仅写入 `runtime/real-fusion.local.json`。训练与测试都要有两类真值，产品不能跨分区，训练应满足降维样本数量。数据不足时不生成指标。
4. 在 `/api/wo03/events` 可筛选冲突和复核事件。提交意见时需递增 `previous_sequence`。`HOLD` 待查、`RETEST` 复测、`REJECT` 拒收、`CONFIRM_OK` 仅允许原本无复核要求的 OK 记录。意见只追加，不能抹去历史或重写原算法值。

## 规则的依据和影响

优先使用工单01 TC-04、06、11、12 及工单03-3 M02–M10。明确尺寸超差保持 NG。外观置信度达 0.95 且为 NG 时保留拒收，若声音正常仍登记冲突复核。外观正常与声音异常组合为 REVIEW。任一模型置信度低于 0.80、工况不明、尺寸跨界或证据缺失须审核。综合分为外观及声音置信的 0.55、0.45 权重和，只作证据强度提示。数值、时间窗与置信阈值均为项目联调设置，须按客户验证集和不合格成本另行确认。

## 核查和回退

`QC03_LOCAL=1` 下运行 `python -m unittest discover -s tests/wo03 -p test_fusion.py -v`，结果见 `experiments/wo03/tests/fusion.json`。现场配对正向流程以测试替身验证协议，不能计为 M01 实物通过。发现关联不一致应隔离整个数据批次，保全日志，恢复已验证策略及匹配的配置与模型版本，再运行回归。系统始终不发设备放行信号。
