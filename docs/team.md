# 团队分工

项目：盲文点字单元图像分类（AngelinaDataset，51 类）。

GitHub：https://github.com/bssjjs/braille

> 说明：本表分工由组长杜力扬确定，每名成员至少负责 1 个基础模块和 1 个扩展项；不需要填写 GitHub 账号。当前仓库代码、测试与文档已由项目初始化完成，组员需按自己负责的模块在功能分支补有效提交并完成至少一次 PR 评审，评审记录和提交作者是 M9 的评分证据。自评表目前只认领 X14–X16、X18；X13、X17 的相关工作保留但不计分。

| 成员 | 姓名 / 学号 | 负责基础模块 | 负责扩展项 | 主要文件 |
|---|---|---|---|---|
| 组长 | 杜力扬 / 2428624284 | M1 问题定义与设计文档、M9 协作规范 | X13 记录接口与代码版本、X14 MLflow 实验检索 | `docs/design.md`、`docs/architecture.md`、`docs/adr/`、`CONTRIBUTING.md`、`src/braille/tracking/` |
| 组员 1 | 王振哲 / 2428624001 | M3 配置校验、M4 数据流水线 | X15 评估体系扩展 | `src/braille/common/config.py`、`src/braille/data/`、`src/braille/evaluate/metrics.py`、`src/braille/compare.py` |
| 组员 2 | 赵帅豪 / 2428624144 | M5 模型训练与模型包、M6 评估与对比 | X16 Grad-CAM 与遮挡检验 | `src/braille/models/`、`src/braille/training/`、`src/braille/model_io/`、`src/braille/evaluate/`、`src/braille/explain.py` |
| 组员 3 | 杨帆 / 2428624047 | M7 推理与批量预测 | X17 错误分析 | `src/braille/inference.py`、`reports/explain/test/resnet18/` |
| 组员 4 | 李培强 / 2428624077 | M2 仓库与入口、M8 质量门与测试 | X18 校准与拒识 | `pyproject.toml`、`.gitignore`、`.gitattributes`、`.editorconfig`、`src/braille/cli.py`、`src/braille/quality.py`、`tests/`、`src/braille/evaluate/calibration.py` |

## 协作状态

- 已推送 GitHub：https://github.com/bssjjs/braille 。
- 仍需每人用自己的账号在 `feature/<模块>` 或 `docs/<模块>` 分支提交至少一次，并让另一名组员在 PR 上留下评审意见。
- `docs/self-assessment.md` 的负责人列已补齐；成员独立提交后再核对与 `docs/team.md` 是否一致。
- 仍需打 tag：`step-1` …、`mid-review`、`final`。
