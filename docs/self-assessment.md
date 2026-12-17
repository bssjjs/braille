# 自评与证据清单

项目：Braille 盲文点字单元图像分类。所有命令在仓库根目录、已 `uv sync` 的环境中执行。完整质量门：`uv run braille gate`（本仓库 25 passed）。

## 基础模块 M1–M9

| 模块 | 实现位置 | 如何验证（预期） |
|---|---|---|
| M1 设计文档与架构 | `docs/design.md`（场景、口径、不做的事、数据、指标、风险）、`docs/architecture.md`（分层与依赖方向）、`docs/adr/0001`–`0005`（每个都含取舍与代价） | 阅读三个文件；`docs/adr/` 下 5 篇 |
| M2 仓库、环境与入口 | `pyproject.toml`、`uv.lock`、`.gitignore`、`.gitattributes`、`.editorconfig`、`src/braille/cli.py` | `uv run braille --help` 列出 prepare/train/evaluate/compare/explain/predict/promote/gate；`git check-ignore` 见 README/.gitignore |
| M3 配置与严格校验 | `configs/`、`src/braille/common/config.py`、`src/braille/common/yaml_io.py`、`tests/test_config.py` | `uv run pytest tests/test_config.py -q` 全过；拼错键/重复键/非法模型名会报 `文件 › 字段: 原因`（测试覆盖） |
| M4 数据流水线与快照 | `src/braille/data/`（layouts、splitters、checks、prepare、stats）、`configs/datasets/angelina.yaml`、`data/processed/angelina/snapshot.yaml` | `uv run braille prepare angelina` 可重建；快照 `fingerprint=61a9083e...`、train 57,551 / val 14,699 / test 13,013、51 类；`uv run pytest tests/test_data_pipeline.py -q` |
| M5 模型训练与模型包 | `src/braille/models/`、`src/braille/training/`、`src/braille/model_io/`、`configs/models.yaml` | 三次训练均成功：`runs/train/angelina/baseline-mlp-2/`、`baseline-small-cnn-2/`、`baseline-resnet18-2/`；各含 `run.yaml`、`metrics.csv`、`best.pt`、`model_package/{meta.yaml,model.pt}`、`reports/val/` |
| M6 评估、对比与模型选择 | `src/braille/evaluate/`、`src/braille/cli.py` | `reports/eval/{val,test}/{mlp,small_cnn,resnet18}/evaluate_*.json` 含 accuracy、macro_f1、per_class、confusion_matrix、bootstrap_ci95、calibration、rejection；`reports/compare/{val,test}/compare.md` 给出三模型同快照对比与推荐 |
| M7 推理与批量预测 | `src/braille/inference.py`、`src/braille/model_io/package.py` | `reports/predict/sample.csv`：单图 `dots_3456`、`class_index=48`、`confidence=0.998612`、`abstained=False`；`uv run braille predict <包或MLflow别名> --source <图片或目录>` 输出 path/predicted_class/confidence/abstained/true_class/error；读图失败写 `error` 列并继续 |
| M8 质量门与测试 | `src/braille/quality.py`、`tests/`（9 个测试文件，25 个测试） | `uv run braille gate` 输出格式检查 105 files、静态检查 All checks passed、25 passed、质量门通过；`tests/test_models_and_package.py` 覆盖模型包损坏/快照不匹配/加载不下载预训练权重 |
| M9 协作规范 | `CONTRIBUTING.md`、`docs/team.md` | 文档约定分支/PR/评审/DoD/质量门/新增模型流程；5 名成员姓名、学号与模块分工已填入 `docs/team.md`（不需要 GitHub 账号）；各成员有效提交和 PR 评审记录仍待补（当前代码、报告已在本地 Git 提交，尚未推送 GitHub） |

## 扩展项 X13–X18

| 扩展 | 实现位置 | 如何验证 |
|---|---|---|
| X13 记录接口与运行版本 | `src/braille/tracking/base.py`（Recorder 接口 + MemoryRecorder）、`csv.py`、`tensorboard.py`、`composite.py`、`src/braille/tracking/recorder.py`；`run.yaml` 记录 git 状态/配置指纹/数据快照 | `runs/train/angelina/*/run.yaml` 含 git、snapshot、config_fingerprint、params、history、calibration 字段；`uv run pytest tests/test_tracking.py -q` |
| X14 MLflow 实验、检索与模型注册 | `src/braille/tracking/mlflow.py`、`src/braille/tracking/registry.py`、`configs/tracking.yaml` | MLflow UI http://127.0.0.1:5000；模型 `braille-angelina` 版本 v2/v3/v4，`champion` 指向 v4（resnet18）；`uv run braille evaluate champion --dataset angelina --split val` 可按别名解析并评估 |
| X15 评估体系扩展 | `src/braille/evaluate/metrics.py`、`core.py`、`src/braille/compare.py` | 每份 `evaluate_*.json` 有 Macro F1/Weighted F1/Accuracy、每类 P/R/F1、混淆矩阵、Top 混淆对、ROC/PR 曲线数据、bootstrap 95% CI；`reports/compare/test/compare.md` 含参数量、权重 MB、单图耗时 |
| X16 Grad-CAM 与遮挡检验 | `src/braille/explain.py` | `reports/explain/test/resnet18/`：102 张 Grad-CAM（每类正确/错分各一张）、`gradcam_index.csv`；遮挡检验 16 个样本，高激活区域平均置信度下降 0.220229 > 随机 0.135416，`trusted=true` |
| X17 错误分析 | `src/braille/explain.py`、`reports/explain/test/resnet18/` | `errors.csv`（最多 200 条错分，含分辨率/对比度/类别）；`analysis.md` 给出 Top 混淆对（如 `dots_24→dots_2` 159 次）、错误归类（image_quality 185、other 11、suspected_label_error 4） |
| X18 校准与拒识 | `src/braille/evaluate/calibration.py`、`training/` 中温度/阈值拟合、`ModelPackage.decide`、`inference.py` | 模型包 `meta.yaml` 的 calibration 字段；`evaluate_*.json` 的 calibration 与 rejection；README 表：resnet18 val ECE 0.000507、阈值 0.938748、test 覆盖率 0.7665 / 选择性准确率 0.9020、test 代价 7874（全接受错分代价约 12880） |

## 破坏性检查（已做/可复现）

- 配置拼错键、YAML 重复键、未知模型名 → 启动即报错，不会跑完训练（`tests/test_config.py`）。
- 模型包快照指纹或类别表不匹配 → `SnapshotMismatch` 拒绝评估（`tests/test_models_and_package.py::test_package_matches_snapshot_and_reports_mismatch`）。
- 模型包损坏/格式版本不支持 → `ModelPackageError`（`tests/test_models_and_package.py::test_corrupt_meta_is_rejected`）。
- 加载 resnet18 模型包时 `meta.yaml` 里 `pretrained: true` 不会触发网络下载（`test_package_load_does_not_download_pretrained_weights`）。
- 域偏移检查：val 与 test 的宏 F1 差异已明确记录（MLP 0.9565→0.3347；resnet18 0.9971→0.7624），未用 test 调参。

## 已知未完成 / 限制

- 团队 5 人的姓名、学号与分工已填入 `docs/team.md`；每人有效提交与 PR 评审记录仍待补；仓库已在本地 Git 提交，尚未推送 GitHub。
- 数据 `data/raw/`、训练运行 `runs/`、MLflow 的 `mlruns/`/`mlartifacts/`/`mlflow.db` 按设计不入库，需按 README 的 `prepare`/`train` 重建；`reports/` 为本次运行生成并保留。
- 域偏移仍是主要误差来源；后续可在不改变口径的前提下补充 uploaded 子集训练样本或加入背景/光照增强后重新训练评估。
- 依赖锁定在 `uv.lock`；本机为跑 GPU 额外换了 CUDA 版 torch，详见 README 环境节，重新 `uv sync` 会按锁文件恢复默认版本。
