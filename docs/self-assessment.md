# 自评表：Braille

项目：Braille 盲文点字单元图像分类（AngelinaDataset，51 类）。所有命令在仓库根目录、已执行 `uv sync` 的环境中运行；完整质量门为 `uv run braille gate`（当前 25 passed）。

## 基础模块

| 模块 | 负责人 | 自评分 | 证据（文件路径） | 验证命令 | 预期输出 |
|---|---|---:|---|---|---|
| M1 问题定义与架构设计 | 杜力扬 | 10 | `docs/design.md`、`docs/architecture.md`、`docs/adr/0001`–`0005` | `git ls-files docs/design.md docs/architecture.md docs/adr` | 7 个路径；设计文档含场景、口径、数据（含 51 类数量附录）、指标、风险与不做的事；5 篇 ADR 均含背景、方案、决定与代价 |
| M2 仓库骨架与分层 | 李培强 | 5 | `pyproject.toml`、`uv.lock`、`.python-version`、`.gitignore`、`src/braille/cli.py` | `uv run braille --help` | 列出 prepare/train/evaluate/compare/explain/predict/promote/gate 8 个子命令；依赖由 `uv.lock` 锁定 |
| M3 配置与校验 | 王振哲 | 5 | `configs/`、`src/braille/common/config.py`、`src/braille/common/yaml_io.py`、`tests/test_config.py` | `uv run pytest tests/test_config.py -q` | `4 passed`；拼错键、重复键、未知模型名启动即报错，消息带文件和字段路径 |
| M4 数据流水线 | 王振哲 | 10 | `src/braille/data/`、`configs/datasets/angelina.yaml`、`tests/test_data_pipeline.py` | `uv run pytest tests/test_data_pipeline.py -q` | `6 passed`；`prepare` 生成 `data/processed/angelina/snapshot.yaml`，行数 85,263、指纹 `61a9083e...` |
| M5 模型训练与模型包 | 赵帅豪 | 10 | `src/braille/models/`、`src/braille/training/`、`src/braille/model_io/`、`configs/models.yaml`、`tests/test_models_and_package.py`、`tests/test_e2e.py` | `uv run pytest tests/test_models_and_package.py tests/test_e2e.py -q` | `8 passed`；交付包中 `runs/train/angelina/baseline-{mlp,small-cnn,resnet18}-2/` 各有完整模型包与训练记录 |
| M6 模型包与评估 | 赵帅豪 | 5 | `src/braille/evaluate/`、`reports/eval/`、`reports/compare/` | `uv run pytest tests/test_metrics_calibration.py tests/test_e2e.py -q` | `3 passed`；`reports/compare/test/compare.md` 给出同快照三模型对比与推荐 |
| M7 推理入口 | 杨帆 | 5 | `src/braille/inference.py`、`src/braille/model_io/package.py`、`reports/predict/sample.csv` | `uv run pytest tests/test_models_and_package.py -q` | `7 passed`；预测输出 `path,predicted_class,confidence,abstained,true_class,error`，坏图逐张写 `error` |
| M8 测试与质量门 | 李培强 | 5 | `src/braille/quality.py`、`tests/`（7 个 `test_*.py` + `conftest.py`，共 25 个测试） | `uv run braille gate` | ruff 格式检查与静态检查通过，`25 passed`，质量门通过 |
| M9 团队协作 | 杜力扬 | 1（待补） | `CONTRIBUTING.md`、`docs/team.md` | `git log --format='%h %an %s' -5` | `CONTRIBUTING.md` 与 5 人分工表已就绪；仓库已推送 GitHub，但成员各自的独立功能提交与 PR 评审记录尚未补齐 |

基础模块自评合计：**56 / 60**（M9 暂时只计 1 分）。

## 扩展项

| 编号 | 档位 | 负责人 | 证据 | 验证命令 | 预期输出 | 变更成本（A 类：改前 → 改后） |
|---|---:|---|---|---|---|---|
| X14 MLflow 实验检索 | 10 | 杜力扬 | `src/braille/tracking/mlflow.py`、`src/braille/tracking/registry.py`、`src/braille/cli.py`、`configs/tracking.yaml`、`tests/test_tracking.py` | `uv run pytest tests/test_tracking.py::test_mlflow_run_registry_alias_and_resolution -q` | `1 passed`；MLflow 作为 Recorder 实现写入参数/指标/工件；支持按数据集检索 run、注册模型版本与别名，评估/推理可按 `champion` 等别名解析；交付包内 `mlflow.db` 已含 v2/v3/v4 与 `champion` 别名 |
| X15 评估体系扩展 | 10 | 王振哲 | `src/braille/evaluate/metrics.py`、`src/braille/evaluate/compare.py`、`tests/test_metrics_calibration.py` | `uv run pytest tests/test_metrics_calibration.py -q` | `2 passed`；每类 ROC/PR、宏/加权平均、bootstrap 95% CI 进入评估 JSON；对比只接受同数据集、同快照、同划分的模型，并列参数量、权重 MB、单图耗时与推荐 |
| X16 Grad-CAM 与可信度检验 | 10 | 赵帅豪 | `src/braille/explain.py`、`reports/explain/test/resnet18/`、`tests/test_e2e.py` | `uv run pytest tests/test_e2e.py -q` | `1 passed`；`gradcam/` 102 张热力图、`gradcam_index.csv`、`analysis.md` 含遮挡检验（高激活区平均置信度下降 0.220229，随机区 0.135416，`trusted=true`） |
| X18 校准与拒识 | 10 | 李培强 | `src/braille/evaluate/calibration.py`、`src/braille/training/`、`src/braille/model_io/package.py`、`src/braille/inference.py`、`tests/test_metrics_calibration.py` | `uv run pytest tests/test_metrics_calibration.py -q` | `2 passed`；校准曲线、ECE、Brier；温度与拒识阈值在 val 上拟合写入模型包；覆盖率–准确率曲线进入评估报告，低置信度输出 `abstained=True` |
| X13 记录接口与代码版本 | 未认领 | 杜力扬 | 已有 `src/braille/tracking/{base,csv,tensorboard,memory,composite}.py` 与 Git 状态记录代码 | — | 不计分：当前测试未直接覆盖 `MemoryRecorder`，历史训练运行早于 Git 初始化，`run.yaml`/`meta.yaml` 中 Git 提交为 `unknown` | — |
| X17 错误分析 | 未认领 | 杨帆 | 已有 `reports/explain/test/resnet18/analysis.md` 的错分归类 | — | 不计分：未完成“至少一条改进并报告前后指标” | — |

扩展项申报合计：**40 / 40**（只认领 X14、X15、X16、X18；任务书扩展分上限 40）。X13、X17 的实现/分析保留在仓库中，但不计入得分，避免材料与任务书条件不符。

## 破坏实验

| 改坏了什么 | 哪条检查变红 | 提交或截图 |
|---|---|---|
| YAML 中写重复键，或配置键拼错 | 启动即报 `ConfigError`，指出“文件 › 字段: 原因” | `tests/test_config.py::test_strict_yaml_rejects_duplicate_keys`、`tests/test_config.py::test_validation_error_names_file_and_field` |
| 模型包的快照指纹或类别表与当前数据不一致 | `SnapshotMismatch` 拒绝评估，不输出指标 | `tests/test_models_and_package.py::test_package_matches_snapshot_and_reports_mismatch` |
| 模型包 `meta.yaml` 损坏或格式版本不支持 | `ModelPackageError` | `tests/test_models_and_package.py::test_corrupt_meta_is_rejected` |
| 推理输入中有坏图或声明通道数不符 | 坏图逐张写入 `error` 行；预处理拒绝错误通道数 | `tests/test_models_and_package.py::test_inference_error_rows_are_explicit`、`tests/test_models_and_package.py::test_preprocess_rejects_declared_channel_mismatch` |
| 质量门某一步失败 | `gate` 立即停止并返回非零 | `tests/test_gate.py::test_gate_stops_on_failure` |

以上破坏场景由 pytest 用例固定，可随 `uv run braille gate` 一起复现；本轮 25 个测试全部通过。

## 复用声明

| 来源 | 复用了什么 | 本组改了什么 |
|---|---|---|
| 课程任务书 / `steel-defect` 示例项目 | 只参考分层与命名约定（`data/`、`models/`、`tracking/`、配置 + 注册表、`runs/` 与模型包契约） | 独立实现盲文单元分类的数据流水线、模型、训练、评估、解释、追踪与推理；未复制代码 |
| `IlyaOvodov/AngelinaDataset`（v1.1） | 原始图像、CSV/JSON 标注与预定义 train/val/test 划分 | 只读取数据；实现 `csv_boxes` 布局、51 类类别表、快照、检查与划分 |
| PyTorch、torchvision、MLflow、pandas、scikit-learn、Pillow、PyYAML、TensorBoard 等第三方库 | 库 API 与 ImageNet 预训练 `resnet18` 权重 | 按项目配置和注册表接入，未修改第三方源码 |

## 已知未完成 / 限制

- **M9**：成员姓名、学号和分工已填入 `docs/team.md`，仓库已推送 https://github.com/bssjjs/braille ；但成员各自的独立功能分支提交、每个基础模块的 PR 评审记录和 `step-*` / `mid-review` / `final` tag 仍待补齐。这是当前唯一未完成的基础模块。
- **X13 / X17**：相关代码和错误分析已保留，但不认领为扩展项（原因见上表）；扩展分已由 X14–X16、X18 达到上限。
- **数据与产物**：`data/`、`.venv/` 不入 Git，也不放进交付压缩包；数据按 README 下载并用给出的 SHA256 命令校验，再执行 `uv run braille prepare angelina` 重建。交付压缩包额外包含 `runs/`、`reports/`、`mlflow.db`、`mlartifacts/`、`mlruns/` 和 `.git/`，方便直接查看结果与按别名推理。
- **域偏移**：test 全部来自 `uploaded` 子集，是主要误差来源；后续可补充 uploaded 训练样本或背景/光照增强后重新训练评估。
- **运行环境**：本机 GPU 实验另装了 CUDA 版 torch；重新 `uv sync` 会按 `uv.lock` 恢复默认版本，详见 README 环境节。
