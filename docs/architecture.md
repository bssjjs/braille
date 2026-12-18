# 架构说明

## 分层与依赖方向

```text
入口层        braille.cli / __main__
                  │  解析参数、调用流程、输出 JSON
流程层        data.prepare        training.runner      evaluate.*        inference / explain
                  │                    │                    │                  │
能力层        data.layouts/splitters  models(zoo/config)   model_io(package, preprocessing)
              data.checks/stats       tracking(记录接口)    frame_source
                  │                    │                    │                  │
基础层        common（paths、config 校验、yaml、hashing、registry、git、errors）
```

- 入口层只解析参数和选流程，不写数据逻辑。
- 流程层中，**训练可以调用评估的指标和校准**（在验证集上监控与拟合温度/阈值）；**评估和推理不导入训练**，只通过 `model_io` 读模型包；推理不导入 `data.prepare`。
- 能力层通过注册表扩展：布局 `folder / filename / csv_boxes`，划分 `random / stratified / predefined`，检查 `readable / class_known / duplicate / balance / split_coverage`，模型 `mlp / small_cnn / resnet18`。新增时只加文件并在配置/注册表登记，调用方不改。
- 基础层不依赖业务模块，所有错误有统一 `BrailleError` 子类，CLI 统一打印 `错误: ...` 并返回非零退出码。

## 数据流与产物契约

### 1. 原始数据 → 标准表（`prepare`）

`configs/datasets/angelina.yaml` 指定根目录、布局、类别表、划分和检查项。`braille prepare angelina` 输出到 `data/processed/angelina/`：

| 文件 | 写入方 | 内容 |
|---|---|---|
| `index.csv` | `data.prepare` | 标准表：`path,class_name,label,split,content_hash`（预定义划分另带 `source_split`）；`label=-1` 表示类别表外的稀有类 |
| `snapshot.yaml` | `data.prepare` | `format_version`、数据集名、来源、布局/划分方式、配置指纹、整表指纹、类别表、通道、统计量、行数/划分计数、检查摘要 |
| `checks.yaml` | `data.prepare` | 每个检查项的名称、级别（error/warning）和摘要 |
| `dropped.csv` | `data.prepare` | 按 `exclude` 清单剔除的行及原因；没有剔除时不生成 |
| `images/…` | 布局实现 | `csv_boxes` 裁出的单元图；`folder`/`filename` 引用原图 |
| `checks/`、图像信息 | `data.prepare` | 检查报告所需明细 |

**契约**：读取快照的模块先 `load_snapshot(verify_files=True)` 核对整表指纹（以及可选的逐文件哈希）；训练、评估、对比、解释都要求模型包的 `dataset.snapshot_fingerprint` 与当前快照一致，否则拒绝。

### 2. 配置 → 训练运行（`train`）

- `configs/models.yaml`：启用开关、输入规格（`input_size`、`channels`、`normalization`）、结构参数、推荐超参；`configs/train.yaml`：公共训练设置；`configs/tracking.yaml`：记录器和 MLflow。
- 训练写入 `runs/train/<数据集>/<运行名>/`：`run.yaml`（生效配置及指纹、Git commit/dirty、快照指纹、参数、指标、校准、状态、模型注册信息）、`run.log`、`metrics.csv`、`calibration.yaml`、`best.pt`、`reports/val/`（评估报告、曲线 JSON、混淆矩阵、预测 CSV）、`tensorboard/`。
- 每次运行独立目录、不覆盖旧运行；同一 `--run-name` 重复运行会自动加数字后缀。

### 3. 模型包（唯一推理入口）

`runs/train/<数据集>/<运行名>/model_package/` 含 `model.pt` 和 `meta.yaml`：

- `format_version: 1`
- `model.name` + `model.config`（重建网络结构）
- `preprocess`：`input_size`、`channels`、`mean`、`std`、`normalization`、`resize`、`layout`（训练/评估/推理共用同一个预处理函数，由模型声明 × 训练集统计算出）
- `classes`：模型输出下标到类别名的映射
- `dataset.name` + `dataset.snapshot_fingerprint`
- `training`：训练配置与结果摘要
- `calibration`：温度、拒识阈值、验证集覆盖率/选择性准确率等

加载时核对格式版本、必填字段和权重；评估/对比/解释先核对数据集名、快照指纹、类别表；推理用 `predictions.csv` 记录 `path, predicted_class, class_index, confidence, abstained, true_class, error`，坏图逐张记 `error` 而不是中断整批。

### 4. 评估、对比、解释

- `evaluate`：只认模型包；输出到 `reports/eval/<数据集>/<划分>/<运行名>/`（JSON/Markdown、混淆矩阵 PNG、预测 CSV、每类指标、ROC/PR/校准/覆盖率曲线、bootstrap CI）。默认 `--split val`，最终交付明确使用 `test`。
- `compare`：同一数据集、同一快照、同一划分的模型包才允许比较；输出 `reports/compare/compare.json|md`，含参数量、权重/包大小、单图推理耗时和推荐理由。
- `explain`：输出 `reports/explain/analysis.json|md`、`gradcam/`（每类正确/错误样本热力图）、`gradcam_index.csv`、`errors.csv`（错分归类）。
- `tracking`：训练循环只调用 `Recorder` 接口；实现有 CSV、TensorBoard、MLflow、Composite（多路复用）、Memory（测试）。MLflow 记录参数、指标、工件和模型版本别名，供检索和按别名加载。

## 扩展项对应实现

| 扩展 | 实现位置 | 产物/入口 |
|---|---|---|
| X13 记录接口与代码版本（未认领） | `tracking/base.py`、`csv.py`、`tensorboard.py`、`memory.py`、`common/git.py`、`runner.py` | 运行目录记录 Git commit/dirty/配置指纹/快照指纹；dirty 按配置 warn/refuse |
| X14 MLflow | `tracking/mlflow.py`、`tracking/registry.py`、`cli.py` | MLflow experiment、参数/指标/工件、模型注册表与 alias；`evaluate/predict/explain` 支持别名 |
| X15 评估体系扩展 | `evaluate/metrics.py`、`compare.py` | 每类 ROC/AP、宏/加权平均、bootstrap CI；同快照自动对比与推荐 |
| X16 Grad-CAM 与可信度 | `explain.py` | 自动定位最后卷积层、热力图还原原图；遮挡高亮区 vs 随机区检验 |
| X17 错误分析（未认领） | `explain.py` | 混淆类别对、低质量、疑似标错、背景捷径分类；未完成改进项，不报告改进前后指标 |
| X18 校准与拒识 | `evaluate/calibration.py`、`model_io/package.py`、`inference.py` | 校准曲线、ECE、Brier、温度缩放、验证集代价最优拒识阈值；覆盖率-准确率曲线 |

## 边界说明

训练流程调用 `evaluate.metrics` 和 `evaluate.calibration` 做验证监控和温度/阈值拟合，这是有意设计（见 ADR-0002）；`evaluate` 与 `inference` 不反向依赖训练代码，模型包是它们之间唯一契约。
