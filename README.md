# Braille —— 盲文点字单元图像分类

课程工程化项目：对 AngelinaDataset 的 51 类盲文点字单元图做分类，从数据校验、配置、训练、建模、评估到推理和 MLflow 实验管理走通一条可复现流水线。低置信度样本输出"交人工"，不硬猜。

- 数据集：`IlyaOvodov/AngelinaDataset`（Ovodov et al., ICCV 2021），334 张整页图、85,263 个单元、51 个已知点型；另有 176 个稀有类单元标为 `label=-1` 不参与训练，但保留在统计和快照里。
- 主指标：**Macro F1**（类别不均衡，最大/最小约 149 倍）；同时报告 Accuracy、Weighted F1、ECE/Brier、覆盖率与选择性准确率。
- 细节与取舍：[docs/design.md](docs/design.md)、[docs/architecture.md](docs/architecture.md)、[docs/adr/](docs/adr/)；分工与提交要求见 [docs/team.md](docs/team.md)、[CONTRIBUTING.md](CONTRIBUTING.md)。

## 结果速览

三个模型在同一数据快照 `61a9083e37a684f1042fd40822b76cfaf5d63d888535e31f921486dc560200fb` 上训练/评估；训练与模型选择只看 val，test 只用于最终报告。

| 模型 | 参数量 | 权重 MB | val Acc | val Macro F1 | test Acc | test Macro F1 | test ECE | 单图 ms (测试机 GPU) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 1,193,011 | 4.553 | 0.9907 | 0.9565 | 0.4679 | 0.3347 | 0.1760 | 0.161 |
| small_cnn | 247,763 | 0.954 | 0.9886 | 0.9024 | 0.4816 | 0.3436 | 0.3132 | 0.814 |
| **resnet18（ImageNet 预训练）** | 11,202,675 | 42.8 | **0.9988** | **0.9971** | **0.8008** | **0.7624** | 0.1240 | 4.376 |

**重要发现：test 全部来自 `uploaded` 子集，而 train/val 来自 books + handwritten，存在明显域偏移。** train/val 上接近 99% 的模型换到 test 后 MLP/small_cnn 掉到约 47%/48%，预训练 resnet18 仍有约 80% 准确率（Macro F1 0.7624）。模型选择仍只看 val，推荐 **resnet18**；test 是最终如实报告，不参与调参。

校准与拒识（温度、阈值在 val 上拟合后写入模型包；错分代价 5、复核代价 1）：

| 模型 | val ECE | val 阈值 | val 覆盖率 | val 选择性准确率 | test 覆盖率 | test 选择性准确率 |
|---|---:|---:|---:|---:|---:|---:|
| MLP | 0.00197 | 0.7187 | 0.9903 | 0.9953 | 0.4301 | 0.6653 |
| small_cnn | 0.00365 | 0.7715 | 0.9792 | 0.9972 | 0.6223 | 0.6068 |
| resnet18 | 0.00051 | 0.9387 | 0.9982 | 0.9993 | 0.7665 | 0.9020 |

完整报告（混淆矩阵、每类指标、ROC/PR、bootstrap 95% CI、错分样例、Grad-CAM 与遮挡检验）：

- 评估：`reports/eval/{val,test}/{mlp,small_cnn,resnet18}/`
- 对比：`reports/compare/{val,test}/compare.{md,json}`
- 可解释性与错误分析（resnet18，test）：`reports/explain/test/resnet18/analysis.md`（102 张 Grad-CAM、遮挡高激活区平均置信度下降 0.2202，随机区 0.1354）
- 推理样例：`reports/predict/sample.csv`

## 环境

- Python 3.12，依赖用 uv 管理；支持 Windows PowerShell 7 / macOS / Linux。
- 标准安装：`uv sync`（锁文件 `uv.lock` 提交）。
- 本机运行环境：Windows + RTX 4060；`uv sync` 在 Windows 默认装 CPU 版 torch，本次实验另装了 CUDA 版：

```powershell
uv pip install --python .venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu132 "torch==2.14.0+cu132" "torchvision==0.29.1+cu132"
```

不装 CUDA 也能跑通（`--device cpu`），只是训练慢。注意 `uv run` 默认会按 `uv.lock` 重新同步环境，把 CUDA 版 torch 换回 CPU 版；装好后请用 `.venv\Scripts\python.exe -m braille ...` 或 `uv run --no-sync braille ...` 运行 GPU 训练。本次实验的 GPU 训练即用前者完成。`resnet18` 的 ImageNet 预训练权重首次会下载到 torch 缓存；若本机缓存目录不可写，可先手动下载 `resnet18-f37072fd.pth` 到 `runs/torch_cache/hub/checkpoints/` 并设置 `TORCH_HOME` 指向 `runs/torch_cache`（加载/推理模型包不再下载权重，权重在 `model.pt` 里）。

- 数据获取（原始数据不进 Git）：从 [`IlyaOvodov/AngelinaDataset`](https://github.com/IlyaOvodov/AngelinaDataset) 下载仓库 ZIP 并解压到 `data/raw/angelina/`；或克隆后删除其中的 `.git/`：

```powershell
git clone https://github.com/IlyaOvodov/AngelinaDataset.git data/raw/angelina
Remove-Item -Recurse -Force data/raw/angelina/.git
```

  目录应包含 `README.md`、`.gitignore`、`books/`、`handwritten/`、`not_braille/`、`uploaded/`、`pics/`、`src/`，共 1,018 个文件。校验整体 SHA256（按相对路径的 POSIX 字符串排序，每行 `<sha256>  <相对路径>`，UTF-8 + LF）：

```powershell
uv run python -c "import hashlib,pathlib; r=pathlib.Path('data/raw/angelina'); f=sorted(p.relative_to(r).as_posix() for p in r.rglob('*') if p.is_file()); print(hashlib.sha256(('\n'.join(hashlib.sha256((r/p).read_bytes()).hexdigest()+'  '+p for p in f)+'\n').encode()).hexdigest())"
```

  预期输出：`2568b47d22b507a22cea265cdd97be46dba818dc9bcc89006dc2e5107eb14779`。说明见 [docs/design.md](docs/design.md)。

## 快速开始

```powershell
uv sync
# 数据未放在 data/raw/angelina/ 时，先按上方「环境」节下载并校验
uv run braille prepare angelina  # 预期 data/processed/angelina/snapshot.yaml 中 85,263 行、指纹 61a9083e37a684f1042fd40822b76cfaf5d63d888535e31f921486dc560200fb
uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db  # 另开终端；不想用可把 configs/tracking.yaml 的 mlflow.enabled 改为 false

uv run braille train angelina mlp --run-name my-mlp --device auto
uv run braille train angelina small_cnn --run-name my-small-cnn --device auto
uv run braille train angelina resnet18 --run-name my-resnet18 --device auto

uv run braille evaluate runs/train/angelina/my-resnet18/model_package --split val --output reports/eval/val/my_resnet18
uv run braille evaluate runs/train/angelina/my-resnet18/model_package --split test --output reports/eval/test/my_resnet18
uv run braille compare angelina runs/train/angelina/my-mlp/model_package runs/train/angelina/my-small-cnn/model_package runs/train/angelina/my-resnet18/model_package --split test --output reports/compare/test
uv run braille explain runs/train/angelina/my-resnet18/model_package --split test --output reports/explain/test/my_resnet18
uv run braille predict runs/train/angelina/my-resnet18/model_package --source data/processed/angelina/images/test/uploaded/test2/0c62b07dc3ff44e4982cbb573f3b6d95.labeled/00000.png --output reports/predict/sample.csv --device auto
```

命令帮助：`uv run braille --help`（`prepare / train / evaluate / compare / explain / predict / promote / gate`）。配置在 `configs/`：`datasets/angelina.yaml`、`models.yaml`、`train.yaml`、`tracking.yaml`；改配置后若快照指纹变化，训练入口会拒绝旧包，需要重新 `prepare`。

质量门（本次交付已全部通过）：

```powershell
uv run braille gate   # ruff format --check → ruff check → pytest（25 passed）
```

## MLflow

- 启动：`uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db`，UI 为 http://127.0.0.1:5000。
- 训练每次运行记录参数、指标、工件、本地完整模型包，并登记模型 `braille-angelina` 新版本；配置别名默认 `challenger`。
- 本次训练：MLP run `1896a661a6674fd98bcc7b8e76feac19`（v2）、small_cnn `e5a38a4ab13146e5a4aa95de25524ddb`（v3）、resnet18 `d63954cd88b948a8b89c06435055c31d`（v4，val Macro F1 最高）。
- 推荐模型已提升为 `champion`：

```powershell
uv run braille promote angelina d63954cd88b948a8b89c06435055c31d --alias champion
uv run braille predict champion --dataset angelina --source <图片或目录> --device auto   # 直接按别名解析并推理
```

- `runs/train/<数据集>/<运行名>/` 始终保存完整本地事实（`run.yaml`、`metrics.csv`、`best.pt`、`model_package/`、报告），不依赖 MLflow 数据库；MLflow 关闭时仍写本地 CSV/TensorBoard。

## 项目结构

```text
configs/                   数据集、模型、训练、追踪配置
docs/                      设计说明、架构分层、5 篇 ADR、团队分工、自评
src/braille/
  cli.py                   命令入口（只做参数解析与调度）
  common/                  errors / registry / 配置校验 / YAML 严格加载 / 路径
  data/                    layouts（folder/filename/csv_boxes）、splitters、checks、prepare、统计
  models/                  Registry + zoo/（mlp、small_cnn、resnet18）
  model_io/                模型包读写、预处理
  training/                训练循环、早停、校准拟合、模型包写出
  evaluate/                指标、校准、评估、对比
  tracking/                Recorder 接口、CSV/TensorBoard/MLflow/Composite/Memory、注册表
  inference.py             预测与拒识输出
  explain.py               Grad-CAM、遮挡检验、错误分析
  quality.py               质量门
tests/                     pytest（含合成小数据集端到端测试）
reports/                   本次交付的评估/对比/解释/推理样例
```

## 口径与已知限制

- 划分沿用原数据集（同页单元不跨集合）：train 57,551 / val 14,699 / test 13,013；test 全为 uploaded，因此域偏移是本次最大限制，也是后续应做的改进方向（背景/光照增强或补充 uploaded 训练样本）。
- 模型包强制核对快照指纹、数据集名和类别表；评估、对比、推理都只读模型包，不依赖训练入口。
- `dots_*` 只表示点型位置，尚未映射到盲文字符；不做整页检测、转写、在线服务。
- 数据与模型权重不进 Git（`.gitignore` 已排除 `data/`、`runs/`、`mlruns/`、`mlartifacts/` 等）。
- 复用声明：没有复制老师项目代码；沿用其分层与命名约定（`data/`、`models/`、`tracking/`、配置 + 注册表、`runs/` 与模型包结构）；第三方库见 `pyproject.toml`（PyTorch、torchvision、MLflow、pandas、scikit-learn 等）。老师提供的任务书口径已落实为模块 M1–M9 与扩展 X14–X16、X18，证据清单见 [docs/self-assessment.md](docs/self-assessment.md)。X13 第一档代码已保留但未认领（`MemoryRecorder` 没有直接测试，历史训练 run 的 Git 提交为 `unknown`）；X17 只做了错误分析，未完成“改进 + 前后指标”，也不认领。
- 组内分工表已填入成员姓名、学号与模块分工（见 [docs/team.md](docs/team.md)）；仓库已推送 https://github.com/bssjjs/braille ，当前 `main` 与远程同步；成员各自的独立功能提交、PR 评审和里程碑 tag 仍待补齐。
