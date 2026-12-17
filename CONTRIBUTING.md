# 协作约定

## 环境与命令

- Python 3.12 + uv；`uv sync` 安装依赖（含 dev 组）。
- 质量门：`uv run braille gate`（ruff 格式检查 → ruff 静态检查 → pytest）。
- 入口：`uv run braille prepare|train|evaluate|predict|compare|explain|promote`。
- MLflow：先启动 `uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db`，或把 `configs/tracking.yaml` 的 `mlflow.enabled` 改为 `false`（本地 CSV/TensorBoard 仍会写）。

## 分层与命名

- 入口层：`src/braille/cli.py` 只解析参数、调用流程、打印 JSON，不写数据或模型逻辑。
- 流程层：`data.prepare`、`training.runner`、`evaluate.*`、`inference`、`explain`；评估和推理不得导入训练模块。
- 能力层：`data.layouts/splitters/checks`、`models`、`model_io`、`tracking`；基础层：`common`（不导入业务）。
- 新增能力用注册表装饰器登记（`@MODELS.register("name")` 等），不在业务代码里写 `if model == ...`。
- 文件用 `snake_case`，类用 `PascalCase`，配置键用 `snake_case`；面向用户的错误信息用中文并带文件/字段路径。
- 编码与换行遵循 `.editorconfig` / `.gitattributes`；不提交 `.venv`、`data/`、`runs/`、`mlruns/`、`mlartifacts/`、`playground/`、`mlflow.db`。

## 怎么加

- **模型**：在 `src/braille/models/zoo/` 新增一个文件，类继承 `torch.nn.Module` 并用 `@MODELS.register("名字")` 登记（构造函数接收 `channels/input_size/num_classes` 及自己的参数）；在 `configs/models.yaml` 加一段启用配置。调用方不改。
- **检查项**：在 `src/braille/data/checks/` 新增实现并注册，在数据集配置 `checks:` 中列出；检查只报告不删除数据。
- **数据集**：在 `configs/datasets/` 新增 YAML（根目录、布局、类别表、划分、检查、exclude），运行 `uv run braille prepare <名>`；数据放 `data/raw/`（不进 Git）。
- **布局/划分**：在对应 `layouts/` 或 `splitters/` 加实现并注册，配置里改 `layout.method` / `split.method`。

## 完成定义（DoD）

1. 功能有测试，且 `uv run braille gate` 全绿。
2. 相关配置示例、README/文档同步更新；不留下 TODO 占位。
3. 报告与数字由代码重新生成，不手改结果。
4. 分支 + PR；至少一名其他成员评审后合并；提交信息说明改了什么、怎么验证。
5. 不提交数据、模型权重或密钥；不悄悄放宽检查项。

## 分支与提交

- `main` 保持可运行；功能分支命名 `feature/<模块>`，文档分支 `docs/<主题>`。
- 每个里程碑打 `step-*` tag，提交前打 `mid-review`、`final`。
- 代码、测试、文档一并提交；单个提交只做一件事，便于评审。
