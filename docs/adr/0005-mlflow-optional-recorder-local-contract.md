# ADR-0005 本地运行目录是事实来源，MLflow 是可插拔记录器

## 背景

课程要求用 MLflow（扩展 X13/X14），但评分和复现要求一个干净的本地仓库就能跑通，不能把结果只留在 MLflow 数据库里；训练循环也不应因为换记录工具而改动。

## 决定

- 训练循环只调用 `tracking.base.Recorder` 接口；实现有 CSV、TensorBoard、MLflow、Composite 和内存实现（测试）。
- 每次运行在 `runs/train/<数据集>/<运行名>/` 保存完整本地事实：`run.yaml`、`metrics.csv`、`best.pt`、模型包、报告；MLflow 记录参数、指标、工件、模型版本和别名，用于检索和对比。
- 开启 MLflow 时它作为 Composite 的一路，训练同时写本地和 MLflow；推理/评估既接受本地模型包目录，也接受 MLflow 别名（`--dataset` + alias），别名解析结果会缓存到 `runs/cache/`。
- **取舍**：本地目录始终是完整记录；MLflow 服务不可用时训练启动会失败并报 `TrackingError`，不会静默跳过（配置里 `mlflow.enabled: false` 可显式关闭，见 `configs/tracking.yaml`）。

## 代价

- 需要本地启动 MLflow 服务（`mlflow server`），多一个进程和端口依赖；答辩机器要先起服务。
- 同一运行同时写两份，磁盘占用增加；MLflow 上传是逐文件 POSIX 路径（为兼容 Windows 服务端），文件多时稍慢。
- 换来的是：离线可复查、可换记录器、MLflow 检索/注册表能力和本地可复现事实互不依赖。
