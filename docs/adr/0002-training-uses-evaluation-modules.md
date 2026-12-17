# ADR-0002 训练可调用评估指标与校准，评估/推理不反向依赖训练

## 背景

训练每个 epoch 要算验证集 Macro F1 做早停；训练结束后要在验证集上拟合温度缩放和拒识阈值，并生成验证报告。这三件事和独立 `evaluate` 命令必须用同一套指标与校准实现，否则报告数字和早停依据会不一致。课程任务书强调评估与推理不要依赖训练。

## 决定

- 依赖方向：`training` → `evaluate.metrics` / `evaluate.calibration` / `evaluate.core`；`evaluate` 和 `inference` 不导入 `training`。
- 训练结束后写入模型包和运行目录；独立 `evaluate`、`predict`、`compare`、`explain` 只从快照和模型包读取，不知道训练入口的存在。
- 验证集指标由 `evaluate.metrics` 计算，校准参数只拟合一次并写进 `model_package/meta.yaml`，推理直接复用包里的温度/阈值。

## 代价

- 改动 `evaluate.metrics` 的函数签名或返回字段会同时影响训练早停、验证报告和独立评估，需要一起跑测试。
- `training` 同时认识 `evaluate` 和 `model_io`，模块依赖图不是严格的分层有向无环（存在流程层之间的横向依赖）；换来的是指标与校准只有一份实现。

## 排除的选项

把指标/校准下沉到独立的 `metrics` 包、让训练与评估各自实现。前者会增加一个没有业务归属的包并迫使现有三个模块同时改动（对课程项目是过度设计）；后者会带来两套数字，是更坏的结果。
