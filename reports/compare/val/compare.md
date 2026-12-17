# 模型对比报告

- 数据集：`angelina`，快照指纹 `61a9083e37a684f1042fd40822b76cfaf5d63d888535e31f921486dc560200fb`
- 对比划分：`val`（各模型使用同一快照、同一划分）
- 说明：单图耗时指模型前向一次的墙钟时间，不含读盘/预处理；小模型可能受 Python 开销影响。

| 模型 | 目录 | Macro F1 | Accuracy | Weighted F1 | ECE | 参数量 | 权重 MB | 单图 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mlp | `runs/train/angelina/baseline-mlp-2/model_package` | 0.9565 | 0.9907 | 0.9904 | 0.0020 | 1,193,011 | 4.553 | 0.3150 |
| small_cnn | `runs/train/angelina/baseline-small-cnn-2/model_package` | 0.9024 | 0.9886 | 0.9872 | 0.0037 | 247,763 | 0.954 | 12.8830 |
| resnet18 | `runs/train/angelina/baseline-resnet18-2/model_package` | 0.9971 | 0.9988 | 0.9989 | 0.0005 | 11,202,675 | 42.8 | 17.6940 |

## 推荐

- **resnet18**（`runs/train/angelina/baseline-resnet18-2/model_package`）：验证集宏 F1 最高；Macro F1 0.9971。

推荐以验证集表现和代价为准，测试集报告只用于最终交付评估。
