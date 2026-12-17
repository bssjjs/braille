from braille.common.errors import ConfigError
from braille.data.checks import CHECKS, CheckContext, CheckReport, finding


@CHECKS.register("balance")
def check_balance(frame, params, ctx: CheckContext) -> CheckReport:
    allowed = {"min_count", "max_min_ratio"}
    extra = set(params) - allowed
    if extra:
        raise ConfigError(f"{ctx.source} › checks.balance: 未知参数 {sorted(extra)}")
    min_count = int(params.get("min_count", 1))
    max_ratio = float(params.get("max_min_ratio", 10))
    train = frame[(frame["split"] == "train") & (frame["label"] >= 0)]
    counts = train["class_name"].value_counts()
    counts = {c: int(counts.get(c, 0)) for c in ctx.classes}
    values = list(counts.values())
    minimum = min(values) if values else 0
    maximum = max(values) if values else 0
    ratio = maximum / minimum if minimum > 0 else float("inf")
    findings = []
    below = [c for c, n in counts.items() if n < min_count]
    for c in below[:100]:
        findings.append(
            finding(
                "train",
                "warning",
                f"训练集类别 {c} 只有 {counts[c]} 个样本，低于阈值 {min_count}",
                "补充样本，或确认该类是否应该保留在类别表",
                class_name=c,
                count=counts[c],
            )
        )
    if maximum and ratio > max_ratio:
        findings.append(
            finding(
                "train",
                "warning",
                f"训练集最不平衡比 {ratio:.1f}（最多 {maximum} / 最少 {minimum}），"
                f"超过阈值 {max_ratio}",
                "使用 macro F1 评价，并考虑分层采样、类权重或数据增强",
            )
        )
    if not train.size:
        level = "error"
    elif below or ratio > max_ratio:
        level = "warning"
    else:
        level = "ok"
    counts_dict = {
        "train_known": int(len(train)),
        "min_class_count": minimum,
        "max_class_count": maximum,
        "max_min_ratio": round(ratio, 3) if ratio != float("inf") else None,
        "classes_below_min": len(below),
        "per_class": counts,
    }
    return CheckReport(
        "balance",
        level,
        f"训练集每类最少 {minimum}、最多 {maximum}，{len(below)} 个类别低于阈值 {min_count}",
        counts_dict,
        findings,
    )
