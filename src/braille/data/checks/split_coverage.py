from braille.data.checks import CHECKS, CheckContext, CheckReport, finding

SPLITS = ("train", "val", "test")


@CHECKS.register("split_coverage")
def check_split_coverage(frame, params, ctx: CheckContext) -> CheckReport:
    del params
    if "split" not in frame.columns:
        return CheckReport(
            "split_coverage",
            "error",
            "标准表缺少 split 列",
            {"splits": {}},
            [finding("", "error", "没有划分信息")],
        )
    findings = []
    split_counts = {}
    split_classes = {}
    for split in SPLITS:
        part = frame[frame["split"] == split]
        known = part[part["label"] >= 0]
        split_counts[split] = int(len(part))
        split_classes[split] = int(known["class_name"].nunique())
        if len(part) == 0:
            findings.append(
                finding(split, "error", f"{split} 划分是空的", "检查划分配置或原始划分文件")
            )
    classes_present = set(frame.loc[frame["label"] >= 0, "class_name"])
    train_classes = set(
        frame.loc[(frame["split"] == "train") & (frame["label"] >= 0), "class_name"]
    )
    missing_train = sorted(set(ctx.classes) - train_classes)
    unseen = sorted(set(ctx.classes) - classes_present)
    for c in missing_train:
        if c not in unseen:
            findings.append(
                finding(
                    "train",
                    "warning",
                    f"类别 {c} 在其他划分出现，但训练集没有样本",
                    "调整划分，或将该类从类别表移除",
                    class_name=c,
                )
            )
    for c in unseen:
        findings.append(
            finding(
                "",
                "warning",
                f"类别 {c} 在全部数据中都没有样本",
                "确认类别表是否有多余条目",
                class_name=c,
            )
        )
    level = (
        "error"
        if any(f["level"] == "error" for f in findings)
        else ("warning" if findings else "ok")
    )
    counts = {
        "rows_by_split": split_counts,
        "known_classes_by_split": split_classes,
        "classes_missing_from_train": len(missing_train),
        "classes_unseen": len(unseen),
    }
    return CheckReport(
        "split_coverage",
        level,
        "划分行数 "
        + ", ".join(f"{s}={split_counts[s]}" for s in SPLITS)
        + f"；训练集缺失 {len(missing_train)} 个已知类别",
        counts,
        findings[:100],
    )
