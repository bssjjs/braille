from braille.data.checks import CHECKS, CheckContext, CheckReport, finding


@CHECKS.register("duplicate")
def check_duplicate(frame, params, ctx: CheckContext) -> CheckReport:
    merged = frame[["path", "class_name", "label"]].merge(
        ctx.info[["path", "content_hash"]], on="path", how="left"
    )
    merged = merged[merged["content_hash"].notna() & (merged["content_hash"] != "")]
    findings = []
    duplicate_groups = conflict_groups = duplicate_rows = 0
    for content_hash, group in merged.groupby("content_hash", sort=True):
        if len(group) < 2:
            continue
        duplicate_groups += 1
        duplicate_rows += len(group) - 1
        classes = sorted(set(group["class_name"].astype(str)))
        if len(classes) > 1:
            conflict_groups += 1
            findings.append(
                finding(
                    str(group.iloc[0]["path"]),
                    "error",
                    f"相同内容哈希 {content_hash[:12]}… 出现在不同类别: {classes}",
                    "核对是否为标错或重复样本，确认后在 exclude 里登记",
                    duplicate_paths=group["path"].tolist()[:20],
                )
            )
        else:
            findings.append(
                finding(
                    str(group.iloc[0]["path"]),
                    "warning",
                    f"发现 {len(group)} 张内容相同的图片，类别 {classes[0]}",
                    "确认是否为重复样本",
                    duplicate_paths=group["path"].tolist()[:20],
                )
            )
    level = "error" if conflict_groups else ("warning" if duplicate_groups else "ok")
    counts = {
        "rows": int(len(frame)),
        "duplicate_groups": duplicate_groups,
        "duplicate_extra_rows": duplicate_rows,
        "label_conflict_groups": conflict_groups,
    }
    findings = findings[:100]
    return CheckReport(
        "duplicate",
        level,
        f"{duplicate_groups} 组重复内容，其中 {conflict_groups} 组类别冲突",
        counts,
        findings,
    )
