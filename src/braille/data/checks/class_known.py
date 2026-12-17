from braille.data.checks import CHECKS, CheckContext, CheckReport, finding


@CHECKS.register("class_known")
def check_class_known(frame, params, ctx: CheckContext) -> CheckReport:
    unknown = frame[frame["label"] < 0]
    findings = [
        finding(
            str(row["path"]),
            "warning",
            f"未知类别 {row['class_name']}",
            "确认类别拼写或在配置的类别表里补充；不用的类别可登记到 exclude",
        )
        for _, row in unknown.head(100).iterrows()
    ]
    level = "warning" if len(unknown) else "ok"
    counts = {"rows": int(len(frame)), "unknown": int(len(unknown))}
    return CheckReport(
        "class_known",
        level,
        f"{len(frame)} 行中有 {len(unknown)} 行类别不在类别表（label=-1）",
        counts,
        findings,
    )
