from braille.data.checks import CHECKS, CheckContext, CheckReport, finding
from braille.data.checks.base import worst


@CHECKS.register("readable")
def check_readable(frame, params, ctx: CheckContext) -> CheckReport:
    ctx.source  # noqa: B018
    info = ctx.info.set_index("path")
    bad = info[~info["readable"]]
    findings = [
        finding(
            str(path),
            "error",
            f"图片无法读取: {row['error']}",
            "修复文件，或在数据集配置的 exclude 里登记路径和原因",
        )
        for path, row in bad.head(100).iterrows()
    ]
    extra = []
    if "channels" in frame.columns:
        pass
    level = "error" if len(bad) else "ok"
    summary = f"{len(frame)} 张图，{len(bad)} 张无法读取"
    counts = {"images": int(len(frame)), "unreadable": int(len(bad))}
    return CheckReport("readable", level, summary, counts, findings + extra)


__all__ = ["check_readable", "worst"]
