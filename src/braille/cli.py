"""Unified CLI: prepare / train / evaluate / predict / compare / explain / promote."""

import argparse
import json
import logging
import sys
from pathlib import Path

from braille.common.errors import BrailleError
from braille.common.paths import display_path, project_root, resolve_path
from braille.common.yaml_io import load_yaml
from braille.data.prepare import prepare_dataset
from braille.data.snapshot import load_snapshot, snapshot_dir
from braille.evaluate.compare import compare_packages
from braille.evaluate.core import evaluate_package
from braille.explain import analyze_package
from braille.inference import collect_images, predict_paths, write_predictions
from braille.model_io.package import ModelPackage
from braille.quality import run_gate
from braille.tracking.config import load_tracking_config
from braille.tracking.registry import (
    find_run_id,
    promote_alias,
    resolve_model_ref,
)
from braille.training.runner import run_training

log = logging.getLogger("braille")


def _dump(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def _resolve_local_or_alias(
    ref: str, root: Path, tracking_cfg: dict, dataset: str | None
) -> tuple[Path, str]:
    """Return (package directory, dataset name); a local directory wins over an MLflow alias."""
    local = Path(ref)
    if not local.is_absolute():
        local = root / local
    meta_file = None
    if (local / "meta.yaml").is_file():
        meta_file = local / "meta.yaml"
    elif (local / "model_package" / "meta.yaml").is_file():
        meta_file = local / "model_package" / "meta.yaml"
    if meta_file is not None:
        meta = load_yaml(meta_file)
        return resolve_model_ref(
            local,
            tracking_cfg,
            dataset=dataset or meta["dataset"]["name"],
            cache_dir=root / "runs" / "cache",
        ), dataset or meta["dataset"]["name"]
    if not dataset:
        raise BrailleError(f"{ref!r} 是 MLflow 别名/版本，必须用 --dataset 指定数据集")
    package = resolve_model_ref(
        ref, tracking_cfg, dataset=dataset, cache_dir=root / "runs" / "cache"
    )
    return package, dataset


def cmd_prepare(args) -> int:
    root = project_root()
    out = resolve_path(args.out, root) if args.out else None
    meta = prepare_dataset(args.dataset, root=root, out_dir=out)
    _dump(
        {
            "dataset": meta["dataset"],
            "fingerprint": meta["fingerprint"],
            "counts": meta["counts"],
            "checks": meta["checks"],
            "output": display_path(
                resolve_path(out or f"data/processed/{meta['dataset']}", root), root
            ),
        }
    )
    return 0


def cmd_train(args) -> int:
    root = project_root()
    overrides = {
        key: value
        for key, value in {
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "augment": args.augment,
            "device": args.device,
            "seed": args.seed,
            "patience": args.patience,
        }.items()
        if value is not None
    }
    result = run_training(
        args.dataset,
        args.model,
        root=root,
        run_name=args.run_name,
        overrides=overrides,
        register_model=not args.no_register,
    )
    _dump(
        {
            "run_name": result["run_name"],
            "run_dir": display_path(Path(result["run_dir"]), root),
            "model_package": display_path(Path(result["model_package"]), root),
            "metrics": result["metrics"],
            "mlflow_run_id": result["mlflow_run_id"],
            "model_registry": result["model_registry"],
        }
    )
    return int(result["exit_code"])


def cmd_evaluate(args) -> int:
    root = project_root()
    tracking_cfg = load_tracking_config(root=root)
    package, dataset = _resolve_local_or_alias(args.package, root, tracking_cfg, args.dataset)
    output = (
        resolve_path(args.output, root)
        if args.output
        else (root / "reports" / "eval" / dataset / args.split / package.parent.name)
    )
    result = evaluate_package(
        package,
        snapshot_dir(dataset, root),
        args.split,
        output,
        root=root,
        device=args.device,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    metrics = result["metrics"]
    _dump(
        {
            "split": args.split,
            "output": display_path(output, root),
            "accuracy": metrics.get("accuracy"),
            "macro_f1": metrics.get("macro_f1"),
            "weighted_f1": metrics.get("weighted_f1"),
            "calibration": metrics.get("calibration"),
        }
    )
    return 0


def cmd_predict(args) -> int:
    root = project_root()
    tracking_cfg = load_tracking_config(root=root)
    package_dir, dataset = _resolve_local_or_alias(args.package, root, tracking_cfg, args.dataset)
    package = ModelPackage.load(package_dir, device=args.device)
    source = resolve_path(args.source, root)
    paths = collect_images(source)
    labels = None
    if dataset:
        snap_dir = snapshot_dir(dataset, root)
        if (snap_dir / "snapshot.yaml").is_file():
            snap = load_snapshot(snap_dir, root=root, verify_files=False)
            frame = snap.rows()
            labels = {
                str(p): name
                for p, name, label in zip(frame["path"], frame["class_name"], frame["label"])
                if int(label) >= 0
            }
    rows = predict_paths(package, paths, batch_size=args.batch_size)
    for row in rows:
        rel = display_path(Path(row["path"]), root)
        row["path"] = rel
        row["true_class"] = labels.get(rel, "") if labels else ""
    output = (
        resolve_path(args.output, root)
        if args.output
        else root / "reports" / "predict" / "predictions.csv"
    )
    write_predictions(rows, output)
    errors = [r for r in rows if r.get("error")]
    print(f"推理 {len(rows)} 张，其中 {len(errors)} 张失败；结果写入 {display_path(output, root)}")
    for row in errors:
        print(f"  {row['path']}: {row['error']}")
    return 0


def cmd_compare(args) -> int:
    root = project_root()
    tracking_cfg = load_tracking_config(root=root)
    package_dirs = [
        _resolve_local_or_alias(ref, root, tracking_cfg, args.dataset)[0] for ref in args.packages
    ]
    output = resolve_path(args.output, root) if args.output else root / "reports" / "compare"
    report = compare_packages(
        package_dirs,
        snapshot_dir(args.dataset, root),
        args.split,
        output_dir=output,
        root=root,
        device=args.device,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    print(f"对比报告写入 {display_path(output, root)}")
    _dump(report["recommendation"])
    return 0


def cmd_explain(args) -> int:
    root = project_root()
    tracking_cfg = load_tracking_config(root=root)
    package, dataset = _resolve_local_or_alias(args.package, root, tracking_cfg, args.dataset)
    output = resolve_path(args.output, root) if args.output else root / "reports" / "explain"
    report = analyze_package(
        package,
        snapshot_dir(dataset, root),
        output,
        split=args.split,
        samples_per_class=args.samples_per_class,
        occlusion_samples=args.occlusion_samples,
        device=args.device,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    _dump(
        {
            "output": display_path(output, root),
            "n_samples": report["n_samples"],
            "n_wrong": report["n_wrong"],
            "occlusion": report["occlusion"],
            "top_confusions": report["top_confusions"][:5],
            "error_categories": report["error_categories"],
        }
    )
    return 0


def cmd_promote(args) -> int:
    root = project_root()
    tracking_cfg = load_tracking_config(root=root)
    run_id = find_run_id(tracking_cfg, args.run)
    info = promote_alias(tracking_cfg, dataset=args.dataset, run_id=run_id, alias=args.alias)
    _dump(info)
    return 0


def cmd_gate(_args) -> int:
    return run_gate(project_root())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="braille", description="盲文点字单元图像分类：prepare → train → evaluate → predict"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="按配置扫描数据、检查并生成快照")
    p.add_argument("dataset")
    p.add_argument("--out", help="输出目录（默认 data/processed/<数据集>）")
    p.set_defaults(func=cmd_prepare)

    t = sub.add_parser("train", help="按模型名训练并打包模型")
    t.add_argument("dataset")
    t.add_argument("model")
    t.add_argument("--run-name")
    t.add_argument("--epochs", type=int)
    t.add_argument("--lr", type=float)
    t.add_argument("--batch-size", type=int)
    t.add_argument("--augment", choices=["none", "color_jitter"])
    t.add_argument("--device", choices=["auto", "cpu", "cuda"])
    t.add_argument("--seed", type=int)
    t.add_argument("--patience", type=int)
    t.add_argument("--no-register", action="store_true", help="不登记到 MLflow 模型注册表")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="只认模型包评估，先核对快照指纹")
    e.add_argument("package", help="模型包目录、训练运行目录，或 MLflow 别名/版本")
    e.add_argument("--dataset", help="数据集名（本地模型包可省略）")
    e.add_argument("--split", default="val", choices=["train", "val", "test"])
    e.add_argument("--output", help="输出目录（默认 reports/eval/<数据集>/<划分>/<运行名>）")
    e.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    e.add_argument("--batch-size", type=int, default=256)
    e.add_argument("--seed", type=int, default=42)
    e.set_defaults(func=cmd_evaluate)

    pr = sub.add_parser("predict", help="对单张图或文件夹推理")
    pr.add_argument("package", help="模型包目录、训练运行目录，或 MLflow 别名/版本")
    pr.add_argument("--source", required=True, help="单张图片或图片文件夹")
    pr.add_argument("--dataset", help="数据集名（本地模型包可省略；用于补充真实类别）")
    pr.add_argument("--output", help="预测 CSV 路径（默认 reports/predict/predictions.csv）")
    pr.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    pr.add_argument("--batch-size", type=int, default=64)
    pr.set_defaults(func=cmd_predict)

    c = sub.add_parser("compare", help="同一快照上对比多个模型包")
    c.add_argument("dataset")
    c.add_argument("packages", nargs="+")
    c.add_argument("--split", default="val", choices=["train", "val", "test"])
    c.add_argument("--output", default="reports/compare")
    c.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    c.add_argument("--batch-size", type=int, default=256)
    c.add_argument("--seed", type=int, default=42)
    c.set_defaults(func=cmd_compare)

    x = sub.add_parser("explain", help="Grad-CAM、遮挡检验与错误分析")
    x.add_argument("package", help="模型包目录、训练运行目录，或 MLflow 别名/版本")
    x.add_argument("--dataset", help="数据集名（本地模型包可省略）")
    x.add_argument("--split", default="val", choices=["train", "val", "test"])
    x.add_argument("--output", default="reports/explain")
    x.add_argument("--samples-per-class", type=int, default=2)
    x.add_argument("--occlusion-samples", type=int, default=16)
    x.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    x.add_argument("--batch-size", type=int, default=256)
    x.add_argument("--seed", type=int, default=42)
    x.set_defaults(func=cmd_explain)

    r = sub.add_parser("promote", help="把某个训练 run 的模型版本设为别名（如 champion）")
    r.add_argument("dataset")
    r.add_argument("run", help="MLflow run_id 或 run 名称")
    r.add_argument("--alias", default="champion")
    r.set_defaults(func=cmd_promote)

    g = sub.add_parser("gate", help="质量门：格式检查、静态检查、pytest")
    g.set_defaults(func=cmd_gate)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        return args.func(args)
    except BrailleError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
