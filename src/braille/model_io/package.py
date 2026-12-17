"""Model package: weights + everything needed to reproduce inference."""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from braille.common.errors import ModelPackageError
from braille.common.paths import project_root
from braille.common.yaml_io import dump_yaml, load_yaml
from braille.models import build_model

FORMAT_VERSION = 1


def default_device(choice: str = "auto") -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice.startswith("cuda") and not torch.cuda.is_available():
        raise ModelPackageError("请求了 CUDA，但当前环境没有可用 GPU")
    return torch.device(choice)


def write_model_package(
    directory: Path,
    *,
    model: torch.nn.Module,
    model_name: str,
    model_config: dict,
    preprocess: dict,
    classes: list[str],
    dataset_name: str,
    snapshot_fingerprint: str,
    training: dict,
    calibration: dict | None = None,
) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(state, directory / "model.pt")
    meta = {
        "format_version": FORMAT_VERSION,
        "model": {"name": model_name, "config": model_config},
        "preprocess": preprocess,
        "classes": list(classes),
        "dataset": {"name": dataset_name, "snapshot_fingerprint": snapshot_fingerprint},
        "training": training,
        "calibration": calibration or {"temperature": 1.0, "reject_threshold": None},
    }
    dump_yaml(directory / "meta.yaml", meta)
    return directory


@dataclass
class ModelPackage:
    directory: Path
    meta: dict
    model: torch.nn.Module
    device: torch.device

    @property
    def classes(self) -> list[str]:
        return list(self.meta["classes"])

    @property
    def preprocess(self) -> dict:
        return dict(self.meta["preprocess"])

    @property
    def temperature(self) -> float:
        return float((self.meta.get("calibration") or {}).get("temperature") or 1.0)

    @property
    def reject_threshold(self) -> float | None:
        value = (self.meta.get("calibration") or {}).get("reject_threshold")
        return None if value is None else float(value)

    @property
    def dataset_name(self) -> str:
        return self.meta["dataset"]["name"]

    @property
    def snapshot_fingerprint(self) -> str:
        return self.meta["dataset"]["snapshot_fingerprint"]

    @classmethod
    def load(cls, directory: str | Path, device: str = "cpu") -> "ModelPackage":
        directory = Path(directory)
        if not (directory / "meta.yaml").is_file() or not (directory / "model.pt").is_file():
            raise ModelPackageError(f"{directory}: 不是模型包（需要 meta.yaml 和 model.pt）")
        meta = load_yaml(directory / "meta.yaml")
        if not isinstance(meta, dict):
            raise ModelPackageError(f"{directory / 'meta.yaml'}: 内容需要映射")
        version = meta.get("format_version")
        if version != FORMAT_VERSION:
            raise ModelPackageError(
                f"{directory / 'meta.yaml'}: 不支持的模型包格式版本 {version!r}"
                f"（当前支持 {FORMAT_VERSION}）"
            )
        required = {"model", "preprocess", "classes", "dataset", "training"}
        missing = sorted(required - set(meta))
        if missing:
            raise ModelPackageError(f"{directory / 'meta.yaml'}: 缺少字段 {missing}")
        try:
            # 权重来自 model.pt，加载时不再下载预训练权重
            model_config = dict(meta["model"]["config"])
            params = dict(model_config.get("params") or {})
            if "pretrained" in params:
                params["pretrained"] = False
                model_config["params"] = params
            model = build_model(meta["model"]["name"], model_config)
            state = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
        except ModelPackageError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ModelPackageError(f"{directory}: 构建或加载模型失败: {exc}") from exc
        dev = default_device(device)
        model.to(dev)
        model.eval()
        return cls(directory=directory, meta=meta, model=model, device=dev)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            return self.model(x.to(self.device))

    def probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        return F.softmax(logits / self.temperature, dim=1)

    def decide(self, probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        confidence, top = probs.max(dim=1)
        threshold = self.reject_threshold
        if threshold is None:
            abstain = torch.zeros_like(confidence, dtype=torch.bool)
        else:
            abstain = confidence < threshold
        return top, confidence, abstain

    def display_path(self, root: Path | None = None) -> str:
        root = root or project_root()
        try:
            return self.directory.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            return self.directory.as_posix()
