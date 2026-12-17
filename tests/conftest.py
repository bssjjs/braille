"""Shared fixtures: a tiny self-contained dataset + configs under tmp_path."""

import uuid
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from braille.common.paths import project_root
from braille.common.yaml_io import dump_yaml


@pytest.fixture(autouse=True)
def _clear_project_root_cache():
    project_root.cache_clear()
    yield
    project_root.cache_clear()


def _make_image(path, class_index, index):
    image = Image.new("RGB", (16, 16), (0, 0, 0))
    draw = ImageDraw.Draw(image)
    if class_index in (0, 2):
        draw.ellipse((3, 5, 7, 9), fill=(255, 255, 255))
    if class_index in (1, 2):
        draw.ellipse((9, 5, 13, 9), fill=(255, 255, 255))
    # One unique noise pixel keeps every file distinct.
    image.putpixel((index % 16, (index * 3 + class_index) % 16), (128, 128, 128))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


@pytest.fixture
def workspace_factory(tmp_path):
    def _make(
        *,
        classes=("dots_1", "dots_2", "dots_12"),
        n_per_class=8,
        balance_min_count=2,
        balance_max_min_ratio=10,
        exclude=None,
        models=("small_cnn", "mlp"),
        mlflow=False,
        tensorboard=False,
    ):
        root = tmp_path / f"ws_{uuid.uuid4().hex[:8]}"
        classes = list(classes)
        raw_root = root / "data" / "raw" / "tiny"
        images = []
        for class_index, class_name in enumerate(classes):
            for index in range(n_per_class):
                path = raw_root / class_name / f"{class_name}_{index}.png"
                _make_image(path, class_index, index)
                images.append(path)

        dataset_cfg = {
            "name": "tiny",
            "root": "data/raw/tiny",
            "layout": {"method": "folder"},
            "classes": classes,
            "channels": 3,
            "split": {
                "method": "stratified",
                "ratios": {"train": 0.5, "val": 0.25, "test": 0.25},
                "seed": 42,
            },
            "stats": {"size": [16, 16]},
            "checks": [
                {"name": "readable"},
                {"name": "class_known"},
                {"name": "duplicate"},
                {
                    "name": "balance",
                    "params": {
                        "min_count": balance_min_count,
                        "max_min_ratio": balance_max_min_ratio,
                    },
                },
                {"name": "split_coverage"},
            ],
            "exclude": dict(exclude or {}),
        }
        dump_yaml(root / "configs" / "datasets" / "tiny.yaml", dataset_cfg)

        model_entries = {}
        specs = {
            "mlp": {"hidden": 8, "dropout": 0.0},
            "small_cnn": {"width": 4},
            "resnet18": {"pretrained": False},
        }
        for name, params in specs.items():
            model_entries[name] = {
                "enabled": name in models,
                "input_size": [16, 16],
                "channels": 3,
                "normalization": "dataset",
                "params": params,
                "train": {"lr": 0.01, "batch_size": 8, "epochs": 1},
            }
        dump_yaml(root / "configs" / "models.yaml", {"models": model_entries})

        tracking_uri = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
        tracking_cfg = {
            "mlflow": {
                "enabled": mlflow,
                "tracking_uri": tracking_uri,
                "experiment": "tests",
                "model_name_prefix": "braille-",
                "alias": "challenger",
            },
            "tensorboard": tensorboard,
            "csv": True,
            "git_dirty": "warn",
        }
        dump_yaml(root / "configs" / "tracking.yaml", tracking_cfg)

        train_cfg = {
            "seed": 42,
            "num_workers": 0,
            "device": "cpu",
            "optimizer": "adamw",
            "weight_decay": 0.0,
            "scheduler": "cosine",
            "label_smoothing": 0.0,
            "augment": "none",
            "early_stopping": {
                "monitor": "val_macro_f1",
                "mode": "max",
                "patience": 1,
                "min_delta": 0.0,
            },
            "calibration": {"error_cost": 5, "referral_cost": 1},
        }
        dump_yaml(root / "configs" / "train.yaml", train_cfg)

        return SimpleNamespace(
            root=root,
            classes=classes,
            dataset="tiny",
            images=images,
            image_paths=images,
            snapshot_dir=root / "data" / "processed" / "tiny",
        )

    return _make


@pytest.fixture
def workspace(workspace_factory):
    return workspace_factory()
