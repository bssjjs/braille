"""Torch datasets/loaders; image reading and tensor conversion are shared with inference."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from braille.common.errors import DataError
from braille.model_io.preprocessing import open_image, to_tensor


class CellDataset(Dataset):
    def __init__(self, frame, root: Path, spec: dict, augment: str = "none"):
        self.paths = [root / p if not Path(p).is_absolute() else Path(p) for p in frame["path"]]
        self.labels = frame["label"].to_numpy(dtype="int64")
        self.channels = int(spec["channels"])
        self.spec = spec
        self.transform = None
        if augment == "color_jitter":
            from torchvision import transforms

            self.transform = transforms.ColorJitter(
                brightness=0.3, contrast=0.3, saturation=0.0, hue=0.0
            )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        image = open_image(self.paths[index], self.channels, strict_channels=True)
        if self.transform is not None:
            image = self.transform(image)
        return to_tensor(image, self.spec), int(self.labels[index])


def make_loader(
    frame,
    root: Path,
    spec: dict,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    augment: str,
    seed: int,
) -> DataLoader:
    dataset = CellDataset(frame, root, spec, augment=augment)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator if shuffle else None,
        persistent_workers=False,
    )


def train_val_frames(snapshot) -> tuple:
    train = snapshot.rows(split="train", known_only=True)
    val = snapshot.rows(split="val", known_only=True)
    if train.empty or val.empty:
        raise DataError("训练或验证划分为空（只统计已知类别样本）")
    return train, val
