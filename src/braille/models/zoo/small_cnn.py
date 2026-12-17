import torch.nn as nn

from braille.models import MODELS


@MODELS.register("small_cnn")
class SmallCNN(nn.Module):
    """Small from-scratch CNN: three conv blocks and global average pooling."""

    def __init__(
        self, channels: int, input_size: tuple[int, int], num_classes: int, width: int = 32
    ):
        super().__init__()
        del input_size
        w = int(width)
        self.features = nn.Sequential(
            nn.Conv2d(channels, w, 3, padding=1, bias=False),
            nn.BatchNorm2d(w),
            nn.ReLU(inplace=True),
            nn.Conv2d(w, w * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(w * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(w * 2, w * 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(w * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(w * 4, w * 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(w * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(w * 4, num_classes)

    def forward(self, x):
        x = self.features(x)
        return self.head(x.flatten(1))
