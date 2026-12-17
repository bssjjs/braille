import torch.nn as nn

from braille.models import MODELS


@MODELS.register("mlp")
class MLP(nn.Module):
    """Baseline: plain fully-connected network over the flattened cell image."""

    def __init__(
        self,
        channels: int,
        input_size: tuple[int, int],
        num_classes: int,
        hidden: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        height, width = input_size
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * height * width, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)
