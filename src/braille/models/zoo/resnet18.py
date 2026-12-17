import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from braille.models import MODELS


@MODELS.register("resnet18")
class ResNet18(nn.Module):
    """ImageNet-pretrained ResNet-18 backbone with a dataset-sized head."""

    def __init__(
        self,
        channels: int,
        input_size: tuple[int, int],
        num_classes: int,
        pretrained: bool = True,
    ):
        super().__init__()
        del input_size
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = resnet18(weights=weights)
        if channels != 3:
            self.net.conv1 = nn.Conv2d(channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.net.fc = nn.Linear(self.net.fc.in_features, num_classes)

    def forward(self, x):
        return self.net(x)
