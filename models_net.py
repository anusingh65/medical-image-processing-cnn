import torch
import torch.nn as nn
from torchvision import models


def build_resnet2d(num_classes: int, n_channels: int, multi_label: bool = False) -> nn.Module:
    m = models.resnet18(weights=None)
    m.conv1 = nn.Conv2d(
        n_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
    )
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


class Small3DCNN(nn.Module):
    """Lightweight 3D CNN for 28^3 MedMNIST volumes."""

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),
        )
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.flatten(1)
        return self.fc(x)
