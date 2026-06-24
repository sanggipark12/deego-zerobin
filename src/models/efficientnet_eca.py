"""EfficientNet + ECA(Efficient Channel Attention) 분류기.
deego-ai-v3 custom_model.py 의 ECALayer / CustomEfficientNetWithECA 계승."""
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import (EfficientNet_B0_Weights, EfficientNet_B1_Weights,
                                EfficientNet_B2_Weights)

_BACKBONES = {
    "b0": (models.efficientnet_b0, EfficientNet_B0_Weights.IMAGENET1K_V1),
    "b1": (models.efficientnet_b1, EfficientNet_B1_Weights.IMAGENET1K_V1),
    "b2": (models.efficientnet_b2, EfficientNet_B2_Weights.IMAGENET1K_V1),
}


class ECALayer(nn.Module):
    """Efficient Channel Attention: 채널 평균 풀링 후 1D conv 로 채널 간 상호작용."""

    def __init__(self, channel, k_size=3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size,
                              padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, 1, c)   # [B, 1, C]
        y = self.conv(y)
        y = self.sigmoid(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class CustomEfficientNetWithECA(nn.Module):
    def __init__(self, base="b0", num_classes=5, ratio=0.4, k_size=3, pretrained=True):
        super().__init__()
        if base not in _BACKBONES:
            raise ValueError(f"지원하지 않는 backbone: {base} (b0/b1/b2)")
        ctor, weights = _BACKBONES[base]
        backbone = ctor(weights=weights if pretrained else None)

        self.features = backbone.features
        out_channels = backbone.classifier[1].in_features

        self.eca = ECALayer(out_channels, k_size=k_size)
        self.pooling = nn.AdaptiveAvgPool2d((1, 1))

        hidden_size = int(out_channels * ratio)
        self.classifier = nn.Sequential(
            nn.Linear(out_channels, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.eca(x)
        x = self.pooling(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def build_model(base="b0", num_classes=5, ratio=0.4, k_size=3, pretrained=True):
    return CustomEfficientNetWithECA(
        base=base, num_classes=num_classes, ratio=ratio,
        k_size=k_size, pretrained=pretrained,
    )
