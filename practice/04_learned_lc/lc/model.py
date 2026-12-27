"""BEV place-recognition model: ResNet18 -> GeM -> FC -> L2 normalize."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class GeM(nn.Module):
    """Generalized mean pooling over H, W: (mean x^p)^(1/p), learnable p.

    p = 1 is average pooling, p -> inf is max pooling. Position-agnostic, so a
    structure shifted by a cell gives (almost) the same pooled value.
    """

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(p)))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (B, C, H, W) -> (B, C)
        # x^p overflows fp16 under AMP; even fp32 overflows for large x and p
        # (9^50 > 3.4e38), so watch p in TensorBoard if it ever drifts far above ~10.
        x = x.float()
        return x.clamp(min=self.eps).pow(self.p).mean(dim=(-2, -1)).pow(1.0 / self.p)


class PlaceNet(nn.Module):
    def __init__(self, in_channels: int = 3, dim: int = 256, pretrained: bool = True, gem_p: float = 3.0):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=weights)
        # BEV channels (height, density, intensity) are not R, G, B: give every
        # input channel the same filter, the mean of the RGB filters. Summed over
        # 3 identical inputs this reproduces the response to a gray image.
        w = r.conv1.weight.data.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1)
        r.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        r.conv1.weight.data.copy_(w)
        self.backbone = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool,
                                      r.layer1, r.layer2, r.layer3, r.layer4)  # drop avgpool, fc
        self.pool = GeM(gem_p)
        self.fc = nn.Linear(512, dim)

    def forward(self, bev: torch.Tensor) -> torch.Tensor:  # (B, 3, 200, 200) -> (B, dim), unit length
        f = self.backbone(bev)           # (B, 512, 7, 7)
        return F.normalize(self.fc(self.pool(f)), dim=1)

    def param_groups(self, lr_backbone: float, lr_head: float) -> list[dict]:
        """Small lr for pretrained layers, larger for the new head (GeM p, FC)."""
        return [
            {"params": self.backbone.parameters(), "lr": lr_backbone},
            {"params": list(self.pool.parameters()) + list(self.fc.parameters()), "lr": lr_head},
        ]
