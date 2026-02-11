"""
MobileNetV3-Small encoder for depth estimation.

Extracts multi-scale features from RGB input using a lightweight backbone.
Uses ImageNet pretrained weights for better initialization while staying
under 5M parameter budget.
"""

from typing import Iterable, cast

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class MobileNetV3Encoder(nn.Module):
    """MobileNetV3-Small feature encoder with multi-scale outputs.

    Extracts features at multiple resolutions for skip connections.
    Uses ImageNet pretrained weights for better initialization.

    Much more parameter-efficient than ResNet-18 (~2.5M vs ~11M params).

    Output feature maps (for 320x240 input):
        - feat1: 1/4 resolution (80x60), 16 channels
        - feat2: 1/8 resolution (40x30), 24 channels
        - feat3: 1/16 resolution (20x15), 48 channels
        - feat4: 1/32 resolution (10x8), 576 channels
    """

    def __init__(self, pretrained: bool = True):
        """Initialize MobileNetV3-Small encoder.

        Args:
            pretrained: If True, load ImageNet pretrained weights
        """
        super().__init__()

        # Load pretrained MobileNetV3-Small
        if pretrained:
            weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
            backbone = mobilenet_v3_small(weights=weights)
        else:
            backbone = mobilenet_v3_small(weights=None)

        # Extract feature extraction stages
        features = list(backbone.features.children())

        # Split into multi-scale stages
        # Stage 0-1: Initial conv + first inverted residual (stride 2)
        self.stage1 = nn.Sequential(*features[0:2])  # -> 1/4, 16 channels
        self.stage2 = nn.Sequential(*features[2:4])  # -> 1/8, 24 channels
        self.stage3 = nn.Sequential(*features[4:9])  # -> 1/16, 48 channels
        self.stage4 = nn.Sequential(*features[9:])  # -> 1/32, 576 channels

        # Store output channel counts for decoder
        self.out_channels = [16, 24, 48, 576]

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Extract multi-scale features from input RGB image.

        Args:
            x: Input RGB image (B, 3, H, W), normalized to [0, 1]

        Returns:
            Dictionary with feature maps at different scales:
                "feat1": 1/4 resolution, 16 channels
                "feat2": 1/8 resolution, 24 channels
                "feat3": 1/16 resolution, 48 channels
                "feat4": 1/32 resolution, 576 channels
        """
        feat1 = self.stage1(x)  # 1/4 resolution
        feat2 = self.stage2(feat1)  # 1/8 resolution
        feat3 = self.stage3(feat2)  # 1/16 resolution
        feat4 = self.stage4(feat3)  # 1/32 resolution

        return {
            "feat1": feat1,
            "feat2": feat2,
            "feat3": feat3,
            "feat4": feat4,
        }
