"""
Complete monocular depth estimation model.

Combines encoder and decoder for end-to-end depth prediction.
"""

import torch
import torch.nn as nn

from .decoder import DepthDecoder
from .encoder import MobileNetV3Encoder


class DepthEstimationModel(nn.Module):
    """
    End-to-end monocular depth estimation model.

    Architecture:
        - Encoder: MobileNetV3-Small (pretrained on ImageNet)
        - Decoder: Lightweight upsampling decoder with skip connections

    Input: RGB image (B, 3, H, W) normalized to [0, 1]
    Output: Depth map (B, 1, H/4, W/4) in [0, 1] range (relative depth)

    Design constraints:
        - Total parameters < 5M
        - Input resolution: 320x240 or 384x384
        - Output resolution: 1/4 of input (80x60 or 96x96)
        - Mixed precision compatible
    """

    def __init__(self, pretrained_encoder: bool = True):
        """
        Initialize depth estimation model.

        Args:
            pretrained_encoder: If True, use ImageNet pretrained MobileNetV3-Small
        """
        super().__init__()

        self.encoder = MobileNetV3Encoder(pretrained=pretrained_encoder)
        self.decoder = DepthDecoder(encoder_channels=self.encoder.out_channels)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """
        Predict depth from RGB image.

        Args:
            rgb: Input RGB image (B, 3, H, W), values in [0, 1]

        Returns:
            Predicted depth map (B, 1, H/4, W/4), values in [0, 1]

        Note:
            Output depth is relative (scale-invariant). Values represent
            relative depth ordering, not absolute metric depth.
        """
        # Extract multi-scale features
        features = self.encoder(rgb)

        # Decode to depth
        depth = self.decoder(features)

        return depth

    def count_parameters(self) -> dict[str, int]:
        """
        Count model parameters.

        Returns:
            Dictionary with parameter counts:
                "encoder": Encoder parameters
                "decoder": Decoder parameters
                "total": Total parameters
        """
        encoder_params = sum(p.numel() for p in self.encoder.parameters())
        decoder_params = sum(p.numel() for p in self.decoder.parameters())
        total_params = encoder_params + decoder_params

        return {
            "encoder": encoder_params,
            "decoder": decoder_params,
            "total": total_params,
        }


def create_depth_model(pretrained: bool = True) -> DepthEstimationModel:
    """
    Factory function to create depth estimation model.

    Args:
        pretrained: If True, use ImageNet pretrained encoder

    Returns:
        Initialized depth estimation model
    """
    model = DepthEstimationModel(pretrained_encoder=pretrained)
    return model
