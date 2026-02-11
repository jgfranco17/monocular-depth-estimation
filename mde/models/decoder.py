"""
Lightweight decoder for depth estimation.

Upsamples encoder features to produce dense depth predictions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class UpBlock(nn.Module):
    """
    Single upsampling block with skip connection.

    Performs bilinear upsampling followed by convolution with skip features.
    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
    ):
        """
        Initialize upsampling block.

        Args:
            in_channels: Channels from previous decoder layer
            skip_channels: Channels from encoder skip connection
            out_channels: Output channels after processing
        """
        super().__init__()

        # Reduce skip connection channels
        self.skip_conv = nn.Sequential(
            nn.Conv2d(skip_channels, skip_channels // 2, kernel_size=1),
            nn.BatchNorm2d(skip_channels // 2),
            nn.ReLU(inplace=True),
        )

        # Process combined features
        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels + skip_channels // 2,
                out_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """
        Upsample and fuse with skip connection.

        Args:
            x: Features from previous decoder layer (B, C_in, H, W)
            skip: Skip connection from encoder (B, C_skip, 2*H, 2*W)

        Returns:
            Upsampled and processed features (B, C_out, 2*H, 2*W)
        """
        # Upsample to match skip resolution
        x = F.interpolate(
            x,
            size=skip.shape[2:],
            mode='bilinear',
            align_corners=False,
        )

        # Process skip connection
        skip = self.skip_conv(skip)

        # Concatenate and process
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)

        return x


class DepthDecoder(nn.Module):
    """
    Lightweight depth decoder with skip connections.

    Upsamples encoder features through multiple stages to produce
    a dense depth map at 1/4 input resolution.
    """

    def __init__(self, encoder_channels: list[int] = [16, 24, 48, 576]):
        """
        Initialize depth decoder.

        Args:
            encoder_channels: Channel counts from encoder [feat1, feat2, feat3, feat4]
        """
        super().__init__()

        # Decoder channels (progressively reduce)
        decoder_channels = [128, 64, 32, 16]

        # Initial projection from bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(encoder_channels[3], decoder_channels[0], kernel_size=1),
            nn.BatchNorm2d(decoder_channels[0]),
            nn.ReLU(inplace=True),
        )

        # Upsampling blocks with skip connections
        self.up1 = UpBlock(
            decoder_channels[0],
            encoder_channels[2],
            decoder_channels[1],
        )
        self.up2 = UpBlock(
            decoder_channels[1],
            encoder_channels[1],
            decoder_channels[2],
        )
        self.up3 = UpBlock(
            decoder_channels[2],
            encoder_channels[0],
            decoder_channels[3],
        )

        # Final depth prediction head
        self.depth_head = nn.Sequential(
            nn.Conv2d(decoder_channels[3], 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid(),  # Output in [0, 1] range
        )

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Decode features to depth map.

        Args:
            features: Multi-scale features from encoder with keys:
                'feat1', 'feat2', 'feat3', 'feat4'

        Returns:
            Predicted depth map (B, 1, H/4, W/4) in [0, 1] range
        """
        # Start from bottleneck features
        x = self.bottleneck(features['feat4'])

        # Progressive upsampling with skip connections
        x = self.up1(x, features['feat3'])  # 1/32 -> 1/16
        x = self.up2(x, features['feat2'])  # 1/16 -> 1/8
        x = self.up3(x, features['feat1'])  # 1/8 -> 1/4 (final)

        # Predict depth
        depth = self.depth_head(x)

        return depth
