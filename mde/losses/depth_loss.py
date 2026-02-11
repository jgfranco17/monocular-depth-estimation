"""Combined depth estimation loss.

Integrates scale-invariant depth loss with edge-aware smoothness
regularization for robust monocular depth prediction.
"""

import torch
import torch.nn as nn

from mde.losses.scale_invariant import ScaleInvariantLoss
from mde.losses.smoothness import EdgeAwareSmoothness


class DepthLoss(nn.Module):
    """Combined loss for depth estimation.

    Combines:
        1. Scale-invariant depth loss (primary supervision)
        2. Edge-aware smoothness regularization

    Total Loss = L_depth + λ_smooth * L_smooth

    The smoothness weight controls the tradeoff between depth accuracy
    and spatial coherence. Too high → over-smoothed, blurry edges.
    Too low → noisy, discontinuous predictions.
    """

    def __init__(self, smoothness_weight: float = 0.001, variance_weight: float = 0.85):
        """Initialize combined depth loss.

        Args:
            smoothness_weight: Weight for smoothness term (λ_smooth)
                Typical range: 0.001 - 0.01
                Higher → smoother but potentially blurrier depth
            variance_weight: Weight for variance term in scale-invariant loss
                Typical range: 0.5 - 1.0
                Higher → stronger scale invariance
        """
        super().__init__()

        self.smoothness_weight = smoothness_weight

        # Component losses
        self.depth_loss = ScaleInvariantLoss(variance_weight=variance_weight)
        self.smoothness_loss = EdgeAwareSmoothness()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        image: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Compute combined depth loss.

        Args:
            pred: Predicted depth (B, 1, H, W), values in [0, 1]
            target: Ground truth depth (B, 1, H, W), values in [0, 1]
            image: RGB image (B, 3, H, W), values in [0, 1]
                Used for edge-aware weighting
            mask: Optional validity mask (B, 1, H, W), 1=valid, 0=invalid

        Returns:
            Dictionary with:
                'total': Total weighted loss
                'depth': Scale-invariant depth loss (unweighted)
                'smoothness': Smoothness loss (unweighted)

        Raises:
            ValueError: If validation fails in component losses
        """
        # Compute component losses
        loss_depth = self.depth_loss(pred, target, mask)
        loss_smooth = self.smoothness_loss(pred, image)

        # Combine with weighting
        total_loss = loss_depth + self.smoothness_weight * loss_smooth

        return {
            "total": total_loss,
            "depth": loss_depth,
            "smoothness": loss_smooth,
        }


def create_depth_loss(smoothness_weight: float = 0.001, variance_weight: float = 0.85) -> DepthLoss:
    """Factory function to create depth loss.

    Args:
        smoothness_weight: Weight for smoothness regularization
        variance_weight: Weight for scale-invariance in depth loss

    Returns:
        Initialized DepthLoss module
    """
    return DepthLoss(
        smoothness_weight=smoothness_weight,
        variance_weight=variance_weight,
    )
