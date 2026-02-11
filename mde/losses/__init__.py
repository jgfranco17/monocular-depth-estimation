"""Loss functions for depth estimation training."""

from mde.losses.depth_loss import DepthLoss, create_depth_loss
from mde.losses.scale_invariant import ScaleInvariantLoss, scale_invariant_loss
from mde.losses.smoothness import EdgeAwareSmoothness, edge_aware_smoothness

__all__ = [
    "ScaleInvariantLoss",
    "scale_invariant_loss",
    "EdgeAwareSmoothness",
    "edge_aware_smoothness",
    "DepthLoss",
    "create_depth_loss",
]
