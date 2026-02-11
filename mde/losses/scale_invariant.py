"""Scale-invariant depth loss.

Implements log-space depth loss that is invariant to absolute depth scale.
Critical for relative depth estimation where metric scale is not available.
"""

import torch
import torch.nn as nn


class ScaleInvariantLoss(nn.Module):
    """Scale-invariant depth loss (SILog).

    Operates in log-space to handle wide depth ranges and provide
    scale invariance. Essential for monocular depth estimation where
    absolute metric scale is ambiguous.

    Loss = alpha * sqrt(mean(d^2) - lambda * mean(d)^2)
    where d = log(pred) - log(target)

    The variance term (lambda * mean(d)^2) provides scale invariance by
    penalizing the variance of log-depth differences rather than
    their absolute values.

    References:
        "Depth Map Prediction from a Single Image using a Multi-Scale Deep Network"
        Eigen et al., NeurIPS 2014
    """

    def __init__(self, variance_weight: float = 0.85, eps: float = 1e-6):
        """
        Initialize scale-invariant loss.

        Args:
            variance_weight: Weight for variance term (λ), typically 0.5-1.0
                Higher values → stronger scale invariance
                Lower values → more sensitivity to absolute errors
            eps: Small constant for numerical stability in log computation
        """
        super().__init__()
        self.variance_weight = variance_weight
        self.eps = eps

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Compute scale-invariant loss.

        Args:
            pred: Predicted depth (B, 1, H, W), values in (0, 1]
            target: Ground truth depth (B, 1, H, W), values in (0, 1]
            mask: Optional validity mask (B, 1, H, W), 1=valid, 0=invalid

        Returns:
            Scalar loss value

        Raises:
            ValueError: If inputs contain invalid values

        Notes:
            - Both pred and target must be positive (enforced by eps)
            - NaN or Inf in inputs will raise an error
            - Mask allows handling invalid depth regions (e.g., sky, mirrors)
        """
        # Validation
        if torch.any(torch.isnan(pred)) or torch.any(torch.isinf(pred)):
            raise ValueError("Predicted depth contains NaN or Inf")

        if torch.any(torch.isnan(target)) or torch.any(torch.isinf(target)):
            raise ValueError("Target depth contains NaN or Inf")

        # Clamp to ensure positive values for log
        pred = torch.clamp(pred, min=self.eps)
        target = torch.clamp(target, min=self.eps)

        # Compute log difference
        log_diff = torch.log(pred) - torch.log(target)

        # Apply mask if provided
        if mask is not None:
            if mask.shape != pred.shape:
                raise ValueError(f"Mask shape {mask.shape} != pred shape {pred.shape}")
            log_diff = log_diff * mask
            n_valid = torch.sum(mask) + self.eps
        else:
            n_valid = pred.numel()

        # Compute terms
        # mean(d^2)
        sq_log_diff = log_diff**2
        mean_sq = torch.sum(sq_log_diff) / n_valid

        # mean(d)^2
        mean_log_diff = torch.sum(log_diff) / n_valid
        sq_mean = mean_log_diff**2

        # Compute scale-invariant loss
        # α * sqrt(mean(d^2) - λ * mean(d)^2)
        loss = mean_sq - self.variance_weight * sq_mean

        # Ensure non-negative before sqrt (numerical stability)
        loss = torch.clamp(loss, min=0.0)
        loss = torch.sqrt(loss)

        return loss


def scale_invariant_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    variance_weight: float = 0.85,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Functional interface for scale-invariant loss.

    Args:
        pred: Predicted depth (B, 1, H, W)
        target: Ground truth depth (B, 1, H, W)
        variance_weight: Weight for variance term (default: 0.85)
        mask: Optional validity mask (B, 1, H, W)

    Returns:
        Scalar loss value
    """
    loss_fn = ScaleInvariantLoss(variance_weight=variance_weight)
    return loss_fn(pred, target, mask)
