"""Depth estimation metrics.

Implements standard monocular depth evaluation metrics with numerical stability
guarantees. All metrics assume depth values are positive and non-zero.
"""

import torch


def abs_rel(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Compute absolute relative error (Abs Rel).

    Lower is better. Measures relative depth error normalized by ground truth.
    This is the primary metric for evaluating depth estimation quality.

    Formula: mean(|pred - target| / target)

    Args:
        pred: Predicted depth map (B, 1, H, W) or (H, W), positive values
        target: Ground truth depth map, same shape as pred, positive values
        eps: Small constant to prevent division by zero (default: 1e-6)

    Returns:
        Scalar tensor containing mean absolute relative error

    Raises:
        ValueError: If shapes don't match or inputs contain invalid values

    Notes:
        - Both pred and target must contain only positive values
        - NaN or Inf values will raise an error
        - eps prevents division by zero but should not mask real errors
    """
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} != target {target.shape}")

    if torch.any(torch.isnan(pred)) or torch.any(torch.isinf(pred)):
        raise ValueError("Predicted depth contains NaN or Inf values")

    if torch.any(torch.isnan(target)) or torch.any(torch.isinf(target)):
        raise ValueError("Target depth contains NaN or Inf values")

    if torch.any(pred <= 0):
        raise ValueError("Predicted depth must contain only positive values")

    if torch.any(target <= 0):
        raise ValueError("Target depth must contain only positive values")

    # Compute relative error with numerical stability
    rel_error = torch.abs(pred - target) / (target + eps)
    return torch.mean(rel_error)


def rmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute root mean squared error (RMSE).

    Lower is better. Measures average absolute depth error magnitude.
    This is a secondary metric; Abs Rel is prioritized for scale-invariant evaluation.

    Formula: sqrt(mean((pred - target)^2))

    Args:
        pred: Predicted depth map (B, 1, H, W) or (H, W)
        target: Ground truth depth map, same shape as pred

    Returns:
        Scalar tensor containing RMSE

    Raises:
        ValueError: If shapes don't match or inputs contain invalid values

    Notes:
        - Unlike Abs Rel, RMSE is sensitive to depth scale
        - Useful for detecting gross errors and outliers
        - NaN or Inf values will raise an error
    """
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} != target {target.shape}")

    if torch.any(torch.isnan(pred)) or torch.any(torch.isinf(pred)):
        raise ValueError("Predicted depth contains NaN or Inf values")

    if torch.any(torch.isnan(target)) or torch.any(torch.isinf(target)):
        raise ValueError("Target depth contains NaN or Inf values")

    # Compute squared error and take square root of mean
    squared_error = (pred - target) ** 2
    mse = torch.mean(squared_error)
    return torch.sqrt(mse)


def compute_all_metrics(
    pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6
) -> dict[str, float]:
    """
    Compute all depth metrics in a single pass.

    Args:
        pred: Predicted depth map (B, 1, H, W) or (H, W), positive values
        target: Ground truth depth map, same shape as pred, positive values
        eps: Small constant for numerical stability in Abs Rel

    Returns:
        Dictionary with keys:
            - 'abs_rel': Absolute relative error
            - 'rmse': Root mean squared error

    Raises:
        ValueError: If validation fails in any metric computation
    """
    metrics = {
        'abs_rel': abs_rel(pred, target, eps=eps).item(),
        'rmse': rmse(pred, target).item(),
    }
    return metrics
