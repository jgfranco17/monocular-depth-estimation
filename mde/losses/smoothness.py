"""Edge-aware smoothness loss.

Penalizes depth discontinuities while preserving edges aligned with RGB gradients.
Essential for producing spatially coherent depth maps without over-smoothing
at object boundaries.
"""

import torch
import torch.nn as nn


class EdgeAwareSmoothness(nn.Module):
    """Edge-aware smoothness regularization.

    Encourages smooth depth predictions in homogeneous regions while
    preserving discontinuities at image edges. Uses image gradients
    to weight smoothness penalties.

    Loss = mean(|∇_x d| * exp(-|∇_x I|) + |∇_y d| * exp(-|∇_y I|))

    where:
        ∇_x d, ∇_y d = horizontal/vertical depth gradients
        ∇_x I, ∇_y I = horizontal/vertical image gradients

    Exponential weighting reduces smoothness penalty at strong image edges,
    allowing depth discontinuities where RGB transitions occur.

    References:
        "Digging Into Self-Supervised Monocular Depth Estimation"
        Godard et al., ICCV 2019
    """

    def __init__(self):
        """Initialize edge-aware smoothness loss."""
        super().__init__()

    def _gradient_x(self, img: torch.Tensor) -> torch.Tensor:
        """Compute horizontal gradient using finite differences."""
        # Pad right edge to maintain size
        return img[:, :, :, :-1] - img[:, :, :, 1:]

    def _gradient_y(self, img: torch.Tensor) -> torch.Tensor:
        """Compute vertical gradient using finite differences."""
        # Pad bottom edge to maintain size
        return img[:, :, :-1, :] - img[:, :, 1:, :]

    def forward(self, depth: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        """Compute edge-aware smoothness loss.

        Args:
            depth: Predicted depth map (B, 1, H, W), values in [0, 1]
            image: RGB image (B, 3, H, W), values in [0, 1]
                Used to compute edge-weighting

        Returns:
            Scalar smoothness loss value

        Raises:
            ValueError: If inputs have incompatible shapes or invalid values

        Notes:
            - Depth and image must have same spatial dimensions
            - Gradients computed using simple finite differences
            - Exponential weighting preserves edges from RGB image
        """
        # Validation
        if depth.shape[0] != image.shape[0]:
            raise ValueError(
                f"Batch size mismatch: depth {depth.shape[0]} != image {image.shape[0]}"
            )

        if depth.shape[2:] != image.shape[2:]:
            raise ValueError(
                f"Spatial size mismatch: depth {depth.shape[2:]} != image {image.shape[2:]}"
            )

        if torch.any(torch.isnan(depth)) or torch.any(torch.isinf(depth)):
            raise ValueError("Depth contains NaN or Inf")

        if torch.any(torch.isnan(image)) or torch.any(torch.isinf(image)):
            raise ValueError("Image contains NaN or Inf")

        # Compute depth gradients
        depth_grad_x = self._gradient_x(depth)
        depth_grad_y = self._gradient_y(depth)

        # Compute image gradients (mean across RGB channels for weighting)
        image_grad_x = self._gradient_x(image).abs().mean(dim=1, keepdim=True)
        image_grad_y = self._gradient_y(image).abs().mean(dim=1, keepdim=True)

        # Edge-aware weights: exp(-|gradient|)
        # Strong image edges → small weight → less smoothness penalty
        weight_x = torch.exp(-image_grad_x)
        weight_y = torch.exp(-image_grad_y)

        # Weighted smoothness
        smoothness_x = depth_grad_x.abs() * weight_x
        smoothness_y = depth_grad_y.abs() * weight_y

        # Combine horizontal and vertical smoothness
        loss = smoothness_x.mean() + smoothness_y.mean()

        return loss


def edge_aware_smoothness(depth: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    """Functional interface for edge-aware smoothness loss.

    Args:
        depth: Predicted depth map (B, 1, H, W)
        image: RGB image (B, 3, H, W)

    Returns:
        Scalar smoothness loss value
    """
    loss_fn = EdgeAwareSmoothness()
    return loss_fn(depth, image)
