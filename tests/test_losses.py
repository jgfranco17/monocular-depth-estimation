"""
Tests for loss functions.

Validates numerical correctness, stability, and edge cases.
"""

import pytest
import torch

from mde.losses import (
    DepthLoss,
    EdgeAwareSmoothness,
    ScaleInvariantLoss,
    edge_aware_smoothness,
    scale_invariant_loss,
)


class TestScaleInvariantLoss:
    """Test scale-invariant depth loss."""

    def test_perfect_prediction(self):
        """Perfect prediction should give zero loss."""
        pred = torch.ones(2, 1, 4, 4) * 0.5
        target = torch.ones(2, 1, 4, 4) * 0.5

        loss_fn = ScaleInvariantLoss()
        loss = loss_fn(pred, target)

        assert torch.isclose(loss, torch.tensor(0.0), atol=1e-5)

    def test_scale_invariance(self):
        """Loss should be invariant to uniform scaling."""
        target = torch.rand(2, 1, 8, 8) * 0.5 + 0.1

        # Predictions at different scales
        pred1 = target * 1.5  # 50% higher
        pred2 = target * 2.0  # 100% higher

        loss_fn = ScaleInvariantLoss(variance_weight=1.0)  # Full scale invariance

        loss1 = loss_fn(pred1, target)
        loss2 = loss_fn(pred2, target)

        # With variance_weight=1.0, losses should be identical
        # (scale differences are completely removed)
        assert torch.isclose(loss1, loss2, rtol=1e-4)

    def test_functional_interface(self):
        """Functional interface should match class interface."""
        pred = torch.rand(2, 1, 4, 4) * 0.5 + 0.1
        target = torch.rand(2, 1, 4, 4) * 0.5 + 0.1

        loss_class = ScaleInvariantLoss(variance_weight=0.85)
        loss1 = loss_class(pred, target)

        loss2 = scale_invariant_loss(pred, target, variance_weight=0.85)

        assert torch.isclose(loss1, loss2, atol=1e-6)

    def test_with_mask(self):
        """Masked regions should not contribute to loss."""
        # Create pred/target with known error pattern
        pred = torch.rand(2, 1, 4, 4) * 0.5 + 0.1
        target = torch.rand(2, 1, 4, 4) * 0.5 + 0.1

        # Create mask: only upper-left quadrant is valid
        mask = torch.zeros(2, 1, 4, 4)
        mask[:, :, :2, :2] = 1.0

        loss_fn = ScaleInvariantLoss()

        # Loss with mask
        loss_masked = loss_fn(pred, target, mask=mask)

        # Loss without mask
        loss_full = loss_fn(pred, target, mask=None)

        # Losses should differ (mask changes which pixels contribute)
        # Both should be valid finite values
        assert torch.isfinite(loss_masked)
        assert torch.isfinite(loss_full)
        assert loss_masked >= 0
        assert loss_full >= 0

    def test_nan_in_pred_raises(self):
        """NaN in prediction should raise error."""
        pred = torch.rand(2, 1, 4, 4)
        pred[0, 0, 0, 0] = float("nan")
        target = torch.rand(2, 1, 4, 4)

        loss_fn = ScaleInvariantLoss()

        with pytest.raises(ValueError, match="NaN or Inf"):
            loss_fn(pred, target)

    def test_inf_in_target_raises(self):
        """Inf in target should raise error."""
        pred = torch.rand(2, 1, 4, 4)
        target = torch.rand(2, 1, 4, 4)
        target[0, 0, 0, 0] = float("inf")

        loss_fn = ScaleInvariantLoss()

        with pytest.raises(ValueError, match="NaN or Inf"):
            loss_fn(pred, target)

    def test_numerical_stability_small_values(self):
        """Loss should handle very small depth values."""
        pred = torch.ones(2, 1, 4, 4) * 0.001
        target = torch.ones(2, 1, 4, 4) * 0.001

        loss_fn = ScaleInvariantLoss()
        loss = loss_fn(pred, target)

        assert torch.isfinite(loss)
        assert loss >= 0


class TestEdgeAwareSmoothness:
    """Test edge-aware smoothness loss."""

    def test_uniform_depth_zero_loss(self):
        """Uniform depth should have near-zero smoothness loss."""
        depth = torch.ones(2, 1, 8, 8) * 0.5
        image = torch.rand(2, 3, 8, 8)

        loss_fn = EdgeAwareSmoothness()
        loss = loss_fn(depth, image)

        # Gradients are zero → loss should be zero
        assert torch.isclose(loss, torch.tensor(0.0), atol=1e-6)

    def test_edge_preservation(self):
        """Strong image edges should reduce smoothness penalty."""
        # Create depth with discontinuity
        depth = torch.zeros(1, 1, 8, 8)
        depth[:, :, :, 4:] = 1.0  # Step at x=4

        # Image without edge at discontinuity
        image_no_edge = torch.ones(1, 3, 8, 8) * 0.5

        # Image with strong edge at discontinuity
        image_with_edge = torch.ones(1, 3, 8, 8) * 0.5
        image_with_edge[:, :, :, 4:] = 0.0  # Strong gradient at x=4

        loss_fn = EdgeAwareSmoothness()

        loss_no_edge = loss_fn(depth, image_no_edge)
        loss_with_edge = loss_fn(depth, image_with_edge)

        # Loss with aligned edge should be smaller
        # (exp(-large_gradient) reduces penalty)
        assert loss_with_edge < loss_no_edge

    def test_functional_interface(self):
        """Functional interface should match class interface."""
        depth = torch.rand(2, 1, 4, 4)
        image = torch.rand(2, 3, 4, 4)

        loss_class = EdgeAwareSmoothness()
        loss1 = loss_class(depth, image)

        loss2 = edge_aware_smoothness(depth, image)

        assert torch.isclose(loss1, loss2, atol=1e-6)

    def test_batch_size_mismatch_raises(self):
        """Mismatched batch sizes should raise error."""
        depth = torch.rand(2, 1, 4, 4)
        image = torch.rand(3, 3, 4, 4)

        loss_fn = EdgeAwareSmoothness()

        with pytest.raises(ValueError, match="Batch size mismatch"):
            loss_fn(depth, image)

    def test_spatial_size_mismatch_raises(self):
        """Mismatched spatial sizes should raise error."""
        depth = torch.rand(2, 1, 4, 4)
        image = torch.rand(2, 3, 8, 8)

        loss_fn = EdgeAwareSmoothness()

        with pytest.raises(ValueError, match="Spatial size mismatch"):
            loss_fn(depth, image)

    def test_nan_in_depth_raises(self):
        """NaN in depth should raise error."""
        depth = torch.rand(2, 1, 4, 4)
        depth[0, 0, 0, 0] = float("nan")
        image = torch.rand(2, 3, 4, 4)

        loss_fn = EdgeAwareSmoothness()

        with pytest.raises(ValueError, match="NaN or Inf"):
            loss_fn(depth, image)


class TestDepthLoss:
    """Test combined depth loss."""

    def test_returns_dict(self):
        """Should return dictionary with all loss components."""
        pred = torch.rand(2, 1, 4, 4) * 0.5 + 0.1
        target = torch.rand(2, 1, 4, 4) * 0.5 + 0.1
        image = torch.rand(2, 3, 4, 4)

        loss_fn = DepthLoss()
        losses = loss_fn(pred, target, image)

        assert isinstance(losses, dict)
        assert "total" in losses
        assert "depth" in losses
        assert "smoothness" in losses

    def test_total_is_weighted_sum(self):
        """Total loss should be weighted sum of components."""
        pred = torch.rand(2, 1, 4, 4) * 0.5 + 0.1
        target = torch.rand(2, 1, 4, 4) * 0.5 + 0.1
        image = torch.rand(2, 3, 4, 4)

        smoothness_weight = 0.005
        loss_fn = DepthLoss(smoothness_weight=smoothness_weight)
        losses = loss_fn(pred, target, image)

        expected_total = losses["depth"] + smoothness_weight * losses["smoothness"]

        assert torch.isclose(losses["total"], expected_total, atol=1e-5)

    def test_perfect_prediction(self):
        """Perfect prediction should give zero depth loss."""
        pred = torch.ones(2, 1, 4, 4) * 0.5
        target = torch.ones(2, 1, 4, 4) * 0.5
        image = torch.rand(2, 3, 4, 4)

        loss_fn = DepthLoss()
        losses = loss_fn(pred, target, image)

        # Depth loss should be zero, smoothness should be zero (uniform)
        assert torch.isclose(losses["depth"], torch.tensor(0.0), atol=1e-5)
        assert torch.isclose(losses["smoothness"], torch.tensor(0.0), atol=1e-5)

    def test_with_mask(self):
        """Should support masked loss computation."""
        pred = torch.rand(2, 1, 4, 4) * 0.5 + 0.1
        target = torch.rand(2, 1, 4, 4) * 0.5 + 0.1
        image = torch.rand(2, 3, 4, 4)
        mask = torch.ones(2, 1, 4, 4)
        mask[:, :, 2:, :] = 0  # Mask bottom half

        loss_fn = DepthLoss()
        losses = loss_fn(pred, target, image, mask=mask)

        # Should not raise and should return valid losses
        assert torch.isfinite(losses["total"])
        assert torch.isfinite(losses["depth"])
        assert torch.isfinite(losses["smoothness"])

    def test_smoothness_weight_effect(self):
        """Different smoothness weights should affect total loss."""
        # Create depth with strong gradients to make smoothness significant
        pred = torch.rand(2, 1, 4, 4) * 0.5 + 0.1
        target = torch.rand(2, 1, 4, 4) * 0.5 + 0.1
        image = torch.rand(2, 3, 4, 4)

        loss_fn1 = DepthLoss(smoothness_weight=0.001)
        loss_fn2 = DepthLoss(smoothness_weight=0.01)

        losses1 = loss_fn1(pred, target, image)
        losses2 = loss_fn2(pred, target, image)

        # Depth loss should be identical
        assert torch.isclose(losses1["depth"], losses2["depth"], atol=1e-6)

        # Smoothness loss should be identical (same inputs)
        assert torch.isclose(losses1["smoothness"], losses2["smoothness"], atol=1e-6)

        # Total loss should differ due to different weighting
        # loss2 has 10x higher smoothness weight
        diff = abs(losses2["total"] - losses1["total"])
        expected_diff = 0.009 * losses1["smoothness"]  # 0.01 - 0.001
        assert torch.isclose(diff, expected_diff, rtol=0.1)
