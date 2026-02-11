"""
Tests for depth estimation metrics.

Validates numerical correctness, stability, and error handling.
"""

import pytest
import torch

from mde.metrics import abs_rel, compute_all_metrics, rmse


class TestAbsRel:
    """Test absolute relative error metric."""

    def test_perfect_prediction(self):
        """Perfect prediction should give zero error."""
        pred = torch.ones(2, 1, 4, 4) * 5.0
        target = torch.ones(2, 1, 4, 4) * 5.0

        error = abs_rel(pred, target)
        assert torch.isclose(error, torch.tensor(0.0), atol=1e-6)

    def test_known_values(self):
        """Test with known ground truth values."""
        # pred = [2, 4], target = [1, 2]
        # rel_errors = [|2-1|/1, |4-2|/2] = [1.0, 1.0]
        # mean = 1.0
        pred = torch.tensor([[2.0, 4.0]])
        target = torch.tensor([[1.0, 2.0]])

        error = abs_rel(pred, target)
        assert torch.isclose(error, torch.tensor(1.0), atol=1e-6)

    def test_uniform_relative_error(self):
        """Test case where relative error is uniform."""
        # All predictions are 50% higher than targets
        target = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        pred = target * 1.5  # 50% higher

        # rel_error = |1.5 - 1.0| / 1.0 = 0.5 for all
        error = abs_rel(pred, target)
        assert torch.isclose(error, torch.tensor(0.5), atol=1e-6)

    def test_batch_processing(self):
        """Ensure metric handles batches correctly."""
        pred = torch.randn(8, 1, 32, 32).abs() + 1.0
        target = torch.randn(8, 1, 32, 32).abs() + 1.0

        error = abs_rel(pred, target)
        assert error.ndim == 0  # Scalar output
        assert error.item() >= 0

    def test_shape_mismatch_raises(self):
        """Mismatched shapes should raise ValueError."""
        pred = torch.ones(2, 1, 4, 4)
        target = torch.ones(2, 1, 8, 8)

        with pytest.raises(ValueError, match="Shape mismatch"):
            abs_rel(pred, target)

    def test_nan_in_pred_raises(self):
        """NaN in prediction should raise ValueError."""
        pred = torch.ones(2, 1, 4, 4)
        pred[0, 0, 0, 0] = float('nan')
        target = torch.ones(2, 1, 4, 4)

        with pytest.raises(ValueError, match="NaN or Inf"):
            abs_rel(pred, target)

    def test_inf_in_pred_raises(self):
        """Inf in prediction should raise ValueError."""
        pred = torch.ones(2, 1, 4, 4)
        pred[0, 0, 0, 0] = float('inf')
        target = torch.ones(2, 1, 4, 4)

        with pytest.raises(ValueError, match="NaN or Inf"):
            abs_rel(pred, target)

    def test_nan_in_target_raises(self):
        """NaN in target should raise ValueError."""
        pred = torch.ones(2, 1, 4, 4)
        target = torch.ones(2, 1, 4, 4)
        target[0, 0, 0, 0] = float('nan')

        with pytest.raises(ValueError, match="NaN or Inf"):
            abs_rel(pred, target)

    def test_negative_pred_raises(self):
        """Negative predicted depth should raise ValueError."""
        pred = torch.ones(2, 1, 4, 4)
        pred[0, 0, 0, 0] = -1.0
        target = torch.ones(2, 1, 4, 4)

        with pytest.raises(ValueError, match="positive values"):
            abs_rel(pred, target)

    def test_zero_pred_raises(self):
        """Zero predicted depth should raise ValueError."""
        pred = torch.ones(2, 1, 4, 4)
        pred[0, 0, 0, 0] = 0.0
        target = torch.ones(2, 1, 4, 4)

        with pytest.raises(ValueError, match="positive values"):
            abs_rel(pred, target)

    def test_negative_target_raises(self):
        """Negative target depth should raise ValueError."""
        pred = torch.ones(2, 1, 4, 4)
        target = torch.ones(2, 1, 4, 4)
        target[0, 0, 0, 0] = -1.0

        with pytest.raises(ValueError, match="positive values"):
            abs_rel(pred, target)

    def test_numerical_stability_small_targets(self):
        """Test numerical stability with very small target values."""
        pred = torch.tensor([[0.001, 0.002]])
        target = torch.tensor([[0.001, 0.002]])

        # Should not crash or produce inf
        error = abs_rel(pred, target, eps=1e-6)
        assert torch.isfinite(error)
        assert error < 1e-3


class TestRMSE:
    """Test root mean squared error metric."""

    def test_perfect_prediction(self):
        """Perfect prediction should give zero error."""
        pred = torch.ones(2, 1, 4, 4) * 3.0
        target = torch.ones(2, 1, 4, 4) * 3.0

        error = rmse(pred, target)
        assert torch.isclose(error, torch.tensor(0.0), atol=1e-6)

    def test_known_values(self):
        """Test with known ground truth values."""
        # pred = [1, 2, 3], target = [0, 0, 0]
        # squared_errors = [1, 4, 9]
        # mse = (1 + 4 + 9) / 3 = 14/3
        # rmse = sqrt(14/3) ≈ 2.1602
        pred = torch.tensor([[1.0, 2.0, 3.0]])
        target = torch.tensor([[0.0, 0.0, 0.0]])

        error = rmse(pred, target)
        expected = torch.sqrt(torch.tensor(14.0 / 3.0))
        assert torch.isclose(error, expected, atol=1e-4)

    def test_symmetric_error(self):
        """RMSE should be symmetric: rmse(a, b) == rmse(b, a)."""
        pred = torch.randn(2, 1, 4, 4)
        target = torch.randn(2, 1, 4, 4)

        error1 = rmse(pred, target)
        error2 = rmse(target, pred)

        assert torch.isclose(error1, error2, atol=1e-6)

    def test_batch_processing(self):
        """Ensure metric handles batches correctly."""
        pred = torch.randn(8, 1, 32, 32)
        target = torch.randn(8, 1, 32, 32)

        error = rmse(pred, target)
        assert error.ndim == 0  # Scalar output
        assert error.item() >= 0

    def test_shape_mismatch_raises(self):
        """Mismatched shapes should raise ValueError."""
        pred = torch.ones(2, 1, 4, 4)
        target = torch.ones(2, 1, 8, 8)

        with pytest.raises(ValueError, match="Shape mismatch"):
            rmse(pred, target)

    def test_nan_in_pred_raises(self):
        """NaN in prediction should raise ValueError."""
        pred = torch.ones(2, 1, 4, 4)
        pred[0, 0, 0, 0] = float('nan')
        target = torch.ones(2, 1, 4, 4)

        with pytest.raises(ValueError, match="NaN or Inf"):
            rmse(pred, target)

    def test_inf_in_target_raises(self):
        """Inf in target should raise ValueError."""
        pred = torch.ones(2, 1, 4, 4)
        target = torch.ones(2, 1, 4, 4)
        target[0, 0, 0, 0] = float('inf')

        with pytest.raises(ValueError, match="NaN or Inf"):
            rmse(pred, target)


class TestComputeAllMetrics:
    """Test combined metric computation."""

    def test_returns_dict(self):
        """Should return dictionary with all metric keys."""
        pred = torch.ones(2, 1, 4, 4) + 0.5
        target = torch.ones(2, 1, 4, 4)

        metrics = compute_all_metrics(pred, target)

        assert isinstance(metrics, dict)
        assert 'abs_rel' in metrics
        assert 'rmse' in metrics

    def test_values_are_floats(self):
        """Metric values should be Python floats, not tensors."""
        pred = torch.ones(2, 1, 4, 4) + 0.5
        target = torch.ones(2, 1, 4, 4)

        metrics = compute_all_metrics(pred, target)

        assert isinstance(metrics['abs_rel'], float)
        assert isinstance(metrics['rmse'], float)

    def test_perfect_prediction_all_zero(self):
        """Perfect prediction should give zero for all metrics."""
        pred = torch.ones(2, 1, 4, 4) * 2.5
        target = torch.ones(2, 1, 4, 4) * 2.5

        metrics = compute_all_metrics(pred, target)

        assert abs(metrics['abs_rel']) < 1e-6
        assert abs(metrics['rmse']) < 1e-6

    def test_propagates_errors(self):
        """Should propagate validation errors from individual metrics."""
        pred = torch.ones(2, 1, 4, 4)
        pred[0, 0, 0, 0] = float('nan')
        target = torch.ones(2, 1, 4, 4)

        with pytest.raises(ValueError):
            compute_all_metrics(pred, target)

    def test_consistent_with_individual_metrics(self):
        """Combined computation should match individual metric calls."""
        pred = torch.randn(4, 1, 8, 8).abs() + 0.5
        target = torch.randn(4, 1, 8, 8).abs() + 0.5

        metrics = compute_all_metrics(pred, target)

        abs_rel_individual = abs_rel(pred, target).item()
        rmse_individual = rmse(pred, target).item()

        assert abs(metrics['abs_rel'] - abs_rel_individual) < 1e-6
        assert abs(metrics['rmse'] - rmse_individual) < 1e-6
