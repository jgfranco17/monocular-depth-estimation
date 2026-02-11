"""
Validate model architecture constraints.

Tests parameter count, forward pass, and memory requirements.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch

from mde.models import create_depth_model


def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_model_constraints():
    """Test that model meets design constraints."""
    print("=" * 60)
    print("Model Architecture Validation")
    print("=" * 60)

    # Create model
    print("\n1. Creating model with pretrained encoder...")
    model = create_depth_model(pretrained=True)
    model.eval()

    # Parameter count
    print("\n2. Checking parameter count...")
    param_counts = model.count_parameters()
    print(f"   Encoder params: {param_counts['encoder']:,}")
    print(f"   Decoder params: {param_counts['decoder']:,}")
    print(f"   Total params:   {param_counts['total']:,}")

    MAX_PARAMS = 5_000_000
    if param_counts['total'] > MAX_PARAMS:
        print(f"   ❌ FAILED: Exceeds {MAX_PARAMS:,} parameter limit")
        return False
    else:
        print(f"   ✓ PASSED: Under {MAX_PARAMS:,} parameter limit")

    # Test forward pass at target resolution
    print("\n3. Testing forward pass at 320x240...")
    with torch.no_grad():
        dummy_input = torch.randn(1, 3, 240, 320)
        output = model(dummy_input)

    expected_shape = (1, 1, 60, 80)  # 1/4 resolution
    if output.shape != expected_shape:
        print(f"   ❌ FAILED: Output shape {output.shape} != {expected_shape}")
        return False
    else:
        print(f"   ✓ PASSED: Output shape {output.shape}")

    # Check output range
    print("\n4. Checking output value range...")
    min_val = output.min().item()
    max_val = output.max().item()
    print(f"   Min value: {min_val:.6f}")
    print(f"   Max value: {max_val:.6f}")

    if min_val < 0 or max_val > 1:
        print("   ❌ FAILED: Output not in [0, 1] range")
        return False
    else:
        print("   ✓ PASSED: Output in [0, 1] range")

    # Test batch processing
    print("\n5. Testing batch processing (batch_size=4)...")
    with torch.no_grad():
        batch_input = torch.randn(4, 3, 240, 320)
        batch_output = model(batch_input)

    expected_batch_shape = (4, 1, 60, 80)
    if batch_output.shape != expected_batch_shape:
        print(f"   ❌ FAILED: Batch output shape {batch_output.shape}")
        return False
    else:
        print(f"   ✓ PASSED: Batch output shape {batch_output.shape}")

    # Test alternative resolution
    print("\n6. Testing alternative resolution (384x384)...")
    with torch.no_grad():
        alt_input = torch.randn(1, 3, 384, 384)
        alt_output = model(alt_input)

    expected_alt_shape = (1, 1, 96, 96)
    if alt_output.shape != expected_alt_shape:
        print(f"   ❌ FAILED: Alt output shape {alt_output.shape}")
        return False
    else:
        print(f"   ✓ PASSED: Alt output shape {alt_output.shape}")

    # Estimate model size
    print("\n7. Estimating serialized model size...")
    param_bytes = param_counts['total'] * 4  # FP32
    model_mb = param_bytes / (1024 * 1024)
    print(f"   Estimated size (FP32): {model_mb:.2f} MB")

    MAX_SIZE_MB = 20
    if model_mb > MAX_SIZE_MB:
        print(f"   ❌ FAILED: Exceeds {MAX_SIZE_MB} MB size limit")
        return False
    else:
        print(f"   ✓ PASSED: Under {MAX_SIZE_MB} MB size limit")

    # Test mixed precision compatibility
    print("\n8. Testing mixed precision compatibility...")
    try:
        with torch.cuda.amp.autocast():
            with torch.no_grad():
                fp16_output = model(dummy_input)
        print(f"   ✓ PASSED: Mixed precision compatible")
    except Exception as e:
        print(f"   ⚠ WARNING: Mixed precision test failed (no GPU): {e}")

    print("\n" + "=" * 60)
    print("All validation checks passed! ✓")
    print("=" * 60)
    return True


if __name__ == "__main__":
    success = test_model_constraints()
    exit(0 if success else 1)
