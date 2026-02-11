"""Unit tests for data loading and transforms.

Run with: pytest tests/test_data.py
"""

from pathlib import Path

import numpy as np
import torch

from mde.data.nyu_dataset import NYUDepthDataset
from mde.data.transforms import (
    AdditiveGaussianNoise,
    ColorJitter,
    Compose,
    GaussianBlur,
    RandomHorizontalFlip,
    get_train_transforms,
    get_val_transforms,
)


def create_dummy_npz(tmp_path: Path, n_samples: int = 10) -> Path:
    """Create a dummy .npz file for testing.

    Args:
        tmp_path: Temporary directory path
        n_samples: Number of samples to create

    Returns:
        Path to created .npz file
    """
    height, width = 240, 320
    rgb = np.random.randint(0, 256, size=(n_samples, height, width, 3), dtype=np.uint8)
    depth = np.random.rand(n_samples, height, width).astype(np.float32)
    depth_min = 0.5
    depth_max = 10.0

    npz_path = tmp_path / 'test_data.npz'
    np.savez_compressed(npz_path, rgb=rgb, depth=depth, depth_min=depth_min, depth_max=depth_max)
    return npz_path


class TestNYUDepthDataset:
    """Tests for NYU Depth V2 dataset class."""

    def test_dataset_loading(self, tmp_path: Path):
        """Test basic dataset loading."""
        npz_path = create_dummy_npz(tmp_path, n_samples=5)
        dataset = NYUDepthDataset(npz_path)

        assert len(dataset) == 5
        assert dataset.height == 240
        assert dataset.width == 320
        assert dataset.depth_min > 0
        assert dataset.depth_max > dataset.depth_min

    def test_dataset_getitem_shapes(self, tmp_path: Path):
        """Test that __getitem__ returns correct tensor shapes."""
        npz_path = create_dummy_npz(tmp_path, n_samples=5)
        dataset = NYUDepthDataset(npz_path)

        rgb, depth = dataset[0]

        assert rgb.shape == (3, 240, 320), f'RGB shape mismatch: {rgb.shape}'
        assert depth.shape == (1, 240, 320), f'Depth shape mismatch: {depth.shape}'
        assert rgb.dtype == torch.float32
        assert depth.dtype == torch.float32

    def test_dataset_value_ranges(self, tmp_path: Path):
        """Test that RGB and depth values are in [0, 1]."""
        npz_path = create_dummy_npz(tmp_path, n_samples=5)
        dataset = NYUDepthDataset(npz_path)

        for i in range(len(dataset)):
            rgb, depth = dataset[i]

            assert rgb.min() >= 0.0, f'RGB min below 0: {rgb.min()}'
            assert rgb.max() <= 1.0, f'RGB max above 1: {rgb.max()}'
            assert depth.min() >= 0.0, f'Depth min below 0: {depth.min()}'
            assert depth.max() <= 1.0, f'Depth max above 1: {depth.max()}'

    def test_dataset_with_metadata(self, tmp_path: Path):
        """Test dataset with metadata return."""
        npz_path = create_dummy_npz(tmp_path, n_samples=3)
        dataset = NYUDepthDataset(npz_path, return_metadata=True)

        *_, metadata = dataset[0]

        assert 'depth_min' in metadata
        assert 'depth_max' in metadata
        assert 'index' in metadata


class TestTransforms:
    """Tests for data augmentation transforms."""

    def test_random_horizontal_flip(self):
        """Test random horizontal flip transform."""
        rgb = torch.rand(3, 240, 320)
        depth = torch.rand(1, 240, 320)

        # Test with p=1.0 (always flip)
        transform = RandomHorizontalFlip(p=1.0)
        rgb_flipped, depth_flipped = transform(rgb, depth)

        # Check that flip was applied
        assert torch.allclose(rgb_flipped, torch.flip(rgb, dims=[2]))
        assert torch.allclose(depth_flipped, torch.flip(depth, dims=[2]))

        # Test with p=0.0 (never flip)
        transform = RandomHorizontalFlip(p=0.0)
        rgb_noflip, depth_noflip = transform(rgb, depth)

        assert torch.equal(rgb_noflip, rgb)
        assert torch.equal(depth_noflip, depth)

    def test_gaussian_blur_depth_unchanged(self):
        """Test that Gaussian blur does not modify depth."""
        rgb = torch.rand(3, 240, 320)
        depth = torch.rand(1, 240, 320)

        transform = GaussianBlur(p=1.0)
        rgb_blurred, depth_out = transform(rgb, depth)

        # Depth should be unchanged
        assert torch.equal(depth_out, depth)
        # RGB should be modified (or at least have same shape)
        assert rgb_blurred.shape == rgb.shape

    def test_color_jitter_range(self):
        """Test that color jitter keeps values in [0, 1]."""
        rgb = torch.rand(3, 240, 320)
        depth = torch.rand(1, 240, 320)

        transform = ColorJitter(brightness_range=(0.5, 1.5), p=1.0)
        rgb_jittered, depth_out = transform(rgb, depth)

        assert rgb_jittered.min() >= 0.0
        assert rgb_jittered.max() <= 1.0
        assert torch.equal(depth_out, depth)

    def test_additive_gaussian_noise_range(self):
        """Test that additive noise keeps values in [0, 1]."""
        rgb = torch.rand(3, 240, 320)
        depth = torch.rand(1, 240, 320)

        transform = AdditiveGaussianNoise(sigma=0.1, p=1.0)
        rgb_noisy, depth_out = transform(rgb, depth)

        assert rgb_noisy.min() >= 0.0
        assert rgb_noisy.max() <= 1.0
        assert torch.equal(depth_out, depth)

    def test_compose_multiple_transforms(self):
        """Test composition of multiple transforms."""
        rgb = torch.rand(3, 240, 320)
        depth = torch.rand(1, 240, 320)

        transform = Compose(
            [
                RandomHorizontalFlip(p=1.0),
                ColorJitter(brightness_range=(0.9, 1.1), p=1.0),
                AdditiveGaussianNoise(sigma=0.01, p=1.0),
            ]
        )

        rgb_transformed, depth_transformed = transform(rgb, depth)

        # Check output shapes
        assert rgb_transformed.shape == rgb.shape
        assert depth_transformed.shape == depth.shape

        # Check value ranges
        assert rgb_transformed.min() >= 0.0
        assert rgb_transformed.max() <= 1.0
        assert depth_transformed.min() >= 0.0
        assert depth_transformed.max() <= 1.0

    def test_train_transforms_pipeline(self):
        """Test full training augmentation pipeline."""
        rgb = torch.rand(3, 240, 320)
        depth = torch.rand(1, 240, 320)

        transform = get_train_transforms()
        rgb_aug, depth_aug = transform(rgb, depth)

        # Check shapes preserved
        assert rgb_aug.shape == rgb.shape
        assert depth_aug.shape == depth.shape

        # Check value ranges
        assert rgb_aug.min() >= 0.0
        assert rgb_aug.max() <= 1.0
        assert depth_aug.min() >= 0.0
        assert depth_aug.max() <= 1.0

    def test_val_transforms_identity(self):
        """Test that validation transforms are identity."""
        rgb = torch.rand(3, 240, 320)
        depth = torch.rand(1, 240, 320)

        transform = get_val_transforms()
        rgb_val, depth_val = transform(rgb, depth)

        # Validation should be identity (no augmentation)
        assert torch.equal(rgb_val, rgb)
        assert torch.equal(depth_val, depth)


class TestDatasetWithTransforms:
    """Test dataset with transforms applied."""

    def test_dataset_with_train_transforms(self, tmp_path: Path):
        """Test dataset with training transforms."""
        npz_path = create_dummy_npz(tmp_path, n_samples=5)
        transform = get_train_transforms()
        dataset = NYUDepthDataset(npz_path, transform=transform)

        rgb, depth = dataset[0]

        # Check shapes
        assert rgb.shape == (3, 240, 320)
        assert depth.shape == (1, 240, 320)

        # Check value ranges after augmentation
        assert rgb.min() >= 0.0
        assert rgb.max() <= 1.0
        assert depth.min() >= 0.0
        assert depth.max() <= 1.0

    def test_dataset_with_val_transforms(self, tmp_path: Path):
        """Test dataset with validation transforms (identity)."""
        npz_path = create_dummy_npz(tmp_path, n_samples=5)
        transform = get_val_transforms()
        dataset = NYUDepthDataset(npz_path, transform=transform)

        rgb, depth = dataset[0]

        # Check shapes
        assert rgb.shape == (3, 240, 320)
        assert depth.shape == (1, 240, 320)

        # Check value ranges
        assert rgb.min() >= 0.0
        assert rgb.max() <= 1.0
        assert depth.min() >= 0.0
        assert depth.max() <= 1.0
