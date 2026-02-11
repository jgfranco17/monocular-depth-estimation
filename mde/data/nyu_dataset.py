"""NYU Depth V2 dataset loader for preprocessed data.

This module loads preprocessed .npz files created by scripts/preprocess_nyu.py.
RGB images are stored as uint8 and converted to float32 tensors normalized to [0, 1].
Depth maps are already normalized to [0, 1] relative scale during preprocessing.
"""

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


class NYUDepthDataset(Dataset):
    """NYU Depth V2 dataset for monocular depth estimation.

    Loads preprocessed RGB-D pairs from .npz files. RGB images are normalized
    to [0, 1], depth maps are already in [0, 1] relative scale.

    Args:
        data_path: Path to .npz file (train.npz or val.npz)
        transform: Optional transform to apply to (rgb, depth) pairs
        return_metadata: Whether to return depth normalization metadata

    Attributes:
        rgb: RGB images as uint8 array (N, H, W, 3)
        depth: Depth maps as float32 array (N, H, W), normalized to [0, 1]
        depth_min: Original minimum depth value (meters) before normalization
        depth_max: Original maximum depth value (meters) before normalization
    """

    def __init__(
        self,
        data_path: Path | str,
        transform: Optional[Callable] = None,
        return_metadata: bool = False,
    ):
        """Initialize NYU Depth V2 dataset.

        Args:
            data_path: Path to preprocessed .npz file
            transform: Optional callable transform (rgb_tensor, depth_tensor) -> (rgb, depth)
            return_metadata: If True, __getitem__ returns (rgb, depth, metadata) tuple
        """
        self.data_path = Path(data_path)
        self.transform = transform
        self.return_metadata = return_metadata

        # Load preprocessed data
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {self.data_path}\n"
                f"Run preprocessing script first:\n"
                f"  python scripts/preprocess_nyu.py"
            )

        print(f"Loading dataset from {self.data_path}...")
        data = np.load(self.data_path)

        # Extract arrays
        self.rgb = data["rgb"]  # (N, H, W, 3) uint8
        self.depth = data["depth"]  # (N, H, W) float32, normalized to [0, 1]
        self.depth_min = float(data["depth_min"])  # Original min depth (meters)
        self.depth_max = float(data["depth_max"])  # Original max depth (meters)

        # Validate shapes
        assert self.rgb.ndim == 4, f"Expected RGB shape (N, H, W, 3), got {self.rgb.shape}"
        assert self.depth.ndim == 3, f"Expected depth shape (N, H, W), got {self.depth.shape}"
        assert self.rgb.shape[0] == self.depth.shape[0], "RGB and depth sample counts mismatch"
        assert (
            self.rgb.shape[1:3] == self.depth.shape[1:3]
        ), "RGB and depth spatial dimensions mismatch"

        self.n_samples = self.rgb.shape[0]
        self.height, self.width = self.depth.shape[1], self.depth.shape[2]

        print(f"✓ Loaded {self.n_samples} samples")
        print(f"  Resolution: {self.width}×{self.height}")
        print(f"  Depth range: [{self.depth_min:.4f}, {self.depth_max:.4f}] meters")
        print(f"  Depth normalized to [0, 1] relative scale")

    def __len__(self) -> int:
        """Return number of samples in dataset."""
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor] | tuple:
        """Get a single RGB-D pair.

        Args:
            idx: Sample index

        Returns:
            If return_metadata=False:
                (rgb, depth) where:
                - rgb: (3, H, W) float32 tensor in [0, 1]
                - depth: (1, H, W) float32 tensor in [0, 1]
            If return_metadata=True:
                (rgb, depth, metadata) where metadata is a dict with depth_min and depth_max
        """
        # Load RGB and depth
        rgb_np = self.rgb[idx]  # (H, W, 3) uint8
        depth_np = self.depth[idx]  # (H, W) float32

        # Convert RGB to float32 [0, 1]
        rgb_np = rgb_np.astype(np.float32) / 255.0

        # Convert to torch tensors
        # RGB: (H, W, 3) -> (3, H, W)
        rgb_tensor = torch.from_numpy(rgb_np).permute(2, 0, 1).contiguous()

        # Depth: (H, W) -> (1, H, W)
        depth_tensor = torch.from_numpy(depth_np).unsqueeze(0)

        # Apply transforms if provided
        if self.transform is not None:
            rgb_tensor, depth_tensor = self.transform(rgb_tensor, depth_tensor)

        # Validate output ranges
        assert (
            rgb_tensor.min() >= 0 and rgb_tensor.max() <= 1.0
        ), f"RGB tensor out of range [0, 1]: [{rgb_tensor.min():.4f}, {rgb_tensor.max():.4f}]"
        assert depth_tensor.min() >= 0 and depth_tensor.max() <= 1.0, (
            f"Depth tensor out of range [0, 1]: "
            f"[{depth_tensor.min():.4f}, {depth_tensor.max():.4f}]"
        )

        if self.return_metadata:
            metadata = {"depth_min": self.depth_min, "depth_max": self.depth_max, "index": idx}
            return rgb_tensor, depth_tensor, metadata

        return rgb_tensor, depth_tensor

    def get_depth_statistics(self) -> dict[str, float]:
        """Compute depth statistics across entire dataset.

        Returns:
            Dictionary with depth statistics (min, max, mean, median, std)
        """
        return {
            "min": float(self.depth.min()),
            "max": float(self.depth.max()),
            "mean": float(self.depth.mean()),
            "median": float(np.median(self.depth)),
            "std": float(self.depth.std()),
            "depth_min_meters": self.depth_min,
            "depth_max_meters": self.depth_max,
        }
