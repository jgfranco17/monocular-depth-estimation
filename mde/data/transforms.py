"""Data augmentation transforms for depth estimation.

Conservative augmentations designed to reflect realistic indoor sensor noise
and illumination variation. No stylized or distribution-shifting transforms.

All transforms operate on (rgb, depth) tensor pairs:
- RGB: (3, H, W) float32 in [0, 1]
- Depth: (1, H, W) float32 in [0, 1]
"""

import random
from typing import Callable

import torch
import torch.nn.functional as F
from torchvision.transforms import functional as TF


class Compose:
    """Compose multiple transforms for (rgb, depth) pairs.

    Args:
        transforms: List of callables that take (rgb, depth) and return (rgb, depth)
    """

    def __init__(self, transforms: list[Callable]):
        self.transforms = transforms

    def __call__(self, rgb: torch.Tensor, depth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply transforms sequentially.

        Args:
            rgb: (3, H, W) tensor
            depth: (1, H, W) tensor

        Returns:
            Transformed (rgb, depth) tuple
        """
        for transform in self.transforms:
            rgb, depth = transform(rgb, depth)
        return rgb, depth


class RandomHorizontalFlip:
    """Randomly flip RGB and depth horizontally with probability p.

    Args:
        p: Probability of applying flip (default: 0.5)
    """

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, rgb: torch.Tensor, depth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply random horizontal flip.

        Args:
            rgb: (3, H, W) tensor
            depth: (1, H, W) tensor

        Returns:
            Flipped (rgb, depth) or original pair
        """
        if random.random() < self.p:
            rgb = TF.hflip(rgb)
            depth = TF.hflip(depth)
        return rgb, depth


class GaussianBlur:
    """Apply Gaussian blur to RGB image only (not depth).

    Simulates slight camera defocus or motion blur. Conservative kernel sizes
    and sigma values to avoid unrealistic degradation.

    Args:
        kernel_size_range: Range of kernel sizes (min, max), must be odd
        sigma_range: Range of sigma values (min, max)
        p: Probability of applying blur (default: 0.3)
    """

    def __init__(
        self,
        kernel_size_range: tuple[int, int] = (3, 5),
        sigma_range: tuple[float, float] = (0.5, 1.0),
        p: float = 0.3,
    ):
        self.kernel_size_range = kernel_size_range
        self.sigma_range = sigma_range
        self.p = p

    def __call__(self, rgb: torch.Tensor, depth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply Gaussian blur to RGB only.

        Args:
            rgb: (3, H, W) tensor
            depth: (1, H, W) tensor (unchanged)

        Returns:
            (blurred_rgb, depth) tuple
        """
        if random.random() < self.p:
            # Sample kernel size (must be odd)
            kernel_size = random.choice(
                [k for k in range(self.kernel_size_range[0], self.kernel_size_range[1] + 1, 2)]
            )
            # Sample sigma
            sigma = random.uniform(*self.sigma_range)
            # Apply blur
            rgb = TF.gaussian_blur(rgb, kernel_size=[kernel_size, kernel_size], sigma=[sigma])

        return rgb, depth


class ColorJitter:
    """Apply brightness jitter to RGB image only.

    Simulates indoor lighting variation. Conservative range to avoid
    distribution shift.

    Args:
        brightness_range: Brightness factor range (min, max), e.g., (0.85, 1.15)
        p: Probability of applying jitter (default: 0.5)
    """

    def __init__(self, brightness_range: tuple[float, float] = (0.85, 1.15), p: float = 0.5):
        self.brightness_range = brightness_range
        self.p = p

    def __call__(self, rgb: torch.Tensor, depth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply brightness jitter to RGB only.

        Args:
            rgb: (3, H, W) tensor
            depth: (1, H, W) tensor (unchanged)

        Returns:
            (jittered_rgb, depth) tuple
        """
        if random.random() < self.p:
            brightness_factor = random.uniform(*self.brightness_range)
            rgb = TF.adjust_brightness(rgb, brightness_factor)
            # Clamp to [0, 1]
            rgb = torch.clamp(rgb, 0.0, 1.0)

        return rgb, depth


class AdditiveGaussianNoise:
    """Add Gaussian noise to RGB image only.

    Simulates sensor noise in low-light conditions. Conservative sigma
    to maintain image quality.

    Args:
        sigma: Standard deviation of Gaussian noise (default: 0.01)
        p: Probability of applying noise (default: 0.3)
    """

    def __init__(self, sigma: float = 0.01, p: float = 0.3):
        self.sigma = sigma
        self.p = p

    def __call__(self, rgb: torch.Tensor, depth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Add Gaussian noise to RGB only.

        Args:
            rgb: (3, H, W) tensor
            depth: (1, H, W) tensor (unchanged)

        Returns:
            (noisy_rgb, depth) tuple
        """
        if random.random() < self.p:
            noise = torch.randn_like(rgb) * self.sigma
            rgb = rgb + noise
            # Clamp to [0, 1]
            rgb = torch.clamp(rgb, 0.0, 1.0)

        return rgb, depth


def get_train_transforms() -> Compose:
    """Get training augmentation pipeline.

    Conservative augmentations reflecting realistic indoor degradation:
    - Random horizontal flip (p=0.5)
    - Gaussian blur (p=0.3, σ=0.5-1.0)
    - Brightness jitter (p=0.5, ±15%)
    - Additive Gaussian noise (p=0.3, σ=0.01)

    Returns:
        Composed transform for (rgb, depth) pairs
    """
    return Compose(
        [
            RandomHorizontalFlip(p=0.5),
            GaussianBlur(kernel_size_range=(3, 5), sigma_range=(0.5, 1.0), p=0.3),
            ColorJitter(brightness_range=(0.85, 1.15), p=0.5),
            AdditiveGaussianNoise(sigma=0.01, p=0.3),
        ]
    )


def get_val_transforms() -> Compose:
    """Get validation transform pipeline.

    No augmentation for validation - identity transform only.

    Returns:
        Identity transform for (rgb, depth) pairs
    """
    return Compose([])  # No augmentation for validation
