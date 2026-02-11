"""Preprocess NYU Depth V2 dataset for training.

This script:
1. Loads nyu_depth_v2_labeled.mat using scipy
2. Extracts 1449 RGB-D pairs (640×480 resolution)
3. Downsamples to 320×240 for efficient training
4. Normalizes depth to [0, 1] relative scale
5. Splits into train (1200 samples) and validation (249 samples)
6. Saves as compressed .npz files
7. Logs dataset statistics
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat
from tqdm import tqdm


def preprocess_nyu_depth_v2(
    raw_path: Path,
    output_dir: Path,
    target_size: tuple[int, int] = (320, 240),
    train_split: float = 0.83,  # ~1200/1449
) -> None:
    """Preprocess NYU Depth V2 dataset.

    Args:
        raw_path: Path to nyu_depth_v2_labeled.mat
        output_dir: Directory to save processed .npz files
        target_size: Target resolution (width, height)
        train_split: Fraction of data for training
    """
    print('NYU Depth V2 Preprocessing')
    print('=' * 70)

    # Verify input file exists
    if not raw_path.exists():
        print(f'✗ Error: Input file not found: {raw_path}')
        print(f'\nRun verification script first:')
        print(f'  python scripts/verify_dataset.py')
        sys.exit(1)

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f'Output directory: {output_dir}')

    # Load .mat file
    print(f'\nLoading .mat file (this may take 1-2 minutes)...')
    try:
        data = loadmat(str(raw_path))
    except Exception as e:
        print(f'✗ Error loading .mat file: {e}')
        sys.exit(1)

    # Extract RGB and depth images
    # NYU format: images (H, W, C, N), depths (H, W, N)
    # where N = 1449 samples, H = 480, W = 640
    rgb_images = data['images']  # Shape: (480, 640, 3, 1449)
    depth_images = data['depths']  # Shape: (480, 640, 1449)

    n_samples = rgb_images.shape[3]
    original_height, original_width = rgb_images.shape[0], rgb_images.shape[1]

    print(f'✓ Loaded dataset')
    print(f'  Samples: {n_samples}')
    print(f'  Original resolution: {original_width}×{original_height}')
    print(f'  Target resolution: {target_size[0]}×{target_size[1]}')

    # Compute train/val split
    n_train = int(n_samples * train_split)
    n_val = n_samples - n_train
    print(f'  Train samples: {n_train}')
    print(f'  Val samples: {n_val}')

    # Process all samples
    print(f'\nProcessing {n_samples} samples...')
    processed_rgb = []
    processed_depth = []
    depth_stats = []

    for i in tqdm(range(n_samples), desc='Processing', unit='samples'):
        # Extract sample (note: MATLAB arrays are in different order)
        rgb = rgb_images[:, :, :, i]  # (480, 640, 3)
        depth = depth_images[:, :, i]  # (480, 640)

        # Convert RGB to PIL Image and resize
        rgb_pil = Image.fromarray(rgb)
        rgb_resized = rgb_pil.resize(target_size, Image.Resampling.BILINEAR)
        rgb_array = np.array(rgb_resized, dtype=np.uint8)  # Keep as uint8 to save space

        # Resize depth using PIL
        depth_pil = Image.fromarray(depth.astype(np.float32))
        depth_resized = depth_pil.resize(target_size, Image.Resampling.BILINEAR)
        depth_array = np.array(depth_resized, dtype=np.float32)

        # Store depth statistics before normalization
        depth_stats.append(
            {
                'min': depth_array.min(),
                'max': depth_array.max(),
                'median': np.median(depth_array),
                'mean': np.mean(depth_array),
            }
        )

        processed_rgb.append(rgb_array)
        processed_depth.append(depth_array)

    # Convert to arrays
    processed_rgb = np.array(processed_rgb, dtype=np.uint8)  # (N, H, W, 3)
    processed_depth = np.array(processed_depth, dtype=np.float32)  # (N, H, W)

    # Compute global depth statistics
    print(f'\nDepth statistics (before normalization):')
    all_depths = np.concatenate([d.flatten() for d in processed_depth])
    print(f'  Min depth: {all_depths.min():.4f} m')
    print(f'  Max depth: {all_depths.max():.4f} m')
    print(f'  Median depth: {np.median(all_depths):.4f} m')
    print(f'  Mean depth: {np.mean(all_depths):.4f} m')
    print(f'  10th percentile: {np.percentile(all_depths, 10):.4f} m')
    print(f'  90th percentile: {np.percentile(all_depths, 90):.4f} m')

    # Normalize depth to [0, 1] using global min/max
    # This ensures consistent scale across train/val splits
    global_min = all_depths.min()
    global_max = all_depths.max()
    processed_depth_normalized = (processed_depth - global_min) / (global_max - global_min)

    print(f'\nNormalization:')
    print(f'  Global min: {global_min:.4f} m → 0.0')
    print(f'  Global max: {global_max:.4f} m → 1.0')

    # Split into train and validation
    train_rgb = processed_rgb[:n_train]
    train_depth = processed_depth_normalized[:n_train]
    val_rgb = processed_rgb[n_train:]
    val_depth = processed_depth_normalized[n_train:]

    # Save train split
    train_path = output_dir / 'train.npz'
    print(f'\nSaving training data to {train_path}...')
    np.savez_compressed(
        train_path,
        rgb=train_rgb,
        depth=train_depth,
        depth_min=global_min,
        depth_max=global_max,
    )
    print(f'✓ Saved {len(train_rgb)} training samples')

    # Save validation split
    val_path = output_dir / 'val.npz'
    print(f'Saving validation data to {val_path}...')
    np.savez_compressed(
        val_path, rgb=val_rgb, depth=val_depth, depth_min=global_min, depth_max=global_max
    )
    print(f'✓ Saved {len(val_rgb)} validation samples')

    # Save metadata
    metadata = {
        'n_samples': n_samples,
        'n_train': n_train,
        'n_val': n_val,
        'original_size': (original_width, original_height),
        'target_size': target_size,
        'depth_min': float(global_min),
        'depth_max': float(global_max),
        'depth_median': float(np.median(all_depths)),
        'depth_mean': float(np.mean(all_depths)),
    }
    metadata_path = output_dir / 'metadata.npz'
    np.savez(metadata_path, **metadata)
    print(f'✓ Saved metadata to {metadata_path}')

    print('\n' + '=' * 70)
    print('✓ Preprocessing complete!')
    print(f'\nProcessed files:')
    print(f'  {train_path}')
    print(f'  {val_path}')
    print(f'  {metadata_path}')
    print(f'\nNext step: Start training')
    print(f'  python train.py')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Preprocess NYU Depth V2 dataset')
    parser.add_argument(
        '--raw-path',
        type=Path,
        default=Path('data/nyu_depth_v2/raw/nyu_depth_v2_labeled.mat'),
        help='Path to raw .mat file',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('data/nyu_depth_v2/processed'),
        help='Output directory for processed data',
    )
    parser.add_argument('--width', type=int, default=320, help='Target width (default: 320)')
    parser.add_argument('--height', type=int, default=240, help='Target height (default: 240)')
    args = parser.parse_args()

    preprocess_nyu_depth_v2(
        raw_path=args.raw_path,
        output_dir=args.output_dir,
        target_size=(args.width, args.height),
    )
