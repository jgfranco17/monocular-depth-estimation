# Monocular Depth Estimation

A low-resource, indoor-focused monocular depth estimation system built for deployment under
strict compute and memory constraints. This project prioritizes stability, predictability,
and explainability over benchmark performance.

## Overview

- **Target Environment:** Indoor scenes (NYU Depth V2 dataset)
- **Hardware Constraints:** Single consumer GPU (< 6GB VRAM)
- **Model Size:** < 5M parameters
- **Training Time:** ≤ 2 hours per experiment
- **Inference Resolution:** 320×240
- **Architecture:** ResNet-18 encoder + lightweight decoder
- **Output:** Relative depth normalized to [0, 1] (scale-invariant)

## Installation

### Requirements

- Python ≥ 3.12
- CUDA-capable GPU (recommended)
- Ubuntu Linux (tested environment)

### Setup

1. Clone the repository:

    ```bash
    git clone <repository-url>
    cd monocular-depth-estimation
    ```

2. Install dependencies using `uv`:

    ```bash
    uv venv
    uv sync
    ```

## Dataset Preparation

### NYU Depth V2

This project uses the NYU Depth V2 dataset (indoor scenes with RGB-D pairs).

#### Step 1: Download the Dataset

1. Download `nyu_depth_v2_labeled.mat` (~2.8 GB) from the official source

    - [Official](http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat)
    - [Mirror](https://tinyurl.com/nyu-depth-v2-mat)

2. Create the raw data directory and place the file

```bash
mkdir -p data/nyu_depth_v2/raw
# Move the downloaded file to data/nyu_depth_v2/raw/nyu_depth_v2_labeled.mat
```

#### Step 2: Verify Dataset Integrity

Run the verification script to check file size and optional MD5 hash

```bash
python scripts/verify_dataset.py
```

Expected output:

```console
✓ File exists: data/nyu_depth_v2/raw/nyu_depth_v2_labeled.mat
✓ File size: ~2.8 GB
✓ MD5 hash: 694a35c3ba45f6a8bcbb1cab809ea94b (optional)
```

#### Step 3: Preprocess the Dataset

Extract RGB-D pairs, downsample to 320×240, and create train/val splits:

```bash
python scripts/preprocess_nyu.py
```

This will:

- Extract 1449 RGB-D pairs from the `.mat` file
- Downsample images from 640×480 to 320×240
- Normalize depth to [0, 1] relative scale
- Split into train (1200 samples) and val (249 samples)
- Save as `.npz` files in `data/nyu_depth_v2/processed/`
- Log depth statistics (min, max, median)

## Training

Train the baseline model with the default configuration:

```bash
python train.py
```

Training uses:

- Automatic mixed precision (FP16)
- Early stopping (patience=15 epochs on validation Abs Rel)
- Gradient clipping (max_norm=1.0)
- NaN/Inf detection with immediate halt
- TensorBoard logging to `runs/`

Checkpoints are saved to `checkpoints/`:

- `last.pth` - most recent epoch
- `best.pth` - best validation Abs Rel

Monitor training progress:

```bash
tensorboard --logdir runs/
```

## Evaluation

Evaluate the best model on the validation set:

```bash
python eval.py --checkpoint checkpoints/best.pth
```

This computes:

- Abs Rel (primary metric)
- RMSE (secondary metric)
- Saves results to `results.json`
- Generates visualization grids (RGB | predicted | GT | error)

### Failure Case Analysis

Identify and visualize worst-performing samples:

```bash
python scripts/find_failure_cases.py --checkpoint checkpoints/best.pth
```

This extracts the top 5% highest-error samples and saves visualizations to `failures/`.

## Project Structure

```text
monocular-depth-estimation/
├── mde/                          # Main package
│   ├── models/                   # Model architectures
│   │   ├── encoder.py           # ResNet-18 encoder
│   │   ├── decoder.py           # Lightweight decoder
│   │   └── depth_model.py       # Complete depth estimation model
│   ├── data/                     # Data loading
│   │   ├── nyu_dataset.py       # NYU Depth V2 dataset
│   │   └── transforms.py        # Augmentations
│   ├── losses/                   # Loss functions
│   │   ├── scale_invariant.py   # Scale-invariant depth loss
│   │   └── edge_aware_smoothness.py
│   ├── metrics/                  # Evaluation metrics
│   │   └── depth_metrics.py     # Abs Rel, RMSE
│   └── utils/                    # Utilities
│       └── visualization.py     # Depth visualization
├── scripts/                      # Helper scripts
│   ├── verify_dataset.py        # Dataset integrity check
│   ├── preprocess_nyu.py        # Dataset preprocessing
│   └── find_failure_cases.py    # Failure analysis
├── tests/                        # Unit tests
├── data/                         # Datasets (gitignored)
├── checkpoints/                  # Model checkpoints (gitignored)
├── runs/                         # TensorBoard logs (gitignored)
├── failures/                     # Failure case visualizations (gitignored)
├── config.yaml                   # Training configuration
├── train.py                      # Training script
├── eval.py                       # Evaluation script
└── pyproject.toml               # Package dependencies
```

## Configuration

Edit `config.yaml` to modify hyperparameters:

- Model architecture (encoder/decoder parameters)
- Data settings (batch size, augmentation)
- Training (learning rate, epochs, early stopping)
- Loss weights (scale-invariant λ, smoothness weight)

## Baseline Acceptance Criteria

Before proceeding to Phase 2 (temporal consistency, optimization), the baseline must satisfy:

1. **Quantitative:** Validation Abs Rel ≤ 0.20
2. **Qualitative:** Reasonable edge alignment on 20 diverse validation samples
3. **Documentation:** Observed failure modes documented in `docs/FAILURE_CASES.md`

## Design Philosophy

This project emphasizes:

- **Robustness** over novelty
- **Explainability** over black-box optimization
- **Engineering discipline** over benchmark chasing
- **Failure transparency** over performance claims

See `docs/CONTEXT.md` for complete design rationale and constraints.

## License

[Add your license here]
