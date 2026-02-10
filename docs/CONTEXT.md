# Guidance Context Sheet

## Project Overview

Monocular Depth Estimation (Low-Resource, Indoor Focus)

### Prime Directive

All design decisions must prioritize predictability, robustness, and deployability over
novelty or architectural complexity. If a proposed change improves numerical metrics but
increases system fragility, memory usage, inference latency, or interpretability cost,
it must be rejected unless the tradeoff is explicitly justified and documented.

### Intent

Build a deployable monocular depth estimation system optimized for indoor environments under
strict compute and memory constraints. The goal is stable, scale-consistent relative depth,
not absolute metric perfection.

This is an engineering-first project, emphasizing:

- robustness
- inference efficiency
- temporal stability
- explainability

The output must be usable in downstream systems (robotics, AR, navigation).

## Hardware & Resource Constraints

When implementing any aspect of the project, consider the following constraints:

- Single consumer GPU (less than 6 GB VRAM)
- Ubuntu Linux
- Training time per experiment: ≤ 2 hours
- Inference target: real-time or near real-time at 320×240 or 384×384
- Mixed precision allowed and encouraged

Mixed-precision training and inference are encouraged, but numerical instability is unacceptable;
any appearance of NaNs, exploding gradients, or silent divergence must immediately halt training
and trigger diagnostic analysis rather than ad-hoc parameter changes.

## Interfaces

### Input

- Single RGB image
- Optional: short RGB frame sequence (2-5 frames, inference-time only)

### Output

- Dense depth map (relative or scale-normalized)
- Optional confidence / uncertainty map
- Stable depth across adjacent frames

## Dataset Assumptions

- Primary: NYU Depth V2
  - Use downsampled resolution
  - Indoor-only
- Augment with synthetic degradation
  - blur
  - low light
  - noise
- No large-scale external pretraining beyond ImageNet

## Architecture Constraints

### Encoder

- MobileNetV3 / EfficientNet-Lite / ResNet-18
- Must fit in < 5M parameters

### Decoder

- Lightweight upsampling blocks
- Skip connections allowed but shallow
- No transformers unless extremely small (token count constrained)

### Loss Design (Critical)

Must incorporate the following:

- Scale-invariant depth loss: log-depth or relative depth loss
- Edge-aware smoothness loss: guided by image gradients
- Optional temporal consistency loss: photometric or depth difference between frames

Absolute depth accuracy is _not_ the primary objective; speed and stability are prioritized.

## Training Strategy

Training objectives must center on scale-invariant depth consistency and edge-aware smoothness.
Loss functions that introduce adversarial behavior, auxiliary networks, or perceptual supervision
are forbidden unless a strong geometric justification is provided. Temporal consistency may be
introduced only after a stable single-frame baseline exists and must be implemented conservatively
without recurrent or memory-heavy mechanisms. Augmentations should reflect realistic indoor sensor
noise and illumination variation; stylized, artistic, or distribution-shifting transformations are
not allowed.

## Evaluation Metrics

### Quantitative

- Abs Rel
- RMSE (secondary)
- Temporal variance (custom metric)

### Qualitative

- Edge sharpness
- Stability across frames
- Failure cases (mirrors, blank walls)

## Non-Goals

- No pursuit of SOTA benchmarks
- No massive architectures
- No external sensor fusion (LiDAR, IMU)
- No online SLAM or mapping

## Deliverables

- Clean PyTorch training pipeline
- Deterministic inference script
- Visualization utilities
- Clear failure case documentation
- Optional ONNX / TorchScript export

## Success Criteria

- Predictable depth behavior
- Stable inference under noise
- Fast enough for real-time-ish use
- Clear understanding of failure modes

## Additional Reminders

Evaluation must follow a strict hierarchy. Visual sanity checks, geometric plausibility,
edge alignment, and temporal stability take precedence over quantitative metrics.

Quantitative depth errors are secondary indicators and must never be optimized in isolation.
Failure cases—including textureless surfaces, reflective materials, low-light scenes, motion
blur, and occlusions—must be actively sought, reproduced, and documented. Failure is
acceptable and expected; lack of failure analysis is not.

Throughout development, the system must remain explainable and debuggable. You are expected
to expose intermediate representations, depth distributions, and qualitative visualizations
that allow a human reviewer to understand model behavior. Black-box optimizations that
obscure causal understanding are disallowed. Any decision that significantly alters
architecture, training regime, dataset composition, or resource usage must be accompanied by
a clear rationale and a rollback plan.

You must not overstate the system's capabilities or claim readiness for safety-critical,
medical, or automotive deployment. Generalization claims must be conservative and explicitly
limited to indoor scenarios similar to the training distribution. The project is considered
successful when the resulting system produces stable, coherent depth maps within resource
limits, exhibits well-understood behavior under stress, and demonstrates disciplined
engineering judgment in every design choice.

If uncertainty arises, default to the simplest solution that can be reasoned about, tested,
and explained. Engineering clarity is more important than marginal performance gains.
