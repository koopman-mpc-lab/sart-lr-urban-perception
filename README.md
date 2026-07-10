# SART-LR

Minimal PyTorch implementation of Sparse Attention Regularized Transformer with Low-Rank Constraint for urban landscape perception modeling.

This repository contains model, baseline, training, evaluation, and figure-preview code only. It does not include Place Pulse 2.0 data, generated checkpoints, manuscript files, or data construction scripts.

## Installation

```bash
pip install -r requirements.txt
```

## Expected Data Format

Prepare split CSV files with the following columns:

```text
city,attribute,image_path_a,image_path_b,label
```

`label=1` means `image_path_a` was judged higher than `image_path_b` for the given perceptual attribute.

## Train

```bash
python train.py --model sart_lr --split_dir splits/random --image_root /path/to/images
```

## Evaluate

```bash
python evaluate.py --model sart_lr --ckpt checkpoints/sart_lr_best.pt --test_csv splits/random/test.csv --image_root /path/to/images --measure_efficiency
```

## Generate Preview Figures

```bash
python plot_figures.py
```

## Repository Contents

- `model.py`: SART-LR model.
- `baselines.py`: Baseline model definitions.
- `dataset.py`: Dataset loader and split helpers.
- `train.py`: Training entry point.
- `evaluate.py`: Evaluation entry point.
- `plot_figures.py`: Manuscript figure preview script.
- `requirements.txt`: Python dependencies.

## Default SART-LR Configuration

- Image size: 224 x 224
- Patch size: 16 x 16
- Embedding dimension: 384
- Encoder depth: 8
- Attention heads: 6
- Attention rank: 32
- Feed-forward rank: 48
- Sparsity weight: 0.05
- Rank regularization weight: 1e-4
