# MCNN: Multi-Column CNN for Crowd Counting

PyTorch implementation of **MCNN** from the paper:

> **"Single-Image Crowd Counting via Multi-Column Convolutional Neural Network"**
> Yingying Zhang, Desen Zhou, Siqin Chen, Shenghua Gao, Yi Ma
> CVPR 2016 | [Paper](https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/Zhang_Single-Image_Crowd_Counting_CVPR_2016_paper.pdf)

## Overview

MCNN uses three parallel CNN columns with different filter sizes (7x7, 5x5, 3x3) to capture multi-scale features for crowd density estimation. The model outputs a density map whose integral gives the estimated crowd count.

### Architecture (Figure 3)

```
Input Image
    |
    +---> Column 1 (Large 7x7):  Conv(16)->Pool->Conv(32)->Pool->Conv(16)->Conv(8)
    |
    +---> Column 2 (Medium 5x5): Conv(20)->Pool->Conv(40)->Pool->Conv(20)->Conv(10)
    |
    +---> Column 3 (Small 3x3):  Conv(24)->Pool->Conv(48)->Pool->Conv(24)->Conv(12)
    |
    v
[Concatenate: 30 channels] -> Conv 1x1 -> Density Map (1 channel)
                                              |
                                              v
                                        sum() = Count
```

### Key Features

- **Multi-scale**: Different filter sizes handle varying head sizes due to perspective
- **Geometry-adaptive density maps**: Gaussian kernel spread adapts to local crowd density using k-nearest neighbor distances
- **Arbitrary input size**: No fixed resolution requirement
- **Transfer learning**: Model trained on one dataset transfers to others

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from mcnn import MCNN
import torch

model = MCNN(in_channels=3)

# Input: (batch, channels, height, width) - arbitrary spatial size
x = torch.randn(1, 3, 480, 640)
density_map = model(x)           # (1, 1, 120, 160) - 1/4 resolution
count = density_map.sum().item()  # estimated crowd count
```

## Training

### Dataset Preparation

Download [ShanghaiTech dataset](https://github.com/desenzhou/ShanghaiTechDataset) and organize as:

```
data/ShanghaiTech/
    part_A/
        train_data/
            images/       # IMG_1.jpg, IMG_2.jpg, ...
            ground-truth/ # GT_IMG_1.mat, GT_IMG_2.mat, ...
        test_data/
            images/
            ground-truth/
    part_B/
        ...
```

### Run Training

```bash
# ShanghaiTech Part A
python train.py --data_dir data/ShanghaiTech/part_A --epochs 200

# ShanghaiTech Part B
python train.py --data_dir data/ShanghaiTech/part_B --epochs 200

# With config file
python train.py --config configs/default.yaml
```

### Inference

```bash
python inference.py --image test.jpg --checkpoint outputs/best.pt

# With density map visualization
python inference.py --image test.jpg --checkpoint outputs/best.pt --visualize
```

## Results (from paper)

### ShanghaiTech Dataset

| Method | Part A MAE | Part A MSE | Part B MAE | Part B MSE |
|--------|-----------|-----------|-----------|-----------|
| LBP+RR | 303.2 | 371.0 | 59.1 | 81.7 |
| Zhang et al. | 181.8 | 277.7 | 32.0 | 49.8 |
| **MCNN** | **110.2** | **173.2** | **26.4** | **41.3** |

### UCF_CC_50

| Method | MAE | MSE |
|--------|-----|-----|
| Idrees et al. | 419.5 | 541.6 |
| **MCNN** | **377.6** | 509.1 |

### UCSD

| Method | MAE | MSE |
|--------|-----|-----|
| Zhang et al. | 1.60 | 3.31 |
| **MCNN** | **1.07** | **1.35** |

## Density Map Generation

Ground truth density maps are generated using **geometry-adaptive Gaussian kernels**:

```
F(x) = sum_i delta(x - x_i) * G_sigma_i(x)
sigma_i = beta * d_i  (beta=0.3, d_i = avg distance to k nearest neighbors)
```

This adapts the kernel spread to local crowd density, handling perspective distortion without requiring a perspective map.

## Project Structure

```
MCNN-Crowd-Counting/
├── mcnn/
│   ├── __init__.py
│   ├── model.py        # MCNN architecture (3-column CNN)
│   ├── density.py      # Geometry-adaptive density map generation
│   └── dataset.py      # ShanghaiTech dataset loader
├── train.py            # Training script
├── inference.py        # Inference with visualization
├── configs/
│   └── default.yaml    # Default configuration
├── requirements.txt
└── setup.py
```

## Evaluation Metrics

- **MAE** (Mean Absolute Error): Accuracy of crowd count estimates
- **MSE** (Mean Squared Error): Robustness of estimates

## Citation

```bibtex
@inproceedings{zhang2016single,
    title={Single-Image Crowd Counting via Multi-Column Convolutional Neural Network},
    author={Zhang, Yingying and Zhou, Desen and Chen, Siqin and Gao, Shenghua and Ma, Yi},
    booktitle={IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
    year={2016}
}
```

## License

This is an independent reimplementation for educational purposes.
