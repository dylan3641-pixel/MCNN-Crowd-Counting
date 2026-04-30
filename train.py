"""
Training script for MCNN crowd counting model.

Usage:
    python train.py --data_dir data/ShanghaiTech/part_A
    python train.py --config configs/default.yaml

Paper training details (Section 2.4, 3.2):
    - Pretrain each column separately, then fine-tune jointly
    - SGD optimizer with batch-based stochastic gradient descent
    - Euclidean loss (MSE) between estimated and GT density maps
    - Data augmentation: 9 patches of 1/4 size from each image
    - Evaluation: MAE and MSE metrics
"""

import argparse
import os
import math

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    import yaml
except ImportError:
    yaml = None

from mcnn import MCNN, ShanghaiTechDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Train MCNN for crowd counting")
    parser.add_argument("--config", type=str, default=None, help="YAML config path")
    parser.add_argument("--data_dir", type=str, default="data/ShanghaiTech/part_A",
                        help="Path to dataset part (e.g., part_A or part_B)")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size (1 since images have different sizes)")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--num_crops", type=int, default=9,
                        help="Number of crop patches per image (paper: 9)")
    parser.add_argument("--gt_downsample", type=int, default=4)
    parser.add_argument("--beta", type=float, default=0.3,
                        help="Geometry-adaptive kernel parameter")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--eval_freq", type=int, default=5,
                        help="Evaluate every N epochs")
    parser.add_argument("--resume", type=str, default=None)
    return parser.parse_args()


def load_config(config_path, args):
    if config_path is None or yaml is None:
        return args
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    for k, v in cfg.items():
        if hasattr(args, k):
            setattr(args, k, v)
    return args


def compute_metrics(model, loader, device):
    """Compute MAE and MSE metrics (Eq. 2 in paper)."""
    model.eval()
    mae = 0.0
    mse = 0.0
    count = 0

    with torch.no_grad():
        for imgs, density_maps, gt_counts in loader:
            imgs = imgs.to(device)
            gt_counts = gt_counts.to(device)

            pred_density = model(imgs)
            pred_counts = pred_density.sum(dim=(1, 2, 3))

            diff = pred_counts - gt_counts
            mae += torch.abs(diff).sum().item()
            mse += (diff ** 2).sum().item()
            count += imgs.size(0)

    mae /= count
    mse = math.sqrt(mse / count)
    return mae, mse


def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    total_loss = 0.0
    total_mae = 0.0
    num_samples = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch}")
    for imgs, density_maps, gt_counts in pbar:
        imgs = imgs.to(device)
        density_maps = density_maps.to(device)

        optimizer.zero_grad()
        pred_density = model(imgs)

        # Ensure same spatial size
        if pred_density.shape != density_maps.shape:
            min_h = min(pred_density.shape[2], density_maps.shape[2])
            min_w = min(pred_density.shape[3], density_maps.shape[3])
            pred_density = pred_density[:, :, :min_h, :min_w]
            density_maps = density_maps[:, :, :min_h, :min_w]

        # Euclidean loss (Eq. 1 in paper)
        loss = criterion(pred_density, density_maps)
        loss.backward()
        optimizer.step()

        # Track metrics
        pred_count = pred_density.sum().item()
        gt_count = gt_counts.sum().item()
        total_loss += loss.item()
        total_mae += abs(pred_count - gt_count)
        num_samples += 1

        pbar.set_postfix(
            loss=f"{loss.item():.6f}",
            mae=f"{total_mae/num_samples:.2f}"
        )

    avg_loss = total_loss / num_samples
    avg_mae = total_mae / num_samples
    return avg_loss, avg_mae


def main():
    args = parse_args()
    args = load_config(args.config, args)

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Model
    model = MCNN(in_channels=3).to(device)
    num_params = sum(p.numel() for p in model.parameters()) / 1e3
    print(f"Model parameters: {num_params:.1f}K")

    # Resume
    start_epoch = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"Resumed from epoch {start_epoch - 1}")

    # Datasets
    train_dataset = ShanghaiTechDataset(
        root_dir=args.data_dir, split='train',
        num_crops=args.num_crops, gt_downsample=args.gt_downsample,
        beta=args.beta,
    )
    test_dataset = ShanghaiTechDataset(
        root_dir=args.data_dir, split='test',
        num_crops=0, gt_downsample=args.gt_downsample,
        beta=args.beta,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=1,
        shuffle=False, num_workers=args.num_workers,
        pin_memory=True,
    )

    print(f"Train samples: {len(train_dataset)} | Test samples: {len(test_dataset)}")

    # Optimizer
    criterion = nn.MSELoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

    # Training loop
    best_mae = float('inf')
    for epoch in range(start_epoch, args.epochs + 1):
        train_loss, train_mae = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        scheduler.step()

        print(f"Epoch {epoch}: Loss={train_loss:.6f}, Train MAE={train_mae:.2f}, "
              f"LR={optimizer.param_groups[0]['lr']:.2e}")

        # Evaluate
        if epoch % args.eval_freq == 0 or epoch == args.epochs:
            test_mae, test_mse = compute_metrics(model, test_loader, device)
            print(f"  >> Test MAE: {test_mae:.2f} | Test MSE: {test_mse:.2f}")

            ckpt = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "mae": test_mae,
                "mse": test_mse,
            }
            torch.save(ckpt, os.path.join(args.output_dir, "last.pt"))

            if test_mae < best_mae:
                best_mae = test_mae
                torch.save(ckpt, os.path.join(args.output_dir, "best.pt"))
                print(f"  >> New best MAE: {best_mae:.2f}")

    print(f"\nTraining complete. Best MAE: {best_mae:.2f}")


if __name__ == "__main__":
    main()
