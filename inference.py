"""
Inference script for MCNN crowd counting.

Usage:
    python inference.py --image path/to/image.jpg --checkpoint outputs/best.pt
    python inference.py --image path/to/image.jpg --checkpoint outputs/best.pt --visualize
"""

import argparse

import numpy as np
import torch
from PIL import Image

from mcnn import MCNN


def parse_args():
    parser = argparse.ArgumentParser(description="MCNN Crowd Counting Inference")
    parser.add_argument("--image", type=str, required=True, help="Input image path")
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint")
    parser.add_argument("--visualize", action="store_true",
                        help="Save density map visualization")
    parser.add_argument("--output", type=str, default="output_density.png",
                        help="Output visualization path")
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = MCNN(in_channels=3).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    model.eval()

    # Load and preprocess image
    img = Image.open(args.image).convert('RGB')
    img_np = np.array(img, dtype=np.float32) / 255.0

    # Make dimensions divisible by 4
    H, W = img_np.shape[:2]
    H = (H // 4) * 4
    W = (W // 4) * 4
    img_np = img_np[:H, :W]

    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(device)

    # Predict density map
    density_map = model(img_tensor)
    estimated_count = density_map.sum().item()

    print(f"Image: {args.image}")
    print(f"Image size: {W}x{H}")
    print(f"Estimated crowd count: {estimated_count:.1f}")

    # Visualize
    if args.visualize:
        try:
            import matplotlib.pyplot as plt

            density_np = density_map.squeeze().cpu().numpy()

            fig, axes = plt.subplots(1, 2, figsize=(14, 5))

            axes[0].imshow(img_np)
            axes[0].set_title("Input Image")
            axes[0].axis("off")

            im = axes[1].imshow(density_np, cmap='jet')
            axes[1].set_title(f"Density Map (Count: {estimated_count:.1f})")
            axes[1].axis("off")
            plt.colorbar(im, ax=axes[1], fraction=0.046)

            plt.tight_layout()
            plt.savefig(args.output, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to: {args.output}")
            plt.close()
        except ImportError:
            print("matplotlib not installed. Skipping visualization.")


if __name__ == "__main__":
    main()
