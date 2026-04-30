"""
Dataset loader for ShanghaiTech and other crowd counting datasets.

ShanghaiTech dataset structure:
    ShanghaiTech/
        part_A/
            train_data/
                images/
                    IMG_1.jpg, IMG_2.jpg, ...
                ground-truth/
                    GT_IMG_1.mat, GT_IMG_2.mat, ...
            test_data/
                images/
                ground-truth/
        part_B/
            train_data/
            test_data/

Each .mat file contains 'image_info' with 'location' field
storing annotated head positions as (x, y) coordinates.

Data augmentation (Section 3.2): 9 patches cropped from each image,
each patch is 1/4 size of the original.
"""

import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

try:
    import scipy.io as sio
except ImportError:
    sio = None

try:
    import h5py
except ImportError:
    h5py = None

from .density import generate_density_map, downsample_density_map


class ShanghaiTechDataset(Dataset):
    """ShanghaiTech crowd counting dataset.

    Args:
        root_dir: Path to part_A or part_B directory.
        split: 'train' or 'test'.
        num_crops: Number of random crops per image for augmentation
                   (paper uses 9 for training). Set to 0 for no cropping.
        crop_scale: Fraction of original image for each crop (paper uses 0.5,
                    giving 1/4 area).
        gt_downsample: Downsample factor for ground truth density maps (default 4).
        beta: Geometry-adaptive kernel parameter (paper default 0.3).
    """

    def __init__(self, root_dir, split='train', num_crops=9, crop_scale=0.5,
                 gt_downsample=4, beta=0.3):
        self.root_dir = root_dir
        self.split = split
        self.num_crops = num_crops if split == 'train' else 0
        self.crop_scale = crop_scale
        self.gt_downsample = gt_downsample
        self.beta = beta

        if split == 'train':
            data_dir = os.path.join(root_dir, 'train_data')
        else:
            data_dir = os.path.join(root_dir, 'test_data')

        self.img_dir = os.path.join(data_dir, 'images')
        self.gt_dir = os.path.join(data_dir, 'ground-truth')

        self.img_files = sorted([
            f for f in os.listdir(self.img_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])

    def __len__(self):
        if self.num_crops > 0:
            return len(self.img_files) * self.num_crops
        return len(self.img_files)

    def _load_gt_points(self, img_name):
        """Load ground truth head annotations from .mat file.

        Returns:
            points: (N, 2) array of (y, x) head positions.
        """
        # GT filename: IMG_1.jpg -> GT_IMG_1.mat
        base_name = os.path.splitext(img_name)[0]
        mat_name = f'GT_{base_name}.mat'
        mat_path = os.path.join(self.gt_dir, mat_name)

        if sio is not None and os.path.exists(mat_path):
            mat = sio.loadmat(mat_path)
            # ShanghaiTech format: image_info[0][0][0][0][0] -> (N, 2) array of (x, y)
            points_xy = mat['image_info'][0][0][0][0][0]
            # Convert (x, y) to (y, x) for numpy indexing
            points = points_xy[:, [1, 0]].astype(np.float32)
            return points

        # Try h5py format (some datasets use HDF5)
        if h5py is not None and os.path.exists(mat_path):
            with h5py.File(mat_path, 'r') as f:
                points_xy = np.array(f['image_info']['location'])
                points = points_xy[:, [1, 0]].astype(np.float32)
                return points

        return np.zeros((0, 2), dtype=np.float32)

    def _crop_patch(self, img, points, crop_idx):
        """Crop a random patch from image and adjust point annotations.

        Args:
            img: PIL Image.
            points: (N, 2) array of (y, x) positions.
            crop_idx: Index of the crop (for reproducible random).

        Returns:
            cropped_img: PIL Image.
            cropped_points: (M, 2) array of (y, x) positions within crop.
        """
        W, H = img.size
        crop_h = int(H * self.crop_scale)
        crop_w = int(W * self.crop_scale)

        # Random crop position
        y_start = random.randint(0, H - crop_h)
        x_start = random.randint(0, W - crop_w)

        cropped_img = img.crop((x_start, y_start, x_start + crop_w, y_start + crop_h))

        # Filter and adjust points
        if len(points) > 0:
            mask = (
                (points[:, 0] >= y_start) & (points[:, 0] < y_start + crop_h) &
                (points[:, 1] >= x_start) & (points[:, 1] < x_start + crop_w)
            )
            cropped_points = points[mask].copy()
            cropped_points[:, 0] -= y_start
            cropped_points[:, 1] -= x_start
        else:
            cropped_points = np.zeros((0, 2), dtype=np.float32)

        return cropped_img, cropped_points

    def __getitem__(self, idx):
        if self.num_crops > 0:
            img_idx = idx // self.num_crops
            crop_idx = idx % self.num_crops
        else:
            img_idx = idx
            crop_idx = -1

        img_name = self.img_files[img_idx]
        img_path = os.path.join(self.img_dir, img_name)

        # Load image
        img = Image.open(img_path).convert('RGB')
        points = self._load_gt_points(img_name)

        # Crop if training
        if crop_idx >= 0:
            img, points = self._crop_patch(img, points, crop_idx)

        # Convert image to tensor
        img_np = np.array(img, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)  # (C, H, W)

        # Generate density map
        H, W = img_np.shape[:2]
        density_map = generate_density_map((H, W), points, beta=self.beta)

        # Downsample density map (paper: 1/4 due to two max pooling layers)
        density_map = downsample_density_map(density_map, factor=self.gt_downsample)
        density_tensor = torch.from_numpy(density_map).unsqueeze(0)  # (1, H/4, W/4)

        # Ensure image dimensions are divisible by 4
        _, h, w = img_tensor.shape
        new_h = (h // self.gt_downsample) * self.gt_downsample
        new_w = (w // self.gt_downsample) * self.gt_downsample
        img_tensor = img_tensor[:, :new_h, :new_w]

        count = torch.tensor(len(points), dtype=torch.float32)

        return img_tensor, density_tensor, count
