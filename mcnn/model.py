"""
Multi-Column Convolutional Neural Network (MCNN) for Crowd Density Estimation.

Reference: "Single-Image Crowd Counting via Multi-Column Convolutional Neural Network"
(Zhang et al., CVPR 2016)

Architecture (Figure 3 in paper):
    3 parallel CNN columns with different filter sizes (7x7, 5x5, 3x3).
    Outputs are concatenated and mapped to a density map via 1x1 convolution.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ColumnCNN(nn.Module):
    """Single column of the MCNN.

    Structure: Conv -> ReLU -> MaxPool -> Conv -> ReLU -> MaxPool -> Conv -> ReLU -> Conv -> ReLU

    Args:
        in_channels: Number of input channels (1 for grayscale, 3 for RGB).
        kernel_size: Filter size for this column (7, 5, or 3).
        channels: List of output channels for each conv layer.
    """

    def __init__(self, in_channels, kernel_size, channels):
        super().__init__()
        padding = kernel_size // 2  # same padding

        self.conv1 = nn.Conv2d(in_channels, channels[0], kernel_size, padding=padding)
        self.conv2 = nn.Conv2d(channels[0], channels[1], kernel_size, padding=padding)
        self.conv3 = nn.Conv2d(channels[1], channels[2], kernel_size, padding=padding)
        self.conv4 = nn.Conv2d(channels[2], channels[3], kernel_size, padding=padding)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = self.relu(self.conv3(x))
        x = self.relu(self.conv4(x))
        return x


class MCNN(nn.Module):
    """Multi-Column Convolutional Neural Network for crowd density estimation.

    Three parallel CNN columns with different filter sizes capture
    features at different scales, modeling heads of various sizes
    due to perspective distortion.

    Column 1 (Large):  7x7 filters, channels [16, 32, 16, 8]
    Column 2 (Medium): 5x5 filters, channels [20, 40, 20, 10]
    Column 3 (Small):  3x3 filters, channels [24, 48, 24, 12]

    Merged feature maps (8+10+12=30 channels) are mapped to
    a single-channel density map via 1x1 convolution.

    Input: (B, C, H, W) - image (grayscale or RGB)
    Output: (B, 1, H/4, W/4) - estimated crowd density map
           (spatial resolution reduced by 4x due to two 2x2 max pooling layers)
    """

    def __init__(self, in_channels=3):
        super().__init__()

        # Three columns with different filter sizes (paper Figure 3)
        self.column_large = ColumnCNN(in_channels, kernel_size=7, channels=[16, 32, 16, 8])
        self.column_medium = ColumnCNN(in_channels, kernel_size=5, channels=[20, 40, 20, 10])
        self.column_small = ColumnCNN(in_channels, kernel_size=3, channels=[24, 48, 24, 12])

        # 1x1 conv to fuse multi-column features into density map
        # 8 + 10 + 12 = 30 channels merged
        self.fuse = nn.Conv2d(30, 1, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) - input image

        Returns:
            density_map: (B, 1, H/4, W/4) - estimated crowd density map.
                         Integrate (sum) over spatial dimensions to get crowd count.
        """
        # Process through three parallel columns
        out_large = self.column_large(x)
        out_medium = self.column_medium(x)
        out_small = self.column_small(x)

        # Concatenate along channel dimension
        merged = torch.cat([out_large, out_medium, out_small], dim=1)

        # Fuse to single-channel density map
        density_map = self.fuse(merged)

        return density_map

    def count(self, x):
        """Estimate crowd count from input image.

        Args:
            x: (B, C, H, W) - input image

        Returns:
            counts: (B,) - estimated crowd count for each image
        """
        density_map = self.forward(x)
        counts = density_map.sum(dim=(1, 2, 3))
        return counts
