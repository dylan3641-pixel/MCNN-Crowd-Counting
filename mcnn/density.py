"""
Geometry-Adaptive Density Map Generation.

Reference: Section 2.2 of the paper.

For each annotated head at position x_i, the density is computed as:
    F(x) = sum_i delta(x - x_i) * G_sigma_i(x)

where sigma_i = beta * d_i, and d_i is the average distance to the
k nearest neighbors. This accounts for perspective distortion by
adapting the Gaussian kernel spread to the local crowd density.

Default parameters from paper: beta = 0.3, k = 3
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import KDTree


def generate_density_map(image_shape, points, beta=0.3, k=3):
    """Generate geometry-adaptive crowd density map.

    Args:
        image_shape: (H, W) tuple - spatial dimensions of the image.
        points: (N, 2) numpy array - annotated head positions (y, x).
        beta: Gaussian spread parameter (default 0.3 from paper).
        k: Number of nearest neighbors for distance estimation.

    Returns:
        density_map: (H, W) numpy array - crowd density map.
                     The integral (sum) equals the number of people.
    """
    H, W = image_shape
    density_map = np.zeros((H, W), dtype=np.float32)

    if len(points) == 0:
        return density_map

    points = np.array(points, dtype=np.float32)

    if len(points) == 1:
        # Single point: use fixed sigma
        y, x = int(min(points[0, 0], H - 1)), int(min(points[0, 1], W - 1))
        y, x = max(0, y), max(0, x)
        density_map[y, x] = 1.0
        density_map = gaussian_filter(density_map, sigma=15.0)
        return density_map

    # Build KDTree for nearest neighbor queries
    tree = KDTree(points)

    for i, point in enumerate(points):
        y, x = int(min(point[0], H - 1)), int(min(point[1], W - 1))
        y, x = max(0, y), max(0, x)

        # Query k+1 nearest neighbors (including the point itself)
        k_actual = min(k + 1, len(points))
        distances, _ = tree.query(point, k=k_actual)

        if k_actual > 1:
            # Average distance to k nearest neighbors (exclude self at index 0)
            avg_distance = np.mean(distances[1:])
            sigma = beta * avg_distance
        else:
            sigma = 15.0  # fallback for isolated points

        sigma = max(sigma, 0.5)  # minimum sigma to avoid degenerate Gaussians

        # Place a delta at the head position
        point_map = np.zeros((H, W), dtype=np.float32)
        point_map[y, x] = 1.0

        # Convolve with adaptive Gaussian
        point_density = gaussian_filter(point_map, sigma=sigma)
        density_map += point_density

    return density_map


def generate_fixed_density_map(image_shape, points, sigma=15.0):
    """Generate density map with fixed Gaussian kernel.

    Used for datasets where crowd is not evenly distributed
    (e.g., UCSD dataset, Section 3.4 of paper).

    Args:
        image_shape: (H, W) tuple.
        points: (N, 2) numpy array - head positions (y, x).
        sigma: Fixed Gaussian spread parameter.

    Returns:
        density_map: (H, W) numpy array.
    """
    H, W = image_shape
    density_map = np.zeros((H, W), dtype=np.float32)

    if len(points) == 0:
        return density_map

    for point in points:
        y, x = int(min(point[0], H - 1)), int(min(point[1], W - 1))
        y, x = max(0, y), max(0, x)
        density_map[y, x] += 1.0

    density_map = gaussian_filter(density_map, sigma=sigma)
    return density_map


def downsample_density_map(density_map, factor=4):
    """Downsample density map by a factor while preserving total count.

    The MCNN uses two 2x2 max pooling layers, reducing spatial
    resolution by 1/4. Ground truth density maps must be downsampled
    accordingly (Section 2.3 Remarks).

    Args:
        density_map: (H, W) numpy array.
        factor: Downsampling factor (default 4).

    Returns:
        downsampled: (H/factor, W/factor) numpy array.
    """
    H, W = density_map.shape
    new_H, new_W = H // factor, W // factor

    # Reshape and sum to preserve total count
    density_map_cropped = density_map[:new_H * factor, :new_W * factor]
    downsampled = density_map_cropped.reshape(new_H, factor, new_W, factor).sum(axis=(1, 3))

    return downsampled
