"""Blur detection with the variance of the Laplacian.

The Laplacian is a second-derivative filter. It responds strongly to edges:

    sharp image  -> many strong edges -> high Laplacian variance
    blurry image -> smeared edges     -> low Laplacian variance

This is a classic, cheap no-reference sharpness metric (Pech-Pacheco et al.).
It is not perfect: a photo of a blank wall is "sharp" but has few edges, so
the score is low. That is why the pipeline also looks at brightness and
resolution, and why thresholds must be tuned on real data.
"""

from __future__ import annotations

import cv2
import numpy as np

from iqa.utils.images import resize_to_width


def laplacian_variance(gray_image: np.ndarray, resize_width: int = 640) -> float:
    """Return Laplacian variance after optional width normalization."""
    if gray_image.size == 0:
        raise ValueError("Cannot measure blur of an empty image.")

    working = gray_image
    if resize_width and gray_image.shape[1] > resize_width:
        working = resize_to_width(gray_image, resize_width)

    # CV_64F keeps negative responses; variance would be wrong on uint8.
    laplacian = cv2.Laplacian(working, cv2.CV_64F)
    return float(laplacian.var())


def is_blurry(variance: float, threshold: float) -> bool:
    """Lower variance means fewer sharp edges."""
    return variance < threshold
