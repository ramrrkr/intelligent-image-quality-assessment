"""Dark / underexposed image detection using brightness and histograms.

A histogram counts how many pixels fall into each intensity bucket (0-255).
A dark photo piles most of its mass on the left side of that chart.

Two signals are used together:
1. Mean brightness: the average gray value of the whole image.
2. Dark pixel ratio: the fraction of pixels below a cutoff (default 40).

Mean alone can be fooled by a small bright logo on a black frame. The
histogram ratio catches that "mostly black" case.
"""

from __future__ import annotations

import numpy as np


def brightness_metrics(gray_image: np.ndarray, dark_pixel_value: int = 40) -> dict[str, float]:
    """Return mean brightness and the share of very dark pixels."""
    if gray_image.size == 0:
        raise ValueError("Cannot measure brightness of an empty image.")

    mean_brightness = float(np.mean(gray_image))
    dark_pixel_ratio = float(np.mean(gray_image < dark_pixel_value))
    return {
        "mean_brightness": mean_brightness,
        "dark_pixel_ratio": dark_pixel_ratio,
    }


def histogram(gray_image: np.ndarray, bins: int = 256) -> np.ndarray:
    """Return a normalized intensity histogram (sums to 1.0)."""
    counts, _ = np.histogram(gray_image, bins=bins, range=(0, 256))
    total = counts.sum()
    if total == 0:
        return counts.astype(np.float64)
    return counts.astype(np.float64) / float(total)


def is_dark(
    mean_brightness: float,
    dark_pixel_ratio: float,
    dark_mean_threshold: float,
    dark_pixel_ratio_threshold: float,
) -> bool:
    """An image is dark if it is dim overall OR mostly made of dark pixels."""
    return (
        mean_brightness < dark_mean_threshold
        or dark_pixel_ratio >= dark_pixel_ratio_threshold
    )
