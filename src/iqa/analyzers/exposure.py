"""Overexposure detection using the bright tail of the histogram.

Overexposed photos have clipped highlights: large regions sit at or near
255, so detail is gone. The histogram's right-hand tail grows.

We flag overexposure when:
- many pixels are near white, AND
- the image is also bright overall.

The second check avoids rejecting a photo that only has a small lamp or
window in frame.
"""

from __future__ import annotations

import numpy as np


def exposure_metrics(gray_image: np.ndarray, bright_pixel_value: int = 245) -> dict[str, float]:
    """Return the share of near-white pixels."""
    if gray_image.size == 0:
        raise ValueError("Cannot measure exposure of an empty image.")

    bright_pixel_ratio = float(np.mean(gray_image >= bright_pixel_value))
    return {"bright_pixel_ratio": bright_pixel_ratio}


def is_overexposed(
    mean_brightness: float,
    bright_pixel_ratio: float,
    overexposed_ratio_threshold: float,
    overexposed_mean_threshold: float,
) -> bool:
    """True when highlights are clipped and the frame is globally bright."""
    return (
        bright_pixel_ratio >= overexposed_ratio_threshold
        and mean_brightness >= overexposed_mean_threshold
    )
