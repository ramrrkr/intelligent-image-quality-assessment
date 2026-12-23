"""Image loading and color conversion.

Pillow loads files as RGB. OpenCV expects BGR. Mixing those two silently
swaps red and blue, which is a common bug. This module converts once, in
one place, so every analyzer sees the same array layout.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def is_supported_image(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def list_image_paths(folder: Path) -> list[Path]:
    """Return image files in a folder, sorted for stable reports."""
    if not folder.exists():
        raise FileNotFoundError(f"Input folder not found: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Input path is not a folder: {folder}")

    paths = [
        path
        for path in folder.rglob("*")
        if path.is_file() and is_supported_image(path)
    ]
    return sorted(paths)


def load_bgr_image(path: Path) -> np.ndarray:
    """Load an image with Pillow and return an OpenCV-style BGR array."""
    try:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            rgb_array = np.array(rgb)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Could not read image: {path}") from exc

    # Pillow gives RGB; OpenCV math in this project uses BGR.
    return cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)


def to_grayscale(bgr_image: np.ndarray) -> np.ndarray:
    """Convert BGR to a single brightness channel (0-255)."""
    if bgr_image.ndim == 2:
        return bgr_image
    return cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)


def resize_to_width(gray_image: np.ndarray, width: int) -> np.ndarray:
    """Resize while keeping aspect ratio. Used to stabilize blur scores."""
    height, current_width = gray_image.shape[:2]
    if current_width == 0 or current_width == width:
        return gray_image
    scale = width / float(current_width)
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(gray_image, (width, new_height), interpolation=cv2.INTER_AREA)
