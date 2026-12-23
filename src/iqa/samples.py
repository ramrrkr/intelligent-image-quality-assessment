"""Create synthetic sample images so the project can be demoed without a dataset.

Each defect uses its own scene. Perceptual hashing is designed to ignore
darkness, blur, and resize, so a darkened copy of another sample would also
count as a duplicate. Separate scenes keep the demo table easy to read.

    good_sharp.jpg          -> accepted
    good_sharp_copy.jpg     -> duplicate of good_sharp
    good_sharp_near.jpg     -> near-duplicate (slightly brighter + recompressed)
    dark.jpg                -> DARK
    overexposed.jpg         -> OVEREXPOSED
    blurry.jpg              -> BLURRY
    low_resolution.jpg      -> LOW_RESOLUTION
    good_pattern_b.jpg      -> accepted, different scene
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _scene_a(width: int = 640, height: int = 480) -> np.ndarray:
    """A sharp synthetic scene with shapes and edges."""
    image = np.full((height, width, 3), 90, dtype=np.uint8)
    cv2.rectangle(image, (40, 40), (280, 300), (30, 180, 220), thickness=-1)
    cv2.circle(image, (460, 180), 90, (40, 40, 210), thickness=-1)
    cv2.line(image, (20, 430), (620, 360), (240, 240, 240), thickness=6)
    cv2.putText(image, "IQA", (70, 200), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (255, 255, 255), 6)
    return image


def _scene_b(width: int = 640, height: int = 480) -> np.ndarray:
    """A second sharp scene so duplicate detection has a true negative."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(0, height, 40):
        color = (40, 160, 40) if (y // 40) % 2 == 0 else (20, 90, 180)
        image[y : y + 40, :] = color
    cv2.rectangle(image, (180, 80), (460, 400), (230, 230, 40), thickness=8)
    # Extra high-frequency marks so Laplacian variance clears the blur threshold.
    for x in range(30, width, 18):
        cv2.line(image, (x, 10), (x, height - 10), (250, 250, 250), 1)
    cv2.putText(image, "B", (280, 260), cv2.FONT_HERSHEY_SIMPLEX, 4.0, (10, 10, 10), 8)
    return image


def _scene_c(width: int = 640, height: int = 480) -> np.ndarray:
    """A third layout used for the blurry sample."""
    image = np.full((height, width, 3), 120, dtype=np.uint8)
    cv2.ellipse(image, (320, 240), (180, 110), 25, 0, 360, (20, 90, 200), -1)
    cv2.rectangle(image, (60, 300), (220, 450), (200, 180, 40), -1)
    for i in range(12):
        cv2.circle(image, (40 + i * 50, 50), 12, (255, 255, 255), -1)
    cv2.putText(image, "CAM", (230, 260), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (255, 255, 255), 5)
    return image


def _scene_e(width: int = 640, height: int = 480) -> np.ndarray:
    """Layout used only for the dark sample."""
    image = np.full((height, width, 3), 140, dtype=np.uint8)
    cv2.rectangle(image, (30, 30), (300, 220), (40, 40, 200), -1)
    cv2.rectangle(image, (340, 180), (610, 450), (40, 200, 40), -1)
    cv2.putText(image, "DARK", (180, 280), cv2.FONT_HERSHEY_SIMPLEX, 2.8, (255, 255, 255), 6)
    return image


def _scene_f(width: int = 640, height: int = 480) -> np.ndarray:
    """Layout used only for the overexposed sample."""
    image = np.full((height, width, 3), 160, dtype=np.uint8)
    cv2.circle(image, (160, 160), 100, (30, 180, 240), -1)
    cv2.circle(image, (470, 300), 120, (200, 80, 40), -1)
    cv2.putText(image, "SUN", (230, 260), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (20, 20, 20), 7)
    return image


def _scene_d(width: int = 640, height: int = 480) -> np.ndarray:
    """A fourth layout used for the tiny-resolution sample."""
    image = np.full((height, width, 3), 70, dtype=np.uint8)
    cv2.rectangle(image, (80, 60), (560, 420), (180, 60, 60), 10)
    cv2.line(image, (80, 60), (560, 420), (240, 240, 240), 4)
    cv2.line(image, (560, 60), (80, 420), (240, 240, 240), 4)
    cv2.putText(image, "LOW", (200, 260), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (255, 255, 0), 6)
    return image


def _save_bgr(path: Path, bgr: np.ndarray, quality: int = 92) -> None:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(path, quality=quality)


def generate_sample_images(output_dir: str | Path) -> list[Path]:
    """Write the demo dataset and return the created file paths."""
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)

    sharp = _scene_a()
    overexposed = np.clip(_scene_f().astype(np.int16) + 150, 0, 255).astype(np.uint8)
    overexposed[:280, :] = 255

    paths = {
        "good_sharp.jpg": sharp,
        "good_sharp_copy.jpg": sharp.copy(),
        "good_pattern_b.jpg": _scene_b(),
        "dark.jpg": np.clip(_scene_e().astype(np.float32) * 0.16, 0, 255).astype(np.uint8),
        "overexposed.jpg": overexposed,
        "blurry.jpg": cv2.GaussianBlur(_scene_c(), (31, 31), 0),
        "low_resolution.jpg": cv2.resize(_scene_d(), (64, 48), interpolation=cv2.INTER_AREA),
    }

    written: list[Path] = []
    for name, image in paths.items():
        path = folder / name
        _save_bgr(path, image)
        written.append(path)

    near = np.clip(sharp.astype(np.int16) + 8, 0, 255).astype(np.uint8)
    near_path = folder / "good_sharp_near.jpg"
    _save_bgr(near_path, near, quality=70)
    written.append(near_path)
    return written
