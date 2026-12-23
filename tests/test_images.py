from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from iqa.utils.images import list_image_paths, load_bgr_image, to_grayscale


def test_load_bgr_image_converts_rgb_file(tmp_path: Path):
    path = tmp_path / "red.png"
    Image.new("RGB", (10, 8), (255, 0, 0)).save(path)
    bgr = load_bgr_image(path)
    # OpenCV stores blue, green, red. A pure red pixel is (0, 0, 255) in BGR.
    assert bgr.shape == (8, 10, 3)
    assert tuple(int(v) for v in bgr[0, 0]) == (0, 0, 255)


def test_list_image_paths_ignores_non_images(tmp_path: Path):
    Image.new("RGB", (4, 4), (1, 2, 3)).save(tmp_path / "a.jpg")
    (tmp_path / "notes.txt").write_text("skip me", encoding="utf-8")
    paths = list_image_paths(tmp_path)
    assert [path.name for path in paths] == ["a.jpg"]


def test_to_grayscale_returns_single_channel(tmp_path: Path):
    path = tmp_path / "grayish.png"
    Image.new("RGB", (6, 6), (10, 20, 30)).save(path)
    gray = to_grayscale(load_bgr_image(path))
    assert gray.ndim == 2
    assert gray.shape == (6, 6)


def test_missing_folder_raises():
    with pytest.raises(FileNotFoundError):
        list_image_paths(Path("definitely-missing-folder-iqa"))
