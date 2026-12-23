"""Shared fixtures: in-memory images and a temporary sample folder."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from iqa.config import load_config
from iqa.samples import generate_sample_images


@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def sharp_bgr() -> np.ndarray:
    image = np.full((240, 320, 3), 100, dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (140, 180), (20, 200, 240), thickness=-1)
    cv2.circle(image, (230, 110), 50, (30, 30, 220), thickness=-1)
    cv2.putText(image, "QA", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4)
    return image


@pytest.fixture
def sharp_gray(sharp_bgr) -> np.ndarray:
    return cv2.cvtColor(sharp_bgr, cv2.COLOR_BGR2GRAY)


@pytest.fixture
def sample_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "samples"
    generate_sample_images(folder)
    return folder
