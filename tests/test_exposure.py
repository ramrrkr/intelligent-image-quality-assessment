import numpy as np

from iqa.analyzers.exposure import exposure_metrics, is_overexposed


def test_white_image_is_overexposed():
    gray = np.full((60, 60), 255, dtype=np.uint8)
    metrics = exposure_metrics(gray, bright_pixel_value=245)
    assert metrics["bright_pixel_ratio"] == 1.0
    assert is_overexposed(255.0, metrics["bright_pixel_ratio"], 0.18, 220.0)


def test_normal_image_is_not_overexposed(sharp_gray):
    metrics = exposure_metrics(sharp_gray, bright_pixel_value=245)
    mean_brightness = float(np.mean(sharp_gray))
    assert not is_overexposed(mean_brightness, metrics["bright_pixel_ratio"], 0.18, 220.0)


def test_small_bright_spot_is_not_enough_to_flag_overexposure():
    gray = np.full((100, 100), 90, dtype=np.uint8)
    gray[0:5, 0:5] = 255
    metrics = exposure_metrics(gray, bright_pixel_value=245)
    mean_brightness = float(np.mean(gray))
    assert metrics["bright_pixel_ratio"] < 0.18
    assert not is_overexposed(mean_brightness, metrics["bright_pixel_ratio"], 0.18, 220.0)
