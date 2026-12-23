import numpy as np

from iqa.analyzers.brightness import brightness_metrics, histogram, is_dark


def test_dark_image_has_low_mean_and_high_dark_ratio():
    gray = np.full((80, 80), 18, dtype=np.uint8)
    metrics = brightness_metrics(gray, dark_pixel_value=40)
    assert metrics["mean_brightness"] < 25
    assert metrics["dark_pixel_ratio"] > 0.9
    assert is_dark(metrics["mean_brightness"], metrics["dark_pixel_ratio"], 50.0, 0.55)


def test_well_lit_image_is_not_dark(sharp_gray):
    metrics = brightness_metrics(sharp_gray, dark_pixel_value=40)
    assert metrics["mean_brightness"] > 50
    assert not is_dark(metrics["mean_brightness"], metrics["dark_pixel_ratio"], 50.0, 0.55)


def test_histogram_is_normalized():
    gray = np.arange(256, dtype=np.uint8).reshape(16, 16)
    hist = histogram(gray)
    assert hist.shape == (256,)
    assert abs(float(hist.sum()) - 1.0) < 1e-9
    assert hist[0] > 0
    assert hist[255] > 0
