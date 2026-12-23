import cv2
import numpy as np

from iqa.analyzers.blur import is_blurry, laplacian_variance


def test_sharp_image_has_higher_laplacian_variance_than_blurred(sharp_gray):
    blurred = cv2.GaussianBlur(sharp_gray, (31, 31), 0)
    sharp_score = laplacian_variance(sharp_gray, resize_width=640)
    blur_score = laplacian_variance(blurred, resize_width=640)
    assert sharp_score > blur_score
    assert not is_blurry(sharp_score, threshold=80.0)
    assert is_blurry(blur_score, threshold=80.0)


def test_flat_image_has_near_zero_variance():
    gray = np.full((120, 120), 128, dtype=np.uint8)
    assert laplacian_variance(gray) < 1.0
