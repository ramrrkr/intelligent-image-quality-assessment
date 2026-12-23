import cv2
import numpy as np

from iqa.analyzers.duplicates import find_duplicate_groups, hamming_distance, perceptual_hash


def test_identical_images_have_zero_hamming_distance(sharp_gray):
    hash_a = perceptual_hash(sharp_gray)
    hash_b = perceptual_hash(sharp_gray.copy())
    assert hash_a == hash_b
    assert hamming_distance(hash_a, hash_b) == 0
    assert len(hash_a) == 16


def test_near_duplicate_stays_close_after_small_brightness_shift(sharp_gray):
    brighter = np.clip(sharp_gray.astype(np.int16) + 8, 0, 255).astype(np.uint8)
    distance = hamming_distance(perceptual_hash(sharp_gray), perceptual_hash(brighter))
    assert distance <= 6


def test_different_scenes_are_not_duplicates(sharp_gray):
    other = np.zeros_like(sharp_gray)
    other[:, ::20] = 255
    distance = hamming_distance(perceptual_hash(sharp_gray), perceptual_hash(other))
    assert distance > 6


def test_find_duplicate_groups_clusters_matching_hashes():
    hashes = {
        "a.jpg": "ffffffffffffffff",
        "b.jpg": "ffffffffffffffff",
        "c.jpg": "0000000000000000",
    }
    groups = find_duplicate_groups(hashes, max_hamming_distance=0)
    assert groups == [["a.jpg", "b.jpg"]]


def test_resized_copy_is_still_near_duplicate(sharp_gray):
    resized = cv2.resize(sharp_gray, (160, 120), interpolation=cv2.INTER_AREA)
    distance = hamming_distance(perceptual_hash(sharp_gray), perceptual_hash(resized))
    assert distance <= 6
