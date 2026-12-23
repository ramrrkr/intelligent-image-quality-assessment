"""Near-duplicate detection with perceptual hashing (pHash).

A cryptographic hash (MD5/SHA) changes completely if one pixel changes.
A perceptual hash stays similar when two images LOOK similar, even after
resize, mild compression, or a small brightness shift.

pHash steps:
1. Resize to 32x32 grayscale (throws away fine detail).
2. Compute a 2D Discrete Cosine Transform (DCT). Low frequencies sit in
   the top-left corner and describe the overall structure.
3. Keep the 8x8 low-frequency block (64 numbers).
4. Set a bit to 1 when a value is above the median, else 0.
5. Pack the 64 bits into a hex string.

Two hashes are compared with Hamming distance: the number of bits that
differ. Distance 0 means the hashes match. Distance <= 6 is treated as a
near-duplicate in the default config.
"""

from __future__ import annotations

import cv2
import numpy as np


def perceptual_hash(gray_image: np.ndarray, hash_size: int = 8, highfreq_factor: int = 4) -> str:
    """Return a 64-bit perceptual hash as a 16-character hex string."""
    if gray_image.size == 0:
        raise ValueError("Cannot hash an empty image.")

    image_size = hash_size * highfreq_factor
    resized = cv2.resize(gray_image, (image_size, image_size), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(resized))
    low_freq = dct[:hash_size, :hash_size]

    # Skip the DC term (overall brightness) when computing the median.
    median = float(np.median(low_freq.flatten()[1:]))
    bits = (low_freq > median).flatten()

    bit_string = "".join("1" if bit else "0" for bit in bits)
    width = hash_size * hash_size // 4
    return f"{int(bit_string, 2):0{width}x}"


def hamming_distance(hash_a: str, hash_b: str) -> int:
    """Count differing bits between two hex perceptual hashes."""
    if len(hash_a) != len(hash_b):
        raise ValueError("Hashes must be the same length.")
    return int(bin(int(hash_a, 16) ^ int(hash_b, 16)).count("1"))


def find_duplicate_groups(
    hashes: dict[str, str],
    max_hamming_distance: int,
) -> list[list[str]]:
    """Group image paths whose hashes are within the distance threshold.

    Uses union-find so A~B and B~C puts A, B, and C in one cluster.
    """
    paths = list(hashes.keys())
    parent = {path: path for path in paths}

    def find(path: str) -> str:
        while parent[path] != path:
            parent[path] = parent[parent[path]]
            path = parent[path]
        return path

    def union(left: str, right: str) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for i, path_a in enumerate(paths):
        for path_b in paths[i + 1 :]:
            distance = hamming_distance(hashes[path_a], hashes[path_b])
            if distance <= max_hamming_distance:
                union(path_a, path_b)

    groups: dict[str, list[str]] = {}
    for path in paths:
        groups.setdefault(find(path), []).append(path)

    return [sorted(group) for group in groups.values() if len(group) > 1]
