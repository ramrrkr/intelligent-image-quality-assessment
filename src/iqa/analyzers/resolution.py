"""Reject images that are too small to be useful training examples."""

from __future__ import annotations


def is_low_resolution(width: int, height: int, min_width: int, min_height: int) -> bool:
    return width < min_width or height < min_height
