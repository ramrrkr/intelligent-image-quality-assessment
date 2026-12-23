"""Load assessment thresholds from YAML, with safe defaults.

Interview tip: keep magic numbers out of analyzer code. A config file lets
you retune for a new camera without rewriting the math.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "brightness": {
        "dark_mean_threshold": 50.0,
        "dark_pixel_value": 40,
        "dark_pixel_ratio_threshold": 0.55,
    },
    "exposure": {
        "bright_pixel_value": 245,
        "overexposed_ratio_threshold": 0.18,
        "overexposed_mean_threshold": 220.0,
    },
    "blur": {
        "laplacian_variance_threshold": 80.0,
        "resize_width": 640,
    },
    "resolution": {
        "min_width": 128,
        "min_height": 128,
    },
    "duplicates": {
        "max_hamming_distance": 6,
    },
    "quality": {
        "min_score": 55.0,
        "weights": {
            "brightness": 0.25,
            "blur": 0.35,
            "exposure": 0.25,
            "resolution": 0.15,
        },
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Return default thresholds, optionally updated from a YAML file."""
    config = deepcopy(DEFAULT_CONFIG)
    if path is None:
        return config

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}

    if not isinstance(loaded, dict):
        raise ValueError("Config file must contain a YAML mapping at the top level.")

    return _deep_merge(config, loaded)
