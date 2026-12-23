"""Turn raw metrics into a 0-100 quality score and a list of issues.

Each component score is 100 when the metric is comfortably good and falls
toward 0 as the metric approaches (or crosses) its reject threshold.

The combined score is a weighted average. Blur has the highest weight
because a blurry training image hurts a vision model more than a slightly
dark one.
"""

from __future__ import annotations

from typing import Any

from iqa.analyzers.blur import is_blurry
from iqa.analyzers.brightness import is_dark
from iqa.analyzers.exposure import is_overexposed
from iqa.analyzers.resolution import is_low_resolution
from iqa.models import ImageMetrics, QualityIssue


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def brightness_score(mean_brightness: float, dark_mean_threshold: float) -> float:
    """Map mean brightness onto 0-100. Mid-range lighting scores highest."""
    if mean_brightness < dark_mean_threshold:
        return _clamp(100.0 * mean_brightness / max(dark_mean_threshold, 1.0))
    # Very bright images lose points later in the exposure score.
    if mean_brightness > 220:
        return _clamp(100.0 - (mean_brightness - 220.0) * 2.0)
    return 100.0


def blur_score(variance: float, threshold: float) -> float:
    """Variance at 2x the threshold is treated as fully sharp."""
    if threshold <= 0:
        return 100.0
    return _clamp(100.0 * variance / (threshold * 2.0))


def exposure_score(bright_pixel_ratio: float, ratio_threshold: float) -> float:
    if ratio_threshold <= 0:
        return 100.0
    overflow = max(0.0, bright_pixel_ratio - (ratio_threshold * 0.25))
    return _clamp(100.0 * (1.0 - overflow / max(ratio_threshold, 1e-6)))


def resolution_score(width: int, height: int, min_width: int, min_height: int) -> float:
    width_ratio = width / float(max(min_width, 1))
    height_ratio = height / float(max(min_height, 1))
    return _clamp(100.0 * min(width_ratio, height_ratio, 1.0))


def collect_issues(metrics: ImageMetrics, config: dict[str, Any]) -> list[QualityIssue]:
    """Apply hard rules and return every issue that fired."""
    issues: list[QualityIssue] = []
    brightness_cfg = config["brightness"]
    exposure_cfg = config["exposure"]
    blur_cfg = config["blur"]
    resolution_cfg = config["resolution"]

    if is_dark(
        metrics.mean_brightness,
        metrics.dark_pixel_ratio,
        brightness_cfg["dark_mean_threshold"],
        brightness_cfg["dark_pixel_ratio_threshold"],
    ):
        issues.append(
            QualityIssue(
                code="DARK",
                message="Image is too dark for reliable training.",
                value=metrics.mean_brightness,
                threshold=brightness_cfg["dark_mean_threshold"],
            )
        )

    if is_overexposed(
        metrics.mean_brightness,
        metrics.bright_pixel_ratio,
        exposure_cfg["overexposed_ratio_threshold"],
        exposure_cfg["overexposed_mean_threshold"],
    ):
        issues.append(
            QualityIssue(
                code="OVEREXPOSED",
                message="Image has clipped highlights / overexposure.",
                value=metrics.bright_pixel_ratio,
                threshold=exposure_cfg["overexposed_ratio_threshold"],
            )
        )

    already_dark = any(issue.code == "DARK" for issue in issues)
    already_overexposed = any(issue.code == "OVEREXPOSED" for issue in issues)
    # Laplacian variance falls when contrast collapses, even if the lens was
    # in focus. Skip the blur rule on dark / overexposed frames so the report
    # names the lighting problem first. The raw variance is still stored.
    if (
        not already_dark
        and not already_overexposed
        and is_blurry(metrics.laplacian_variance, blur_cfg["laplacian_variance_threshold"])
    ):
        issues.append(
            QualityIssue(
                code="BLURRY",
                message="Image looks blurry (low Laplacian variance).",
                value=metrics.laplacian_variance,
                threshold=blur_cfg["laplacian_variance_threshold"],
            )
        )

    if is_low_resolution(
        metrics.width,
        metrics.height,
        resolution_cfg["min_width"],
        resolution_cfg["min_height"],
    ):
        issues.append(
            QualityIssue(
                code="LOW_RESOLUTION",
                message="Image is smaller than the minimum training size.",
                value=float(min(metrics.width, metrics.height)),
                threshold=float(min(resolution_cfg["min_width"], resolution_cfg["min_height"])),
            )
        )

    return issues


def combined_quality_score(metrics: ImageMetrics, config: dict[str, Any]) -> float:
    weights = config["quality"]["weights"]
    parts = {
        "brightness": brightness_score(
            metrics.mean_brightness, config["brightness"]["dark_mean_threshold"]
        ),
        "blur": blur_score(
            metrics.laplacian_variance, config["blur"]["laplacian_variance_threshold"]
        ),
        "exposure": exposure_score(
            metrics.bright_pixel_ratio, config["exposure"]["overexposed_ratio_threshold"]
        ),
        "resolution": resolution_score(
            metrics.width,
            metrics.height,
            config["resolution"]["min_width"],
            config["resolution"]["min_height"],
        ),
    }
    total_weight = sum(weights.values()) or 1.0
    score = sum(parts[name] * weights[name] for name in parts) / total_weight
    return round(_clamp(score), 2)
