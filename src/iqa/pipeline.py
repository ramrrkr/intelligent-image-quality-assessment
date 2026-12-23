"""End-to-end assessment pipeline.

Read this file first when studying the project. It shows the order of work:

    load image -> measure -> score -> find duplicates -> accept or reject
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from iqa.analyzers.blur import laplacian_variance
from iqa.analyzers.brightness import brightness_metrics
from iqa.analyzers.duplicates import find_duplicate_groups, perceptual_hash
from iqa.analyzers.exposure import exposure_metrics
from iqa.analyzers.scorer import collect_issues, combined_quality_score
from iqa.config import load_config
from iqa.models import AssessmentResult, FolderReport, ImageMetrics, QualityIssue
from iqa.utils.images import list_image_paths, load_bgr_image, to_grayscale


def measure_image(path: Path, config: dict[str, Any]) -> ImageMetrics:
    """Load one file and compute every metric the later checks need."""
    bgr = load_bgr_image(path)
    gray = to_grayscale(bgr)
    height, width = gray.shape[:2]

    bright = brightness_metrics(gray, config["brightness"]["dark_pixel_value"])
    exposure = exposure_metrics(gray, config["exposure"]["bright_pixel_value"])
    variance = laplacian_variance(gray, config["blur"]["resize_width"])
    image_hash = perceptual_hash(gray)

    return ImageMetrics(
        path=str(path),
        width=width,
        height=height,
        mean_brightness=round(bright["mean_brightness"], 3),
        dark_pixel_ratio=round(bright["dark_pixel_ratio"], 4),
        bright_pixel_ratio=round(exposure["bright_pixel_ratio"], 4),
        laplacian_variance=round(variance, 3),
        perceptual_hash=image_hash,
    )


def assess_image(path: str | Path, config: dict[str, Any] | None = None) -> AssessmentResult:
    """Assess a single image. Duplicate checks need a folder, so they are skipped."""
    cfg = config or load_config()
    metrics = measure_image(Path(path), cfg)
    issues = collect_issues(metrics, cfg)
    score = combined_quality_score(metrics, cfg)

    if score < cfg["quality"]["min_score"] and not any(issue.code == "LOW_QUALITY" for issue in issues):
        issues.append(
            QualityIssue(
                code="LOW_QUALITY",
                message="Combined quality score is below the minimum.",
                value=score,
                threshold=cfg["quality"]["min_score"],
            )
        )

    return AssessmentResult(
        metrics=metrics,
        issues=issues,
        quality_score=score,
        accepted=len(issues) == 0,
    )


def _choose_keeper(group: list[str], results_by_path: dict[str, AssessmentResult]) -> str:
    """Keep the duplicate with the highest quality score, then the larger file."""

    def sort_key(path: str) -> tuple[int, float, int, str]:
        result = results_by_path[path]
        pixels = result.metrics.width * result.metrics.height
        has_other_issues = any(issue.code != "DUPLICATE" for issue in result.issues)
        # Prefer a clean image, then higher score, then larger size.
        return (0 if has_other_issues else 1, result.quality_score, pixels, path)

    return max(group, key=sort_key)


def apply_duplicate_rules(
    results: list[AssessmentResult],
    config: dict[str, Any],
) -> list[AssessmentResult]:
    """Mark extra copies in each near-duplicate cluster as rejected."""
    results_by_path = {result.metrics.path: result for result in results}
    hashes = {result.metrics.path: result.metrics.perceptual_hash for result in results}
    groups = find_duplicate_groups(hashes, config["duplicates"]["max_hamming_distance"])

    for group in groups:
        keeper = _choose_keeper(group, results_by_path)
        for path in group:
            if path == keeper:
                continue
            result = results_by_path[path]
            result.duplicate_of = keeper
            result.issues.append(
                QualityIssue(
                    code="DUPLICATE",
                    message=f"Near-duplicate of {Path(keeper).name}.",
                    value=0.0,
                    threshold=float(config["duplicates"]["max_hamming_distance"]),
                )
            )
            result.accepted = False

    return results


def assess_folder(
    input_dir: str | Path,
    config: dict[str, Any] | None = None,
) -> FolderReport:
    """Assess every supported image in a folder and return a report object."""
    cfg = config or load_config()
    folder = Path(input_dir)
    paths = list_image_paths(folder)

    results: list[AssessmentResult] = []
    for path in paths:
        try:
            results.append(assess_image(path, cfg))
        except ValueError as exc:
            # Unreadable files are rejected instead of crashing the whole batch.
            dummy = ImageMetrics(
                path=str(path),
                width=0,
                height=0,
                mean_brightness=0.0,
                dark_pixel_ratio=0.0,
                bright_pixel_ratio=0.0,
                laplacian_variance=0.0,
                perceptual_hash="0" * 16,
            )
            results.append(
                AssessmentResult(
                    metrics=dummy,
                    issues=[
                        QualityIssue(
                            code="UNREADABLE",
                            message=str(exc),
                            value=0.0,
                            threshold=0.0,
                        )
                    ],
                    quality_score=0.0,
                    accepted=False,
                )
            )

    apply_duplicate_rules(results, cfg)
    accepted = sum(1 for result in results if result.accepted)
    return FolderReport(
        input_dir=str(folder),
        total=len(results),
        accepted=accepted,
        rejected=len(results) - accepted,
        results=results,
    )
