from iqa.analyzers.scorer import collect_issues, combined_quality_score
from iqa.models import ImageMetrics


def _metrics(**overrides) -> ImageMetrics:
    values = dict(
        path="demo.jpg",
        width=640,
        height=480,
        mean_brightness=120.0,
        dark_pixel_ratio=0.05,
        bright_pixel_ratio=0.01,
        laplacian_variance=250.0,
        perceptual_hash="0123456789abcdef",
    )
    values.update(overrides)
    return ImageMetrics(**values)


def test_good_metrics_produce_no_issues_and_high_score(config):
    metrics = _metrics()
    assert collect_issues(metrics, config) == []
    assert combined_quality_score(metrics, config) >= 80


def test_dark_image_is_flagged_dark_without_a_separate_blur_issue(config):
    metrics = _metrics(mean_brightness=20.0, dark_pixel_ratio=0.9, laplacian_variance=10.0)
    codes = {issue.code for issue in collect_issues(metrics, config)}
    assert "DARK" in codes
    assert "BLURRY" not in codes
    assert combined_quality_score(metrics, config) < config["quality"]["min_score"]


def test_sharp_well_lit_but_low_laplacian_is_blurry(config):
    metrics = _metrics(laplacian_variance=10.0)
    codes = {issue.code for issue in collect_issues(metrics, config)}
    assert codes == {"BLURRY"}


def test_low_resolution_is_flagged(config):
    metrics = _metrics(width=64, height=48)
    codes = {issue.code for issue in collect_issues(metrics, config)}
    assert "LOW_RESOLUTION" in codes
