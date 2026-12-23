from pathlib import Path

from iqa.pipeline import assess_folder, assess_image


def _by_name(report):
    return {Path(result.metrics.path).name: result for result in report.results}


def test_assess_image_accepts_sharp_sample(sample_dir, config):
    result = assess_image(sample_dir / "good_sharp.jpg", config)
    assert result.accepted
    assert result.quality_score >= config["quality"]["min_score"]
    assert result.issues == []


def test_folder_assessment_flags_each_planted_problem(sample_dir, config):
    report = assess_folder(sample_dir, config)
    results = _by_name(report)

    accepted_goods = [
        name
        for name in ("good_sharp.jpg", "good_sharp_copy.jpg", "good_sharp_near.jpg")
        if results[name].accepted
    ]
    assert len(accepted_goods) == 1
    assert results["good_pattern_b.jpg"].accepted

    assert not results["dark.jpg"].accepted
    assert any(issue.code == "DARK" for issue in results["dark.jpg"].issues)

    assert not results["overexposed.jpg"].accepted
    assert any(issue.code == "OVEREXPOSED" for issue in results["overexposed.jpg"].issues)

    assert not results["blurry.jpg"].accepted
    assert any(issue.code == "BLURRY" for issue in results["blurry.jpg"].issues)

    assert not results["low_resolution.jpg"].accepted
    assert any(issue.code == "LOW_RESOLUTION" for issue in results["low_resolution.jpg"].issues)

    duplicate_names = {"good_sharp.jpg", "good_sharp_copy.jpg", "good_sharp_near.jpg"}
    rejected_duplicates = [
        name
        for name in duplicate_names
        if any(issue.code == "DUPLICATE" for issue in results[name].issues)
    ]
    # The keeper stays accepted; the extra copies are marked duplicate.
    assert len(rejected_duplicates) == 2
    assert report.accepted == 2
    assert report.rejected == 6


def test_unreadable_file_is_rejected(tmp_path, config):
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"this is not an image")
    report = assess_folder(tmp_path, config)
    assert report.total == 1
    assert report.results[0].accepted is False
    assert report.results[0].issues[0].code == "UNREADABLE"
