import json
from pathlib import Path

from iqa.io.reports import write_all_reports
from iqa.pipeline import assess_folder


def test_reports_contain_every_image(sample_dir, config, tmp_path: Path):
    report = assess_folder(sample_dir, config)
    output = tmp_path / "out"
    paths = write_all_reports(report, output, copy_images=False)

    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["total"] == report.total
    assert len(payload["results"]) == report.total

    csv_text = paths["csv"].read_text(encoding="utf-8")
    assert "quality_score" in csv_text
    html = paths["html"].read_text(encoding="utf-8")
    assert "Image Quality Assessment Report" in html
    assert "good_sharp.jpg" in html
