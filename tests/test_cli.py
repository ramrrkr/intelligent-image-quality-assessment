from pathlib import Path

from iqa.cli import main


def test_generate_samples_and_assess(tmp_path: Path):
    samples = tmp_path / "samples"
    reports = tmp_path / "reports"

    assert main(["generate-samples", "--output", str(samples)]) == 0
    assert (samples / "good_sharp.jpg").exists()

    assert main(["assess", "--input", str(samples), "--output", str(reports), "--copy"]) == 0
    assert (reports / "report.json").exists()
    assert (reports / "report.csv").exists()
    assert (reports / "report.html").exists()
    assert (reports / "accepted").exists()
    assert (reports / "rejected").exists()
    assert any((reports / "accepted").iterdir())
    assert any((reports / "rejected").iterdir())
