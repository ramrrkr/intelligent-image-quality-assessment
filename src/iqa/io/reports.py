"""Write JSON, CSV, and HTML reports, and optionally copy accepted images."""

from __future__ import annotations

import csv
import json
import shutil
from html import escape
from pathlib import Path

from iqa.models import FolderReport


def write_json_report(report: FolderReport, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")


def write_csv_report(report: FolderReport, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "path",
        "accepted",
        "quality_score",
        "issues",
        "duplicate_of",
        "width",
        "height",
        "mean_brightness",
        "dark_pixel_ratio",
        "bright_pixel_ratio",
        "laplacian_variance",
        "perceptual_hash",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in report.results:
            metrics = result.metrics
            writer.writerow(
                {
                    "path": metrics.path,
                    "accepted": result.accepted,
                    "quality_score": result.quality_score,
                    "issues": ";".join(issue.code for issue in result.issues),
                    "duplicate_of": result.duplicate_of or "",
                    "width": metrics.width,
                    "height": metrics.height,
                    "mean_brightness": metrics.mean_brightness,
                    "dark_pixel_ratio": metrics.dark_pixel_ratio,
                    "bright_pixel_ratio": metrics.bright_pixel_ratio,
                    "laplacian_variance": metrics.laplacian_variance,
                    "perceptual_hash": metrics.perceptual_hash,
                }
            )


def write_html_report(report: FolderReport, output_path: Path) -> None:
    """Write a simple self-contained HTML summary a reviewer can open in a browser."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for result in report.results:
        status = "ACCEPTED" if result.accepted else "REJECTED"
        color = "#166534" if result.accepted else "#991b1b"
        issues = ", ".join(issue.code for issue in result.issues) or "-"
        metrics = result.metrics
        rows.append(
            "<tr>"
            f"<td>{escape(Path(metrics.path).name)}</td>"
            f"<td style='color:{color};font-weight:700'>{status}</td>"
            f"<td>{result.quality_score:.2f}</td>"
            f"<td>{escape(issues)}</td>"
            f"<td>{metrics.mean_brightness:.1f}</td>"
            f"<td>{metrics.laplacian_variance:.1f}</td>"
            f"<td>{metrics.bright_pixel_ratio:.3f}</td>"
            f"<td>{escape(metrics.perceptual_hash)}</td>"
            "</tr>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Image Quality Assessment Report</title>
  <style>
    body {{ font-family: Segoe UI, sans-serif; margin: 24px; color: #111827; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border: 1px solid #d1d5db; padding: 8px; text-align: left; }}
    th {{ background: #f3f4f6; }}
    .summary {{ margin-bottom: 16px; }}
  </style>
</head>
<body>
  <h1>Image Quality Assessment Report</h1>
  <p class="summary">
    Folder: {escape(report.input_dir)}<br>
    Total: {report.total} &nbsp; Accepted: {report.accepted} &nbsp; Rejected: {report.rejected}
  </p>
  <table>
    <thead>
      <tr>
        <th>File</th><th>Decision</th><th>Score</th><th>Issues</th>
        <th>Brightness</th><th>Laplacian var</th><th>Bright ratio</th><th>pHash</th>
      </tr>
    </thead>
    <tbody>
      {''.join(rows)}
    </tbody>
  </table>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")


def copy_split_images(report: FolderReport, output_dir: Path) -> None:
    """Copy accepted images to accepted/ and rejected images to rejected/."""
    accepted_dir = output_dir / "accepted"
    rejected_dir = output_dir / "rejected"
    accepted_dir.mkdir(parents=True, exist_ok=True)
    rejected_dir.mkdir(parents=True, exist_ok=True)

    for result in report.results:
        source = Path(result.metrics.path)
        if not source.exists():
            continue
        destination_dir = accepted_dir if result.accepted else rejected_dir
        shutil.copy2(source, destination_dir / source.name)


def write_all_reports(report: FolderReport, output_dir: Path, copy_images: bool = False) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": output_dir / "report.json",
        "csv": output_dir / "report.csv",
        "html": output_dir / "report.html",
    }
    write_json_report(report, paths["json"])
    write_csv_report(report, paths["csv"])
    write_html_report(report, paths["html"])
    if copy_images:
        copy_split_images(report, output_dir)
    return paths
