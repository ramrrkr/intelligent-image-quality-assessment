"""Command-line interface.

Examples:
    python -m iqa generate-samples --output samples
    python -m iqa assess --input samples --output reports --copy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from iqa.config import load_config
from iqa.io.reports import write_all_reports
from iqa.pipeline import assess_folder
from iqa.samples import generate_sample_images


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="iqa",
        description="Screen images for darkness, blur, overexposure, duplicates, and low quality.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    assess = subparsers.add_parser("assess", help="Assess every image in a folder.")
    assess.add_argument("--input", required=True, help="Folder of images to screen.")
    assess.add_argument("--output", default="reports", help="Folder for JSON/CSV/HTML reports.")
    assess.add_argument("--config", default=None, help="Optional YAML config with thresholds.")
    assess.add_argument(
        "--copy",
        action="store_true",
        help="Copy accepted and rejected images into the output folder.",
    )

    samples = subparsers.add_parser("generate-samples", help="Create synthetic demo images.")
    samples.add_argument("--output", default="samples", help="Folder to write sample images.")
    return parser


def _print_summary(report) -> None:
    print(f"Assessed {report.total} image(s) in {report.input_dir}")
    print(f"Accepted: {report.accepted}    Rejected: {report.rejected}")
    print("-" * 72)
    for result in report.results:
        decision = "ACCEPT" if result.accepted else "REJECT"
        issues = ",".join(issue.code for issue in result.issues) or "-"
        name = Path(result.metrics.path).name
        print(f"{decision:6}  {result.quality_score:6.2f}  {name:24}  {issues}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "generate-samples":
        written = generate_sample_images(args.output)
        print(f"Wrote {len(written)} sample image(s) to {args.output}")
        return 0

    if args.command == "assess":
        config_path = args.config
        if config_path is None and Path("config.yaml").exists():
            config_path = "config.yaml"
        config = load_config(config_path)
        report = assess_folder(args.input, config)
        paths = write_all_reports(report, Path(args.output), copy_images=args.copy)
        _print_summary(report)
        print("-" * 72)
        print(f"JSON : {paths['json']}")
        print(f"CSV  : {paths['csv']}")
        print(f"HTML : {paths['html']}")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
