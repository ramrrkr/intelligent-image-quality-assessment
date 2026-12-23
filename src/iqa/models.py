"""Plain data objects passed between loaders, analyzers, and reports.

Keeping these as dataclasses (instead of loose dictionaries) makes the
pipeline easier to follow in an interview: every field has a name and a type.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ImageMetrics:
    """Numeric measurements taken from one image. No pass/fail decision yet."""

    path: str
    width: int
    height: int
    mean_brightness: float
    dark_pixel_ratio: float
    bright_pixel_ratio: float
    laplacian_variance: float
    perceptual_hash: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QualityIssue:
    """One reason an image may be unsuitable for training."""

    code: str
    message: str
    value: float
    threshold: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AssessmentResult:
    """Final decision for one image after all checks have run."""

    metrics: ImageMetrics
    issues: list[QualityIssue] = field(default_factory=list)
    quality_score: float = 0.0
    accepted: bool = True
    duplicate_of: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "path": self.metrics.path,
            "accepted": self.accepted,
            "quality_score": round(self.quality_score, 2),
            "duplicate_of": self.duplicate_of,
            "issues": [issue.to_dict() for issue in self.issues],
            "metrics": self.metrics.to_dict(),
        }
        return payload


@dataclass
class FolderReport:
    """Summary of a whole folder assessment."""

    input_dir: str
    total: int
    accepted: int
    rejected: int
    results: list[AssessmentResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_dir": self.input_dir,
            "total": self.total,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "results": [result.to_dict() for result in self.results],
        }
