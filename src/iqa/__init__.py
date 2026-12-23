"""Intelligent Image Quality Assessment.

Public entry points:
    from iqa.pipeline import assess_folder
    from iqa.config import load_config
"""

from iqa.config import load_config
from iqa.pipeline import assess_folder, assess_image

__all__ = ["load_config", "assess_folder", "assess_image"]
__version__ = "1.0.0"
