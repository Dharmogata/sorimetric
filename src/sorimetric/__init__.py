"""sorimetric: Korean-aware ASR evaluation, error analysis and LM/data tools."""

__version__ = "0.1.0"

from .metrics import Report, score
from .normalize import Normalizer, sino_korean, verbalize_numbers

__all__ = ["Normalizer", "Report", "score", "sino_korean", "verbalize_numbers", "__version__"]
