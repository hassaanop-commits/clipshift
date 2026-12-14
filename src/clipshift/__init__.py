"""clipshift: find audio/transcript misalignment and data problems in speech datasets."""

__version__ = "0.1.0"

from .align import AlignmentResult, Segment, detect_offsets  # noqa: E402
from .manifest import Row, load_manifest, normalize_text  # noqa: E402
from .scan import ScanResult, repair, scan  # noqa: E402

__all__ = [
    "AlignmentResult", "Segment", "detect_offsets", "Row", "load_manifest",
    "normalize_text", "ScanResult", "repair", "scan", "__version__",
]
