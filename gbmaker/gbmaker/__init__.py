"""GBMaker: build grain boundary, twin and stacking fault cells with pymatgen."""

from importlib.metadata import PackageNotFoundError, version

from gbmaker.grain import Grain, GrainGenerator, IncompatibleMirrorError
from gbmaker.grain_boundary import GrainBoundary, GrainBoundaryGenerator
from gbmaker.warnings import GBMakerWarning

try:
    __version__ = version("gbmaker")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "unknown"

__all__ = [
    "GBMakerWarning",
    "Grain",
    "GrainBoundary",
    "GrainBoundaryGenerator",
    "GrainGenerator",
    "IncompatibleMirrorError",
    "__version__",
]
