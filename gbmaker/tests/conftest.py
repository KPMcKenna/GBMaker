import warnings
from pathlib import Path

import pytest
from pymatgen.core import Structure

from gbmaker.warnings import GBMakerWarning

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture(autouse=True)
def _quiet_gbmaker_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GBMakerWarning)
        yield


@pytest.fixture
def mgo() -> Structure:
    """Conventional rock-salt MgO."""
    return Structure(
        [[4.212, 0, 0], [0, 4.212, 0], [0, 0, 4.212]],
        ["Mg"] * 4 + ["O"] * 4,
        [
            [0, 0, 0],
            [0.5, 0.5, 0],
            [0.5, 0, 0.5],
            [0, 0.5, 0.5],
            [0.5, 0, 0],
            [0, 0.5, 0],
            [0, 0, 0.5],
            [0.5, 0.5, 0.5],
        ],
    )


def example_bulk(name: str) -> Structure:
    return Structure.from_file(EXAMPLES / name / "POSCAR-bulk")
