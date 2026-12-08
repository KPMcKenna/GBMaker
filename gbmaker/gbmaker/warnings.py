"""Warnings raised by GBMaker.

All warnings use the :class:`GBMakerWarning` category so they can be filtered
without affecting warnings from other packages, e.g.::

    import warnings
    from gbmaker.warnings import GBMakerWarning

    warnings.simplefilter("ignore", GBMakerWarning)
"""

import warnings

from pymatgen.core import Structure


class GBMakerWarning(UserWarning):
    """Category for all warnings raised by GBMaker."""


class Warnings:
    """Helpers that emit GBMaker's standard warnings."""

    @classmethod
    def UnitCell(cls, unit_cell: Structure):
        """Warn that the supplied bulk cell is not the conventional standard cell."""
        warnings.warn(
            "The supplied bulk cell is not the conventional standard cell. The "
            "Miller index is interpreted relative to the conventional standard "
            "cell below; pass relative_to_bulk=True to use the supplied cell "
            "instead:\n"
            f"{unit_cell}",
            GBMakerWarning,
            stacklevel=3,
        )
