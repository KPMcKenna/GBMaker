"""Grain boundaries: two Grains stacked along the surface normal."""

import warnings
from itertools import product
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

import numpy as np
from numpy.typing import ArrayLike
from pymatgen.core import Lattice, Site, Structure
from pymatgen.util.typing import SpeciesLike

from .grain import (
    MIRROR_TOL,
    Grain,
    GrainGenerator,
    IncompatibleMirrorError,
    _describe_mirror_misfit,
)
from .molecules import MOLECULE_PROPERTY, MoleculeSpec, merge_sites


def _set_grain_thickness(
    grain: Grain,
    bulk_repeats: int,
    thickness: Optional[float],
    hkl_thickness: Optional[float],
):
    """Apply the thickness options shared by the generator to a Grain."""
    if hkl_thickness is not None:
        grain.hkl_thickness = hkl_thickness
    elif thickness is not None:
        grain.thickness = thickness
    else:
        grain.bulk_repeats = bulk_repeats


class GrainBoundaryGenerator:
    """Generate GrainBoundaries for every combination of grain terminations.

    The generator can be iterated over more than once (each loop yields every
    GrainBoundary afresh), indexed with ``len()``, or advanced with ``next()``.
    """

    def __init__(
        self,
        bulk_0: Structure,
        miller_0: ArrayLike,
        bulk_1: Optional[Structure] = None,
        miller_1: Optional[ArrayLike] = None,
        mirror_x: bool = False,
        mirror_y: bool = False,
        mirror_z: bool = False,
        average_lattice: bool = False,
        vacuum: Optional[float] = None,
        translation_vec: Optional[ArrayLike] = None,
        merge_tol: Optional[float] = None,
        reconstruction: Optional[Callable[[Grain, Site], bool]] = None,
        bonds: Optional[Dict[Sequence[SpeciesLike], float]] = None,
        ftol: float = 0.1,
        tol: float = 0.1,
        max_broken_bonds: int = 0,
        symmetrize: bool = False,
        repair: bool = False,
        bulk_repeats: int = 1,
        thickness: Optional[float] = None,
        hkl_thickness: Optional[float] = None,
        orthogonal_c: bool = False,
        relative_to_bulk_0: bool = False,
        relative_to_bulk_1: bool = False,
        molecules: MoleculeSpec = False,
    ):
        """Initialise the generator with either one or two bulk structures.

        Args:
            bulk_0: Bulk structure of the first grain.
            miller_0: Miller index of the boundary plane in the first grain.
            bulk_1: Bulk structure of the second grain (defaults to ``bulk_0``).
            miller_1: Miller index for the second grain (defaults to ``miller_0``).
            mirror_x, mirror_y, mirror_z: Mirror the second grain along x/y/z.
                On an oblique in-plane cell ``mirror_x`` or ``mirror_y`` alone
                is refused when the structure is built; see GrainBoundary.
            average_lattice: Use the average of the two grains' a and b lengths.
            vacuum: Separation (Angstrom) at the periodic-image boundary.
                Defaults to ``translation_vec[2]`` so both boundaries match.
            translation_vec: Cartesian translation (Angstrom) of the second
                grain. ``translation_vec[2]`` is the gap between the grains.
            merge_tol: Merge sites closer than this (Angstrom) in the output.
                Two copies of a molecule overlap if their centres of mass, or
                any of their atoms, are within ``merge_tol``; they are merged
                into one molecule at the average centre of mass, with an
                orientation halfway between the two. A molecule that overlaps
                an atom not in a molecule is removed.
            reconstruction: ``f(grain, site) -> bool``; sites returning False
                are removed. A molecule is removed whole if any of its atoms
                is rejected.
            bonds: ``{(species_1, species_2): max_bond_length}`` used to filter
                (or repair) terminations that break bonds.
            ftol: Tolerance (Angstrom) for grouping atoms into layers when
                finding terminations.
            tol: Tolerance for StructureMatcher when removing duplicate grains.
            max_broken_bonds: Maximum number of bonds a termination may break.
            symmetrize: Only keep grains whose two surfaces can be made
                symmetric, and symmetrize them.
            repair: Repair broken bonds instead of discarding the termination.
            bulk_repeats: Number of oriented unit cells in each grain.
            thickness: Minimum grain thickness in Angstrom (overrides
                ``bulk_repeats``).
            hkl_thickness: Minimum grain thickness in (hkl) plane spacings
                (overrides ``thickness`` and ``bulk_repeats``).
            orthogonal_c: Make the c-vector perpendicular to the boundary plane.
            relative_to_bulk_0, relative_to_bulk_1: Interpret the Miller index
                relative to the supplied cell rather than the conventional
                standard cell.
            molecules: Keep molecules (e.g. organic cations) whole when
                choosing terminations, symmetrizing, reconstructing and
                merging. True finds them automatically; a dict of bond lengths
                defines them explicitly. See GrainGenerator.

        TODO:
          - Moire lattice matching.
          - Rotation.
        """
        self.grains_0 = GrainGenerator(
            bulk_0,
            miller_0,
            bonds,
            ftol,
            tol,
            max_broken_bonds,
            symmetrize,
            repair,
            orthogonal_c,
            relative_to_bulk_0,
            molecules,
        ).get_grains()
        for g in self.grains_0:
            _set_grain_thickness(g, bulk_repeats, thickness, hkl_thickness)

        self.grains_1: Optional[List[Grain]] = None
        if bulk_1 is not None or miller_1 is not None:
            bulk_1 = bulk_1 if bulk_1 is not None else bulk_0
            miller_1 = miller_1 if miller_1 is not None else miller_0
            self.grains_1 = GrainGenerator(
                bulk_1,
                miller_1,
                bonds,
                ftol,
                tol,
                max_broken_bonds,
                symmetrize,
                repair,
                orthogonal_c,
                relative_to_bulk_1,
                molecules,
            ).get_grains()
            for g in self.grains_1:
                _set_grain_thickness(g, bulk_repeats, thickness, hkl_thickness)

        self._gb_kwargs: Dict[str, Any] = dict(
            mirror_x=mirror_x,
            mirror_y=mirror_y,
            mirror_z=mirror_z,
            average_lattice=average_lattice,
            vacuum=vacuum,
            translation_vec=translation_vec,
            merge_tol=merge_tol,
            reconstruction=reconstruction,
        )
        self._iter = iter(self)

    def _make(self, grain_0: Grain, grain_1: Optional[Grain]) -> "GrainBoundary":
        # copies, so GrainBoundaries made by this generator never share Grains
        return GrainBoundary(
            grain_0.copy(),
            None if grain_1 is None else grain_1.copy(),
            **self._gb_kwargs,
        )

    def __iter__(self) -> Iterator["GrainBoundary"]:
        """Iterate over the GrainBoundaries for every pair of terminations."""
        if self.grains_1 is None:
            return (self._make(g, None) for g in self.grains_0)
        return (self._make(g0, g1) for g0, g1 in product(self.grains_0, self.grains_1))

    def __next__(self) -> "GrainBoundary":
        """Return the next GrainBoundary not yet taken with ``next()``."""
        return next(self._iter)

    def __len__(self) -> int:
        """The number of GrainBoundaries this generator yields."""
        return len(self.grains_0) * (1 if self.grains_1 is None else len(self.grains_1))

    def get_grain_boundaries(self) -> List["GrainBoundary"]:
        """Return a list containing all the generated GrainBoundaries."""
        return list(self)

    @classmethod
    def from_file(
        cls,
        filename_0: str,
        miller_0: ArrayLike,
        filename_1: Optional[str] = None,
        miller_1: Optional[ArrayLike] = None,
        mirror_x: bool = False,
        mirror_y: bool = False,
        mirror_z: bool = False,
        average_lattice: bool = False,
        vacuum: Optional[float] = None,
        translation_vec: Optional[ArrayLike] = None,
        merge_tol: Optional[float] = None,
        reconstruction: Optional[Callable[[Grain, Site], bool]] = None,
        bonds: Optional[Dict[Sequence[SpeciesLike], float]] = None,
        ftol: float = 0.1,
        tol: float = 0.1,
        max_broken_bonds: int = 0,
        symmetrize: bool = False,
        repair: bool = False,
        bulk_repeats: int = 1,
        thickness: Optional[float] = None,
        hkl_thickness: Optional[float] = None,
        orthogonal_c: bool = False,
        relative_to_bulk_0: bool = False,
        relative_to_bulk_1: bool = False,
        molecules: MoleculeSpec = False,
    ) -> "GrainBoundaryGenerator":
        """Create the generator from structure files.

        Opens any file that is parsable by pymatgen.core.Structure.from_file.
        An optional second file or second miller index can be supplied to create
        a GrainBoundary with different materials and/or different oriented grains.
        All other arguments are as for ``__init__``.
        """
        bulk_0 = Structure.from_file(filename_0)
        bulk_1 = None if filename_1 is None else Structure.from_file(filename_1)
        return cls(
            bulk_0,
            miller_0,
            bulk_1,
            miller_1,
            mirror_x=mirror_x,
            mirror_y=mirror_y,
            mirror_z=mirror_z,
            average_lattice=average_lattice,
            vacuum=vacuum,
            translation_vec=translation_vec,
            merge_tol=merge_tol,
            reconstruction=reconstruction,
            bonds=bonds,
            ftol=ftol,
            tol=tol,
            max_broken_bonds=max_broken_bonds,
            symmetrize=symmetrize,
            repair=repair,
            bulk_repeats=bulk_repeats,
            thickness=thickness,
            hkl_thickness=hkl_thickness,
            orthogonal_c=orthogonal_c,
            relative_to_bulk_0=relative_to_bulk_0,
            relative_to_bulk_1=relative_to_bulk_1,
            molecules=molecules,
        )


class GrainBoundary:
    """Two Grains stacked along z to form a periodic grain boundary cell.

    ``grain_0`` sits at the bottom of the cell and ``grain_1`` on top of it.
    Because the cell is periodic there are two boundaries: one between the
    grains (gap ``translation_vec[2]``) and one between ``grain_1`` and the
    periodic image of ``grain_0`` (gap ``vacuum``).

    Note that the mirror and translation settings are stored on ``grain_1``,
    and ``orthogonal_c`` on both Grains, so the Grains passed in are modified.
    Pass ``grain.copy()`` if you want to keep the original unchanged.

    Both grains share one in-plane cell (that of ``grain_0``). A mirror that
    is not a symmetry of a grain's in-plane lattice (``mirror_x`` or
    ``mirror_y`` alone on an oblique cell, see ``Grain.mirror_mismatch``) gives
    that grain a different in-plane cell, and ``get_structure()`` raises
    :class:`IncompatibleMirrorError` instead of breaking the bonds across the
    cell edge or shearing the grain, unless the two grains' mirrored cells
    coincide (e.g. both grains carry the same in-plane mirror) or differ by at
    most ``mirror_tol``.

    TODO:
      * Lattice matching -> find Moire lattice.
    """

    def __init__(
        self,
        grain_0: Grain,
        grain_1: Optional[Grain] = None,
        mirror_x: Optional[bool] = None,
        mirror_y: Optional[bool] = None,
        mirror_z: Optional[bool] = None,
        average_lattice: bool = False,
        translation_vec: Optional[ArrayLike] = None,
        vacuum: Optional[float] = None,
        merge_tol: Optional[float] = None,
        reconstruction: Optional[Callable[[Grain, Site], bool]] = None,
        mirror_tol: float = MIRROR_TOL,
    ):
        """Initialise the GrainBoundary structure.

        Args:
            grain_0: The bottom grain.
            grain_1: The top grain. Defaults to a copy of ``grain_0``.
            mirror_x, mirror_y, mirror_z: Mirror ``grain_1`` along x/y/z. None
                keeps the setting already on ``grain_1``.
            average_lattice: Use the average of the two grains' a and b lengths
                (for grains with slightly mismatched lattices).
            translation_vec: Cartesian translation (Angstrom) of ``grain_1``.
                The z component is the gap between the top atom of ``grain_0``
                and the bottom atom of ``grain_1``. A 2-vector sets only the
                in-plane translation.
            vacuum: Gap (Angstrom) between the top of ``grain_1`` and the
                periodic image of ``grain_0``. Defaults to ``translation_vec[2]``.
            merge_tol: Merge sites closer than this (Angstrom) in the output.
                Two copies of a molecule overlap if their centres of mass, or
                any of their atoms, are within ``merge_tol``; they are merged
                into one molecule at the average centre of mass, with an
                orientation halfway between the two. A molecule that overlaps
                an atom not in a molecule is removed.
            reconstruction: ``f(grain, site) -> bool``; sites returning False
                are removed. A molecule is removed whole if any of its atoms
                is rejected.
            mirror_tol: Largest change (Angstrom) of a grain's in-plane cell
                that a mirror may cause and still be fitted into the common
                cell (by straining that grain by at most this much over its
                cell). See ``mirror_mismatch``.
        """
        self.grain_0 = grain_0
        # never use the same object for both grains: mirroring grain_1 would
        # also mirror grain_0
        if grain_1 is None or grain_1 is grain_0:
            grain_1 = grain_0.copy()
        self.grain_1 = grain_1
        if mirror_x is not None:
            self.grain_1.mirror_x = mirror_x
        if mirror_y is not None:
            self.grain_1.mirror_y = mirror_y
        if mirror_z is not None:
            self.grain_1.mirror_z = mirror_z
        # If either grain is orthogonal both must be orthogonal_c
        if self.grain_0.orthogonal_c or self.grain_1.orthogonal_c:
            self.orthogonalise_c()
        self._translation_vec = np.zeros(3)
        self.translation_vec = (
            np.zeros(3) if translation_vec is None else translation_vec
        )
        self.vacuum = vacuum
        self.reconstruction = reconstruction
        self.merge_tol = merge_tol
        self.average_lattice = average_lattice
        self.mirror_tol = mirror_tol

    def __repr__(self) -> str:
        return (
            f"GrainBoundary(\n  grain_0={self.grain_0!r},\n"
            f"  grain_1={self.grain_1!r},\n"
            f"  translation_vec={np.round(self.translation_vec, 4).tolist()}, "
            f"vacuum={self.vacuum})"
        )

    @property
    def lattice(self) -> Lattice:
        """The Lattice of the GrainBoundary."""
        vacuum = self.vacuum if self.vacuum is not None else self.translation_vec[2]
        height = (
            self.grain_0.thickness
            + self.grain_1.thickness
            + self.translation_vec[2]
            + vacuum
        )
        lattice = self.grain_0.mirrored_lattice.matrix.copy()
        lattice[2] *= height / lattice[2, 2]
        if self.average_lattice:
            lattice[0] /= self.grain_0.lattice.a
            lattice[0] *= (self.grain_0.lattice.a + self.grain_1.lattice.a) / 2
            lattice[1] /= self.grain_0.lattice.b
            lattice[1] *= (self.grain_0.lattice.b + self.grain_1.lattice.b) / 2
        return Lattice(lattice)

    @property
    def mirror_mismatch(self) -> float:
        """In-plane misfit (Angstrom) that the mirrors leave between the grains.

        0 unless a mirror is not a symmetry of a grain's in-plane lattice
        (``Grain.mirror_mismatch``), e.g. ``mirror_x`` on an oblique cell. Then
        it is the larger of the two grains' ``mirror_mismatch``, or, if that is
        more than ``mirror_tol``, the largest difference between the a and b
        vectors of the two grains' mirrored cells (0 when both grains are
        mirrored onto the same cell). ``get_structure()`` raises
        :class:`IncompatibleMirrorError` if this is larger than ``mirror_tol``.
        """
        own = max(self.grain_0.mirror_mismatch, self.grain_1.mirror_mismatch)
        if own <= self.mirror_tol:
            return own
        cell_0 = self.grain_0.mirrored_lattice.matrix[:2]
        cell_1 = self.grain_1.mirrored_lattice.matrix[:2]
        between = float(np.linalg.norm(cell_1 - cell_0, axis=1).max())
        return between if between <= self.mirror_tol else own

    def check_mirrors(self):
        """Raise IncompatibleMirrorError if the mirrored grains cannot share a cell.

        Called by ``get_structure()``. A Cartesian mirror is a rigid
        operation, but ``mirror_x`` or ``mirror_y`` alone maps an oblique
        in-plane lattice onto a different (mirror-image) lattice. Wrapping the
        mirrored grain into the common cell would join atoms across the cell
        edge to the wrong periodic images, and mapping it onto the common cell
        would shear it, so neither is done.
        """
        if self.mirror_mismatch <= self.mirror_tol:
            return
        grain, name = max(
            [(self.grain_0, "grain_0"), (self.grain_1, "grain_1")],
            key=lambda pair: pair[0].mirror_mismatch,
        )
        raise IncompatibleMirrorError(
            _describe_mirror_misfit(grain, name)
            + " Both grains must share one periodic in-plane cell, so this "
            "GrainBoundary cannot be built without breaking the bonds that cross "
            "the cell edge or shearing the mirrored grain. GBMaker does not "
            "change the requested orientation or replace the mirror by a "
            f"different operation. mirror_mismatch = {self.mirror_mismatch:.4g} A "
            f"> mirror_tol = {self.mirror_tol:.4g} A. Options: mirror_z, or "
            "mirror_x together with mirror_y (a 180 degree rotation), keep the "
            "cell; an orientation whose in-plane cell is mirror-symmetric about "
            "x or y; or one of the supercells above with mirror_tol raised to its "
            "mismatch, which strains the mirrored grain by that much. The "
            "mirrored grain on its own is still available from "
            "grain.get_structure(), in its mirrored cell."
        )

    @property
    def grain_offset(self) -> np.ndarray:
        """The offset of the second Grain due to the first Grain and z-translation."""
        return (
            (self.grain_0.thickness + self.translation_vec[2])
            / self.lattice.matrix[2, 2]
            * self.lattice.matrix[2]
        )

    @property
    def translation_vec(self) -> np.ndarray:
        """Cartesian vector (Angstrom) to translate the 2nd Grain by.

        Can be modified in place (``gb.translation_vec[2] = 2.0``) or
        reassigned (``gb.translation_vec += [0, 0, 0.5]``).
        """
        return self._translation_vec

    @translation_vec.setter
    def translation_vec(self, v: ArrayLike):
        """Set a vector to translate the 2nd Grain by in cartesian coordinates.

        A 2-vector sets the in-plane translation and keeps the current z gap.
        """
        v = np.array(v, dtype=float).ravel()
        if len(v) == 2:
            v = np.append(v, self._translation_vec[2])
        elif len(v) != 3:
            raise ValueError(f"translation_vec must have 2 or 3 components, got {v}")
        self.grain_1.translation_vec = v
        self._translation_vec = v

    @property
    def fractional_translation_vec(self) -> np.ndarray:
        """In-plane translation of the 2nd Grain as fractions of a and b."""
        return self.lattice.get_fractional_coords([*self._translation_vec[:2], 0.0])[:2]

    @fractional_translation_vec.setter
    def fractional_translation_vec(self, v: ArrayLike):
        """Set the in-plane translation of the 2nd Grain in fractions of a and b.

        With 2 components the z gap between the grains is left unchanged. A
        third component, if given, sets the z gap **in Angstrom** (this matches
        the behaviour of earlier versions, where e.g. ``[0.25, 0, 0]`` set the
        gap to zero).
        """
        v = np.array(v, dtype=float).ravel()
        if len(v) not in (2, 3):
            raise ValueError(
                f"fractional_translation_vec takes 2 or 3 components, got {v}"
            )
        z = self._translation_vec[2] if len(v) == 2 else v[2]
        cart = self.lattice.get_cartesian_coords([v[0], v[1], 0.0])
        self.translation_vec = [cart[0], cart[1], z]

    def orthogonalise_c(self):
        """Orthogonalise the c-vector of the Grains to make symmetric boundaries."""
        self.grain_0.orthogonal_c = True
        self.grain_1.orthogonal_c = True

    def scan(
        self,
        na: int,
        nb: int,
        nc: int = 1,
        da: Optional[float] = None,
        db: Optional[float] = None,
        dc: Optional[float] = None,
        z_on_both_interfaces: bool = True,
    ) -> Iterator[Structure]:
        """Yield grain boundary Structures on a grid of translations of grain_1.

        The step sizes (da, db, dc) are fractions of the respective lattice
        vectors; by default they divide each vector into ``na``, ``nb`` and
        ``nc`` equal steps. Steps along c are applied to both interfaces (the
        vacuum grows by the same amount) unless ``z_on_both_interfaces`` is
        False or ``vacuum`` is None (in which case both interfaces always use
        ``translation_vec[2]``). Translations are relative to the current
        ``translation_vec``, which is restored once the scan finishes.
        """
        da = 1 / na if da is None else da
        db = 1 / nb if db is None else db
        dc = 1 / nc if dc is None else dc
        a = self.lattice.matrix[0] * da
        b = self.lattice.matrix[1] * db
        c = self.lattice.matrix[2] * dc
        tv = self.translation_vec.copy()
        vacuum = self.vacuum
        try:
            for ia, ib, ic in product(range(na), range(nb), range(nc)):
                self.translation_vec = tv + ia * a + ib * b + ic * c
                if z_on_both_interfaces and vacuum is not None:
                    self.vacuum = vacuum + ic * c[2]
                yield self.get_structure()
        finally:
            self.translation_vec = tv
            self.vacuum = vacuum

    def convergence(
        self,
        bulk_repeats_0: Sequence[int],
        bulk_repeats_1: Optional[Sequence[int]] = None,
    ) -> Iterator["GrainBoundary"]:
        """Yield copies of this GrainBoundary with different bulk repeats.

        Useful for converging grain thickness. By default the same sequence is
        used for both Grains, but a second sequence can be supplied. The
        sequences are zipped together, so the longer one is truncated. Zero
        repeats are skipped. This GrainBoundary is left unchanged.
        """
        bulk_repeats_1 = bulk_repeats_0 if bulk_repeats_1 is None else bulk_repeats_1
        for n_0, n_1 in zip(bulk_repeats_0, bulk_repeats_1):
            if n_0 == 0 or n_1 == 0:
                continue
            gb = self.copy()
            gb.grain_0.bulk_repeats = n_0
            gb.grain_1.bulk_repeats = n_1
            yield gb

    def ab_supercell(self, supercell_dimensions: ArrayLike):
        """Create a supercell from the supplied array.

        If 3 dimensions are supplied then the 3rd is set as the bulk repeats for
        both Grains.
        """
        self.grain_0.make_supercell(supercell_dimensions)
        self.grain_1.make_supercell(supercell_dimensions)

    def _place_grain(self, grain: Structure, offset: np.ndarray) -> np.ndarray:
        """Cartesian coordinates of a grain's sites in the GrainBoundary lattice.

        The in-plane fractional coordinates are kept (so the grain stretches with
        ``average_lattice``) and the height above the grain's base is kept in
        Angstrom. The in-plane offset that comes from a tilted c-vector is
        calculated from that height, so non-orthogonal cells are not sheared.
        """
        frac = grain.frac_coords.copy()
        frac[:, 2] = grain.cart_coords[:, 2] / self.lattice.matrix[2, 2]
        return self.lattice.get_cartesian_coords(frac) + offset

    def get_structure(
        self,
    ) -> Structure:
        """Get the pymatgen.core.Structure object for the GrainBoundary.

        Each site gets a ``grain`` site property (0 or 1) saying which grain it
        came from.
        """
        # translation_vec may have been modified in place since it was set
        self.grain_1.translation_vec = self._translation_vec
        self.check_mirrors()
        with warnings.catch_warnings():
            # a mirror that changes a grain's cell was checked above
            warnings.filterwarnings(
                "ignore", message=".*is not a symmetry of the in-plane lattice"
            )
            grain_0 = self.grain_0.get_structure(reconstruction=self.reconstruction)
            grain_1 = self.grain_1.get_structure(reconstruction=self.reconstruction)
        coords_0 = self._place_grain(grain_0, np.zeros(3))
        coords_1 = self._place_grain(grain_1, self.grain_offset)
        site_properties = {
            k: np.concatenate([v, grain_1.site_properties[k]])
            for k, v in grain_0.site_properties.items()
            if k in grain_1.site_properties
        }
        labels_0 = grain_0.site_properties.get(MOLECULE_PROPERTY)
        labels_1 = grain_1.site_properties.get(MOLECULE_PROPERTY)
        if labels_0 is not None or labels_1 is not None:
            # molecule labels must be unique across both grains
            labels_0 = np.array(
                labels_0 if labels_0 is not None else [-1] * len(grain_0), dtype=int
            )
            labels_1 = np.array(
                labels_1 if labels_1 is not None else [-1] * len(grain_1), dtype=int
            )
            offset = labels_0.max() + 1 if len(labels_0) else 0
            labels_1 = np.where(labels_1 >= 0, labels_1 + max(offset, 0), -1)
            site_properties[MOLECULE_PROPERTY] = np.concatenate([labels_0, labels_1])
        site_properties["grain"] = np.concatenate(
            [np.repeat(0, len(grain_0)), np.repeat(1, len(grain_1))]
        )
        grain_boundary = Structure(
            self.lattice,
            np.concatenate([grain_0.species, grain_1.species]),
            np.concatenate([coords_0, coords_1]),
            to_unit_cell=True,
            coords_are_cartesian=True,
            site_properties=site_properties,
        )
        if self.merge_tol is not None:
            grain_boundary = merge_sites(grain_boundary, self.merge_tol)
        return grain_boundary

    def get_sorted_structure(
        self,
        key: Callable[[Site], Any] = lambda s: (
            s.species.average_electroneg,
            s.species_string,
            s.z,
            s.x,
            s.y,
        ),
    ) -> Structure:
        """Get a sorted pymatgen.core.Structure object for the GrainBoundary."""
        gb = self.get_structure()
        gb.sort(key=key)
        return gb

    def copy(self) -> "GrainBoundary":
        """Create an independent copy of the GrainBoundary."""
        return GrainBoundary(
            self.grain_0.copy(),
            self.grain_1.copy(),
            None,
            None,
            None,
            self.average_lattice,
            self.translation_vec,
            self.vacuum,
            self.merge_tol,
            self.reconstruction,
            self.mirror_tol,
        )
