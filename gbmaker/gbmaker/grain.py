"""Grains: slabs of a bulk crystal cut along a Miller plane."""

import copy
import warnings
from functools import reduce
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

import numpy as np
from numpy.typing import ArrayLike
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import IStructure, Lattice, PeriodicSite, Site, Structure
from pymatgen.core.operations import SymmOp
from pymatgen.core.periodic_table import get_el_sp
from pymatgen.core.surface import Slab, SlabGenerator
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.util.typing import SpeciesLike

from .molecules import (
    MOLECULE_PROPERTY,
    MoleculeSpec,
    label_molecules,
    molecule_centres,
    molecule_groups,
    unwrap_molecule,
)
from .utils import (
    float_gcd,
    mirror_in_plane_cell,
    mirror_supercells,
    orthogonalise,
    rotation,
)
from .warnings import GBMakerWarning, Warnings

#: Default ``mirror_tol`` (Angstrom) of a GrainBoundary: the largest change of
#: the in-plane cell that a mirror may cause before the mirrored grain no
#: longer counts as fitting the boundary's common cell. A Grain also warns when
#: a mirror changes its own cell by more than this.
MIRROR_TOL = 1e-3

#: In-plane cells that differ by less than this (Angstrom) are the same cell.
_SAME_CELL = 1e-8


class IncompatibleMirrorError(ValueError):
    """A mirror is not a symmetry of the in-plane cell the grains must share.

    Raised by ``GrainBoundary.get_structure()`` when ``mirror_x`` or
    ``mirror_y`` (without the other) would give a grain an in-plane lattice
    that differs from the boundary's common cell. Such a grain cannot be put in
    the common periodic cell without breaking the bonds that cross the cell edge
    or straining (shearing) it, so GBMaker refuses rather than change the
    requested operation.
    """


def _mirror_names(mirror: Sequence[bool]) -> str:
    names = [f"mirror_{ax}" for ax, m in zip("xyz", mirror) if m]
    return " + ".join(names) if names else "no mirror"


def _describe_mirror_misfit(grain: "Grain", what: str) -> str:
    """Explain why a grain's in-plane mirror changes its cell."""
    lattice = grain.lattice
    mirrored = grain.mirrored_lattice
    a, b = lattice.matrix[0], lattice.matrix[1]
    ouc = grain.oriented_unit_cell.lattice.matrix
    suggestions = mirror_supercells(ouc, grain._mirror)
    text = (
        f"{_mirror_names(grain._mirror)} is not a symmetry of the in-plane lattice "
        f"of {what} (a = {lattice.a:.3f} A, b = {lattice.b:.3f} A, gamma = "
        f"{lattice.gamma:.2f} deg; 2*b_x/a = {2 * b[0] / a[0]:.4f} is not a whole "
        f"number). The mirrored crystal has the in-plane cell b' = "
        f"({mirrored.matrix[1, 0]:.3f}, {mirrored.matrix[1, 1]:.3f}) A, gamma = "
        f"{mirrored.gamma:.2f} deg: b moves by {grain.mirror_mismatch:.3f} A."
    )
    if suggestions:
        listed = ", ".join(
            f"ab_supercell([{na}, {nb}]) ({mm:.3g} A)" for na, nb, mm in suggestions[:3]
        )
        text += f" Diagonal supercells that reduce this mismatch: {listed}."
    return text


class GrainGenerator(SlabGenerator):
    """Find every distinct termination of a bulk crystal along a Miller plane.

    Iterating over the generator (or calling ``get_grains()``) gives one
    :class:`Grain` per termination, in a fixed order, so a termination can be
    chosen by index. ``next(generator)`` returns them one at a time.

    TODO:
      * Tidy up implementation: slab -> grain, np.ndarray -> ArrayLike, etc
    """

    def __init__(
        self,
        bulk_cell: Structure,
        miller_index: ArrayLike,
        bonds: Optional[Dict[Sequence[SpeciesLike], float]] = None,
        ftol: float = 0.1,
        tol: float = 0.1,
        max_broken_bonds: int = 0,
        symmetrize: bool = False,
        repair: bool = False,
        orthogonal_c: bool = False,
        relative_to_bulk: bool = False,
        molecules: MoleculeSpec = False,
    ):
        """Initialise the GrainGenerator class from any bulk structure.

        The Grain is created with miller index relative to the conventional
        standard structure returned by pymatgen.symmetry.analyzer.SpacegroupAnalyzer.
        This class creates the oriented unit cell from a primitive cell so that the
        returned cell is fairly primitive. Attempts are made to orthogonalise
        the cell without increasing the number of atoms in the oriented unit cell.

        Args:
            bulk_cell: The bulk crystal structure.
            miller_index: The (hkl) plane that forms the grain surfaces.
            bonds: ``{(species_1, species_2): max_bond_length}``. Terminations
                that break more than ``max_broken_bonds`` of these bonds are
                discarded (or repaired if ``repair`` is True).
            ftol: Atoms whose separation along the surface normal is less than
                this (Angstrom) are treated as one layer, which is never cut.
            tol: Length and site tolerance for StructureMatcher when removing
                equivalent terminations.
            max_broken_bonds: Maximum number of broken bonds allowed.
            symmetrize: Keep only grains whose two surfaces can be made
                equivalent by removing atoms, and symmetrize them.
            repair: Repair broken bonds instead of discarding the termination.
            orthogonal_c: Make the c-vector perpendicular to the surface.
            relative_to_bulk: Interpret ``miller_index`` relative to
                ``bulk_cell`` instead of the conventional standard cell.
            molecules: Keep molecules (e.g. the organic cations in a hybrid
                perovskite) whole. ``True`` finds molecules automatically:
                finite groups of atoms containing C or H that are bonded by
                covalent radii (bonds involving metals are ignored). A dict of
                maximum bond lengths, e.g. ``{("C", "N"): 1.5, ("N", "H"):
                1.2}``, defines the bonds explicitly instead (and then any
                finite group counts, not only organic ones). When finding
                terminations each molecule counts as a single point at its
                centre of mass, so a molecule that a termination plane passes
                through is kept whole on the side its centre of mass is on.
                Symmetrizing, reconstruction and merging add or remove whole
                molecules. Each site gets a ``molecule`` property: an index
                that is unique for each molecule in a structure, or -1 for
                atoms that are not in a molecule.
        """
        if relative_to_bulk:
            super().__init__(bulk_cell, miller_index, None, None)
        else:
            sg = SpacegroupAnalyzer(bulk_cell)
            unit_cell = sg.get_conventional_standard_structure()
            # site order and origin do not change the meaning of a Miller
            # index, so only warn when the lattice itself is different
            if not np.allclose(
                unit_cell.lattice.matrix, bulk_cell.lattice.matrix, atol=1e-5
            ):
                Warnings.UnitCell(unit_cell)
            primitive_cell = sg.get_primitive_standard_structure()
            T = sg.get_conventional_to_primitive_transformation_matrix()
            # calculate the miller index relative to the primitive cell
            primitive_miller_index = np.dot(T, miller_index)
            primitive_miller_index /= reduce(float_gcd, primitive_miller_index)
            primitive_miller_index = np.array(
                np.rint(primitive_miller_index), dtype=int
            )
            super().__init__(primitive_cell, primitive_miller_index, None, None)
            # use the conventional standard structure and the supplied miller index
            self.parent = unit_cell
        self.miller_index = np.array(miller_index)
        self.orthogonal_c = orthogonal_c
        self.molecules: List[List[int]] = []
        self._molecule_centres = np.zeros((0, 3))
        if molecules is not None and molecules is not False:
            self.oriented_unit_cell, self.molecules, images = label_molecules(
                self.oriented_unit_cell, molecules
            )
            if not self.molecules:
                warnings.warn(
                    "molecules was set but no molecules were found in the bulk "
                    "structure; terminations are found as normal.",
                    GBMakerWarning,
                    stacklevel=2,
                )
            self._molecule_centres = molecule_centres(
                self.oriented_unit_cell, self.molecules, images
            )
        c_ranges = set() if bonds is None else self._get_c_ranges(bonds)

        grains = []
        for shift in self._calculate_possible_shifts(tol=ftol):
            bonds_broken = 0
            for r in c_ranges:
                if r[0] <= shift <= r[1]:
                    bonds_broken += 1
            grain = self.get_grain(shift)
            if bonds_broken <= max_broken_bonds:
                grains.append(grain)
            elif repair:
                grain.bonds = bonds
                grains.append(grain)

        if symmetrize:
            grains = [g for g in grains if g.can_symmetrize_surfaces(True)]

        match = StructureMatcher(
            ltol=tol,
            stol=tol,
            primitive_cell=False,
            scale=False,
        )
        if len(grains) > 1:
            grains = [grain for grain, *_ in match.group_structures(grains)]
        self._grains: List[Grain] = grains
        self._iter = iter(self._grains)

    def get_grain(self, shift: float = 0.0) -> "Grain":
        """Create a Grain from a fractional shift along c of the oriented unit cell.

        The shift is fractional (not Angstrom, despite what pymatgen's docs say).
        """
        return Grain.from_oriented_unit_cell(
            self.oriented_unit_cell.copy(),
            self.miller_index.copy(),
            shift,
            hkl_spacing=self.parent.lattice.d_hkl(self.miller_index),
            orthogonal_c=self.orthogonal_c,
        )

    def get_grains(self) -> List["Grain"]:
        """Get one Grain for each distinct termination of the oriented unit cell.

        Similar to SlabGenerator.get_slabs() but returns Grains. Grains are
        repaired before they are symmetrized and there is currently no way to
        reverse this order. Each call returns the full list, regardless of how
        many Grains have already been taken with ``next()``.
        """
        return list(self._grains)

    def __len__(self) -> int:
        """The number of distinct terminations found."""
        return len(self._grains)

    def __iter__(self) -> Iterator["Grain"]:
        """Iterate over all the Grains (can be repeated)."""
        return iter(self._grains)

    def __next__(self) -> "Grain":
        """Return the next Grain not yet taken with ``next()``."""
        return next(self._iter)

    @classmethod
    def from_file(
        cls,
        filename: str,
        miller_index: ArrayLike,
        bonds: Optional[Dict[Sequence[SpeciesLike], float]] = None,
        ftol: float = 0.1,
        tol: float = 0.1,
        max_broken_bonds: int = 0,
        symmetrize: bool = False,
        repair: bool = False,
        orthogonal_c: bool = False,
        relative_to_bulk: bool = False,
        molecules: MoleculeSpec = False,
    ) -> "GrainGenerator":
        """Initialise a GrainGenerator from a file containing the bulk structure.

        Takes the same arguments as the __init__ function with the exception of
        filename instead of bulk. This filename is passed to
        pymatgen.core.Structure.from_file() to create the Structure. The supported
        files are the same as those supported by pymatgen.
        """
        return cls(
            Structure.from_file(filename),
            miller_index,
            bonds,
            ftol,
            tol,
            max_broken_bonds,
            symmetrize,
            repair,
            orthogonal_c,
            relative_to_bulk,
            molecules,
        )

    def _calculate_possible_shifts(self, tol: float = 0.1) -> List[float]:
        """Find the fractional c-shifts that give distinct terminations.

        Atoms in the oriented unit cell are grouped into layers along c: two
        atoms are in the same layer when they are separated by a chain of gaps
        (projected onto the surface normal) each smaller than ``tol`` Angstrom.
        This is single-linkage clustering in one periodic dimension. A
        termination plane is placed at the centre of each gap between
        neighbouring layers, so no plane can cut through a layer and every plane
        is at least ``tol / 2`` Angstrom from the nearest atom.

        Returns the shifts (all in [0, 1)) in ascending order, except for the
        cut through the gap that spans the cell boundary, which is placed first
        or last. Its position follows the rule used by GBMaker <= 0.2.0 so that
        the index of each termination (``grains[i]``) is unchanged.

        If molecules are being kept whole, every atom of a molecule is placed
        at the molecule's centre of mass, so molecules count as single points.
        """
        c = np.mod(self.oriented_unit_cell.frac_coords[:, 2], 1.0)
        if len(self._molecule_centres):
            labels = np.array(
                self.oriented_unit_cell.site_properties[MOLECULE_PROPERTY]
            )
            in_molecule = labels >= 0
            c[in_molecule] = self._molecule_centres[labels[in_molecule], 2]
        c = np.sort(c)
        # the position of the next atom up, with the lowest atom wrapped to the top
        c_next = np.append(c[1:], c[0] + 1.0)
        gaps = (c_next - c) * self._proj_height
        midpoints = np.mod((c + c_next) / 2, 1.0)
        is_cut = gaps > tol
        if not np.any(is_cut):
            # every atom is in one layer: cut through the largest (periodic) gap
            return [float(midpoints[np.argmax(gaps)])]
        # gap i lies above atom i; the last gap is the one across the boundary
        inner = [float(m) for m in midpoints[:-1][is_cut[:-1]]]
        if not is_cut[-1]:
            return inner
        wrap = float(midpoints[-1])
        if not inner:
            return [wrap]
        # GBMaker <= 0.2.0 compared midpoints of the lowest atom in each layer:
        # the boundary cut went first if its value folded into [0, 1) was not
        # larger than the first inner value, otherwise last.
        layer_starts = np.flatnonzero(is_cut[:-1]) + 1
        old_wrap = (c[0] + c[layer_starts[-1]]) * 0.5 + 0.5
        if old_wrap >= 1.0:
            old_wrap -= 1
        old_first_inner = (c[0] + c[layer_starts[0]]) * 0.5
        return [wrap, *inner] if old_wrap <= old_first_inner else [*inner, wrap]

    def _get_c_ranges(self, bonds):
        """Ranges of fractional c that a termination plane would break a bond in.

        Reimplementation of a helper removed from pymatgen's SlabGenerator.
        """
        c_ranges = []
        for (s1, s2), bond_dist in bonds.items():
            s1 = get_el_sp(s1)
            s2 = get_el_sp(s2)
            for site in self.oriented_unit_cell:
                if s1 in site.species:
                    for nn in self.oriented_unit_cell.get_neighbors(site, bond_dist):
                        if s2 in nn.species:
                            if nn.frac_coords[2] > 1:
                                c_ranges.append((site.frac_coords[2], 1))
                                c_ranges.append((0, nn.frac_coords[2] - 1))
                            elif nn.frac_coords[2] < 0:
                                c_ranges.append((0, site.frac_coords[2]))
                                c_ranges.append((nn.frac_coords[2] + 1, 1))
                            elif nn.frac_coords[2] != site.frac_coords[2]:
                                c_ranges.append(
                                    (
                                        min(site.frac_coords[2], nn.frac_coords[2]),
                                        max(site.frac_coords[2], nn.frac_coords[2]),
                                    )
                                )
        return c_ranges


class Grain:
    """A slab of bulk crystal with the (hkl) plane in the xy-plane.

    A Grain is built from ``bulk_repeats`` copies of its oriented unit cell
    stacked along c (and ``ab_scale`` copies in-plane), with ``a`` along x and
    the surface normal along z. The lowest atom sits at z = 0. Settings such
    as the thickness, supercell, mirroring and translation are stored on the
    Grain, and ``get_structure()`` builds the pymatgen Structure on request,
    so the settings can be changed at any time.

    ``mirror_x``, ``mirror_y`` and ``mirror_z`` reflect the whole periodic
    grain (x -> -x, y -> -y, or z -> -z followed by a shift that keeps the
    grain above z = 0). ``mirror_z`` and ``mirror_x`` with ``mirror_y`` never
    change the in-plane cell. ``mirror_x`` or ``mirror_y`` alone maps an
    oblique in-plane lattice onto its mirror image, a different lattice;
    ``get_structure()`` then returns the grain in a cell of that mirrored
    lattice (``mirrored_lattice``), so every bond, including bonds across the
    cell edges, keeps its length. See ``mirror_mismatch``.

    Create Grains with :class:`GrainGenerator` or
    :meth:`Grain.from_oriented_unit_cell` rather than ``__init__``.
    """

    def __init__(
        self,
        oriented_unit_cell: Structure,
        miller_index: ArrayLike,
        mirror_x: bool = False,
        mirror_y: bool = False,
        mirror_z: bool = False,
        hkl_spacing: Optional[float] = None,
        bonds: Optional[Dict[Sequence[SpeciesLike], float]] = None,
        orthogonal_c: bool = False,
    ):
        """Initialise the grain from an oriented unit cell and Structure kwargs.

        oriented_unit_cell: A pymatgen Structure contianing the unit cell
                            oriented such that the required millier index is in
                            the ab-plane. This cell should be shifted such that
                            the c = 0 plane is identical as the grain being
                            created.
        mirror_x: Whether to mirror the grain along the x-direction.
        mirror_y: Whether to mirror the grain along the y-direction.
        mirror_z: Whether to mirror the grain along the z-direction.
        hkl_spacing: The separation of the miller index planes for calculating
                     relative thickness.
        bonds: A dictionary of pairs of atomic species and their maximum bond
               length for repairing the surfaces of grains.
        orthogonal_c: Whether to orthogonalise the c-vector.
        """
        self.miller_index = np.array(miller_index)
        self.hkl_spacing = hkl_spacing
        self.oriented_unit_cell = IStructure.from_sites(oriented_unit_cell)
        self.bulk_thickness = self.oriented_unit_cell.lattice.matrix[2, 2]
        self.bulk_repeats = 1
        self.ab_scale = [1, 1]
        self._mirror = np.zeros(3, dtype=bool)
        self.mirror_x = mirror_x
        self.mirror_y = mirror_y
        self.mirror_z = mirror_z
        self._translation_vec = np.zeros(3, dtype=float)
        self._extra_thickness = (
            self.oriented_unit_cell.cart_coords.max(axis=0)[2]
            - self.oriented_unit_cell.lattice.matrix[2, 2]
        )
        self.orthogonal_c = orthogonal_c
        self.bonds = bonds

    def __len__(self) -> int:
        """The number of sites in the structure."""
        # if the attribute '_len' exists then the grain is too be symmetrized
        # and as such does not have a bulk multiple of atoms.
        try:
            return self._len
        except AttributeError:
            ouc_len = (
                self.bulk_repeats
                * np.prod(self.ab_scale)
                * len(self.oriented_unit_cell)
            )
            return ouc_len

    @property
    def symmetrize(self) -> bool:
        """Whether the Grain is to be symmetrized."""
        # if the attribute '_symmetrize' has not been set then this is false.
        try:
            return self._symmetrize
        except AttributeError:
            return False

    @symmetrize.setter
    def symmetrize(self, b: bool):
        """Set whether to symmetrize, checking first that it is possible."""
        # check the surface can be symmetrized before allowing it to be set.
        if b:
            self.can_symmetrize_surfaces(True)
            if not self.symmetrize:
                warnings.warn(
                    "Cannot symmetrize surface.", GBMakerWarning, stacklevel=2
                )
        # if trying to set false delete the attribute '_symmetrize' if it exists.
        elif self.symmetrize:
            self.__delattr__("_symmetrize")

    @property
    def lattice(self) -> Lattice:
        """The lattice of the grain (before repair or symmetrize)."""
        h = self.thickness + 5.0
        lattice = self.oriented_unit_cell.lattice.matrix.copy()
        lattice[0] *= self.ab_scale[0]
        lattice[1] *= self.ab_scale[1]
        lattice[2] *= h / lattice[2, 2]
        if self.orthogonal_c:
            lattice[2, :2] = 0
        return Lattice(lattice)

    @property
    def mirror_mismatch(self) -> float:
        """How far (Angstrom) the requested mirror moves b off the in-plane lattice.

        0 when the mirror maps the in-plane lattice of the grain (including any
        ``ab_scale`` supercell) onto itself: always for ``mirror_z`` alone, for
        ``mirror_x`` with ``mirror_y`` and for no mirror, and for ``mirror_x``
        or ``mirror_y`` alone when ``2 * b_x / a`` is a whole number
        (rectangular, centred-rectangular and hexagonal cells with a along a
        mirror line). Otherwise the mirrored grain has a different in-plane cell
        (``mirrored_lattice``) and this is the distance between b and b', the
        nearest vector of the mirrored lattice with the same y component as b,
        which is also how far apart
        bonded atoms across the b edge would end up if the mirrored atoms were
        kept in the original cell.
        """
        return mirror_in_plane_cell(self.lattice.matrix, self._mirror)[1]

    @property
    def mirrored_lattice(self) -> Lattice:
        """The lattice of the Structure returned by ``get_structure()``.

        This is ``lattice`` (before repair or symmetrize), unless an in-plane
        mirror is not a symmetry of the in-plane lattice (see
        ``mirror_mismatch``). Then a and c are unchanged and b is replaced by
        ``b' = (-b_x + k a, b_y, 0)``, the vector of the mirrored lattice with
        the same y component as b and the nearest x component, where
        ``k = round(2 b_x / a)``. The lattice is always the mirror image of the
        original, but only this basis is returned: if ``k == 0`` (e.g. FAPbI3
        (211), 81.29 -> 98.71 degrees) ``|b'| = |b|`` and gamma becomes
        180 - gamma; if ``k != 0`` both differ (e.g. MgO (310): k = 1,
        |b| 4.207 -> 6.652 A, gamma 57.69 -> 32.31 degrees, not 122.31). The
        cell area is always unchanged.
        """
        lattice = self.lattice
        matrix, mismatch = mirror_in_plane_cell(lattice.matrix, self._mirror)
        if mismatch <= _SAME_CELL:
            return lattice
        return Lattice(matrix)

    @property
    def charge(self) -> Optional[float]:
        """Charge of the structure."""
        # if the unit cell has charge multiply that charge up with the repeats.
        try:
            chg = self.oriented_unit_cell.charge * (self.bulk_repeats + self.symmetrize)
            chg *= np.prod(self.ab_scale)
        except TypeError:
            chg = None
        return chg

    @property
    def sites(self) -> List[PeriodicSite]:
        """List of all the sites in the Grain."""
        return list(self)

    def __iter__(self) -> Iterator[PeriodicSite]:
        return self.get_structure().__iter__()

    def __getitem__(self, ind: int) -> PeriodicSite:
        """Return a specific site when the Grain is indexed."""
        return self.sites[ind]

    @property
    def bonds(self) -> Optional[Dict[Sequence[SpeciesLike], float]]:
        """Dictonary of pairs of atomic species and their maximum bond length."""
        return self._bonds

    @bonds.setter
    def bonds(self, bonds: Optional[Dict[Sequence[SpeciesLike], float]]):
        """Set the maximum bond length between pairs of atoms for repairing."""
        self._bonds = dict(bonds) if bonds is not None else None
        # if the surface is to be symmetrized, check that this is still possible.
        if self.symmetrize:
            self.__delattr__("_symmetrize")
            self.can_symmetrize_surfaces(True)
            if self.symmetrize:
                return
            else:
                warnings.warn(
                    "Can no longer symmetrize surfaces.", GBMakerWarning, stacklevel=2
                )
        # calculate the extra thicknes this repairing adds to the Grain.
        self._extra_thickness = float(
            self.get_structure().cart_coords.max(axis=0)[2]
            - self.bulk_thickness * self.bulk_repeats
        )

    @property
    def extra_thickness(self) -> float:
        """Thickness added by lack of periodic boundary, repairs or symmetrizing."""
        return self._extra_thickness

    @property
    def thickness(self) -> float:
        """The thickness of the grain in Angstrom."""
        bulk = (self.bulk_repeats + int(self.symmetrize)) * self.bulk_thickness
        return self.extra_thickness + bulk

    @thickness.setter
    def thickness(self, thickness: float):
        """Sets the thickness of the grain as close as possible to the supplied value.

        This method will set the thickness of the grain (in Angstrom) to the
        value supplied, or as close as possible. It does this by calculating the
        required amount of oriented unit cells to add to the grain.  If the value
        supplied is not a multiple of the bulk thickness then the smallest amount
        of bulk repeats are added to make the thickness larger than the supplied value.
        """
        thickness -= self.thickness
        # small tolerance so a thickness that is already met exactly is kept
        n = np.ceil(thickness / self.bulk_thickness - 1e-8)
        self.bulk_repeats = max(1, self.bulk_repeats + int(n))

    @property
    def hkl_thickness(self) -> float:
        """The thickness of the grain in units of the (hkl) interplanar spacing."""
        return self.thickness / self._get_hkl_spacing()

    @hkl_thickness.setter
    def hkl_thickness(self, thickness: float):
        """Sets the thickness of the grain as close as possible to the supplied value.

        This method will set the thickness of the grain (in multiples of the
        (hkl) interplanar spacing) to the value supplied, or as close as
        possible. It does this by calculating the required amount of oriented
        unit cells to add to the grain. If the value supplied is not a multiple
        of the bulk thickness then the smallest amount of bulk repeats are added
        to make the thickness larger than the supplied value.
        """
        self.thickness = thickness * self._get_hkl_spacing()

    def _get_hkl_spacing(self) -> float:
        """The (hkl) interplanar spacing, estimated if it was not supplied."""
        if self.hkl_spacing is None:
            warnings.warn(
                "hkl_spacing was not supplied when creating this Grain; estimating "
                "it from the oriented unit cell. Create Grains with GrainGenerator "
                "or pass hkl_spacing to get the spacing of the bulk structure.",
                GBMakerWarning,
                stacklevel=3,
            )
            self.hkl_spacing = (
                SpacegroupAnalyzer(self.oriented_unit_cell)
                .get_conventional_standard_structure()
                .lattice.d_hkl(self.miller_index.copy())
            )
        return self.hkl_spacing

    @property
    def bulk_repeats(self) -> int:
        """The amount of bulk repeats required to achieve the desired thickness."""
        return self.__getattribute__("_thickness_n")

    @bulk_repeats.setter
    def bulk_repeats(self, n: int):
        """Sets the amount of repeats of the oriented unit cell in the grain.

        This method sets the number of oriented unit cells to be present in the
        exported grain.
        """
        self._thickness_n = int(n)

    @property
    def mirror_x(self):
        """Whether to mirror the Grain along x (x -> -x); see ``mirror_mismatch``."""
        return self._mirror[0]

    @mirror_x.setter
    def mirror_x(self, b: bool):
        """Sets whether to mirror the Grain along the x-direction."""
        self._mirror[0] = b

    @property
    def mirror_y(self):
        """Whether to mirror the Grain along y (y -> -y); see ``mirror_mismatch``."""
        return self._mirror[1]

    @mirror_y.setter
    def mirror_y(self, b: bool):
        """Sets whether to mirror the Grain along the y-direction."""
        self._mirror[1] = b

    @property
    def mirror_z(self):
        """Whether to mirror the Grain along z (z -> -z); see ``mirror_mismatch``."""
        return self._mirror[2]

    @mirror_z.setter
    def mirror_z(self, b: bool):
        """Sets whether to mirror the Grain along the z-direction."""
        self._mirror[2] = b

    def copy(self) -> "Grain":
        """Create an independent copy of the Grain.

        All settings are copied, including the supercell (``ab_scale``),
        translation vector, mirroring, bonds and symmetrization state.
        """
        return copy.deepcopy(self)

    def __repr__(self) -> str:
        return (
            f"Grain(miller_index={self.miller_index.tolist()}, "
            f"formula={self.oriented_unit_cell.composition.reduced_formula!r}, "
            f"n_sites={len(self)}, thickness={self.thickness:.3f} A, "
            f"bulk_repeats={self.bulk_repeats}, "
            f"ab_scale={[int(x) for x in self.ab_scale]})"
        )

    @property
    def orthogonal_c(self) -> bool:
        """Whether to orthogonalise the c-vector."""
        return self._orth_c

    @orthogonal_c.setter
    def orthogonal_c(self, b: bool):
        """Sets whether to orthogonalise the c-vector."""
        self._orth_c = bool(b)

    def can_symmetrize_surfaces(self, set_symmetrize: bool = False) -> bool:
        """Checks if the surfaces of the Grain can be symmetrized.

        If the grain can be symmetrized, after any optional bond repairing, this
        method returns True. If the set_symmetrize flag is passed as True then
        the Grain.symmetrize flag will be set to return value of the method.
        """
        if self.symmetrize:
            return True
        # get two repeats of the bulk so that the slab can be reduced to symmetrize.
        slab = self.get_slab(bulk_repeats=2)
        # reset the extra thickness and '_len' (this could have been called
        # from bonds whilst previously being able to symmetrize)
        self._extra_thickness = slab.cart_coords.max(axis=0)[2] - (
            2 * self.bulk_thickness
        )
        try:
            self.__delattr__("_len")
        except AttributeError:
            pass
        if slab.is_symmetric():
            return True
        slab = self.symmetrize_surfaces(slab)
        if slab is None:
            return False
        elif set_symmetrize:
            self._symmetrize = True
            self._extra_thickness = slab.cart_coords.max(axis=0)[2] - (
                2 * self.bulk_thickness
            )
            self._len = len(slab)
            return True
        else:
            return True

    def symmetrize_surfaces(self, struct: Structure) -> Optional[Structure]:
        """Attempt to symmetrize both surfaces of the grain.

        This method is a reworking of the pymatgen method for SlabGenerator:
        nonstoichiometric_symmetrized_slab
        """
        slab = Slab(
            Lattice(struct.lattice.matrix.copy()),
            struct.species_and_occu,
            struct.cart_coords,
            self.miller_index.copy(),
            self.oriented_unit_cell.copy(),
            0,
            [1, 1, 1],
            False,
            coords_are_cartesian=True,
            site_properties=struct.site_properties,
        )
        if slab.is_symmetric():
            return struct

        # set the bulk thickness to 2 this means that
        slab.sort(key=lambda site: (round(site.z, 8), site.bulk_equivalent))
        # maybe add energy at some point
        # slab.energy = init_slab.energy
        grain = None
        # never remove more than one oriented unit cell's worth of atoms
        max_removed = len(self.oriented_unit_cell) * int(np.prod(self.ab_scale))
        removed = 0
        while removed < max_removed and len(slab) > 0:
            # Keep removing sites from the TOP one by one (whole molecules at a
            # time) until both surfaces are symmetric or one oriented unit
            # cell's worth of atoms has been removed.
            label = slab[len(slab) - 1].properties.get(MOLECULE_PROPERTY, -1)
            if label is not None and label >= 0:
                labels = slab.site_properties[MOLECULE_PROPERTY]
                to_remove = [i for i, m in enumerate(labels) if m == label]
            else:
                to_remove = [len(slab) - 1]
            if removed + len(to_remove) > max_removed:
                break
            slab.remove_sites(to_remove)
            removed += len(to_remove)
            # Check if the altered surface is symmetric
            if slab.is_symmetric():
                # reset the slab thickness as we have removed atoms,
                # reducing the bulk thickness.
                grain = Structure.from_sites(slab, self.charge)
                break
        return grain

    def make_supercell(self, scaling_matrix: ArrayLike):
        """Create a super cell of the Grain.

        If an array of length 3 is supplied then the third element is used to
        set the bulk repeats.
        """
        sm = np.array(scaling_matrix, dtype=int).ravel()
        if len(sm) not in (2, 3):
            raise ValueError(
                "scaling_matrix must be a sequence of 2 or 3 integers "
                f"(got {scaling_matrix!r}); general 3x3 supercells are not supported."
            )
        if np.any(sm < 1):
            raise ValueError(f"Supercell dimensions must be >= 1, got {sm.tolist()}")
        self.ab_scale = sm[:2]
        if len(sm) == 3:
            self.bulk_repeats = sm[2]

    @property
    def translation_vec(self) -> np.ndarray:
        """A 2D vector to translate the Grain by in cartesian coordinates.

        Whilst this is a 3D array the 3rd dimension is always zero.
        """
        return self._translation_vec

    @translation_vec.setter
    def translation_vec(self, vector: ArrayLike):
        """Set a vector to translate the Grain by in cartesian coordinates.

        If a 3D translation vector is supplied only the first two dimensions are
        taken.
        """
        vector = np.array(vector)
        self._translation_vec[:2] = vector[:2]

    @property
    def fractional_translation_vec(self) -> np.ndarray:
        """The in-plane translation of the Grain as fractions of its a and b vectors."""
        return self.lattice.get_fractional_coords(self._translation_vec)[:2]

    @fractional_translation_vec.setter
    def fractional_translation_vec(self, vector: ArrayLike):
        """Set a vector to translate the Grain by in fractional coordinates.

        If a 3D translation vector is supplied only the first two dimensions are
        taken.
        """
        vector = np.array(vector, dtype=float)[:2]
        vector = self.lattice.get_cartesian_coords([*vector, 0.0])
        self._translation_vec[:2] = vector[:2]

    def get_structure(
        self,
        reconstruction: Optional[Callable[["Grain", Site], bool]] = None,
    ) -> Structure:
        """Get the pymatgen.core.Structure object for the Grain.

        A reconstruction function can be supplied that takes the Grain and a site
        and returns a bool specifying whether to include the site in the final
        Structure.
        """
        # if we want to symmetrize then we need to add another bulk repeat
        # this bulk repeat will be removed during the symmetrizing and ensures
        # that the thickness is above the set amount
        cart_shifts = [
            np.dot(shift, self.oriented_unit_cell.lattice.matrix)
            for shift in np.ndindex(
                (
                    *self.ab_scale,
                    self.bulk_repeats + self.symmetrize,
                ),
            )
        ]
        sites = []
        cart_coords = self.oriented_unit_cell.cart_coords + self.translation_vec
        if self.symmetrize:
            lattice = self.lattice.matrix.copy()
            lattice[2] *= (
                1 + self.oriented_unit_cell.lattice.matrix[2, 2] / lattice[2, 2]
            )
            lattice = Lattice(lattice)
        else:
            lattice = self.lattice
        # each copy of a molecule needs its own label
        n_molecules = 1 + max(
            self.oriented_unit_cell.site_properties.get(MOLECULE_PROPERTY, [-1])
        )
        for coord, site in zip(cart_coords, self.oriented_unit_cell):
            label = site.properties.get(MOLECULE_PROPERTY, -1)
            for k, shift in enumerate(cart_shifts):
                c = np.round(lattice.get_fractional_coords(coord + shift), 14) % 1
                properties = site.properties
                if label >= 0:
                    properties = {
                        **properties,
                        MOLECULE_PROPERTY: label + n_molecules * k,
                    }
                sites.append(
                    PeriodicSite(
                        site.species,
                        c,
                        lattice,
                        to_unit_cell=False,
                        coords_are_cartesian=False,
                        properties=properties,
                    )
                )

        # the wrapping in pymatgen is succeptible to floating point errors and we
        # need to make sure that the 'bottom' layer stays on the bottom
        struct = self.repair_broken_bonds(Structure.from_sites(sites, self.charge))
        if self.symmetrize:
            struct = self.symmetrize_surfaces(struct)
            if struct is None:
                raise ValueError(
                    "Could not symmetrize the surfaces of this Grain with the "
                    "current settings (bonds, supercell). Set grain.symmetrize = "
                    "False or change the settings."
                )
        # after we have built, repaired and symmetrized the grain we can now
        # mirror in cartesian directions.
        if np.any(self._mirror):
            mirror = np.power([-1, -1, -1], self._mirror)
            height = self.thickness / self.lattice.matrix[2, 2]
            z_shift = self.lattice.matrix[2] * height
            z_shift *= -int(self.mirror_z) * mirror
            c = struct.cart_coords
            c *= mirror
            c += z_shift
            # The mirrored atoms are periodic in the mirrored lattice. Wrapping
            # them back into the original cell is only right if the mirror maps
            # that cell's in-plane lattice onto itself; otherwise every atom
            # bonded across the b edge would be joined to the wrong periodic
            # image of its partner (molecules there would be torn apart), so
            # the grain is kept in its mirrored cell instead.
            lattice = self.mirrored_lattice
            mismatch = self.mirror_mismatch
            if mismatch > MIRROR_TOL:
                warnings.warn(
                    _describe_mirror_misfit(self, "this grain")
                    + " The mirrored grain is returned in the mirrored cell; it "
                    "cannot share a periodic cell with an unmirrored copy of the "
                    "grain (GrainBoundary raises IncompatibleMirrorError).",
                    GBMakerWarning,
                    stacklevel=2,
                )
            c = np.round(lattice.get_fractional_coords(c), 12) % 1
            struct = Structure(
                lattice.matrix.copy(),
                struct.species_and_occu,
                c,
                struct.charge,
                False,
                False,
                False,
                struct.site_properties,
            )
        if reconstruction is not None:
            del_i = {
                i
                for i, site in enumerate(struct.sites)
                if not reconstruction(self, site)
            }
            # a molecule is removed whole if any of its atoms is rejected
            for indices in molecule_groups(struct).values():
                if del_i.intersection(indices):
                    del_i.update(indices)
            struct.remove_sites(sorted(del_i))
        return struct

    def get_sorted_structure(
        self,
        reconstruction: Optional[Callable[["Grain", Site], bool]] = None,
        key: Callable[[Site], Any] = lambda s: (
            s.species.average_electroneg,
            s.species_string,
            s.z,
            s.x,
            s.y,
        ),
    ) -> Structure:
        """Get a sorted pymatgen.core.Structure object for the Grain.

        A reconstruction function can be supplied that takes the Grain and a site
        and returns a bool specifying whether to include the site in the final
        Structure.
        """
        struct = self.get_structure(reconstruction=reconstruction)
        struct.sort(key=key)
        return struct

    def get_slab(
        self,
        bulk_repeats: Optional[int] = None,
        reconstruction: Optional[Callable[["Grain", Site], bool]] = None,
    ) -> Slab:
        """Get a pymatgen.core.surface.Slab object for the Grain.

        A reconstruction function can be supplied that takes the Grain and a site
        and returns a bool specifying whether to include the site in the final
        Structure.

        It can often be useful to have a bulk repeats that is different to the
        value stored in the Grain, most commonly one extra repeat, and so a
        temporary value can be supplied.
        """
        br = self.bulk_repeats
        if bulk_repeats is not None:
            self.bulk_repeats = bulk_repeats
        slab = self.get_structure(reconstruction)
        self.bulk_repeats = br
        return Slab(
            Lattice(slab.lattice.matrix.copy()),
            slab.species_and_occu,
            slab.cart_coords,
            self.miller_index.copy(),
            self.oriented_unit_cell.copy(),
            0,
            [1, 1, 1],
            False,
            coords_are_cartesian=True,
            site_properties=slab.site_properties,
        )

    @classmethod
    def from_oriented_unit_cell(
        cls,
        oriented_unit_cell: Structure,
        miller_index: ArrayLike,
        shift: float = 0.0,
        mirror_x: bool = False,
        mirror_y: bool = False,
        mirror_z: bool = False,
        hkl_spacing: Optional[float] = None,
        bonds: Optional[Dict[Sequence[SpeciesLike], float]] = None,
        orthogonal_c: bool = False,
        molecules: MoleculeSpec = False,
    ) -> "Grain":
        """Create a Grain from an oriented unit cell and a c-vector fractional shift.

        This method will prepare the oriented unit cell for the Grain and should
        be used to create the class, rather than using the init method. The
        oriented unit cell is decorated with 'bulk equivalent' to identify atoms,
        rotated so that the ab-plane lies in the xy-plane and that the a-vector
        runs parallel to the x-direction.

        ``molecules`` labels the molecules in the cell (see GrainGenerator) if
        the cell does not already have a ``molecule`` site property. It does not
        change ``shift``: use GrainGenerator to find shifts that keep molecules
        whole.
        """
        # try and orthogonalise the structure
        ouc = oriented_unit_cell.copy()
        if (
            molecules is not None
            and molecules is not False
            and MOLECULE_PROPERTY not in ouc.site_properties
        ):
            ouc, *_ = label_molecules(ouc, molecules)
        if "bulk_equivalent" not in ouc.site_properties:
            dataset = SpacegroupAnalyzer(ouc).get_symmetry_dataset()
            # spglib >= 2.5 returns an object; older versions return a dict
            equivalent = getattr(dataset, "equivalent_atoms", None)
            if equivalent is None:
                equivalent = dataset["equivalent_atoms"]
            ouc.add_site_property("bulk_equivalent", list(map(int, equivalent)))
        # first rotate the oriented unit cell so that the miller index is along z
        R = rotation(np.cross(*ouc.lattice.matrix[:2]))
        symmop = SymmOp.from_rotation_and_translation(rotation_matrix=R)
        ouc.apply_operation(symmop)
        # then rotate the oriented unit cell so that the a-vector lies along x
        theta = np.arccos(ouc.lattice.matrix[0, 0] / ouc.lattice.a)
        theta *= -1 if ouc.lattice.matrix[0, 1] > 0 else 1
        symmop = SymmOp.from_axis_angle_and_translation(
            [0, 0, 1],
            theta,
            True,
        )
        ouc.apply_operation(symmop)
        ouc = orthogonalise(ouc)
        origin_shift = ouc.lattice.get_cartesian_coords([0, 0, shift])
        ouc.translate_sites(
            indices=range(len(oriented_unit_cell)),
            vector=-origin_shift,
            to_unit_cell=True,
            frac_coords=False,
        )
        groups = molecule_groups(ouc)
        if groups:
            # wrapping split the molecules; put each back together in the cell
            # that holds its centre of mass, so it is on the correct side of
            # the termination plane (its atoms may stick out of the cell in c)
            ouc = cls._place_molecules(ouc, groups, wrap_c=True)
        ouc.sort(key=lambda site: (round(site.z, 8), site.bulk_equivalent))
        origin_shift = ouc.frac_coords[0]
        ouc.translate_sites(
            indices=range(len(oriented_unit_cell)),
            vector=-origin_shift,
            to_unit_cell=False,
            frac_coords=True,
        )
        # lets try and remove the floating point error from the structure
        lattice = np.round(ouc.lattice.matrix, 15)
        frac = np.round(ouc.frac_coords, 15)
        if groups:
            # wrap in-plane only: atoms may legitimately have c >= 1 when
            # molecules protrude below the lowest framework atom
            groups = molecule_groups(ouc)
            frac[:, :2] = np.mod(frac[:, :2], 1)
            frac[np.abs(frac) < 1e-12] = 0.0
            ouc = Structure(lattice, ouc.species_and_occu, frac,
                            site_properties=ouc.site_properties)  # fmt: skip
            frac = cls._place_molecules(ouc, groups, wrap_c=False).frac_coords
        else:
            frac = np.mod(frac, 1)
        ouc = Structure(
            lattice,
            ouc.species_and_occu,
            frac,
            ouc.charge,
            False,
            False,
            False,
            ouc.site_properties,
        )
        grain = cls(
            ouc,
            miller_index,
            mirror_x,
            mirror_y,
            mirror_z,
            hkl_spacing,
            bonds,
            orthogonal_c,
        )
        return grain

    @staticmethod
    def _place_molecules(
        struct: Structure, groups: Dict[int, List[int]], wrap_c: bool
    ) -> Structure:
        """Reassemble each molecule with its centre of mass inside the cell.

        The centre is folded into [0, 1) along a and b, and also along c if
        ``wrap_c`` is True. Atoms are not wrapped individually.
        """
        frac = struct.frac_coords.copy()
        axes = 3 if wrap_c else 2
        for indices in groups.values():
            unwrapped = unwrap_molecule(struct.lattice, frac[indices])
            weights = [struct[i].species.weight for i in indices]
            com = np.average(unwrapped, axis=0, weights=weights)
            unwrapped[:, :axes] -= np.floor(com[:axes])
            frac[indices] = unwrapped
        return Structure(
            struct.lattice,
            struct.species_and_occu,
            frac,
            struct.charge,
            False,
            False,
            False,
            struct.site_properties,
        )

    def repair_broken_bonds(self, struct: Structure) -> Structure:
        """Repair bonds on the surface of the Grain.

        Very heavily taken from pymatgen.core.surface.SlabGenerator.repair_broken_bonds
        with tweaks to improve lookoup speed and ensure that the 'lowest' atom
        is located at z = 0.

        TODO:
            Use bulk equivalent property to specify the coordination of the atom
        """
        if self.bonds is None:
            return struct
        else:
            struct = Structure.from_sites(struct)
        for pair in self.bonds.keys():
            blength = self.bonds[pair]
            # First lets determine which element should be the
            # reference (center element) to determine broken bonds.
            # e.g. P for a PO4 bond. Find integer coordination
            # numbers of the pair of elements wrt to each other
            cn_dict = {}
            for i, el in enumerate(pair):
                cnlist = set()
                for site in self.oriented_unit_cell:
                    poly_coord = 0
                    if site.species_string == el:
                        for nn in self.oriented_unit_cell.get_neighbors(site, blength):
                            if nn[0].species_string == pair[i - 1]:
                                poly_coord += 1
                        cnlist.add(poly_coord)
                cn_dict[el] = cnlist
            # We make the element with the higher coordination our reference
            if max(cn_dict[pair[0]]) > max(cn_dict[pair[1]]):
                element1, element2 = pair
            else:
                element2, element1 = pair
            for i, site in enumerate(struct):
                # Determine the coordination of our reference
                if site.species_string == element1:
                    poly_coord = 0
                    for neighbor in struct.get_neighbors(site, blength):
                        poly_coord += 1 if neighbor.species_string == element2 else 0
                    # suppose we find an undercoordinated reference atom
                    if poly_coord not in cn_dict[element1]:
                        # We get the reference atom of the broken bonds
                        # (undercoordinated), move it to the other surface
                        struct = self.move_to_other_side(struct, [i])
                        # find its NNs with the corresponding
                        # species it should be coordinated with
                        neighbors = struct.get_neighbors(
                            struct[i], blength, include_index=True
                        )
                        tomove = [
                            nn[2]
                            for nn in neighbors
                            if nn[0].species_string == element2
                        ]
                        tomove.append(i)
                        # and then move those NNs along with the central
                        # atom back to the other side of the slab again
                        struct = self.move_to_other_side(struct, tomove)
        struct.translate_sites(
            range(len(struct)),
            [0, 0, -struct.frac_coords.min(axis=0)[2]],
            to_unit_cell=False,
        )
        return struct

    def move_to_other_side(
        self,
        init_struct: Structure,
        index: ArrayLike,
    ) -> Structure:
        """Moves a collection of atoms to the other side of the Structure.

        The collection of atoms are identified by their index within the Structure
        and are shifted by integer multiples of the oriented unit cell c-vector.
        As such is unsuitable for symmetrized or modified Grain surfaces.
        """
        struct = init_struct.copy()
        # in small cells the periodic repeat of a site is sometimes included
        # this needs to be removed otherwise the site is moved twice.
        index = np.unique(index)
        weights = [s.species.weight for s in struct]
        com = np.average(struct.frac_coords, weights=weights, axis=0)

        # Sort the index of sites based on which side they are on
        top_site_index = [i for i in index if struct[i].frac_coords[2] > com[2]]
        bottom_site_index = [i for i in index if struct[i].frac_coords[2] < com[2]]

        s = (
            self.oriented_unit_cell.lattice.matrix[2]
            * (self.bulk_repeats + int(self.symmetrize))
            * self.bulk_thickness
            / self.oriented_unit_cell.lattice.matrix[2, 2]
        )
        s *= np.ceil(s[2] / self.bulk_thickness) * self.bulk_thickness / s[2]

        # Translate sites to the opposite surfaces
        struct.translate_sites(
            top_site_index,
            -s,
            frac_coords=False,
            to_unit_cell=False,
        )
        struct.translate_sites(
            bottom_site_index,
            s,
            frac_coords=False,
            to_unit_cell=False,
        )
        return struct
