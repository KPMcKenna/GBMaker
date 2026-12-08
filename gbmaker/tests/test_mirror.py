"""Mirrors of periodic grains, in particular in-plane mirrors on oblique cells.

A Cartesian mirror is a rigid operation, but ``mirror_x`` or ``mirror_y`` on
its own maps an oblique in-plane lattice onto a different (mirror-image)
lattice. GBMaker <= 0.3.0 wrapped the mirrored atoms back into the unmirrored
cell, which joined every atom bonded across the b edge to the wrong periodic
image of its partner: in FAPbI3 (211) (in-plane angle 81.29 degrees) three of
16 formamidinium (FA) ions were torn apart and four H atoms left isolated, and
the damage persisted in GrainBoundary.

These tests check the actual Cartesian geometry, including periodic images,
against the unmirrored structure: the full minimum-image distance matrix,
every molecule's internal vectors (which also fixes the orientation of the
mirror) and an FA audit that does not use GBMaker's molecule finder or labels.
"""

import warnings
from itertools import combinations

import numpy as np
import pytest
from conftest import EXAMPLES, example_bulk
from pymatgen.core import Lattice, Structure

from gbmaker import (
    GBMakerWarning,
    GrainBoundary,
    GrainBoundaryGenerator,
    GrainGenerator,
    IncompatibleMirrorError,
)
from gbmaker.molecules import MOLECULE_PROPERTY, molecule_groups, unwrap_molecule
from gbmaker.utils import mirror_in_plane_cell, mirror_supercells

REFERENCE = EXAMPLES.parent / "reproduction" / "reference"

#: Bond cut-offs of the independent FA audit (Angstrom). They suit this
#: verification input only and are not a general bond model.
AUDIT_CUTOFF = {("C", "N"): 1.60, ("C", "H"): 1.25, ("H", "N"): 1.25}
FA_ATOMS = 8
GAMMA_211 = 81.2888  # in-plane angle of the FAPbI3 (211) grain, degrees

MIRRORS = {
    "": (False, False, False),
    "x": (True, False, False),
    "y": (False, True, False),
    "z": (False, False, True),
    "xy": (True, True, False),
    "xz": (True, False, True),
    "yz": (False, True, True),
    "xyz": (True, True, True),
}


def matrix(flags: str) -> np.ndarray:
    """The Cartesian operation that the mirror flags stand for."""
    return np.diag([-1.0 if m else 1.0 for m in MIRRORS[flags]])


def mirrored(grain, flags: str):
    """A copy of ``grain`` with exactly the mirrors in ``flags`` switched on."""
    grain = grain.copy()
    grain.mirror_x, grain.mirror_y, grain.mirror_z = MIRRORS[flags]
    return grain


def in_plane_flip(flags: str) -> bool:
    """mirror_x or mirror_y but not both: the in-plane lattice is mirrored."""
    return ("x" in flags) != ("y" in flags)


# --------------------------------------------------------------- geometry audits


def organic_bonds(struct: Structure) -> dict:
    """``{(i, j): d}`` for C-N, C-H and N-H pairs within the audit cut-offs.

    ``d`` is the minimum-image distance, so bonds across cell edges count.
    """
    symbols = [site.species_string for site in struct]
    organic = [i for i, el in enumerate(symbols) if el in ("C", "N", "H")]
    if not organic:
        return {}
    d = struct.lattice.get_all_distances(
        struct.frac_coords[organic], struct.frac_coords[organic]
    )
    bonds = {}
    for (p, i), (q, j) in combinations(enumerate(organic), 2):
        cut = AUDIT_CUTOFF.get(tuple(sorted((symbols[i], symbols[j]))))
        if cut is not None and d[p, q] <= cut:
            bonds[i, j] = d[p, q]
    return bonds


def fa_audit(struct: Structure):
    """(whole FA ions, isolated H atoms), from geometry alone.

    A whole FA has a C bonded to two N and one H, each N bonded to the C and
    two H, and five distinct H each bonded once. An isolated H has no C or N
    within the cut-off. Labels and GBMaker's molecule finder are not used.
    """
    symbols = [site.species_string for site in struct]
    adjacent = [set() for _ in struct]
    for i, j in organic_bonds(struct):
        adjacent[i].add(j)
        adjacent[j].add(i)

    def neighbours(i):
        return sorted(symbols[j] for j in adjacent[i])

    whole = 0
    for c, el in enumerate(symbols):
        if el != "C" or neighbours(c) != ["H", "N", "N"]:
            continue
        nitrogens = [i for i in adjacent[c] if symbols[i] == "N"]
        if any(neighbours(n) != ["C", "H", "H"] for n in nitrogens):
            continue
        hydrogens = {
            h for p in (c, *nitrogens) for h in adjacent[p] if symbols[h] == "H"
        }
        if len(hydrogens) == 5 and all(len(adjacent[h]) == 1 for h in hydrogens):
            whole += 1
    isolated = sum(el == "H" and not adjacent[i] for i, el in enumerate(symbols))
    return whole, isolated


def round_trip(struct: Structure, tmp_path, name: str) -> Structure:
    """Write an element-sorted POSCAR and read it back."""
    path = tmp_path / f"{name}.vasp"
    struct.get_sorted_structure().to(fmt="poscar", filename=str(path))
    return Structure.from_file(path)


def molecule_cart(struct: Structure, indices) -> np.ndarray:
    """Cartesian coordinates of one molecule, made whole across cell edges."""
    frac = unwrap_molecule(struct.lattice, struct.frac_coords[list(indices)])
    return struct.lattice.get_cartesian_coords(frac)


def internal_vectors(struct: Structure, indices) -> np.ndarray:
    cart = molecule_cart(struct, indices)
    return cart - cart[0]


def periodic_distances(struct: Structure) -> np.ndarray:
    """Minimum-image distances between all sites.

    With a c-vector perpendicular to the plane this is pymatgen's distance
    matrix. A tilted c-vector only sets how the slab repeats across the
    vacuum, so then only in-plane images (a and b) are used: these hold every
    bond of the slab, including bonds across cell edges and corners.
    """
    c = struct.lattice.matrix[2]
    if np.abs(c[:2]).max() < 1e-8:
        return struct.distance_matrix
    cart = struct.cart_coords
    diff = cart[None, :, :] - cart[:, None, :]
    a, b = struct.lattice.matrix[:2]
    best = np.full(diff.shape[:2], np.inf)
    for n_a in range(-2, 3):
        for n_b in range(-2, 3):
            d = np.linalg.norm(diff + n_a * a + n_b * b, axis=-1)
            best = np.minimum(best, d)
    return best


def assert_rigid_image(before: Structure, after: Structure, op: np.ndarray):
    """``after`` is ``before`` moved by the rigid operation ``op``.

    Every minimum-image distance (bonds across cell edges and corners
    included) is unchanged, and every molecule's internal vectors are
    ``op`` applied to the originals, which also checks the orientation.
    """
    assert after.species == before.species
    np.testing.assert_allclose(
        periodic_distances(after), periodic_distances(before), rtol=0, atol=1e-8
    )
    groups = molecule_groups(before)
    assert groups == molecule_groups(after)
    for indices in groups.values():
        np.testing.assert_allclose(
            internal_vectors(after, indices),
            internal_vectors(before, indices) @ op.T,
            rtol=0,
            atol=1e-8,
        )


def edges_crossed(struct: Structure, indices) -> set:
    """The cell edges ('a', 'b', 'c') across which a molecule is split."""
    frac = struct.frac_coords[list(indices)]
    image = np.rint(unwrap_molecule(struct.lattice, frac) - frac)
    return {ax for ax, n in zip("abc", np.abs(image).max(axis=0)) if n}


# -------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def grain_211():
    """First (211) termination of the bundled FAPbI3, as in the bug report."""
    gg = GrainGenerator(
        example_bulk("FAPbI3"), [2, 1, 1], relative_to_bulk=True, molecules=True
    )
    grain = gg.get_grains()[0]
    grain.orthogonal_c = True
    return grain


@pytest.fixture
def grain(grain_211):
    return grain_211.copy()


# ------------------------------------------------------------- the 211 cell


def test_211_cell_is_oblique_and_only_in_plane_flips_change_it(grain):
    assert len(grain) == 192
    assert grain.lattice.gamma == pytest.approx(GAMMA_211, abs=1e-3)
    # b' = (-b_x + k a, b_y) with k = round(2 b_x / a) = 0 here, which is why
    # |b| is kept and gamma becomes 180 - gamma (not true for k != 0, below)
    a, b = grain.lattice.matrix[:2]
    assert round(2 * b[0] / a[0]) == 0
    for flags in MIRRORS:
        g = mirrored(grain, flags)
        lattice = g.mirrored_lattice
        assert lattice.abc == pytest.approx(grain.lattice.abc)
        if in_plane_flip(flags):
            assert g.mirror_mismatch == pytest.approx(8.0568, abs=1e-3)
            assert lattice.gamma == pytest.approx(180 - GAMMA_211, abs=1e-3)
        else:
            assert g.mirror_mismatch == 0
            np.testing.assert_array_equal(lattice.matrix, grain.lattice.matrix)


@pytest.mark.parametrize("flags", list(MIRRORS))
def test_single_grain_mirror_is_rigid(grain, flags):
    """All mirrors, including x/y on the oblique cell, move every atom rigidly."""
    before = grain.get_structure()
    after = mirrored(grain, flags).get_structure()
    assert_rigid_image(before, after, matrix(flags))


@pytest.mark.parametrize("flags", ["", "x", "y", "z"])
def test_single_grain_poscar_round_trip(grain, flags, tmp_path):
    """The reported check: 16 whole FA and no isolated H for every mirror."""
    s = round_trip(mirrored(grain, flags).get_structure(), tmp_path, flags or "none")
    assert len(s) == 192
    assert fa_audit(s) == (16, 0)


@pytest.mark.parametrize("flags", ["x", "y"])
def test_every_original_bond_survives_in_plane_mirror(grain, flags):
    """Follow each original C-N/C-H/N-H bond (by site index) across the mirror."""
    before = grain.get_structure()
    after = mirrored(grain, flags).get_structure()
    bonds = organic_bonds(before)
    assert len(bonds) == 16 * 7
    for (i, j), d in bonds.items():
        assert after.get_distance(i, j) == pytest.approx(d, abs=1e-8)


def test_supplied_references(grain, tmp_path):
    """Unmirrored and z-mirrored grains are unchanged; x is now repaired."""
    for name, flags in (("before", ""), ("after_z", "z")):
        ref = Structure.from_file(REFERENCE / f"{name}.vasp")
        new = round_trip(mirrored(grain, flags).get_structure(), tmp_path, name)
        assert new.species == ref.species
        np.testing.assert_allclose(new.lattice.matrix, ref.lattice.matrix, atol=1e-8)
        np.testing.assert_allclose(new.cart_coords, ref.cart_coords, atol=1e-8)
    # the reference x-mirrored grain documents the old, broken result
    assert fa_audit(Structure.from_file(REFERENCE / "after_x.vasp")) == (13, 4)
    new_x = round_trip(mirrored(grain, "x").get_structure(), tmp_path, "after_x")
    assert fa_audit(new_x) == (16, 0)
    assert new_x.lattice.gamma == pytest.approx(180 - GAMMA_211, abs=1e-3)


def test_in_plane_flip_warns_and_others_do_not(grain):
    with pytest.warns(GBMakerWarning, match="not a symmetry of the in-plane"):
        mirrored(grain, "x").get_structure()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for flags in ("", "z", "xy"):
            mirrored(grain, flags).get_structure()
    assert not [w for w in caught if issubclass(w.category, GBMakerWarning)]


# ------------------------------------------------------------ grain boundaries


@pytest.mark.parametrize("flags", ["x", "y", "xz"])
@pytest.mark.parametrize("gap", [0.0, 2.0])
def test_in_plane_mirror_boundary_is_refused(grain, flags, gap):
    """No common periodic cell exists: refuse rather than tear or shear."""
    mirror = dict(zip(("mirror_x", "mirror_y", "mirror_z"), MIRRORS[flags]))
    gb = GrainBoundary(
        grain, **mirror, translation_vec=[0, 0, gap], vacuum=gap, merge_tol=1.0
    )
    assert gb.mirror_mismatch == pytest.approx(8.0568, abs=1e-3)
    with pytest.raises(IncompatibleMirrorError, match="98.71 deg") as err:
        gb.get_structure()
    assert isinstance(err.value, ValueError)
    assert "ab_supercell([1, 5])" in str(err.value)
    # the requested operation was not changed behind the user's back
    assert tuple(gb.grain_1._mirror) == MIRRORS[flags]
    # the mirrored grain on its own is still a rigid image
    assert_rigid_image(
        gb.grain_0.get_structure(), gb.grain_1.get_structure(), matrix(flags)
    )


@pytest.mark.parametrize(
    "flags, gap, n_atoms, n_fa",
    [
        ("", 0.0, 384, 32),
        ("z", 0.0, 352, 28),  # four overlapping FA merged away, whole
        ("", 2.0, 384, 32),
        ("z", 2.0, 384, 32),
        ("xy", 2.0, 384, 32),  # 180 degree rotation keeps the cell
    ],
)
def test_boundary_controls_round_trip(grain, flags, gap, n_atoms, n_fa, tmp_path):
    mirror = dict(zip(("mirror_x", "mirror_y", "mirror_z"), MIRRORS[flags]))
    gb = GrainBoundary(
        grain, **mirror, translation_vec=[0, 0, gap], vacuum=gap, merge_tol=1.0
    )
    assert gb.mirror_mismatch == 0
    s = gb.get_structure()
    reloaded = round_trip(s, tmp_path, f"gb_{flags or 'none'}_{gap}")
    assert len(reloaded) == n_atoms
    assert fa_audit(reloaded) == (n_fa, 0)
    groups = molecule_groups(s)
    assert len(groups) == n_fa
    assert all(len(v) == FA_ATOMS for v in groups.values())


def source_molecules(gb: GrainBoundary) -> dict:
    """Map each GrainBoundary molecule label to (grain structure, indices)."""
    grains = [gb.grain_0.get_structure(), gb.grain_1.get_structure()]
    groups = [molecule_groups(g) for g in grains]
    offset = max(grains[0].site_properties[MOLECULE_PROPERTY]) + 1
    sources = {label: (grains[0], idx) for label, idx in groups[0].items()}
    sources.update(
        {label + offset: (grains[1], idx) for label, idx in groups[1].items()}
    )
    return sources


@pytest.mark.parametrize("flags, gap", [("z", 0.0), ("z", 2.0), ("", 0.0)])
def test_boundary_separates_removal_and_clashes_from_bond_changes(grain, flags, gap):
    """Each output molecule is either an untouched copy of a source molecule,
    or an averaged (merged) whole FA; removed molecules are removed whole.
    """
    mirror = dict(zip(("mirror_x", "mirror_y", "mirror_z"), MIRRORS[flags]))
    gb = GrainBoundary(
        grain, **mirror, translation_vec=[0, 0, gap], vacuum=gap, merge_tol=1.0
    )
    s = gb.get_structure()
    sources = source_molecules(gb)
    groups = molecule_groups(s)
    assert set(groups) <= set(sources)
    unchanged = merged = 0
    for label, indices in groups.items():
        source, src_indices = sources[label]
        assert len(indices) == len(src_indices) == FA_ATOMS
        new = internal_vectors(s, indices)
        old = internal_vectors(source, src_indices)
        if np.allclose(new, old, atol=1e-8):
            unchanged += 1
        else:
            # averaged with an overlapping copy: still a whole, bonded FA
            merged += 1
            sub = Structure.from_sites([s[i] for i in indices])
            assert fa_audit(sub) == (1, 0)
    removed = len(sources) - len(groups)
    assert len(s) == 2 * len(grain) - FA_ATOMS * removed
    # every original intramolecular bond of an untouched molecule is intact,
    # so any short contact left is between molecules (an interfacial clash)
    assert merged == removed
    assert unchanged + merged == len(groups)
    if gap == 2.0:
        assert removed == 0


def test_coincident_in_plane_mirrors_build(grain, tmp_path):
    """Both grains mirrored in x share the mirrored cell: the x-mirror image of
    the z twin, built without strain (combined operation)."""
    grain_0 = mirrored(grain, "x")
    gb = GrainBoundary(
        grain_0, grain.copy(), mirror_x=True, mirror_z=True,
        translation_vec=[0, 0, 2.0], vacuum=2.0,
    )  # fmt: skip
    ref = GrainBoundary(
        grain.copy(), mirror_z=True, translation_vec=[0, 0, 2.0], vacuum=2.0
    )
    assert gb.mirror_mismatch == 0
    s, r = gb.get_structure(), ref.get_structure()
    assert s.lattice.gamma == pytest.approx(180 - GAMMA_211, abs=1e-3)
    assert_rigid_image(r, s, matrix("x"))
    gb.merge_tol = 1.0
    assert fa_audit(round_trip(gb.get_structure(), tmp_path, "coincident")) == (32, 0)


def test_near_fitting_supercell_needs_explicit_tolerance(grain, tmp_path):
    """[1, 5] supercells of the 211 cell almost fit mirror_x (0.023 A)."""
    best = mirror_supercells(grain.oriented_unit_cell.lattice.matrix, MIRRORS["x"])
    assert best[0][:2] == (1, 5)
    gb = GrainBoundary(grain, mirror_x=True, translation_vec=[0, 0, 2.0], vacuum=2.0)
    gb.ab_supercell([1, 5])
    assert gb.mirror_mismatch == pytest.approx(0.0229, abs=1e-3)
    with pytest.raises(IncompatibleMirrorError):
        gb.get_structure()
    gb.mirror_tol = 0.05
    assert gb.copy().mirror_tol == 0.05
    s = gb.get_structure()
    assert fa_audit(round_trip(s, tmp_path, "supercell")) == (160, 0)
    # the mirrored grain is strained by 0.023 A over 133 A: molecules keep
    # their shape to well below 1e-3 A
    sources = source_molecules(gb)
    for label, indices in molecule_groups(s).items():
        source, src = sources[label]
        new, old = molecule_cart(s, indices), molecule_cart(source, src)
        d_new = np.linalg.norm(new[:, None] - new[None], axis=-1)
        d_old = np.linalg.norm(old[:, None] - old[None], axis=-1)
        assert np.abs(d_new - d_old).max() < 1e-3


def test_generator_defers_the_check(grain):
    gbg = GrainBoundaryGenerator(
        example_bulk("FAPbI3"), [2, 1, 1], relative_to_bulk_0=True,
        molecules=True, mirror_x=True, orthogonal_c=True,
    )  # fmt: skip
    for gb in gbg:
        assert gb.mirror_mismatch > 1
        with pytest.raises(IncompatibleMirrorError):
            gb.get_structure()


# ------------------------------------------------------ further edge cases


@pytest.mark.parametrize("flags", ["x", "y", "z"])
def test_non_orthogonal_c(flags):
    gg = GrainGenerator(
        example_bulk("FAPbI3"), [2, 1, 1], relative_to_bulk=True, molecules=True
    )
    grain = gg.get_grains()[0]
    assert not grain.orthogonal_c
    assert np.abs(grain.lattice.matrix[2, :2]).max() > 1  # tilted c
    after = mirrored(grain, flags)
    assert_rigid_image(grain.get_structure(), after.get_structure(), matrix(flags))
    # the c-vector (vacuum direction) is kept, so boundaries are not sheared
    np.testing.assert_array_equal(
        after.mirrored_lattice.matrix[2], grain.lattice.matrix[2]
    )
    assert fa_audit(after.get_structure()) == (16, 0)


@pytest.mark.parametrize("scale", [[2, 1], [1, 2], [2, 3]])
def test_supercells_of_the_grain(grain, scale):
    grain.make_supercell(scale)
    before = grain.get_structure()
    after = mirrored(grain, "x")
    assert after.mirror_mismatch > 1
    assert_rigid_image(before, after.get_structure(), matrix("x"))


def test_custom_bond_cutoffs():
    bonds = {("C", "N"): 1.5, ("N", "H"): 1.2, ("C", "H"): 1.2}
    gg = GrainGenerator(
        example_bulk("FAPbI3"), [2, 1, 1], relative_to_bulk=True, molecules=bonds
    )
    grain = gg.get_grains()[0]
    grain.orthogonal_c = True
    for flags in ("x", "y"):
        after = mirrored(grain, flags).get_structure()
        assert_rigid_image(grain.get_structure(), after, matrix(flags))
        assert len(molecule_groups(after)) == 16
        assert fa_audit(after) == (16, 0)


def test_fix_does_not_depend_on_molecule_labels():
    """Without molecules=True there are no labels, and the mirror is still rigid."""
    grain = GrainGenerator(example_bulk("FAPbI3"), [2, 1, 1], relative_to_bulk=True)
    grain = grain.get_grains()[0]
    before = grain.get_structure()
    assert MOLECULE_PROPERTY not in before.site_properties
    assert_rigid_image(before, mirrored(grain, "x").get_structure(), matrix("x"))


def test_reconstruction_after_in_plane_mirror(grain):
    """Reconstruction runs on the mirrored grain and removes whole molecules."""
    g = mirrored(grain, "x")
    full = g.get_structure()
    z_cut = g.thickness / 2
    s = g.get_structure(reconstruction=lambda grain, site: site.z < z_cut)
    assert 0 < len(s) < len(full)
    kept = {int(m) for m in s.site_properties[MOLECULE_PROPERTY] if m >= 0}
    groups, full_groups = molecule_groups(s), molecule_groups(full)
    assert set(groups) == kept
    for label, indices in groups.items():
        assert len(indices) == FA_ATOMS
        np.testing.assert_allclose(
            internal_vectors(s, indices),
            internal_vectors(full, full_groups[label]),
            atol=1e-8,
        )
    assert fa_audit(s) == (len(groups), 0)


def test_reconstruction_then_merge_in_boundary(grain):
    """Each grain is reconstructed (after mirroring) before the merge."""
    gb = GrainBoundary(
        grain, mirror_z=True, translation_vec=[0, 0, 0], vacuum=0.0, merge_tol=1.0,
        reconstruction=lambda g, site: site.z < g.thickness - 2.0,
    )  # fmt: skip
    s = gb.get_structure()
    groups = molecule_groups(s)
    assert all(len(v) == FA_ATOMS for v in groups.values())
    assert fa_audit(s) == (len(groups), 0)


# --------------------------------------------- chiral reference: orientation

CHFClBr = np.array(
    [[0, 0, 0], [0.63, 0.63, 0.63], [-0.8, -0.8, 0.8], [-1.0, 1.0, -1.0],
     [1.1, -1.1, -1.1]]
)  # fmt: skip
CHFClBr_ELEMENTS = ["C", "H", "F", "Cl", "Br"]


def chiral_grain(gamma: float):
    """A grain of one chiral CHFClBr per cell, translated onto the cell corner.

    The molecule is split across both in-plane edges (and the corner).
    """
    lattice = Lattice.from_parameters(8, 8, 8, 90, 90, gamma)
    coords = np.vstack(
        [
            CHFClBr + lattice.get_cartesian_coords([0, 0, 0.5]),
            lattice.get_cartesian_coords([0.5, 0.5, 0.5]),
        ]
    )
    bulk = Structure(lattice, CHFClBr_ELEMENTS + ["Cs"], coords,
                     coords_are_cartesian=True)  # fmt: skip
    gg = GrainGenerator(bulk, [0, 0, 1], relative_to_bulk=True, molecules=True)
    grain = next(g for g in gg if molecule_groups(g.get_structure()))
    s = grain.get_structure()
    (indices,) = molecule_groups(s).values()
    carbon = indices[[s[i].species_string for i in indices].index("C")]
    grain.translation_vec = -s[carbon].coords[:2] + [0.01, 0.02]
    s = grain.get_structure()
    (indices,) = molecule_groups(s).values()
    assert edges_crossed(s, indices) == {"a", "b"}
    return grain


def handedness(struct: Structure) -> float:
    """Sign of the CHFClBr stereocentre: +1 or -1."""
    (indices,) = molecule_groups(struct).values()
    cart = molecule_cart(struct, indices)
    el = [struct[i].species_string for i in indices]
    c, f, cl, br = (cart[el.index(x)] for x in ("C", "F", "Cl", "Br"))
    return float(np.sign(np.linalg.det([f - c, cl - c, br - c])))


@pytest.mark.parametrize("gamma", [75.0, 90.0, 120.0])
@pytest.mark.parametrize("flags", ["x", "y", "z", "xy", "xyz"])
def test_mirror_orientation_on_chiral_reference(gamma, flags):
    grain = chiral_grain(gamma)
    before = grain.get_structure()
    g = mirrored(grain, flags)
    after = g.get_structure()
    assert_rigid_image(before, after, matrix(flags))
    odd = sum(MIRRORS[flags]) % 2 == 1
    assert handedness(after) == (-1 if odd else 1) * handedness(before)
    compatible = gamma != 75.0 or not in_plane_flip(flags)
    assert (g.mirror_mismatch < 1e-8) == compatible


@pytest.mark.parametrize("gamma", [90.0, 120.0])
def test_boundary_mirror_orientation_on_chiral_reference(gamma):
    """On a mirror-symmetric cell grain_1 is the x-mirror image of grain_0."""
    gb = GrainBoundary(chiral_grain(gamma), mirror_x=True, translation_vec=[0, 0, 2])
    s = gb.get_structure()
    groups = molecule_groups(s)
    grain_of = np.array(s.site_properties["grain"])
    (m0,) = [v for v in groups.values() if grain_of[v[0]] == 0]
    (m1,) = [v for v in groups.values() if grain_of[v[0]] == 1]
    np.testing.assert_allclose(
        internal_vectors(s, m1), internal_vectors(s, m0) @ matrix("x"), atol=1e-8
    )
    gb_oblique = GrainBoundary(chiral_grain(75.0), mirror_x=True)
    with pytest.raises(IncompatibleMirrorError):
        gb_oblique.get_structure()


# ----------------------------------------------------------- inorganic cells


def test_inorganic_oblique_cell_mgo_310():
    """The same failure without molecules: MgO (310) has a 57.7 degree cell."""
    grain = next(GrainGenerator(example_bulk("MgO"), [3, 1, 0], orthogonal_c=True))
    grain.bulk_repeats = 2
    before = grain.get_structure()
    after = mirrored(grain, "x")
    assert after.mirror_mismatch > 1
    assert_rigid_image(before, after.get_structure(), matrix("x"))
    # here k = round(2 b_x / a) = 1, so the returned basis b' = M b + a is not
    # simply the original b at 180 - gamma, but it spans the mirrored lattice
    lattice, cell = grain.lattice, after.mirrored_lattice
    assert round(2 * lattice.matrix[1, 0] / lattice.matrix[0, 0]) == 1
    assert cell.b == pytest.approx(6.652, abs=1e-3) != lattice.b
    assert cell.gamma == pytest.approx(32.31, abs=1e-2)
    assert cell.gamma != pytest.approx(180 - lattice.gamma, abs=1)
    assert_same_metric(cell, lattice)
    gb = GrainBoundary(grain, mirror_x=True, translation_vec=[0, 0, 2.0])
    with pytest.raises(IncompatibleMirrorError):
        gb.get_structure()
    # the underlying lattice is rectangular: a [1, 7] supercell fits exactly
    best = mirror_supercells(grain.oriented_unit_cell.lattice.matrix, MIRRORS["x"])
    assert best[0][:2] == (1, 7) and best[0][2] < 1e-8
    gb.ab_supercell([1, 7])
    assert gb.mirror_mismatch < 1e-8
    s = gb.get_structure()
    d = s.distance_matrix
    np.fill_diagonal(d, np.inf)
    assert d.min() > 1.9


@pytest.mark.parametrize("hkl", [[1, 1, 1], [1, 0, 0]])
def test_mirror_symmetric_inorganic_cells_unchanged(hkl):
    grain = next(GrainGenerator(example_bulk("MgO"), hkl, orthogonal_c=True))
    for flags in ("x", "y"):
        g = mirrored(grain, flags)
        assert g.mirror_mismatch < 1e-8
        np.testing.assert_array_equal(g.mirrored_lattice.matrix, grain.lattice.matrix)
        assert_rigid_image(grain.get_structure(), g.get_structure(), matrix(flags))


# ------------------------------------------------------------ cell helper


@pytest.mark.parametrize(
    "a, b, compatible",
    [
        ([4, 0, 0], [0, 5, 0], True),  # rectangular
        ([4, 0, 0], [2, 3, 0], True),  # centred rectangular / hexagonal
        ([4, 0, 0], [-2, 3.464, 0], True),
        ([4, 0, 0], [6, 3, 0], True),  # b_x outside the cell, 2 b_x / a = 3
        ([4, 0, 0], [1, 3, 0], False),
        ([4, 0, 0], [-0.3, 3, 0], False),
    ],
)
def test_mirror_in_plane_cell(a, b, compatible):
    m = np.array([a, b, [0.5, -0.2, 7.0]], dtype=float)
    for flags in ("", "z", "xy", "xyz"):
        out, mismatch = mirror_in_plane_cell(m, MIRRORS[flags])
        assert mismatch == 0
        np.testing.assert_array_equal(out, m)
    for flags in ("x", "y", "xz", "yz"):
        out, mismatch = mirror_in_plane_cell(m, MIRRORS[flags])
        assert (mismatch < 1e-12) == compatible
        np.testing.assert_array_equal(out[[0, 2]], m[[0, 2]])
        assert out[1, 1] == m[1, 1]
        # b' is a vector of the mirrored lattice: (-b_x, b_y) + k a
        k = (out[1, 0] + m[1, 0]) / m[0, 0]
        assert k == pytest.approx(round(k), abs=1e-12)
        assert mismatch == pytest.approx(abs(out[1, 0] - m[1, 0]))
        assert mismatch <= m[0, 0] / 2 + 1e-12


def assert_same_metric(lattice_1: Lattice, lattice_2: Lattice):
    """Same lattice up to a rotation or reflection (equal Niggli-reduced cells)."""
    red_1 = lattice_1.get_niggli_reduced_lattice()
    red_2 = lattice_2.get_niggli_reduced_lattice()
    np.testing.assert_allclose(red_1.abc, red_2.abc, atol=1e-8)
    np.testing.assert_allclose(red_1.angles, red_2.angles, atol=1e-6)


@pytest.mark.parametrize(
    "b, k",
    [([1.5, 3, 0], 1), ([-1.5, 3, 0], -1), ([5.5, 3, 0], 3), ([0.9, 3, 0], 0)],
)
def test_mirrored_basis_with_lattice_shift(b, k):
    """b' = M b + k a: |b'| = |b| and gamma' = 180 - gamma only when k = 0."""
    a = np.array([4.0, 0, 0])
    m = np.array([a, b, [0.3, -0.4, 10.0]])
    lattice = Lattice(m)
    for flags in ("x", "y", "xz"):
        out, mismatch = mirror_in_plane_cell(m, MIRRORS[flags])
        mirrored_b = np.array([-b[0], b[1], 0.0])
        np.testing.assert_allclose(out[1], mirrored_b + k * a, atol=1e-12)
        assert mismatch == pytest.approx(abs(out[1, 0] - b[0]))
        cell = Lattice(out)
        assert cell.volume == pytest.approx(lattice.volume)
        if k == 0:
            assert cell.b == pytest.approx(lattice.b)
            assert cell.gamma == pytest.approx(180 - lattice.gamma)
        else:
            assert cell.b != pytest.approx(lattice.b)
            assert cell.gamma != pytest.approx(180 - lattice.gamma)
        # the in-plane lattice is the mirror image: (a, b') spans the same
        # lattice as (a, M b), which has the original's metric
        in_plane = Lattice([a, out[1], [0, 0, 10.0]])
        assert_same_metric(in_plane, Lattice([a, b, [0, 0, 10.0]]))


def test_mirror_in_plane_cell_needs_grain_axes():
    with pytest.raises(ValueError, match="a along x"):
        mirror_in_plane_cell(np.eye(3)[[1, 0, 2]], MIRRORS["x"])
