from collections import Counter

import numpy as np
import pytest
from conftest import example_bulk
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice, Structure
from scipy.spatial.transform import Rotation

from gbmaker import GrainBoundary, GrainBoundaryGenerator, GrainGenerator
from gbmaker.molecules import (
    MOLECULE_PROPERTY,
    _align,
    find_molecules,
    merge_sites,
    molecule_groups,
    unwrap_molecule,
)

FA_SIZE = 8  # formamidinium, CH(NH2)2+


@pytest.fixture(scope="module")
def fapbi3() -> Structure:
    return example_bulk("FAPbI3")


def count_fa(struct):
    """(whole FA molecules, atoms of C, N and H not in a whole FA)."""
    molecules, _ = find_molecules(struct)
    whole = sum(1 for m in molecules if len(m) == FA_SIZE)
    counts = Counter(s.species_string for s in struct)
    stray = counts["C"] + counts["N"] + counts["H"] - FA_SIZE * whole
    return whole, stray


class TestFindMolecules:
    def test_fapbi3_has_four_formamidinium(self, fapbi3):
        molecules, _ = find_molecules(fapbi3)
        assert len(molecules) == 4
        for m in molecules:
            assert Counter(fapbi3[i].species_string for i in m) == {
                "C": 1,
                "N": 2,
                "H": 5,
            }

    @pytest.mark.parametrize("name", ["MgO", "Sb2Se3", "mHfO2", "Cu3AsS4", "Fe3O4"])
    def test_inorganic_structures_have_no_organic_molecules(self, name):
        assert find_molecules(example_bulk(name))[0] == []

    def test_inorganic_molecular_units_on_request(self):
        s = example_bulk("Cu3AsS4")
        molecules, _ = find_molecules(s, require_organic=False)
        assert molecules
        assert all(
            sorted({s[i].species_string for i in m}) == ["As", "S"] for m in molecules
        )

    def test_explicit_bonds(self, fapbi3):
        bonds = {("C", "N"): 1.5, ("N", "H"): 1.2, ("C", "H"): 1.2}
        molecules, _ = find_molecules(fapbi3, bonds=bonds)
        assert sorted(len(m) for m in molecules) == [FA_SIZE] * 4

    def test_images_make_molecules_whole(self, fapbi3):
        molecules, images = find_molecules(fapbi3)
        for m in molecules:
            cart = fapbi3.lattice.get_cartesian_coords(
                fapbi3.frac_coords[m] + images[m]
            )
            span = np.linalg.norm(cart[:, None] - cart[None], axis=-1).max()
            assert span < 4.5

    def test_unwrap_molecule(self, fapbi3):
        molecules, images = find_molecules(fapbi3)
        m = molecules[0]
        wrapped = np.mod(fapbi3.frac_coords[m] + images[m] + 0.37, 1)
        unwrapped = unwrap_molecule(fapbi3.lattice, wrapped)
        cart = fapbi3.lattice.get_cartesian_coords(unwrapped)
        assert np.linalg.norm(cart[:, None] - cart[None], axis=-1).max() < 4.5


@pytest.mark.parametrize("hkl", [[1, 0, 0], [1, 1, 0], [1, 1, 1], [2, 1, 0]])
def test_terminations_keep_molecules_whole(fapbi3, hkl):
    without = GrainGenerator(fapbi3, hkl)
    gg = GrainGenerator(fapbi3, hkl, molecules=True)
    assert 0 < len(gg) <= len(without)
    for grain in gg:
        grain.bulk_repeats = 2
        s = grain.get_structure()
        whole, stray = count_fa(s)
        assert stray == 0
        groups = molecule_groups(s)
        assert len(groups) == whole
        assert all(len(v) == FA_SIZE for v in groups.values())


def test_terminations_break_molecules_without_option(fapbi3):
    # documents why the option exists
    strays = []
    for grain in GrainGenerator(fapbi3, [2, 1, 0]):
        grain.bulk_repeats = 2
        strays.append(count_fa(grain.get_structure())[1])
    assert max(strays) > 0


@pytest.mark.parametrize("hkl", [[1, 0, 0], [2, 1, 0]])
def test_stacked_grains_reproduce_bulk(fapbi3, hkl):
    grain = next(GrainGenerator(fapbi3, hkl, molecules=True))
    grain.bulk_repeats = 2
    ouc = grain.oriented_unit_cell
    gap = ouc.lattice.matrix[2, 2] - ouc.cart_coords[:, 2].max()
    s = GrainBoundary(grain, translation_vec=[0, 0, gap]).get_structure()
    ref = Structure.from_sites(ouc) * [1, 1, 4]
    matcher = StructureMatcher(
        primitive_cell=False, scale=False, attempt_supercell=False
    )
    assert matcher.fit(s, ref)


def test_molecule_labels_unique_in_boundary(fapbi3):
    gbg = GrainBoundaryGenerator(
        fapbi3, [1, 0, 0], molecules=True, mirror_z=True, bulk_repeats=2,
        translation_vec=[0, 0, 2.0],
    )  # fmt: skip
    gb = next(gbg)
    gb.ab_supercell([2, 1])
    s = gb.get_structure()
    groups = molecule_groups(s)
    assert all(len(v) == FA_SIZE for v in groups.values())
    assert len(groups) == count_fa(s)[0]
    # every molecule comes from a single grain
    grain = np.array(s.site_properties["grain"])
    assert all(len(set(grain[v])) == 1 for v in groups.values())


def test_no_molecule_property_by_default(mgo):
    grain = next(GrainGenerator(mgo, [1, 1, 1]))
    assert MOLECULE_PROPERTY not in grain.get_structure().site_properties


class TestMerging:
    @pytest.mark.parametrize("hkl, tol", [([1, 0, 0], 0.5), ([1, 1, 1], 1.0)])
    def test_merge_removes_whole_molecules(self, fapbi3, hkl, tol):
        grain = next(GrainGenerator(fapbi3, hkl, molecules=True, orthogonal_c=True))
        grain.bulk_repeats = 2
        gb = GrainBoundary(grain, mirror_z=True, translation_vec=[0, 0, 0])
        unmerged = gb.get_structure()
        gb.merge_tol = tol
        merged = gb.get_structure()
        assert len(merged) < len(unmerged)
        whole, stray = count_fa(merged)
        assert stray == 0
        assert len(molecule_groups(merged)) == whole
        # grain 0 molecules are kept in preference to grain 1
        grain_label = np.array(merged.site_properties["grain"])
        n0 = len({m for m, g in zip(merged.site_properties["molecule"], grain_label)
                  if m >= 0 and g == 0})  # fmt: skip
        assert n0 == len(molecule_groups(grain.get_structure()))

    def test_atom_by_atom_merge_leaves_fragments(self, fapbi3):
        # documents the behaviour the molecule-aware merge replaces
        grain = next(GrainGenerator(fapbi3, [1, 0, 0], orthogonal_c=True))
        grain.bulk_repeats = 2
        gb = GrainBoundary(
            grain, mirror_z=True, translation_vec=[0, 0, 0], merge_tol=0.5
        )
        assert count_fa(gb.get_structure())[1] > 0

    def test_with_merge_bond_lengths_unchanged(self, fapbi3):
        grain = next(
            GrainGenerator(fapbi3, [1, 1, 1], molecules=True, orthogonal_c=True)
        )
        grain.bulk_repeats = 2
        gb = GrainBoundary(
            grain, mirror_z=True, translation_vec=[0, 0, 0], merge_tol=1.0
        )
        s = gb.get_structure()
        ref = sorted_bonds(fa_reference(fapbi3)[0])
        for indices in molecule_groups(s).values():
            cart = s.lattice.get_cartesian_coords(
                unwrap_molecule(s.lattice, s.frac_coords[indices])
            )
            # the FA molecules in the bulk file differ by ~1e-4 A
            np.testing.assert_allclose(sorted_bonds(cart), ref, atol=1e-3)

    def test_without_molecules_matches_pymatgen(self, mgo):
        s = mgo * [2, 1, 1]
        s.append("Mg", [0.01, 0, 0])
        expected = s.copy()
        expected.merge_sites(tol=0.2, mode="delete")
        merged = merge_sites(s, 0.2)
        assert len(merged) == len(expected) == len(s) - 1

    def test_atoms_within_a_molecule_never_merge(self, fapbi3):
        labelled = GrainGenerator(fapbi3, [1, 0, 0], molecules=True)
        grain = labelled.get_grains()[0]
        s = grain.get_structure()
        # tolerance larger than C-H and N-H bonds
        merged = merge_sites(s, 1.2)
        assert count_fa(merged) == count_fa(s)


def fa_reference(fapbi3):
    """Cartesian coordinates, elements and masses of one FA molecule."""
    molecules, images = find_molecules(fapbi3)
    m = molecules[0]
    cart = fapbi3.lattice.get_cartesian_coords(fapbi3.frac_coords[m] + images[m])
    elements = [fapbi3[i].species_string for i in m]
    masses = np.array([fapbi3[i].species.weight for i in m])
    return cart, elements, masses


def sorted_bonds(cart):
    d = np.linalg.norm(cart[:, None] - cart[None], axis=-1)
    return np.sort(d[(d > 0) & (d < 1.6)])


def two_molecule_box(a_cart, a_el, b_cart, b_el):
    return Structure(
        Lattice.cubic(20),
        a_el + b_el,
        np.vstack([a_cart, b_cart]),
        coords_are_cartesian=True,
        site_properties={MOLECULE_PROPERTY: [0] * len(a_el) + [1] * len(b_el)},
    )


class TestAveragedMerge:
    # below 90 degrees the rotation is unambiguous: FA's C2 symmetry can only
    # offer an alternative of at least 180 - theta degrees
    @pytest.mark.parametrize("theta", [20, 60, 85])
    def test_average_position_and_half_rotation(self, fapbi3, theta):
        cart, el, w = fa_reference(fapbi3)
        a = cart - np.average(cart, axis=0, weights=w) + 10
        rng = np.random.default_rng(theta)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        shift = np.array([0.3, -0.2, 0.25])
        b = Rotation.from_rotvec(np.radians(theta) * axis).apply(a - 10) + 10 + shift
        perm = rng.permutation(len(el))  # atom order must not matter
        s = two_molecule_box(a, el, b[perm], [el[i] for i in perm])
        merged = merge_sites(s, tol=1.0)
        expected = (
            Rotation.from_rotvec(np.radians(theta / 2) * axis).apply(a - 10)
            + 10
            + shift / 2
        )
        assert len(merged) == len(el)
        np.testing.assert_allclose(merged.cart_coords, expected, atol=1e-8)

    @pytest.mark.parametrize("theta", [120, 150, 175])
    def test_large_rotation_gives_midpoint(self, fapbi3, theta):
        """The merged molecule is turned equally far from both copies."""
        cart, el, w = fa_reference(fapbi3)
        a = cart - np.average(cart, axis=0, weights=w)
        axis = np.array([1.0, 2.0, -0.5]) / np.linalg.norm([1.0, 2.0, -0.5])
        b = Rotation.from_rotvec(np.radians(theta) * axis).apply(a)
        merged = merge_sites(two_molecule_box(a + 10, el, b + 10, el), tol=1.0)
        m = merged.cart_coords - 10

        def turn(p, q):
            perm, rot, deviation = _align(p, q, el, el, w)
            # FA in the bulk file is only C2-symmetric to ~1e-4 A
            assert deviation < 1e-3
            return np.degrees(np.arccos(np.clip((np.trace(rot) - 1) / 2, -1, 1)))

        to_a, to_b = turn(a, m), turn(b, m)
        assert to_a == pytest.approx(to_b, abs=1e-6)
        assert to_a <= 90 + 1e-6

    def test_mirror_image_of_planar_molecule_is_averaged(self, fapbi3):
        cart, el, w = fa_reference(fapbi3)
        a = cart - np.average(cart, axis=0, weights=w) + 10
        b = Rotation.from_euler("x", 40, degrees=True).apply((a - 10) * [1, 1, -1])
        merged = merge_sites(two_molecule_box(a, el, b + 10.2, el), tol=1.0)
        assert len(merged) == len(el)
        np.testing.assert_allclose(
            sorted_bonds(merged.cart_coords), sorted_bonds(a), atol=1e-6
        )
        w_merged = [site.species.weight for site in merged]
        np.testing.assert_allclose(
            np.average(merged.cart_coords, axis=0, weights=w_merged), 10.1, atol=1e-8
        )

    def test_chiral_mirror_images_are_not_averaged(self):
        x = np.array([[0, 0, 0], [0.63, 0.63, 0.63], [-0.8, -0.8, 0.8],
                      [-1.0, 1.0, -1.0], [1.1, -1.1, -1.1]])  # fmt: skip
        el = ["C", "H", "F", "Cl", "Br"]
        s = two_molecule_box(x + 10, el, x * [1, 1, -1] + [10, 10, 10.2], el)
        with pytest.warns(UserWarning, match="could not be averaged"):
            merged = merge_sites(s, tol=1.0)
        np.testing.assert_allclose(merged.cart_coords, x + 10, atol=1e-8)

    def test_keep_first_option(self, fapbi3):
        cart, el, w = fa_reference(fapbi3)
        a = cart - np.average(cart, axis=0, weights=w) + 10
        b = Rotation.from_euler("z", 30, degrees=True).apply(a - 10) + 10.2
        s = two_molecule_box(a, el, b, el)
        merged = merge_sites(s, tol=1.0, average_molecules=False)
        np.testing.assert_allclose(merged.cart_coords, a, atol=1e-8)

    def test_three_copies_average_equally(self, fapbi3):
        cart, el, w = fa_reference(fapbi3)
        a = cart - np.average(cart, axis=0, weights=w)
        copies = [a + 10, a + [10.3, 10, 10], a + [10, 10.3, 10]]
        s = Structure(
            Lattice.cubic(20),
            el * 3,
            np.vstack(copies),
            coords_are_cartesian=True,
            site_properties={MOLECULE_PROPERTY: [0] * 8 + [1] * 8 + [2] * 8},
        )
        merged = merge_sites(s, tol=0.5)
        np.testing.assert_allclose(merged.cart_coords, a + [10.1, 10.1, 10], atol=1e-8)


def test_symmetrize_removes_whole_molecules(fapbi3):
    grains = GrainGenerator(fapbi3, [1, 0, 0], molecules=True, symmetrize=True)
    assert len(grains) == 2  # PbI2- and FAI-terminated
    for grain in grains:
        s = grain.get_structure()
        assert count_fa(s)[1] == 0
        assert grain.get_slab().is_symmetric()


@pytest.mark.parametrize("hkl", [[1, 0, 0], [2, 1, 0]])
def test_symmetrize_removes_at_most_one_unit_cell(fapbi3, hkl):
    # regression: removing whole molecules must count atoms, not steps, or a
    # grain can be stripped down to a single inorganic layer
    grains = GrainGenerator(
        fapbi3, hkl, molecules=True, symmetrize=True, orthogonal_c=True
    )
    assert len(grains) >= 1
    for grain in grains:
        s = grain.get_structure()
        assert len(s) >= grain.bulk_repeats * len(grain.oriented_unit_cell)
        assert count_fa(s) == (len(molecule_groups(s)), 0)
        assert len(molecule_groups(s)) > 0
        assert grain.get_slab().is_symmetric()


def test_reconstruction_removes_whole_molecules(fapbi3):
    grain = next(GrainGenerator(fapbi3, [1, 0, 0], molecules=True))
    grain.bulk_repeats = 3
    z_cut = grain.thickness / 2
    s = grain.get_structure(reconstruction=lambda g, site: site.z < z_cut)
    assert count_fa(s)[1] == 0
    for indices in molecule_groups(s).values():
        assert all(s[i].z < z_cut for i in indices)


def test_no_molecules_found_warns(mgo):
    from gbmaker import GBMakerWarning

    with pytest.warns(GBMakerWarning, match="no molecules"):
        GrainGenerator(mgo, [1, 1, 1], molecules=True)
