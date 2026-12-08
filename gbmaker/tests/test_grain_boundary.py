import numpy as np
import pytest
from conftest import EXAMPLES, example_bulk
from pymatgen.analysis.structure_matcher import StructureMatcher

from gbmaker import GrainBoundary, GrainBoundaryGenerator, GrainGenerator


def min_distance(struct) -> float:
    d = struct.distance_matrix
    np.fill_diagonal(d, np.inf)
    return d.min()


def bulk_gap(grain) -> float:
    """z gap that makes two stacked grains continue the bulk crystal."""
    ouc = grain.oriented_unit_cell
    return ouc.lattice.matrix[2, 2] - ouc.cart_coords[:, 2].max()


@pytest.mark.parametrize(
    "name, hkl",
    [
        ("MgO", [1, 1, 1]),
        ("MgO", [3, 1, 0]),
        ("Sb2Se3", [0, 1, 1]),
        ("mHfO2", [1, 0, 1]),
    ],
)
def test_unmirrored_boundary_reproduces_bulk(name, hkl):
    """Regression: non-orthogonal c-vectors used to be sheared in-plane."""
    grain = next(GrainGenerator(example_bulk(name), hkl))
    grain.bulk_repeats = 2
    gb = GrainBoundary(grain, translation_vec=[0, 0, bulk_gap(grain)])
    s = gb.get_structure()
    ref = grain.oriented_unit_cell * [1, 1, 4]
    assert len(s) == len(ref)
    matcher = StructureMatcher(
        primitive_cell=False, scale=False, attempt_supercell=False
    )
    assert matcher.fit(s, ref)


def test_grain_positions_preserved_in_boundary():
    grain = next(GrainGenerator(example_bulk("Sb2Se3"), [0, 1, 1]))
    gb = GrainBoundary(grain, translation_vec=[0, 0, 1.0])
    s = gb.get_structure()
    g = grain.get_structure()
    for site_gb, site_g in zip(s[: len(g)], g):
        frac = s.lattice.get_fractional_coords(site_g.coords)
        assert site_gb.distance_and_image_from_frac_coords(frac)[0] < 1e-6


def test_stacking_fault_has_sensible_distances(mgo):
    gb = GrainBoundaryGenerator(mgo, [1, 1, 1], hkl_thickness=5).get_grain_boundaries()[
        0
    ]
    gb.fractional_translation_vec = [0.25, 0, 0]
    gb.translation_vec += (
        2.0 / gb.grain_0.lattice.matrix[2, 2] * gb.grain_0.lattice.matrix[2]
    )
    assert min_distance(gb.get_structure()) > 1.9


def test_mirror_twin_has_grain_property(mgo):
    grain = next(GrainGenerator(mgo, [3, 1, 0], orthogonal_c=True))
    grain.hkl_thickness = 5
    gb = GrainBoundary(grain, mirror_z=True, translation_vec=[0, 0, 2.0])
    s = gb.get_structure()
    assert set(s.site_properties["grain"]) == {0, 1}
    assert len(s) == 2 * len(grain)
    assert not gb.grain_0.mirror_z and gb.grain_1.mirror_z


def test_same_grain_twice_is_copied(mgo):
    grain = next(GrainGenerator(mgo, [1, 1, 1]))
    gb = GrainBoundary(grain, grain, mirror_z=True)
    assert gb.grain_1 is not gb.grain_0
    assert not grain.mirror_z


class TestTranslation:
    def test_two_vector_in_constructor(self, mgo):
        grain = next(GrainGenerator(mgo, [1, 1, 1]))
        gb = GrainBoundary(grain, translation_vec=[0.5, 0.5])
        np.testing.assert_allclose(gb.translation_vec, [0.5, 0.5, 0])

    def test_two_vector_keeps_z(self, mgo):
        gb = GrainBoundary(
            next(GrainGenerator(mgo, [1, 1, 1])), translation_vec=[0, 0, 2]
        )
        gb.translation_vec = [1, 0]
        np.testing.assert_allclose(gb.translation_vec, [1, 0, 2])

    def test_fractional_round_trip_keeps_z(self, mgo):
        gb = GrainBoundary(
            next(GrainGenerator(mgo, [1, 1, 1])), translation_vec=[0, 0, 2]
        )
        gb.fractional_translation_vec = [0.25, 0.5]
        np.testing.assert_allclose(gb.fractional_translation_vec, [0.25, 0.5])
        assert gb.translation_vec[2] == pytest.approx(2)

    def test_fractional_three_components_sets_gap_in_angstrom(self, mgo):
        gb = GrainBoundary(
            next(GrainGenerator(mgo, [1, 1, 1])), translation_vec=[0, 0, 2]
        )
        gb.fractional_translation_vec = [0.25, 0, 1.5]
        assert gb.translation_vec[2] == pytest.approx(1.5)

    def test_in_place_edit_reaches_grain_1(self, mgo):
        gb = GrainBoundary(next(GrainGenerator(mgo, [1, 1, 1])))
        gb.translation_vec[0] = 1.0
        gb.get_structure()
        assert gb.grain_1.translation_vec[0] == pytest.approx(1.0)


class TestScanAndConvergence:
    def test_scan_yields_grid_and_restores_state(self, mgo):
        grain = next(GrainGenerator(mgo, [1, 1, 1], orthogonal_c=True))
        gb = GrainBoundary(
            grain, mirror_z=True, translation_vec=[0, 0, 2.0], vacuum=3.0
        )
        structures = list(gb.scan(na=2, nb=3))
        assert len(structures) == 6
        np.testing.assert_allclose(gb.translation_vec, [0, 0, 2.0])
        assert gb.vacuum == 3.0

    def test_scan_c_steps_grow_vacuum_in_angstrom(self, mgo):
        grain = next(GrainGenerator(mgo, [1, 1, 1], orthogonal_c=True))
        gb = GrainBoundary(grain, translation_vec=[0, 0, 2.0], vacuum=2.0)
        c0 = gb.lattice.c
        dc = 0.5 / c0  # half an Angstrom per step
        heights = [s.lattice.c for s in gb.scan(1, 1, nc=3, dc=dc)]
        np.testing.assert_allclose(np.diff(heights), 1.0, atol=1e-8)

    def test_convergence_keeps_supercell_and_original(self, mgo):
        gb = GrainBoundaryGenerator(
            mgo, [1, 1, 1], mirror_z=True
        ).get_grain_boundaries()[0]
        gb.ab_supercell([2, 2])
        n_before = len(gb.get_structure())
        gbs = list(gb.convergence(range(4)))
        assert [g.grain_0.bulk_repeats for g in gbs] == [1, 2, 3]
        for i, g in enumerate(gbs, start=1):
            assert list(g.grain_0.ab_scale) == [2, 2]
            assert len(g.get_structure()) == i * n_before
        assert gb.grain_0.bulk_repeats == 1


class TestGenerator:
    def test_reiterable_and_len(self, mgo):
        gbg = GrainBoundaryGenerator(mgo, [1, 1, 1], mirror_z=True, symmetrize=True)
        assert len(gbg) == 2
        assert len(list(gbg)) == len(gbg.get_grain_boundaries()) == 2
        next(gbg)

    def test_two_orientations(self):
        gbg = GrainBoundaryGenerator(
            example_bulk("MgO"), [1, 0, 0], miller_1=[1, 1, 0], average_lattice=True
        )
        assert len(gbg) == len(gbg.grains_0) * len(gbg.grains_1)

    def test_thickness_options(self, mgo):
        gbg = GrainBoundaryGenerator(mgo, [1, 1, 1], thickness=12.0)
        assert all(g.thickness >= 12.0 for g in gbg.grains_0)

    def test_generated_boundaries_are_independent(self, mgo):
        gb_a, gb_b = GrainBoundaryGenerator(
            mgo, [1, 1, 1], symmetrize=True
        ).get_grain_boundaries()
        gb_a.grain_0.bulk_repeats = 5
        assert gb_b.grain_0.bulk_repeats == 1

    def test_from_file(self):
        gbg = GrainBoundaryGenerator.from_file(
            str(EXAMPLES / "MgO" / "POSCAR-bulk"),
            [1, 1, 1],
            mirror_z=True,
            symmetrize=True,
        )
        assert len(gbg) >= 1
