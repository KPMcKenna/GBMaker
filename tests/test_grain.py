import numpy as np
import pytest
from conftest import example_bulk
from pymatgen.analysis.structure_matcher import StructureMatcher

from gbmaker import Grain, GrainGenerator


def min_distance(struct) -> float:
    d = struct.distance_matrix
    np.fill_diagonal(d, np.inf)
    return d.min()


class TestTerminations:
    def test_mgo_111_symmetrized_terminations(self, mgo):
        # Mg- and O-terminated (111) grains are related by inversion so are one
        # termination, until the surfaces are symmetrized
        assert len(GrainGenerator(mgo, [1, 1, 1])) == 1
        grains = GrainGenerator(mgo, [1, 1, 1], symmetrize=True).get_grains()
        assert len(grains) == 2
        formulas = {g.get_structure()[0].species_string for g in grains}
        assert formulas == {"Mg", "O"}

    @pytest.mark.parametrize(
        "name, hkl, ftol",
        [
            ("Sb2Se3", [0, 1, 1], 0.6),
            ("CuPbSbS3", [0, 1, 1], 0.8),
            ("mHfO2", [1, 0, 1], 0.1),
        ],
    )
    def test_cuts_never_split_a_layer(self, name, hkl, ftol):
        gg = GrainGenerator(example_bulk(name), hkl, ftol=ftol)
        c = np.mod(gg.oriented_unit_cell.frac_coords[:, 2], 1)
        for shift in gg._calculate_possible_shifts(ftol):
            dist = np.abs((c - shift + 0.5) % 1 - 0.5) * gg._proj_height
            assert dist.min() >= ftol / 2 - 1e-9

    def test_shifts_in_unit_interval(self, mgo):
        gg = GrainGenerator(mgo, [3, 1, 0])
        shifts = gg._calculate_possible_shifts(0.1)
        assert all(0 <= s < 1 for s in shifts)

    def test_single_layer_gives_one_shift(self, mgo):
        gg = GrainGenerator(mgo, [1, 0, 0])
        # a huge tolerance merges every atom into one layer
        assert len(gg._calculate_possible_shifts(tol=100)) == 1

    def test_termination_order_matches_v0_2_0(self):
        # thicknesses of each termination, in the order GBMaker 0.2.0 returned them
        expected = {
            ("mHfO2", (1, 0, 0), 0.02): [4.505, 4.191, 4.025, 4.313],
            ("mHfO2", (1, 0, 1), 0.1): [3.205, 2.327, 3.263],
            ("Cu3AsS4", (1, 0, 0), 0.1): [5.411, 6.031, 3.99],
        }
        # For both mHfO2 cases the 0.2.0 rule compares a value that is exactly
        # 1.0 on paper, so floating-point rounding decides whether the cut
        # across the cell boundary is listed first or last, and it differs
        # between platforms (e.g. Linux vs macOS). Accept either end for those;
        # the order of all other terminations must match.
        boundary_cut_ambiguous = {("mHfO2", (1, 0, 0)), ("mHfO2", (1, 0, 1))}
        for (name, hkl, ftol), thicknesses in expected.items():
            gg = GrainGenerator(example_bulk(name), list(hkl), ftol=ftol)
            got = [round(float(g.thickness), 3) for g in gg]
            allowed = [thicknesses]
            if (name, hkl) in boundary_cut_ambiguous:
                allowed += [thicknesses[1:] + thicknesses[:1]]  # first -> last
                allowed += [thicknesses[-1:] + thicknesses[:-1]]  # last -> first
            assert got in allowed


class TestGenerator:
    def test_can_iterate_twice(self, mgo):
        gg = GrainGenerator(mgo, [1, 1, 1], symmetrize=True)
        assert len(list(gg)) == len(list(gg)) == len(gg) == 2

    def test_next_and_get_grains(self, mgo):
        gg = GrainGenerator(mgo, [1, 1, 1], symmetrize=True)
        next(gg)
        assert len(gg.get_grains()) == 2
        next(gg)
        with pytest.raises(StopIteration):
            next(gg)

    def test_from_file(self):
        from conftest import EXAMPLES

        gg = GrainGenerator.from_file(
            str(EXAMPLES / "mHfO2" / "POSCAR-bulk"), [1, 0, 1]
        )
        assert len(gg) == 3


class TestGrain:
    def test_stacked_repeats_reproduce_bulk(self, mgo):
        grain = next(GrainGenerator(mgo, [1, 1, 0]))
        grain.bulk_repeats = 3
        s = grain.get_structure()
        assert len(s) == 3 * len(grain.oriented_unit_cell)
        assert min_distance(s) == pytest.approx(4.212 / 2, abs=1e-3)

    def test_thickness_setter(self, mgo):
        grain = next(GrainGenerator(mgo, [1, 1, 1]))
        grain.thickness = 15.0
        assert grain.thickness >= 15.0
        assert grain.thickness - grain.bulk_thickness < 15.0

    def test_thickness_never_below_one_repeat(self, mgo):
        grain = next(GrainGenerator(mgo, [1, 1, 1]))
        grain.thickness = 0.0
        assert grain.bulk_repeats == 1

    def test_hkl_thickness_getter_and_setter(self, mgo):
        grain = next(GrainGenerator(mgo, [1, 1, 1]))
        d111 = 4.212 / np.sqrt(3)
        assert grain.hkl_spacing == pytest.approx(d111)
        grain.hkl_thickness = 6
        assert grain.hkl_thickness == pytest.approx(grain.thickness / d111)
        assert grain.hkl_thickness >= 6

    def test_copy_keeps_all_settings(self, mgo):
        grain = next(GrainGenerator(mgo, [1, 1, 1]))
        grain.make_supercell([2, 3, 4])
        grain.translation_vec = [0.5, 0.25, 0]
        grain.mirror_z = True
        g2 = grain.copy()
        assert list(g2.ab_scale) == [2, 3] and g2.bulk_repeats == 4
        np.testing.assert_allclose(g2.translation_vec, [0.5, 0.25, 0])
        assert g2.mirror_z
        assert StructureMatcher().fit(g2.get_structure(), grain.get_structure())
        # independent
        g2.translation_vec = [1, 1, 0]
        np.testing.assert_allclose(grain.translation_vec, [0.5, 0.25, 0])

    def test_fractional_translation_round_trip(self, mgo):
        grain = next(GrainGenerator(mgo, [1, 1, 1]))
        grain.fractional_translation_vec = [0.25, 0.5]
        np.testing.assert_allclose(grain.fractional_translation_vec, [0.25, 0.5])

    def test_make_supercell_validates(self, mgo):
        grain = next(GrainGenerator(mgo, [1, 1, 1]))
        with pytest.raises(ValueError):
            grain.make_supercell([2])
        with pytest.raises(ValueError):
            grain.make_supercell([0, 1])

    def test_symmetrize(self, mgo):
        for grain in GrainGenerator(mgo, [1, 1, 1], symmetrize=True):
            assert grain.symmetrize
            s = grain.get_slab()
            assert s.is_symmetric()

    def test_repr(self, mgo):
        assert "Grain(miller_index=[1, 1, 1]" in repr(
            next(GrainGenerator(mgo, [1, 1, 1]))
        )

    def test_from_oriented_unit_cell(self):
        from conftest import EXAMPLES
        from pymatgen.core import Structure

        ouc = Structure.from_file(EXAMPLES.parent / "tutorial" / "ouc_POSCAR")
        grain = Grain.from_oriented_unit_cell(ouc, [3, 1, 0], 0)
        lat = grain.oriented_unit_cell.lattice.matrix
        # a along x, b in the xy-plane, c pointing up
        assert abs(lat[0, 1]) < 1e-8 and abs(lat[0, 2]) < 1e-8
        assert abs(lat[1, 2]) < 1e-8 and lat[2, 2] > 0
        assert grain.oriented_unit_cell.cart_coords[:, 2].min() == pytest.approx(
            0, abs=1e-8
        )
