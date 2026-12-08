"""Mirrors of a FAPbI3 (211) grain, whose in-plane cell is oblique (81.3 deg).

mirror_z (a twin across the boundary plane) keeps the in-plane cell, so it
works in a GrainBoundary. mirror_x or mirror_y alone maps this oblique cell
onto its mirror image (98.7 deg): a single mirrored grain is returned in that
mirrored cell with every formamidinium (FA) ion intact, but it cannot share a
periodic cell with an unmirrored grain, so GrainBoundary refuses to build it
(IncompatibleMirrorError) instead of tearing apart the FA ions on the cell
edge. A supercell in which the mirror nearly fits can be used by allowing the
small strain explicitly with mirror_tol.

Every structure is written as an element-sorted POSCAR, read back, and checked
with geometry alone: periodic C-N <= 1.60 A and C-H/N-H <= 1.25 A, a whole FA
being C bonded to 2 N + 1 H and each N to the C + 2 H. These cut-offs suit this
check only; they are not a general bond model.
"""

import warnings
from itertools import combinations

from pymatgen.core import Structure

from gbmaker import GrainBoundary, GrainGenerator, IncompatibleMirrorError
from gbmaker.warnings import GBMakerWarning

CUTOFF = {("C", "N"): 1.60, ("C", "H"): 1.25, ("H", "N"): 1.25}


def fa_count(struct):
    """(whole FA, isolated H) from minimum-image distances only."""
    el = [site.species_string for site in struct]
    organic = [i for i, e in enumerate(el) if e in ("C", "N", "H")]
    d = struct.distance_matrix
    adj = {i: set() for i in organic}
    for i, j in combinations(organic, 2):
        if d[i, j] <= CUTOFF.get(tuple(sorted((el[i], el[j]))), 0):
            adj[i].add(j)
            adj[j].add(i)
    whole = 0
    for c in (i for i in organic if el[i] == "C"):
        n = [j for j in adj[c] if el[j] == "N"]
        h = {j for p in [c, *n] for j in adj[p] if el[j] == "H"}
        if (
            len(adj[c]) == 3
            and len(n) == 2
            and all(sorted(el[j] for j in adj[k]) == ["C", "H", "H"] for k in n)
            and len(h) == 5
            and all(len(adj[j]) == 1 for j in h)
        ):
            whole += 1
    return whole, sum(el[i] == "H" and not adj[i] for i in organic)


def write_and_check(struct, filename):
    struct.get_sorted_structure().to(fmt="poscar", filename=filename)
    s = Structure.from_file(filename)
    whole, isolated = fa_count(s)
    print(f"  {filename:28s} {len(s):5d} atoms  gamma = {s.lattice.gamma:6.2f}  "
          f"{whole:3d} whole FA  {isolated} isolated H")  # fmt: skip


bulk = Structure.from_file("POSCAR-bulk")
gg = GrainGenerator(bulk, [2, 1, 1], relative_to_bulk=True, molecules=True)
grain = gg.get_grains()[0]
grain.orthogonal_c = True
print(f"(211) grain: {len(grain)} atoms, in-plane gamma = {grain.lattice.gamma:.2f}")

print("Single grains (a fresh copy for each mirror):")
for axis in ["none", "x", "y", "z"]:
    g = grain.copy()
    if axis != "none":
        setattr(g, f"mirror_{axis}", True)
    print(f"  mirror {axis}: mirror_mismatch = {g.mirror_mismatch:.3f} A")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GBMakerWarning)  # x, y: cell changes
        write_and_check(g.get_structure(), f"211_grain_{axis}.vasp")

print("Grain boundaries (grain_0 unmirrored; 2 A gap at both interfaces):")
for axis in ["none", "z", "x"]:
    mirror = {} if axis == "none" else {f"mirror_{axis}": True}
    gb = GrainBoundary(
        grain.copy(), **mirror, translation_vec=[0, 0, 2.0], vacuum=2.0, merge_tol=1.0
    )
    try:
        write_and_check(gb.get_structure(), f"211_gb_{axis}.vasp")
    except IncompatibleMirrorError as err:
        print(f"  mirror {axis}: refused, IncompatibleMirrorError:\n    {err}")

# Opt-in: in a [1, 5] supercell mirror_x misses the lattice by only 0.023 A
# (over 133 A); allowing that strain explicitly builds the boundary.
gb = GrainBoundary(grain.copy(), mirror_x=True, translation_vec=[0, 0, 2.0],
                   vacuum=2.0, merge_tol=1.0)  # fmt: skip
gb.ab_supercell([1, 5])
gb.mirror_tol = 0.05
print(f"[1, 5] supercell, mirror_x: mirror_mismatch = {gb.mirror_mismatch:.4f} A")
write_and_check(gb.get_structure(), "211_gb_x_supercell_1x5.vasp")
