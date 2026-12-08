"""Before/after table for mirrored FAPbI3 (211) grains and grain boundaries.

Runs against whichever GBMaker is importable, using only API that exists in
both GBMaker 0.3.0 and the revised version, so the same command gives the
"before" and "after" columns:

    PYTHONPATH=/path/to/gbmaker python compare_mirror.py /path/to/gbmaker

Every structure is checked twice: by geometry against the unmirrored grain
(minimum-image distances, and each molecule's internal vectors against the
mirror applied to the original ones), and by the FA audit of check_mirror.py
after an element-sorted POSCAR round trip.
"""

import argparse
import tempfile
import warnings
from pathlib import Path

import numpy as np
from check_mirror import count_fa_and_isolated_h
from pymatgen.core import Structure

from gbmaker import GrainBoundary, GrainGenerator
from gbmaker.molecules import molecule_groups, unwrap_molecule

warnings.simplefilter("ignore")
FLAGS = {"none": "", "x": "x", "y": "y", "z": "z", "x+y": "xy", "x+z": "xz"}


def mirrored(grain, flags):
    grain = grain.copy()
    for axis in "xyz":
        setattr(grain, f"mirror_{axis}", axis in flags)
    return grain


def audit(struct, tmp):
    path = Path(tmp) / "check.vasp"
    struct.get_sorted_structure().to(fmt="poscar", filename=str(path))
    reloaded = Structure.from_file(path)
    return (len(reloaded), *count_fa_and_isolated_h(reloaded))


def slab_distances(struct):
    """Minimum-image distances over in-plane images only (vacuum along c)."""
    cart = struct.cart_coords
    diff = cart[None] - cart[:, None]
    a, b = struct.lattice.matrix[:2]
    shifts = [i * a + j * b for i in range(-2, 3) for j in range(-2, 3)]
    return np.min([np.linalg.norm(diff + s, axis=-1) for s in shifts], axis=0)


def geometry_errors(before, after, flags):
    """(max change of any distance, max error of molecule internal vectors)."""
    op = np.diag([-1.0 if ax in flags else 1.0 for ax in "xyz"])
    d = np.abs(slab_distances(after) - slab_distances(before)).max()
    vec = 0.0
    for idx in molecule_groups(before).values():
        u0 = before.lattice.get_cartesian_coords(
            unwrap_molecule(before.lattice, before.frac_coords[idx])
        )
        u1 = after.lattice.get_cartesian_coords(
            unwrap_molecule(after.lattice, after.frac_coords[idx])
        )
        vec = max(vec, np.abs((u1 - u1[0]) - (u0 - u0[0]) @ op.T).max())
    return d, vec


def edge_crossing_report(grain):
    """Which molecules are stored split across a cell edge, and how much the
    largest internal distance of each changes under mirror_x."""
    before = grain.get_structure()
    after = mirrored(grain, "x").get_structure()
    rows = {}
    for label, idx in molecule_groups(before).items():
        frac = before.frac_coords[idx]
        image = np.rint(unwrap_molecule(before.lattice, frac) - frac)
        edges = "".join(ax for ax, n in zip("ab", np.abs(image).max(axis=0)) if n)
        d0 = before.lattice.get_all_distances(frac, frac)
        d1 = after.lattice.get_all_distances(
            after.frac_coords[idx], after.frac_coords[idx]
        )
        rows.setdefault(edges or "none", []).append((label, np.abs(d1 - d0).max()))
    for edges, items in sorted(rows.items()):
        labels = ", ".join(str(m) for m, _ in sorted(items))
        worst = max(change for _, change in items)
        print(f"- split across edge {edges}: molecules {labels}; largest change "
              f"of an internal distance under mirror_x {worst:.3g} A")  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="folder with examples/")
    args = parser.parse_args()
    bulk = Structure.from_file(args.checkout / "examples" / "FAPbI3" / "POSCAR-bulk")
    gg = GrainGenerator(bulk, [2, 1, 1], relative_to_bulk=True, molecules=True)
    tilted = gg.get_grains()[0]
    grain = tilted.copy()
    grain.orthogonal_c = True

    with tempfile.TemporaryDirectory() as tmp:
        print("| Single (211) grain | c | Atoms | Whole FA | Isolated H | gamma (deg) "
              "| max dist. change (A) | max molecule vector error (A) |")  # fmt: skip
        print("|---|---|---:|---:|---:|---:|---:|---:|")
        for c_label, base in (("orthogonal", grain), ("tilted", tilted)):
            before = base.get_structure()
            names = FLAGS if c_label == "orthogonal" else {"x": "x", "z": "z"}
            for name, flags in names.items():
                after = mirrored(base, flags).get_structure()
                n, whole, iso = audit(after, tmp)
                d, vec = geometry_errors(before, after, flags)
                print(f"| mirror {name} | {c_label} | {n} | {whole} | {iso} | "
                      f"{after.lattice.gamma:.2f} | {d:.3g} | {vec:.3g} |")  # fmt: skip

        print()
        print("| GrainBoundary (grain_0 unmirrored) | Interfaces | Atoms | Whole FA "
              "| Isolated H |")  # fmt: skip
        print("|---|---|---:|---:|---:|")
        settings = {
            "touching, merge_tol=1.0": dict(translation_vec=[0, 0, 0], vacuum=0.0),
            "2 A gaps, merge_tol=1.0": dict(translation_vec=[0, 0, 2], vacuum=2.0),
        }
        for label, kwargs in settings.items():
            for name in ("none", "x", "y", "z"):
                mirror = {} if name == "none" else {f"mirror_{name}": True}
                gb = GrainBoundary(grain.copy(), **mirror, merge_tol=1.0, **kwargs)
                try:
                    n, whole, iso = audit(gb.get_structure(), tmp)
                    print(f"| mirror {name} | {label} | {n} | {whole} | {iso} |")
                except ValueError as err:
                    print(f"| mirror {name} | {label} | refused: "
                          f"{type(err).__name__} | | |")  # fmt: skip

    print()
    edge_crossing_report(grain)
    print()
    mgo = Structure.from_file(args.checkout / "examples" / "MgO" / "POSCAR-bulk")
    g = GrainGenerator(mgo, [3, 1, 0], orthogonal_c=True).get_grains()[0]
    g.bulk_repeats = 2
    before = g.get_structure()
    after = mirrored(g, "x").get_structure()
    d = slab_distances(after)
    np.fill_diagonal(d, np.inf)
    change = geometry_errors(before, after, "x")[0]
    print(f"MgO (310) grain (gamma {g.lattice.gamma:.2f}), mirror x: shortest "
          f"Mg-O {d.min():.3f} A, max distance change {change:.3g} A")  # fmt: skip


if __name__ == "__main__":
    main()
