# GBMaker

GBMaker builds periodic simulation cells for planar defects (grain boundaries,
twin boundaries, stacking faults, domain walls and interfaces between
different orientations or materials) from a bulk crystal structure. It is
built on [pymatgen](https://pymatgen.org) and writes anything pymatgen can,
e.g. VASP POSCAR files.

## Installation

Python 3.12 or newer. Optionally create and activate a virtual environment,
then from the repository root:

```bash
pip install .
```

Optional extras:

```bash
pip install ".[vis]"       # VTK structure viewer used in some examples
pip install ".[tutorial]"  # Jupyter, nglview and ASE for the tutorial notebook
pip install ".[dev]"       # pytest and ruff for development
```

## Quick start

A symmetric Σ5 (310) tilt boundary in MgO, made by mirroring a grain in z:

```python
from pymatgen.core import Structure
from gbmaker import GrainGenerator, GrainBoundary

bulk = Structure.from_file("examples/MgO/POSCAR-bulk")

grains = GrainGenerator(bulk, [3, 1, 0], orthogonal_c=True).get_grains()
grain = grains[0]          # one Grain per distinct termination
grain.hkl_thickness = 5    # at least 5 (310) plane spacings thick

gb = GrainBoundary(grain, mirror_z=True, translation_vec=[0, 0, 2.0])
gb.get_sorted_structure().to(filename="POSCAR", fmt="poscar")
```

Or do everything in one call, for every combination of terminations:

```python
from gbmaker import GrainBoundaryGenerator

gbg = GrainBoundaryGenerator.from_file(
    "examples/MgO/POSCAR-bulk", [3, 1, 0],
    mirror_z=True, orthogonal_c=True, hkl_thickness=5, translation_vec=[0, 0, 2.0],
)
for i, gb in enumerate(gbg):
    gb.get_sorted_structure().to(filename=f"{i}_POSCAR", fmt="poscar")
```

## Concepts

**Grain.** A slab of the bulk crystal cut so that the Miller plane `(hkl)`
lies in the xy-plane, with `a` along x and the surface normal along z. It is
built from repeats of an *oriented unit cell*. `GrainGenerator` finds every
distinct termination (where the cut is made) and returns one `Grain` for each.
Duplicate terminations, including ones related by symmetry, are removed.

**GrainBoundary.** Two grains stacked along z in one periodic cell: `grain_0`
at the bottom and `grain_1` on top. Because the cell is periodic it contains
two boundaries:

```
  ┌──────────────┐  ← periodic image of grain_0
  │   vacuum     │  gap at the second boundary (defaults to translation_vec[2])
  │   grain_1    │  mirrored / translated
  │ translation_vec[2]  gap between the grains
  │   grain_0    │
  └──────────────┘
```

- `mirror_x/y/z` reflect `grain_1`: `mirror_z=True` makes a mirror/twin
  boundary, and an in-plane translation with no mirror makes a stacking fault.
- **In-plane mirrors need a mirror-symmetric in-plane cell.** `mirror_x`
  (x → −x) or `mirror_y` alone is a symmetry of the in-plane lattice only if
  `2·b_x/a` is a whole number (rectangular, centred-rectangular and hexagonal
  cells with `a` on a mirror line). On an oblique cell, e.g. FAPbI3 (211) at
  81.3°, the mirrored grain has a different cell (98.7°):
  `grain.get_structure()` returns it in that cell (`grain.mirrored_lattice`)
  with every bond intact, but it cannot share a periodic cell with an
  unmirrored grain, so `GrainBoundary.get_structure()` raises
  `IncompatibleMirrorError` (a `ValueError`) with an explanation rather than
  break the bonds across the cell edge or shear the grain. `mirror_z`, and
  `mirror_x` with `mirror_y` (a 180° rotation), always keep the cell.
  `grain.mirror_mismatch` and `gb.mirror_mismatch` give the misfit in Å; the
  error lists diagonal supercells in which it is small, which can be used by
  raising `mirror_tol` to accept that strain explicitly.
- `translation_vec` moves `grain_1` in Cartesian Å. Its z component is the gap
  between the top atom of `grain_0` and the bottom atom of `grain_1`.
  `fractional_translation_vec` sets the in-plane part in fractions of a and b.
- `orthogonal_c=True` makes the c-vector perpendicular to the boundary. Use
  it for mirrored grains so that both boundaries in the cell are equivalent.
- `grain_1` can have a different Miller index or material
  (`GrainBoundaryGenerator(bulk_0, miller_0, bulk_1, miller_1)`).
  `average_lattice=True` strains both grains to their average in-plane
  lattice; there is no automatic lattice matching yet.

### Common options

| Option | Where | Meaning |
| --- | --- | --- |
| `bulk_repeats`, `thickness`, `hkl_thickness` | Grain / generator | Grain thickness as a number of oriented unit cells, a minimum in Å, or a minimum in (hkl) spacings |
| `make_supercell([na, nb(, nc)])`, `ab_supercell(...)` | Grain / GrainBoundary | In-plane supercell (and optionally bulk repeats) |
| `ftol` | GrainGenerator | Atoms closer than this (Å, along the normal) count as one layer when finding terminations |
| `bonds`, `max_broken_bonds`, `repair` | GrainGenerator | Discard (or repair) terminations that break bonds, e.g. `bonds={("Si", "O"): 1.8}` |
| `symmetrize` | GrainGenerator | Keep only terminations whose two surfaces can be made equivalent, and make them so |
| `relative_to_bulk` | GrainGenerator | Read the Miller index relative to the supplied cell instead of the conventional standard cell |
| `molecules` | GrainGenerator / generator | Keep molecules (e.g. organic cations) whole; see below |
| `vacuum` | GrainBoundary | Gap at the second boundary; set a large value to make a single interface with vacuum |
| `merge_tol` | GrainBoundary | Delete one of any pair of sites closer than this (Å) |
| `reconstruction` | GrainBoundary | `f(grain, site) -> bool`; sites returning `False` are removed (e.g. faceted boundaries) |
| `mirror_tol` | GrainBoundary | Largest in-plane misfit (Å, default 0.001) that an in-plane mirror may leave and still be strained into the common cell |

### Molecular and hybrid crystals

For structures that contain molecules, such as the organic cations in hybrid
perovskites (FAPbI3, MAPbI3) or molecular crystals, pass `molecules=True` to
`GrainGenerator` or `GrainBoundaryGenerator`:

```python
gg = GrainGenerator(bulk, [2, 1, 0], molecules=True)
gb = GrainBoundary(gg.get_grains()[0], mirror_z=True, merge_tol=1.0)
```

- **Finding molecules.** A molecule is a finite group of bonded atoms that
  contains C or H. Bonds are judged from covalent radii and only between two
  non-metals, so the cation is never joined to the Pb-I framework. To define
  the bonds yourself, pass a dict instead of `True`, e.g.
  `molecules={("C", "N"): 1.5, ("N", "H"): 1.2, ("C", "H"): 1.2}`. Any finite
  group then counts, which also covers inorganic units such as PO4 or AsS4.
- **Terminations** never cut a molecule. Each molecule counts as a single
  point at its centre of mass, and is kept whole on the side of the
  termination plane its centre is on, so a molecule may stick out slightly
  from the surface.
- **Merging** (`merge_tol`) merges overlapping copies of a molecule (centres
  of mass, or any of their atoms, within `merge_tol`) into one molecule. It
  sits at the average of their centres of mass, with an orientation halfway
  between theirs and their average shape. Atoms are paired using the bond
  graph, so symmetry-equivalent atoms (e.g. the two NH2 groups of FA) are
  paired however fits best, and the smallest rotation is used. Copies that
  no rotation can superimpose (different molecules, or mirror images of a
  chiral molecule) are not averaged: the `grain_0` copy is kept, with a
  warning. A molecule overlapping an atom that isn't in a molecule is
  removed, and atoms inside one molecule are never merged with each other.
- **Symmetrizing and `reconstruction`** add or remove whole molecules.
- **Mirrors** move whole periodic grains rigidly, so molecules that cross a
  cell edge stay whole (see the note on in-plane mirrors above).
- Every output site has a `molecule` property: the same number for all atoms
  of one molecule, or -1 for atoms that are not in a molecule.

See `examples/FAPbI3/210_grain_boundary_molecules.py` and, for mirrors of an
oblique cell, `examples/FAPbI3/211_mirror_molecules.py`.

### Workflows

- **Translation scans** (γ-surfaces): `gb.scan(na, nb)` yields structures on
  an `na × nb` grid of in-plane translations of `grain_1`.
- **Thickness convergence:** `gb.convergence(range(2, 8))` yields copies of
  the boundary with increasing grain thickness.

The site property `grain` (0 or 1) on every output structure records which
grain each atom came from.

## Examples

`examples/` has a script for each of these, each with its own bulk structure:

| Material | Script | Shows |
| --- | --- | --- |
| MgO | `310_grain_boundary.py` | Symmetric tilt boundary from a mirrored grain |
| MgO | `111_stacking_fault.py` | Stacking fault via in-plane translation |
| MgO | `111_twin_boundary_converge.py` | Symmetrized twin, thickness convergence |
| MgO | `11-2_grain_boundary_scan.py` | Translation scan |
| MgO | `11-2_grain_boundary_reconstruction.py` | Faceted boundary using `reconstruction` |
| mHfO2 | `100-101_asymm_grain_boundary.py` | Asymmetric boundary between two orientations |
| BaTiO3 | `111_twin_boundary.py` | Symmetrized twin |
| Cu3AsS4 | `100_stacking_fault.py` | Stacking fault |
| CuPbSbS3 | `011_domain_wall.py` | Domain wall via `mirror_y` |
| FAPbI3 | `210_grain_boundary_molecules.py` | Keeping organic molecules whole (`molecules=True`) |
| FAPbI3 | `211_mirror_molecules.py` | Mirrors of an oblique (211) cell: what works, what is refused and why |
| Fe3O4, Sb2Se3, FAPbI3 | various | Boundaries in complex structures |

There is also an interactive notebook in `tutorial/GBMaker.ipynb`.

## Development

```bash
pip install -e ".[dev]"
pytest -m "not examples"   # unit tests (a few seconds)
pytest -m examples         # run every example script
ruff check gbmaker tests
```

## License

MIT
