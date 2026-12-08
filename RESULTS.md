# RESULTS: in-plane mirrors of molecular grains

Independent revision of Keith McKenna's GBMaker 0.3.0 (supplied source, commit
5830d5d). Licence and credit are unchanged (MIT, © 2022 Keith McKenna and Adam
Kerrigan). Nothing was published or pushed.

Run on Linux (aarch64) with Python 3.12.16, pymatgen 2026.3.23, numpy 2.5.5,
scipy 1.18.1, spglib 2.8.0 and networkx 3.7. These are newer than `uv.lock`
(pymatgen 2025.3.10). On the original source the supplied `check_mirror.py`
reproduced the reported counts. Its three POSCARs match `reproduction/reference/`
to within 1.5e-11 Å.

## Diagnosis

`Grain.get_structure()` reflected the Cartesian coordinates of the atoms of one
cell. Those atoms are stored wrapped into [0, 1). It then converted the result
back to fractional coordinates of the **unmirrored** lattice and wrapped them
again. That gives the mirror image of the periodic crystal only if the mirror
maps the in-plane lattice onto itself.

With a along x, `mirror_x` maps a to −a, which is always a lattice vector. It
maps b to (−b_x, b_y) = b − (2b_x/a)·a, which is a lattice vector only if
2b_x/a is a whole number. `mirror_y` has the same condition, because it differs
from `mirror_x` by a 180° rotation, which every 2D lattice has. `mirror_z` and
`mirror_x` + `mirror_y` always keep the in-plane lattice.

- **FAPbI3 (211):** a = 20.131 Å, b = (4.028, 26.291) Å, γ = 81.29°,
  2b_x/a = 0.4002. The nearest lattice vector to the mirrored b is 8.057 Å
  away. Every atom bonded across the b edge was joined to the wrong periodic
  image of its partner. The broken FA ions are exactly the three stored split
  across the b edge (labels 4, 6 and 8). Their internal distances changed by up
  to 7.28 Å. The one split across the a edge (label 2) survived, as did the
  twelve not split at all.
- **Atom counts and labels were unchanged**, which is why checks based on
  counts or labels missed the fault.
- **Not specific to molecules:** MgO (310) (γ = 57.69°, 2b_x/a = 4/7) lost its
  shortest Mg–O distance under `mirror_x` (2.103 → 1.778 Å).
- **Bundled examples:** all of them use mirror-symmetric cells (rectangular or
  hexagonal) or `mirror_z`, so they were not affected.

**A valid rigid reflection versus a cell that cannot be shared.** A single
mirrored grain is a valid rigid object. It is simply periodic in the mirrored
lattice. A GrainBoundary, however, needs one periodic in-plane cell shared by
both grains. For (211), the unmirrored cell (81.29°) and the mirrored one
(98.71°) are not the same lattice. The only ways to share one cell are to break
the bonds at the cell edge (the old behaviour), to shear grain_1 (b would move
8 Å over 26 Å), or to substitute a different operation. All three are refused.

## Fix

- **`Grain.get_structure()`:** if the mirror is a symmetry of the in-plane
  lattice (within 1e-8 Å), the code path and output are unchanged. Otherwise the
  grain is returned in a cell of the mirrored lattice (`Grain.mirrored_lattice`),
  so the reflection is rigid, and a `GBMakerWarning` explains the change. a and
  c are kept. b becomes **b' = (−b_x + k·a, b_y) with k = round(2b_x/a)**: the
  vector of the mirrored lattice nearest to b with the same y component.
  `Grain.mirror_mismatch` = |b' − b|.
- **Note on the returned basis (your check):** |b'| = |b| and γ' = 180° − γ
  only when k = 0. That holds for FAPbI3 (211) (k = 0: 81.29° → 98.71°, |b|
  kept) but not in general. For MgO (310), k = 1 and the returned cell has
  |b'| = 6.652 Å (|b| = 4.207 Å) and γ' = 32.31°, not 122.31°. It is still the
  mirror-image lattice: b' − M·b = a, and the area and the Niggli-reduced cell
  are unchanged. The nearest-shift basis is kept deliberately, because it is
  the one in which a near-fitting supercell has a small mismatch. For the
  FAPbI3 [1, 5] supercell k = 2, and with k = 0 the mismatch would be about
  40 Å instead of 0.023 Å. The docstrings, CHANGELOG and tests now state this
  explicitly (`test_mirrored_basis_with_lattice_shift` covers k = −1, 0, 1, 3,
  and the MgO (310) test covers k = 1).
- **`GrainBoundary.get_structure()`** calls `check_mirrors()`. This raises
  `IncompatibleMirrorError`, a `ValueError`, with an explanation: the cells,
  γ, 2b_x/a, the mismatch, and diagonal supercells with a small mismatch. The
  requested orientation and operation are never changed.
  - It still builds when both grains' mirrored cells coincide (for example
    grain_0 `mirror_x` with grain_1 `mirror_x` + `mirror_z`).
  - It also builds when the mismatch is at most `mirror_tol` (default 0.001 Å).
    The user can raise `mirror_tol` to accept a small, uniform strain of the
    mirrored grain explicitly, for example a [1, 5] supercell at 0.0229 Å over
    133 Å.
  - `GrainBoundary.lattice` is now taken from `grain_0.mirrored_lattice`. This
    is identical to before unless grain_0 itself carries such a mirror.
- **New helpers:** `gbmaker.utils.mirror_in_plane_cell` and
  `mirror_supercells`.

## Before / after

Output of `reproduction/compare_mirror.py`. Each structure was round-tripped
through an element-sorted POSCAR, then audited with periodic C–N ≤ 1.60 Å,
C–H/N–H ≤ 1.25 Å and FA coordination. Distances use minimum images over in-plane
periodicity. These cut-offs are for verification only.

| Single (211) grain | Original: FA / isolated H / max distance change | Revised: FA / isolated H / max distance change / γ |
|---|---|---|
| no mirror | 16 / 0 / 0 | 16 / 0 / 0 / 81.29° |
| x | 13 / 4 / 7.78 Å | 16 / 0 / 3e-11 Å / 98.71° |
| y | 13 / 4 / 7.78 Å | 16 / 0 / 3e-11 Å / 98.71° |
| z | 16 / 0 / 3e-11 Å | 16 / 0 / 3e-11 Å / 81.29° |
| x + y | 16 / 0 / 3e-11 Å | 16 / 0 / 3e-11 Å / 81.29° |
| x + z | 13 / 4 / 7.78 Å | 16 / 0 / 3e-11 Å / 98.71° |
| x, tilted c | 12 / 8 / 7.58 Å | 16 / 0 / 3e-11 Å / 98.71° |

In the revised version, each molecule's internal vectors equal the mirror
matrix applied to the originals to within 2e-11 Å, which also checks the
orientation. The originally reported N–C pair (sites 2 and 16) went from 1.309006 to
8.519810 Å under the x and y mirrors in the original. In the revised version
it stays at 1.309006 Å, and the unmodified `check_mirror.py` now
reports no bond over its cut-offs.

| GrainBoundary (merge_tol=1.0) | Original: atoms / FA / isolated H | Revised |
|---|---|---|
| none, touching | 384 / 32 / 0 | 384 / 32 / 0 (unchanged) |
| x or y, touching | 384 / 29 / 4 | `IncompatibleMirrorError` |
| z, touching | 352 / 28 / 0 | 352 / 28 / 0 (4 FA removed whole by the merge) |
| none or z, 2 Å gaps | 384 / 32 / 0 | 384 / 32 / 0 (unchanged) |
| x or y, 2 Å gaps | 384 / 29 / 4 | `IncompatibleMirrorError` |
| x + y, 2 Å gaps | 384 / 32 / 0 | 384 / 32 / 0 (unchanged) |
| grain_0 x, grain_1 x + z, 2 Å gaps | 384 / 26 / 8 | 384 / 32 / 0, the exact x-image of the z twin |
| x with `ab_supercell([1, 5])`, `mirror_tol=0.05` | not measured | 1920 / 160 / 0; molecule distances change < 1e-3 Å |

**Regression check.** All 13 bundled examples give byte-identical output: 64
POSCAR and stdout files compared against the original source. The (210)
example still gives 736 atoms and 60 whole FA.

## Tests

| | Original 0.3.0 | Revised |
|---|---:|---:|
| Unit tests | 88 passed | 163 passed (88 existing + 75 in `tests/test_mirror.py`) |
| Example scripts | 13 passed | 14 passed (new `211_mirror_molecules.py`) |
| Total | 101 passed | **177 passed, 0 failed** |

`ruff check gbmaker tests` and `ruff format --check` are clean.

The new tests separate three things:

1. Rigid reflection: the full minimum-image distance matrix, per-molecule
   internal vectors (= M·original), and bond-by-bond tracing.
2. Intentional whole-molecule removal by merging (each label is either complete
   or absent; averaged molecules are still whole FA).
3. Interfacial contacts, as distinct from any original intramolecular bond
   changing.

When run against the original source, the geometric assertions fail for every
`mirror_x`/`mirror_y` case.

## Edge cases exercised

- **Mirror combinations:** x, y, z, x+y, x+z, y+z, x+y+z.
- **Cell shapes:** orthogonal and tilted c; supercells [2, 1], [1, 2] and [2, 3].
- **Molecule definitions:** custom `molecules={...}` cut-offs, and
  `molecules=False` (the fix does not depend on labels).
- **Reconstruction:** after the mirror, and reconstruction plus merge in a
  boundary.
- **Chiral reference:** CHFClBr split across both in-plane edges and the corner,
  in γ = 75°, 90° and 120° cells. Handedness flips exactly for odd mirrors, and
  internal vectors equal M·original.
- **Boundary orientation:** grain_1 is the x-image of grain_0 on symmetric cells.
- **Inorganic cells:** MgO (310) is refused at the base cell but builds exactly
  with `ab_supercell([1, 7])`. MgO (111) and (100) are unchanged.
- **Generator:** `GrainBoundaryGenerator` defers the check to `get_structure()`.

## Assumptions and remaining limitations

- **Cell layout:** grain cells must have a along x and b in the xy-plane, which
  `GrainGenerator` and `Grain.from_oriented_unit_cell` always give. Otherwise
  an in-plane mirror raises `ValueError`.
- **No coincidence-cell search:** errors suggest only diagonal supercells up to
  8 × 8. Non-diagonal supercells are not available through `make_supercell`.
- **Different bulks or orientations:** a boundary whose in-plane mirror changes
  grain_1's cell is refused unless the mirrored cells coincide basis vector by
  basis vector. Equivalent but differently chosen bases are not recognised.
- **Tilted c:** the c (vacuum) vector of a mirrored grain is kept, so periodic
  images across the vacuum differ. The tests compare in-plane periodic
  distances for tilted cells.
- **Pre-existing, unchanged:** grain_1's in-plane translation is applied before
  its mirror. With `mirror_x`, a requested +0.5 Å x shift moves grain_1 by
  −0.5 Å (checked on MgO (100)). `mirror_z` is not affected.
- **Near-symmetric cells:** for cells within `mirror_tol` but not within 1e-8 Å
  of mirror symmetry, coordinates now change by at most that misfit, spread as
  a strain instead of a seam.
- **Not tested:** the locked dependency versions, macOS, and Python 3.13.
  Pre-existing lint issues in older example scripts (outside the CI lint scope)
  were left untouched.

## Files changed

- `gbmaker/grain.py`: rigid in-plane mirror; `mirror_mismatch`,
  `mirrored_lattice`, `IncompatibleMirrorError`, warning.
- `gbmaker/grain_boundary.py`: `mirror_tol`, `mirror_mismatch`,
  `check_mirrors()`; common cell from `grain_0.mirrored_lattice`.
- `gbmaker/utils.py`: `mirror_in_plane_cell`, `mirror_supercells`.
- `gbmaker/__init__.py`: exports `IncompatibleMirrorError`.
- `tests/test_mirror.py` (new, 75 tests).
- `examples/FAPbI3/211_mirror_molecules.py` (new).
- `reproduction/compare_mirror.py` (new).
- `README.md`, `CHANGELOG.md`, this file.

## Commands

From the folder containing `pyproject.toml`:

```bash
pip install -e ".[dev]"                      # Python >= 3.12
pytest                                       # all 177 (examples included)
pytest -m "not examples"                     # 163 unit tests
ruff check gbmaker tests
cd examples/FAPbI3 && python 211_mirror_molecules.py && cd -
cd reproduction
python check_mirror.py ../examples/FAPbI3/POSCAR-bulk   # supplied check
python compare_mirror.py ..                             # "after" tables
PYTHONPATH=/path/to/original-0.3.0 python compare_mirror.py /path/to/original-0.3.0   # "before"
```

For the "before" column, `PYTHONPATH` must point to an unmodified 0.3.0 checkout,
and the editable install of this version must not shadow it: use a separate
environment.
