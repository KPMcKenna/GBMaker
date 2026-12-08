# Changelog

## Unreleased

### Added

- `molecules` option on `GrainGenerator`, `GrainBoundaryGenerator` (and their
  `from_file`) and `Grain.from_oriented_unit_cell`, for structures with
  molecules such as hybrid perovskites:
  - Molecules (finite bonded groups containing C or H, or groups defined by a
    dict of bond lengths) are found automatically.
  - Terminations never cut a molecule. Each molecule counts as a point at its
    centre of mass and is kept whole on that side of the plane. This works
    for every orientation, including ones like FAPbI3 (210) where no flat
    plane misses every molecule.
  - `merge_tol` merges overlapping copies of a molecule into one at the
    average centre of mass, with the mean (halfway) orientation and average
    shape. Atoms are paired via the bond graph, and the smallest rotation is
    used for symmetric molecules. Copies that can't be superimposed by a
    rotation (e.g. chiral mirror images) keep the `grain_0` copy, with a
    warning. `gbmaker.molecules.merge_sites(..., average_molecules=False)`
    keeps the first copy instead.
  - Symmetrizing and `reconstruction` remove whole molecules. Symmetrizing
    still removes at most one oriented unit cell's worth of atoms.
  - A `molecule` site property labels each molecule uniquely in grains and
    grain boundaries.
- `gbmaker.molecules` module (`find_molecules`, `merge_sites`, ...).
- Example `examples/FAPbI3/210_grain_boundary_molecules.py` and 27 tests.

Without `molecules` the output is unchanged.

### Fixed (may change output)

- **`mirror_x` or `mirror_y` tore apart bonds across the cell edge of oblique
  in-plane cells.** The mirrored atoms were wrapped back into the unmirrored
  cell, but on an oblique cell (`2·b_x/a` not a whole number) a mirror maps
  the in-plane lattice onto a different one, so every atom bonded across the
  b edge was joined to the wrong periodic image of its partner. In FAPbI3
  (211) (81.29°) 3 of 16 formamidinium ions were broken and 4 H left
  isolated (one C–N bond 1.309 → 8.520 Å); the same happened to inorganic
  cells (MgO (310): shortest Mg–O 2.103 → 1.778 Å) and survived into
  GrainBoundary. Now:
  - `Grain.get_structure()` returns such a grain in a cell of its mirrored
    lattice (`Grain.mirrored_lattice`: a and c unchanged, b replaced by the
    nearest vector of the mirrored lattice, `(-b_x + k a, b_y)` with
    `k = round(2 b_x / a)`), so the reflection is rigid, with a
    `GBMakerWarning`. For FAPbI3 (211) k = 0, so |b| is kept and γ goes
    81.29° → 98.71°; for k ≠ 0 the returned |b| and γ differ from |b| and
    180° − γ (MgO (310): k = 1, γ 57.69° → 32.31°).
  - `GrainBoundary.get_structure()` raises `IncompatibleMirrorError` (a
    `ValueError`) explaining why, because the mirrored grain cannot share the
    common cell without broken bonds or shear. It still builds when both
    grains' mirrored cells coincide, or when the misfit is within
    `mirror_tol` (then the mirrored grain is strained uniformly by at most
    that much instead of being torn at one edge).
  - Mirrors that are symmetries of the cell (all bundled examples, `mirror_z`,
    `mirror_x` + `mirror_y`, rectangular and hexagonal cells) give
    byte-identical output. Cells within 1e-8 Å of mirror symmetry are
    treated as symmetric; between that and `mirror_tol` the coordinates
    change by at most the (tiny) misfit.

### Added

- `IncompatibleMirrorError`; `Grain.mirror_mismatch`,
  `Grain.mirrored_lattice`; `GrainBoundary(mirror_tol=0.001)`,
  `GrainBoundary.mirror_mismatch`, `GrainBoundary.check_mirrors()`;
  `gbmaker.utils.mirror_in_plane_cell` and `mirror_supercells`.
- Example `examples/FAPbI3/211_mirror_molecules.py`, tests
  `tests/test_mirror.py` (75 tests) and `reproduction/compare_mirror.py`.

## 0.3.0

### Fixed (may change output)

- **Grain boundaries with a non-orthogonal c-vector were sheared in-plane.**
  When `orthogonal_c=False`, `GrainBoundary.get_structure()` mapped each grain
  through the taller boundary lattice using the grain's fractional c
  coordinate, so atoms were displaced sideways in proportion to their height
  (by up to 8 Å for Sb2Se3 (011)). This mainly affected stacking faults: in
  `examples/MgO/111_stacking_fault.py`, Mg and O were 1.67 Å apart instead of
  ~2.1 Å. Cells built with `orthogonal_c=True` are unchanged. Stacking two
  unmirrored grains with the bulk interlayer gap now rebuilds the bulk crystal.
- **Termination planes could cut through a layer.** A plane was placed halfway
  between the *lowest* atoms of neighbouring layers, which can fall inside a
  thick layer when `ftol` is large. Planes now sit halfway across the gap
  between layers. With the default `ftol` the terminations found are the same,
  and the order of `get_grains()` is unchanged from 0.2.0, so `grains[i]`
  still refers to the same termination.
- Orientations with a single layer per oriented unit cell (e.g. MgO (100))
  raised `IndexError`; removed debug `print`s of the shifts.

### Fixed (API)

- `Grain.hkl_thickness` returned the thickness in Å; it now returns it in
  (hkl) plane spacings.
- `fractional_translation_vec` (Grain and GrainBoundary) returned the
  Cartesian vector; it now returns fractions of a and b.
- `GrainBoundary.fractional_translation_vec = [fa, fb]` replaced the z gap
  with a fractional value; it now keeps it. A third component still sets the
  z gap in Å, as before.
- `GrainBoundary(..., translation_vec=[x, y])` raised `AttributeError`.
- In-place edits such as `gb.translation_vec[0] = 1.0` now reach `grain_1`.
- `Grain.copy()` dropped the supercell and translation, so
  `GrainBoundary.copy()` and `convergence()` lost `ab_supercell` settings.
- `GrainBoundary(g, g, mirror_z=True)` mirrored both grains; `grain_1` is now
  copied when it is the same object as `grain_0`.
- `convergence()` and `scan()` no longer leave the GrainBoundary modified.
  `scan()` now grows the vacuum by the c-step in Å (previously it added the
  fractional step).
- `GrainGenerator` and `GrainBoundaryGenerator` can be iterated more than
  once; `get_grains()` always returns every grain. Each GrainBoundary from a
  generator has its own grains.
- Setting `thickness` or `hkl_thickness` never makes `bulk_repeats` < 1.
- `rotation()` returned the identity for vectors pointing along -z.
- The "non-conventional cell" warning fired when only the atom order
  differed; it now compares lattices.

### Changed

- Warnings use the `gbmaker.GBMakerWarning` category. Importing GBMaker no
  longer replaces Python's global warning formatter.
- Symmetrization failures raise `ValueError` with a message (was a bare
  `TypeError`); `make_supercell` validates its input.
- `repr()` for Grain and GrainBoundary; `len()` for both generators;
  `gbmaker.__version__`.

### Added

- pytest suite (48 unit tests plus a smoke test of every example script),
  GitHub Actions CI, ruff config, `test`/`dev` extras.
- README covering concepts, options and examples.
- Examples that used the VTK viewer now run without VTK.
