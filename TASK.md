# Independent GBMaker revision for molecular grains

Please implement and test a revision of Keith McKenna’s supplied GBMaker 0.3.0 source at commit 5830d5dc86113d681f9bc9a9de6eb8faa9898cdf. Work exclusively from the supplied source, its existing public API, and the observations below. Use your own diagnosis and design. Work locally in the provided project. Return usable source edits, tests and an example. Do not publish or push anything.

## Observations on the supplied source

All 101 bundled pytest cases passed. The bundled FAPbI3 (210) example yielded a 736-atom boundary with 60 intact formamidinium (FA, CH5N2) ions. Automatic molecular handling preserved FA and MA on the ordinary grain cuts we checked. The reproducible problem concerns an in-plane reflection after a grain has already been constructed.

From the source root, using the supplied 48-atom examples/FAPbI3/POSCAR-bulk:

    from pymatgen.core import Structure
    from gbmaker import GrainGenerator, GrainBoundary
    bulk = Structure.from_file("examples/FAPbI3/POSCAR-bulk")
    grain = GrainGenerator(bulk, [2, 1, 1], relative_to_bulk=True,
                           molecules=True).get_grains()[0]
    grain.orthogonal_c = True

Use a fresh grain (or a copy of the original) for each operation. The first termination has 192 atoms and an in-plane lattice angle of 81.29 degrees. After an element-sorted POSCAR export and reload, the unreflected grain and z-only reflection each give 16 complete FA, zero isolated H. With x-only or y-only reflection each gives 13 complete FA and four isolated H. One original intramolecular N–C pair (zero-based indices 2 and 16 in the original unsorted get_structure() output) has minimum-image separation 1.309006 Å before and 8.519810 Å after either in-plane reflection. Five original C–N/C–H/N–H pairs exceed the audit cutoffs. Atom counts and stored molecule labels alone can miss this.

The issue survives assembly. Keep grain 0 unreflected and use GrainBoundary(grain, mirror_x=True, translation_vec=[0,0,0], vacuum=0.0, merge_tol=1.0). The final 384-atom POSCAR has 29 complete FA and four isolated H. At the same settings the unreflected result has 32 complete FA and zero isolated H. With a 2 Å gap at each periodic interface (translation_vec=[0,0,2], vacuum=2.0, merge_tol=1.0), the unreflected and z-only bicrystals each have 32 complete FA, while x-only and y-only each give 29 and four isolated H. The 2 Å setting is a construction control rather than a proposed equilibrium interface.

## Work requested

1. Reproduce and explain the failure with the original source. Inspect the meaning of a Cartesian reflection for a molecule straddling a periodic edge in an oblique lattice. Distinguish a valid rigid reflection from a reflection that is crystallographically incompatible with a requested common interface cell. If any geometry is unsupported, explain and test its treatment. Do not silently change the requested orientation or substitute a different mirror operation.
2. Implement a general fix and preserve the intended behaviour of the documented API, working (210) example, inorganic structures and the no-mirror path. Check actual Cartesian molecular geometry, including the periodic images, rather than relying solely on counts or labels. Avoid tuning to site indices, shifts or to this one input.
3. Add focused regression tests for x, y, the z and no-mirror controls, and a complete GrainBoundary construction through a POSCAR round trip. For a supported rigid reflection verify per-molecule connectivity and internal minimum-image distances (or suitable equivalent invariants) against the pre-reflection structure. Check the actual mirror orientation on a suitable reference as well. Separate interfacial clashes or intentional whole-molecule removal from an original intramolecular bond changing.
4. Investigate additional realistic edge cases and add targeted checks where justified. Consider molecules across cell edges/corners, skew versus orthogonal surface cells, supercells or combined operations, custom molecular bond cutoffs and merge/reconstruction sequencing. Distinguish cases actually exercised, assumptions and remaining limitations. Prioritise the reproducible reflection issue over unrelated redesign.
5. Provide a small runnable example using the supplied FAPbI3 bulk POSCAR, commands to run the tests/example, and a short report of before/after results, files changed, full suite totals, and remaining caveats. Preserve the project licence and source credit. If execution is unavailable, identify pending checks and provide the actual code for local verification.

The companion check_mirror.py and three reference POSCARs document the original x and z control runs. The standalone audit uses periodic C–N ≤ 1.60 Å and C–H/N–H ≤ 1.25 Å plus FA coordination. These values are for this verification input. They are not a universal production bond model.
