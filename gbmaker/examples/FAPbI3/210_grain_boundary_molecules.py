"""(210) grains and a mirror boundary in FAPbI3 that keep every FA molecule whole.

With ``molecules=True`` GBMaker finds the formamidinium (FA) cations
automatically. Each termination plane treats a molecule as a single point at
its centre of mass, so no molecule is ever cut. Merging, symmetrizing and
reconstruction also add or remove whole molecules. Compare with
210_grain_boundary.py, which repairs broken molecules using bond lengths.
"""

from pymatgen.core import Structure

from gbmaker import GrainBoundary, GrainGenerator

bulk = Structure.from_file("./POSCAR-bulk")

# One Grain per termination whose two surfaces can be made equivalent.
# symmetrize=True removes whole FA molecules (and single Pb/I atoms) from the
# top of the grain until both surfaces are symmetric; no molecule is broken.
gg = GrainGenerator(
    bulk,
    [2, 1, 0],
    molecules=True,
    symmetrize=True,
    orthogonal_c=True,
)
for i, g in enumerate(gg):
    g.bulk_repeats = 1
    print(f"grain {i}: {g.get_structure().composition.formula}, "
          f"symmetric surfaces: {g.get_slab().is_symmetric()}")  # fmt: skip
    g.get_sorted_structure().to(fmt="poscar", filename=f"{i}-210_grain_molecules.vasp")

# A mirror (twin-like) boundary. The grains touch (zero gap), so the boundary
# layer is duplicated. merge_tol merges each overlapping pair of FA molecules
# into one, placed at their average centre of mass with an orientation halfway
# between the two, instead of deleting individual atoms.
grain = gg.get_grains()[0]
grain.bulk_repeats = 2
gb = GrainBoundary(
    grain,
    mirror_z=True,
    translation_vec=[0, 0, 0],
    merge_tol=1.0,
)
gb.get_sorted_structure().to(fmt="poscar", filename="210_mirror_gb_molecules.vasp")

# each site has a "molecule" property: the same number for every atom of one
# molecule, and -1 for atoms that are not in a molecule
structure = gb.get_structure()
n_molecules = len(set(structure.site_properties["molecule"]) - {-1})
print(f"grain boundary: {len(structure)} atoms, {n_molecules} whole FA molecules")
