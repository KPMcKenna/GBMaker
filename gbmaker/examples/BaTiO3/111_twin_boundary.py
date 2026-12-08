from gbmaker import GrainGenerator, GrainBoundary
from pymatgen.core import Structure

bulk = Structure.from_file(filename="./POSCAR-bulk")
gg = GrainGenerator(bulk, [1, 1, 1], symmetrize=True)
grains = gg.get_grains()

structures = [g.get_structure() for g in grains]

# Optionally view the terminations (needs VTK: pip install .[vis])
# from pymatgen.vis.structure_vtk import MultiStructuresVis
# vis = MultiStructuresVis()
# vis.set_structures(structures)
# vis.show()

grain = grains[0]

# Set grain thickness to 3 * the d spacing of the (111) plane.
grain.hkl_thickness = 3
grain.orthogonal_c = True

# Generate the grain boundary with the above settings and mirror the second
# grain in z.
gb = GrainBoundary(
    grain_0=grain,
    mirror_z=True,
)

# Output the grain boundary
gb.get_sorted_structure().to(fmt="poscar", filename="111_BTO-twin.vasp")
