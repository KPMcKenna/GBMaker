"""Check FA connectivity in one (211) grain from the bundled FAPbI3 example."""
import argparse
from itertools import combinations
from pathlib import Path

from gbmaker import GrainGenerator
from pymatgen.core import Structure

CUTOFF = {"CN": 1.60, "CH": 1.25, "HN": 1.25}  # Angstrom


def organic_bonds(structure):
    symbols = [site.specie.symbol for site in structure]
    organic = [i for i, symbol in enumerate(symbols) if symbol in ("C", "N", "H")]
    distances = structure.distance_matrix  # minimum image
    bonds = {}
    for i, j in combinations(organic, 2):
        kind = "".join(sorted((symbols[i], symbols[j])))
        if kind in CUTOFF and distances[i, j] <= CUTOFF[kind]:
            bonds[i, j] = (kind, distances[i, j])
    return bonds


def count_fa_and_isolated_h(structure):
    symbols = [site.specie.symbol for site in structure]
    adjacent = [set() for site in structure]
    for i, j in organic_bonds(structure):
        adjacent[i].add(j)
        adjacent[j].add(i)

    def neighbours(i):
        return sorted(symbols[j] for j in adjacent[i])

    whole = 0
    for c, element in enumerate(symbols):
        if element != "C" or neighbours(c) != ["H", "N", "N"]:
            continue
        nitrogens = [i for i in adjacent[c] if symbols[i] == "N"]
        if any(neighbours(n) != ["C", "H", "H"] for n in nitrogens):
            continue
        hydrogens = {h for parent in [c, *nitrogens] for h in adjacent[parent]
                     if symbols[h] == "H"}
        if len(hydrogens) == 5 and all(len(adjacent[h]) == 1 for h in hydrogens):
            whole += 1
    isolated = sum(symbol == "H" and not adjacent[i] for i, symbol in enumerate(symbols))
    return whole, isolated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bulk", type=Path, help="supplied examples/FAPbI3/POSCAR-bulk")
    parser.add_argument("--out", type=Path, default=Path("output"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    bulk = Structure.from_file(args.bulk)

    grain = GrainGenerator(bulk, [2, 1, 1], relative_to_bulk=True, molecules=True).get_grains()[0]
    grain.orthogonal_c = True
    before = grain.get_structure()
    grain.mirror_x = True
    after_x = grain.get_structure()
    grain.mirror_x = False
    grain.mirror_z = True
    after_z = grain.get_structure()

    for stage, structure in (("before", before), ("after_x", after_x), ("after_z", after_z)):
        path = args.out / f"{stage}.vasp"
        structure.get_sorted_structure().to(fmt="poscar", filename=path)
        reloaded = Structure.from_file(path)
        whole, isolated = count_fa_and_isolated_h(reloaded)
        print(f"{stage}: {len(reloaded)} atoms, {whole} whole FA, {isolated} isolated H")

    assert before.species == after_x.species  # Original unsorted site indices match.
    print("Original bonds exceeding the cutoff after x reflection (minimum-image distances):")
    for (i, j), (kind, start) in organic_bonds(before).items():
        end = after_x.get_distance(i, j)
        if end > CUTOFF[kind]:
            print(f"  {kind}, sites {i} and {j}: {start:.6f} -> {end:.6f} A")


if __name__ == "__main__":
    main()
