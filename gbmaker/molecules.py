"""Find molecules (finite bonded clusters of atoms) in periodic structures.

A molecule is a group of two or more atoms that are bonded to each other but
that do not form an infinite (periodic) network. In a hybrid perovskite such
as FAPbI3 the formamidinium cations are molecules, while the Pb-I framework is
not. GBMaker uses this to avoid cutting molecules when choosing terminations
and to treat each molecule as a single unit when merging or symmetrizing.
"""

import warnings
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from pymatgen.core import Element, Lattice, PeriodicSite, Structure
from pymatgen.util.typing import SpeciesLike

#: Site property holding the molecule index of each site (-1 = not in a molecule).
MOLECULE_PROPERTY = "molecule"

#: Covalent radii (Angstrom), Cordero et al., Dalton Trans. 2832 (2008).
_COVALENT_RADII = {
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76,
    "N": 0.71, "O": 0.66, "F": 0.57, "Ne": 0.58, "Na": 1.66, "Mg": 1.41,
    "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Ar": 1.06,
    "K": 2.03, "Ca": 1.76, "Ga": 1.22, "Ge": 1.20, "As": 1.19, "Se": 1.20,
    "Br": 1.20, "Kr": 1.16, "Rb": 2.20, "Sr": 1.95, "In": 1.42, "Sn": 1.39,
    "Sb": 1.39, "Te": 1.38, "I": 1.39, "Xe": 1.40, "Cs": 2.44, "Ba": 2.15,
    "Tl": 1.45, "Pb": 1.46, "Bi": 1.48,
}  # fmt: skip

MoleculeBonds = Dict[Tuple[SpeciesLike, SpeciesLike], float]
MoleculeSpec = Union[bool, MoleculeBonds, None]


def _element(site) -> Optional[Element]:
    """The element of an ordered site, or None for a disordered site."""
    if not site.is_ordered:
        return None
    sp = site.specie
    return Element(getattr(sp, "symbol", str(sp)))


def _default_cutoffs(
    elements: Sequence[Element], tolerance: float
) -> Dict[Tuple[str, str], float]:
    """Bond cut-offs from covalent radii, for bonds between two non-metals."""
    cutoffs = {}
    for i, el_i in enumerate(elements):
        for el_j in elements[i:]:
            if el_i.is_metal or el_j.is_metal:
                continue
            r_i = _COVALENT_RADII.get(el_i.symbol)
            r_j = _COVALENT_RADII.get(el_j.symbol)
            if r_i is None or r_j is None:
                continue
            d = (r_i + r_j) * (1 + tolerance)
            cutoffs[(el_i.symbol, el_j.symbol)] = d
            cutoffs[(el_j.symbol, el_i.symbol)] = d
    return cutoffs


def _user_cutoffs(bonds: MoleculeBonds) -> Dict[Tuple[str, str], float]:
    cutoffs = {}
    for (a, b), d in bonds.items():
        a, b = str(Element(str(a))), str(Element(str(b)))
        cutoffs[(a, b)] = float(d)
        cutoffs[(b, a)] = float(d)
    return cutoffs


def find_molecules(
    structure: Structure,
    bonds: Optional[MoleculeBonds] = None,
    tolerance: float = 0.15,
    require_organic: bool = True,
) -> Tuple[List[List[int]], np.ndarray]:
    """Find the molecules in a periodic structure.

    Atoms are bonded when they are closer than a cut-off. By default the
    cut-off is the sum of covalent radii times ``1 + tolerance`` and only
    bonds between two non-metals are considered, so e.g. Pb-I bonds never join
    a molecule to the inorganic framework. Pass ``bonds`` (as
    ``{("C", "H"): 1.2, ...}``) to give the bonds explicitly instead.

    Connected groups of bonded atoms that are finite (do not bond to their own
    periodic image) and have at least two atoms are molecules. With the default
    cut-offs, only molecules containing C or H are kept unless
    ``require_organic`` is False (e.g. to also keep PO4 or AsS4 units).

    Args:
        structure: The periodic structure.
        bonds: Explicit maximum bond lengths, overriding the defaults.
        tolerance: Fractional tolerance on the covalent-radius cut-offs.
        require_organic: Only keep molecules containing C or H (ignored when
            ``bonds`` is given).

    Returns:
        A list of molecules, each a list of site indices, and an ``(N, 3)``
        integer array of lattice images such that ``frac_coords + images``
        gives every molecule as one connected, unwrapped piece.
    """
    elements = [_element(site) for site in structure]
    if bonds is not None:
        cutoffs = _user_cutoffs(bonds)
    else:
        unique = sorted({el for el in elements if el is not None})
        cutoffs = _default_cutoffs(unique, tolerance)
    images = np.zeros((len(structure), 3), dtype=int)
    if not cutoffs:
        return [], images

    r_max = max(cutoffs.values())
    neighbours: List[List[Tuple[int, np.ndarray]]] = [[] for _ in structure]
    for i, nns in enumerate(structure.get_all_neighbors(r_max)):
        if elements[i] is None:
            continue
        for nn in nns:
            el_j = elements[nn.index]
            if el_j is None:
                continue
            cut = cutoffs.get((elements[i].symbol, el_j.symbol))
            if cut is not None and nn.nn_distance <= cut:
                neighbours[i].append((nn.index, np.array(nn.image, dtype=int)))

    molecules = []
    visited = np.zeros(len(structure), dtype=bool)
    for start in range(len(structure)):
        if visited[start] or not neighbours[start]:
            continue
        visited[start] = True
        images[start] = 0
        component, periodic = [start], False
        queue = deque([start])
        while queue:
            i = queue.popleft()
            for j, image in neighbours[i]:
                target = images[i] + image
                if not visited[j]:
                    visited[j] = True
                    images[j] = target
                    component.append(j)
                    queue.append(j)
                elif not np.array_equal(images[j], target):
                    # reached the same atom in a different cell: infinite network
                    periodic = True
        if periodic or len(component) < 2:
            continue
        if bonds is None and require_organic:
            if not any(elements[k].symbol in ("C", "H") for k in component):
                continue
        molecules.append(sorted(component))
    return molecules, images


def label_molecules(
    structure: Structure,
    molecules: MoleculeSpec = True,
    tolerance: float = 0.15,
) -> Tuple[Structure, List[List[int]], np.ndarray]:
    """Return a copy of ``structure`` with a ``molecule`` site property.

    ``molecules`` is True (find molecules automatically) or a dict of bond
    lengths passed to :func:`find_molecules`. Sites not in a molecule get -1.
    The images that unwrap each molecule are also returned.
    """
    bonds = molecules if isinstance(molecules, dict) else None
    found, images = find_molecules(structure, bonds=bonds, tolerance=tolerance)
    labels = np.full(len(structure), -1, dtype=int)
    for m, indices in enumerate(found):
        labels[indices] = m
    labelled = structure.copy()
    labelled.add_site_property(MOLECULE_PROPERTY, labels.tolist())
    return labelled, found, images


def molecule_centres(
    structure: Structure, molecules: List[List[int]], images: np.ndarray
) -> np.ndarray:
    """Fractional centre of mass of each molecule, folded into [0, 1)."""
    centres = np.zeros((len(molecules), 3))
    for m, indices in enumerate(molecules):
        frac = structure.frac_coords[indices] + images[indices]
        weights = [structure[i].species.weight for i in indices]
        centres[m] = np.mod(np.average(frac, axis=0, weights=weights), 1.0)
    return centres


def molecule_groups(structure: Structure) -> Dict[int, List[int]]:
    """Map each molecule label in a structure to the indices of its sites."""
    if MOLECULE_PROPERTY not in structure.site_properties:
        return {}
    groups: Dict[int, List[int]] = {}
    for i, label in enumerate(structure.site_properties[MOLECULE_PROPERTY]):
        if label is not None and label >= 0:
            groups.setdefault(int(label), []).append(i)
    return groups


def unwrap_molecule(lattice: Lattice, frac_coords: np.ndarray) -> np.ndarray:
    """Move a molecule's atoms to the periodic images that make it one piece.

    Atoms are added one at a time, each at the image closest to an atom that
    has already been placed (Prim's algorithm on minimum-image distances), so
    the result follows the bonds as long as no lattice vector is shorter than
    about twice a bond length. The first atom stays where it is.
    """
    frac = np.array(frac_coords, dtype=float)
    n = len(frac)
    placed = [0]
    remaining = set(range(1, n))
    while remaining:
        best = None
        for j in remaining:
            for i in placed:
                d, image = lattice.get_distance_and_image(frac[i], frac[j])
                if best is None or d < best[0]:
                    best = (d, j, frac[j] + image)
        _, j, coords = best
        frac[j] = coords
        placed.append(j)
        remaining.remove(j)
    return frac


def centre_of_mass(structure: Structure, indices: Sequence[int]) -> np.ndarray:
    """Fractional centre of mass of the sites ``indices`` (unwrapped)."""
    frac = unwrap_molecule(structure.lattice, structure.frac_coords[list(indices)])
    weights = [structure[i].species.weight for i in indices]
    return np.average(frac, axis=0, weights=weights)


#: Two overlapping molecules are only averaged if, after the best rotation,
#: no atom is further than this (Angstrom) from its partner. This rejects
#: different molecules and the mirror image of a chiral molecule.
MAX_MERGE_DEVIATION = 0.5


def _molecule_graph(cart: np.ndarray, elements: Sequence[str]):
    """Bond graph of one (unwrapped) molecule, nodes labelled by element."""
    import networkx as nx

    graph = nx.Graph()
    for i, el in enumerate(elements):
        graph.add_node(i, element=el)
    for i in range(len(elements)):
        for j in range(i + 1, len(elements)):
            r = _COVALENT_RADII.get(elements[i], 1.5) + _COVALENT_RADII.get(
                elements[j], 1.5
            )
            if np.linalg.norm(cart[i] - cart[j]) < 1.3 * r:
                graph.add_edge(i, j)
    return graph


def _kabsch(p: np.ndarray, q: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, float]:
    """Proper rotation R minimising the weighted RMSD of ``q @ R.T`` to ``p``.

    ``p`` and ``q`` must already be centred on their weighted centres.
    Returns R and the weighted RMSD after rotation.
    """
    h = (q * w[:, None]).T @ p
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    diff = q @ rot.T - p
    rmsd = float(np.sqrt(np.sum(w * np.sum(diff**2, axis=1)) / np.sum(w)))
    return rot, rmsd


def _align(
    p: np.ndarray,
    q: np.ndarray,
    elements_p: Sequence[str],
    elements_q: Sequence[str],
    w: np.ndarray,
    max_mappings: int = 20000,
    rmsd_tol: float = 0.05,
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """Best atom mapping and proper rotation taking molecule q onto molecule p.

    Every bond-graph isomorphism between the molecules (e.g. swapping the two
    NH2 groups of formamidinium) is tried, with a Kabsch rotation for each.
    A symmetric molecule can be superimposed equally well by several
    rotations (formamidinium by two, related by its C2 axis); among the
    mappings whose RMSD is within ``rmsd_tol`` of the best, the one needing the
    smallest rotation angle is returned as ``(perm, R, max_deviation)``,
    where ``q[perm] @ R.T`` approximates ``p`` and ``max_deviation`` is the
    largest distance between an atom and its partner after the rotation.
    Returns None if the molecules are not the same molecule (different
    elements or bonding).
    """
    from networkx.algorithms.isomorphism import GraphMatcher

    if sorted(elements_p) != sorted(elements_q):
        return None
    matcher = GraphMatcher(
        _molecule_graph(p, elements_p),
        _molecule_graph(q, elements_q),
        node_match=lambda a, b: a["element"] == b["element"],
    )
    candidates = []
    for n, mapping in enumerate(matcher.isomorphisms_iter()):
        if n >= max_mappings:
            break
        perm = np.array([mapping[i] for i in range(len(p))])
        rot, rmsd = _kabsch(p, q[perm], w)
        # rotation angle from the trace of the rotation matrix
        angle = np.arccos(np.clip((np.trace(rot) - 1) / 2, -1.0, 1.0))
        candidates.append((rmsd, angle, perm, rot))
    if not candidates:
        return None
    best_rmsd = min(c[0] for c in candidates)
    _, _, perm, rot = min(
        (c for c in candidates if c[0] <= best_rmsd + rmsd_tol), key=lambda c: c[1]
    )
    deviation = float(np.linalg.norm(q[perm] @ rot.T - p, axis=1).max())
    return perm, rot, deviation


class _MergedMolecule:
    """Running average of the position, orientation and shape of molecules."""

    def __init__(self, cart: np.ndarray, elements: List[str], weights: np.ndarray):
        self.elements = elements
        self.weights = weights
        self.com = np.average(cart, axis=0, weights=weights)
        self.shape = cart - self.com  # centred, in the current orientation
        self.count = 1

    def add(self, cart: np.ndarray, elements: List[str], weights: np.ndarray) -> bool:
        """Average another copy of the molecule in. False if they don't match."""
        com = np.average(cart, axis=0, weights=weights)
        aligned = _align(self.shape, cart - com, self.elements, elements, self.weights)
        if aligned is None or aligned[2] > MAX_MERGE_DEVIATION:
            return False
        perm, rot, _ = aligned
        from scipy.spatial.transform import Rotation

        n = self.count
        # average the shapes in the current frame, then turn the result 1/(n+1)
        # of the way towards the new molecule's orientation (rot maps new -> us,
        # so its inverse maps us -> new); for two molecules this is the midpoint
        shape = (n * self.shape + (cart - com)[perm] @ rot.T) / (n + 1)
        turn = Rotation.from_matrix(rot.T) ** (1 / (n + 1))
        self.shape = turn.apply(shape)
        self.com = (n * self.com + com) / (n + 1)
        self.count += 1
        return True

    @property
    def cart_coords(self) -> np.ndarray:
        return self.com + self.shape


def merge_sites(
    structure: Structure, tol: float, average_molecules: bool = True
) -> Structure:
    """Remove duplicate sites closer than ``tol``, treating molecules as units.

    Sites that are not in a molecule are merged as by pymatgen's
    ``Structure.merge_sites(tol, mode="delete")``. Molecules are then handled
    whole, in order of their ``molecule`` label (so grain 0 comes before
    grain 1 in a GrainBoundary). Two molecules overlap if their centres of mass
    are within ``tol`` or any of their atoms are within ``tol`` of each other.

    With ``average_molecules`` (the default) overlapping copies of the same
    molecule are merged into one molecule that sits at the average of their
    centres of mass, with an orientation halfway between theirs (the geodesic
    mean of the two orientations) and the average of their shapes. The atoms
    are matched using the bond graph, so symmetry-equivalent atoms (e.g. the
    two NH2 groups of formamidinium) are paired in whichever way fits best. If
    the two cannot be superimposed by a rotation (different molecules, or
    mirror images of a chiral molecule) the first is kept and the second
    removed, with a warning. Without ``average_molecules`` the first is always
    kept.

    A molecule with an atom within ``tol`` of a remaining atom that is not in a
    molecule is removed. Atoms inside one molecule are never merged with each
    other. Returns a new Structure with the remaining non-molecular sites
    first, then the molecules' sites in their original order; a merged
    molecule keeps the site properties of the first molecule.
    """
    groups = molecule_groups(structure)
    if not groups:
        merged = structure.copy()
        merged.merge_sites(tol=tol, mode="delete")
        return merged

    lattice = structure.lattice
    in_molecule = np.zeros(len(structure), dtype=bool)
    for indices in groups.values():
        in_molecule[indices] = True

    # sites not in a molecule (there may be none, e.g. in a molecular crystal)
    other_sites = [s for s, m in zip(structure, in_molecule) if not m]
    others = Structure.from_sites(other_sites) if other_sites else []
    if len(others) > 1:
        others.merge_sites(tol=tol, mode="delete")

    labels = sorted(groups)
    unwrapped = {
        m: unwrap_molecule(lattice, structure.frac_coords[groups[m]]) for m in labels
    }
    weights = {
        m: np.array([structure[i].species.weight for i in groups[m]]) for m in labels
    }
    elements = {m: [structure[i].species_string for i in groups[m]] for m in labels}
    centres = np.array(
        [np.average(unwrapped[m], axis=0, weights=weights[m]) for m in labels]
    )
    radii = np.array(
        [
            lattice.get_all_distances(structure.frac_coords[groups[m]], [c]).max()
            for m, c in zip(labels, centres)
        ]
    )
    centre_d = lattice.get_all_distances(centres, centres)

    if len(others):
        mol_frac = structure.frac_coords[in_molecule]
        mol_index = np.flatnonzero(in_molecule)
        clash_other = (
            lattice.get_all_distances(mol_frac, others.frac_coords).min(axis=1) < tol
        )
        clashing_sites = set(mol_index[clash_other])
    else:
        clashing_sites = set()

    kept: List[int] = []
    merged: Dict[int, _MergedMolecule] = {}
    unmatched = 0
    for a, label in enumerate(labels):
        indices = groups[label]
        if clashing_sites.intersection(indices):
            continue
        overlapping = []
        for b in kept:
            if centre_d[a, b] < tol:
                overlapping.append(b)
            elif centre_d[a, b] < tol + radii[a] + radii[b]:
                d = lattice.get_all_distances(
                    structure.frac_coords[indices],
                    structure.frac_coords[groups[labels[b]]],
                )
                if d.min() < tol:
                    overlapping.append(b)
        if not overlapping:
            kept.append(a)
            continue
        if not average_molecules:
            continue
        # merge into the overlapping molecule with the nearest centre
        b = min(overlapping, key=lambda k: centre_d[a, k])
        label_b = labels[b]
        if b not in merged:
            merged[b] = _MergedMolecule(
                lattice.get_cartesian_coords(unwrapped[label_b]),
                elements[label_b],
                weights[label_b],
            )
        # the periodic image of this molecule nearest to the one it merges into
        frac = unwrapped[label]
        frac = frac - np.round(centres[a] - centres[b])
        if not merged[b].add(
            lattice.get_cartesian_coords(frac), elements[label], weights[label]
        ):
            unmatched += 1

    if unmatched:
        warnings.warn(
            f"{unmatched} overlapping molecule(s) could not be averaged with the "
            "molecule they overlap (not superimposable by a rotation); the first "
            "molecule was kept and the other removed.",
            stacklevel=3,
        )

    sites = list(others)
    for a in kept:
        indices = groups[labels[a]]
        if a in merged:
            frac = lattice.get_fractional_coords(merged[a].cart_coords)
            for i, f in zip(indices, frac):
                site = structure[i]
                sites.append(
                    PeriodicSite(site.species, f, lattice, properties=site.properties)
                )
        else:
            sites.extend(structure[i] for i in indices)
    with warnings.catch_warnings():
        # pymatgen drops properties that differ between merged sites; that is
        # reported when merging, so do not warn again here
        warnings.filterwarnings("ignore", message="Not all sites have property")
        return Structure.from_sites(sites, charge=structure._charge)
