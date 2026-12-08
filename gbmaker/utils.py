from typing import List, Sequence, Tuple

import numpy as np
from numpy.typing import ArrayLike
from pymatgen.core import Structure


def orthogonalise(s: Structure) -> Structure:
    """Attempt to orthogonalise the structure.

    Using the fact that a lies on the x axis and b lies in the x-y plane attempt
    to orthogonalise the lattice by either adding or subtracting integer multiples
    a from b and then b from c and a from the modified c.
    """
    l = s.lattice.matrix.copy()
    a1 = l[0, 0]
    b1, b2 = l[1, 0:2]
    c1, c2, c3 = l[2]
    b1 += round(-b1 / a1) * a1
    n = round(-c2 / b2)
    c1 += n * b1
    c2 += n * b2
    c1 += round(-c1 / a1) * a1
    lattice = [[a1, 0, 0], [b1, b2, 0], [c1, c2, c3]]
    return Structure(
        lattice,
        s.species,
        s.cart_coords.tolist(),
        s.charge,
        to_unit_cell=True,
        coords_are_cartesian=True,
        site_properties=s.site_properties,
    )


def rotation(vector: ArrayLike, axis: ArrayLike = [0, 0, 1]) -> np.ndarray:
    """Calculate the rotation matrix that rotates ``vector`` onto ``axis``."""
    r = np.array(vector, dtype=float) / np.linalg.norm(vector)
    axis = np.array(axis, dtype=float) / np.linalg.norm(axis)
    theta = np.arccos(np.clip(np.dot(r, axis), -1.0, 1.0))
    b = np.cross(r, axis)
    mag_b = np.linalg.norm(b)
    if mag_b < 1e-12:
        if np.dot(r, axis) > 0:
            return np.eye(3)
        # antiparallel: rotate by pi about any axis perpendicular to `axis`
        perp = np.cross(axis, [1.0, 0.0, 0.0])
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(axis, [0.0, 1.0, 0.0])
        perp /= np.linalg.norm(perp)
        return 2 * np.outer(perp, perp) - np.eye(3)
    b = b / mag_b
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    q = [c, *np.multiply(s, b)]
    Q = np.array(
        [
            [
                q[0] ** 2 + q[1] ** 2 - q[2] ** 2 - q[3] ** 2,
                2 * (q[1] * q[2] - q[0] * q[3]),
                2 * (q[1] * q[3] + q[0] * q[2]),
            ],
            [
                2 * (q[1] * q[2] + q[0] * q[3]),
                q[0] ** 2 - q[1] ** 2 + q[2] ** 2 - q[3] ** 2,
                2 * (q[2] * q[3] - q[0] * q[1]),
            ],
            [
                2 * (q[1] * q[3] - q[0] * q[2]),
                2 * (q[2] * q[3] + q[0] * q[1]),
                q[0] ** 2 - q[1] ** 2 - q[2] ** 2 + q[3] ** 2,
            ],
        ]
    )
    return Q


def float_gcd(a, b, rtol=1e-05, atol=1e-08):
    """Compute the gcd of two floats.

    https://stackoverflow.com/a/45325587
    """
    t = min(abs(a), abs(b))
    while abs(b) > rtol * t + atol:
        a, b = b, a % b
    return a


def mirror_in_plane_cell(
    matrix: ArrayLike, mirror: Sequence[bool]
) -> Tuple[np.ndarray, float]:
    """The cell of a grain after a Cartesian mirror, and how far b had to move.

    ``matrix`` holds the lattice vectors a, b, c as rows, with a along x and b
    in the xy-plane (as in every Grain). ``mirror`` is ``(mirror_x, mirror_y,
    mirror_z)``. Mirroring a periodic grain also mirrors its in-plane lattice,
    which is then spanned by a (any of these mirrors maps a to +a or -a) and by
    the mirror image of b. The mirrored lattice is the same as the original one
    only if that image of b is an integer combination of a and b. With a along
    x this holds for ``mirror_z`` alone and for ``mirror_x`` together with
    ``mirror_y`` (a 180 degree rotation about z), but for ``mirror_x`` or
    ``mirror_y`` alone only when ``2 * b_x / a`` is an integer (e.g.
    rectangular, centred-rectangular or hexagonal cells with a on a mirror
    line).

    Returns a copy of ``matrix`` in which b is replaced by b', the vector of the
    mirrored lattice with the same y component as b and the nearest x
    component, so that (a, b') is a basis of the mirrored lattice that is as
    close as possible to (a, b); a and c are unchanged. Explicitly,
    ``b' = (-b_x + k a, b_y, 0)`` with ``k = round(2 b_x / a)``, i.e. the
    mirror image of b plus k times a. Only when ``k == 0`` does b' have the
    length of b and make the angle 180 - gamma with a; otherwise its length
    and angle differ (the cell area does not). The second value is
    ``|b' - b|`` in Angstrom: 0 (to rounding) when the mirror is a symmetry of
    the in-plane lattice, otherwise the distance by which every atom bonded
    across the b edge of the cell would be displaced from its partner if the
    mirrored atoms were kept in the original cell.
    """
    matrix = np.array(matrix, dtype=float)
    if matrix.shape != (3, 3):
        raise ValueError(f"expected a 3x3 lattice matrix, got shape {matrix.shape}")
    flip = np.where(np.asarray(mirror, dtype=bool)[:2], -1.0, 1.0)
    if flip[0] * flip[1] > 0:
        # no in-plane mirror, or both (a rotation by 180 degrees): b -> +-b
        return matrix, 0.0
    scale = np.abs(matrix).max()
    if np.abs(matrix[0, 1:]).max() > 1e-8 * scale or abs(matrix[1, 2]) > 1e-8 * scale:
        raise ValueError(
            "mirror_x and mirror_y need a cell with a along x and b in the xy-plane "
            "(as made by GrainGenerator and Grain.from_oriented_unit_cell)"
        )
    a_x, b_x = matrix[0, 0], matrix[1, 0]
    # the mirror image of b, times -1 if needed to keep b's y component, is
    # (-b_x, b_y); adding a whole number of a gives the nearest lattice vector
    new_b_x = -b_x + np.rint(2 * b_x / a_x) * a_x
    out = matrix.copy()
    out[1, 0] = new_b_x
    return out, float(abs(new_b_x - b_x))


def mirror_supercells(
    matrix: ArrayLike,
    mirror: Sequence[bool],
    max_repeat: int = 8,
    max_mismatch: float = 0.1,
) -> List[Tuple[int, int, float]]:
    """Diagonal in-plane supercells in which a Cartesian mirror nearly fits.

    Tries every ``[na, nb]`` up to ``max_repeat`` (as used by
    ``Grain.make_supercell`` and ``GrainBoundary.ab_supercell``) on the cell
    ``matrix`` (see :func:`mirror_in_plane_cell`) and returns
    ``(na, nb, mismatch)`` for those whose mismatch is at most
    ``max_mismatch`` Angstrom, smallest supercells first. Only diagonal
    supercells are tried, so an empty list does not prove that no supercell
    exists.
    """
    matrix = np.array(matrix, dtype=float)
    found = []
    for na in range(1, max_repeat + 1):
        for nb in range(1, max_repeat + 1):
            scaled = matrix.copy()
            scaled[0] *= na
            scaled[1] *= nb
            mismatch = mirror_in_plane_cell(scaled, mirror)[1]
            if mismatch <= max_mismatch:
                found.append((na, nb, mismatch))
    return sorted(found, key=lambda x: (x[0] * x[1], x[2], x[0]))
