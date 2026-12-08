import numpy as np
import pytest

from gbmaker.utils import float_gcd, rotation


@pytest.mark.parametrize(
    "vector",
    [[1, 0, 0], [0, 1, 0], [1, 2, 3], [0, 0, 1], [0, 0, -1], [0.3, -0.2, -5]],
)
def test_rotation_aligns_vector_with_z(vector):
    R = rotation(vector)
    v = np.array(vector, dtype=float) / np.linalg.norm(vector)
    np.testing.assert_allclose(R @ v, [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1)


def test_float_gcd():
    assert float_gcd(0.5, 1.5) == pytest.approx(0.5)
    assert float_gcd(3.0, 2.0) == pytest.approx(1.0)
