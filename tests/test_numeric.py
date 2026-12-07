from fractions import Fraction

import pytest

from scp._numeric import is_float


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, True),
        (0.0, True),
        (False, False),
        (Fraction(1, 2), False),
        ("0.0", False),
    ],
)
def test_is_float(value: object, expected: bool) -> None:
    assert is_float(value) is expected


def test_is_float_accepts_numpy_scalars() -> None:
    np = pytest.importorskip("numpy")

    assert is_float(np.float32(0.5))
    assert is_float(np.float64(0.5))
    assert is_float(np.int64(1))
    assert not is_float(np.bool_(True))
    assert not is_float(np.array([0.5]))
