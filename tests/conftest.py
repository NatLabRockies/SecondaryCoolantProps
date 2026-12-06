from collections.abc import Callable
from typing import Any

import pytest

# Shape used when re-running scalar test cases with ndarray inputs. 2-D, so the
# tests also check that the output shape follows the input shape.
ARRAY_SHAPE = (2, 3)


@pytest.fixture(params=["scalar", "ndarray"])
def wrap(request) -> Callable[[Any], Any]:
    """
    Run a test once with scalar inputs and once with ndarray inputs.

    In ndarray mode the value is broadcast to an array of shape ARRAY_SHAPE, and the
    ndarray tests are skipped if numpy is not installed.
    """
    if request.param == "scalar":
        return lambda value: value

    np = pytest.importorskip("numpy")
    return lambda value: np.full(ARRAY_SHAPE, value, dtype=float)
