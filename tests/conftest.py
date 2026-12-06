from collections.abc import Callable
from typing import Any

import pytest

# Shape used when re-running scalar test cases with array inputs.  2-D, so the tests also
# check that the output shape follows the input shape.
ARRAY_SHAPE = (2, 3)

# Array backends the tests run against.  array_api_strict is the reference implementation
# of the array API standard: it rejects anything outside the standard, so passing with it
# shows scp only relies on standard functionality.  Backends that are not installed are skipped.
ARRAY_BACKENDS = ["numpy", "array_api_strict", "jax.numpy"]


@pytest.fixture(params=["scalar", *ARRAY_BACKENDS])
def backend(request) -> str:
    if request.param != "scalar":
        pytest.importorskip(request.param)
    return request.param


@pytest.fixture
def wrap(backend: str) -> Callable[[Any], Any]:
    """
    Convert a scalar test input for the current backend: unchanged for "scalar", otherwise
    an array of shape ARRAY_SHAPE filled with the value.
    """
    if backend == "scalar":
        return lambda value: value
    xp = pytest.importorskip(backend)
    return lambda value: xp.full(ARRAY_SHAPE, value, dtype=xp.float64)


@pytest.fixture
def unwrap(backend: str) -> Callable[[Any], Any]:
    """
    Convert a result back for comparison with pytest.approx, after checking that an array
    result is an array from the same library as the input, with the input's shape.
    """
    if backend == "scalar":

        def check_scalar(result: Any) -> Any:
            assert type(result) is float
            return result

        return check_scalar

    np = pytest.importorskip("numpy")
    xp = pytest.importorskip(backend)
    array_type = type(xp.zeros(1))

    def check_array(result: Any) -> Any:
        assert isinstance(result, array_type), f"expected a {backend} array, got {type(result)}"
        assert tuple(result.shape) == ARRAY_SHAPE
        return np.from_dlpack(result)

    return check_array
