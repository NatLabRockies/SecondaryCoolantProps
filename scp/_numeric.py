"""
Numeric helpers shared by the fluid classes.

Scalar inputs are evaluated with the standard library ``math`` module and return
plain Python floats.  Any other input (a numpy array, list, tuple, ...) is converted
to a float ``numpy.ndarray`` and evaluated with numpy, returning an array of the same
shape.  numpy is an optional dependency: it is only imported the first time a
non-scalar input is seen, so scalar-only users do not need it installed.
"""

from __future__ import annotations

import math
from numbers import Real
from types import ModuleType
from typing import TYPE_CHECKING, Any, TypeAlias, TypeGuard, TypeVar, cast

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    FloatArray: TypeAlias = npt.NDArray[np.float64]
    FloatOrArray: TypeAlias = float | FloatArray

# Public property methods are typed with FloatT so that type checkers see a float result
# for float input, and an array result for array input.
FloatT = TypeVar("FloatT", float, "npt.NDArray[Any]")

_NUMPY_MISSING_MSG = "Array inputs require numpy. Install it with: pip install 'SecondaryCoolantProps[numpy]'"


def is_float(value: object) -> TypeGuard[Real]:
    """
    Return True for real-valued scalars: ints, floats, and numpy scalars such as
    ``numpy.float32`` or ``numpy.int64``.  Booleans are rejected.
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    # numpy registers its scalar types with numbers.Real, so this check does not
    # require numpy to be importable.
    return type(value).__module__ == "numpy" and isinstance(value, Real)


def numpy() -> ModuleType:
    """
    Import and return numpy, raising a helpful error if it is not installed.
    """
    try:
        import numpy as np  # noqa: PLC0415 - deliberately lazy; numpy is optional
    except ImportError:
        raise TypeError(_NUMPY_MISSING_MSG) from None
    return np


def as_input(value: object) -> FloatOrArray:
    """
    Normalize a property-function input.

    @param value: A real scalar, or an array-like of real values
    @return: A Python float for scalars, otherwise a float ``numpy.ndarray``
    """
    if type(value) is float:  # fast path for the common case
        return value
    if is_float(value):
        return float(value)
    if value is None or isinstance(value, (str, bytes)):
        msg = f"Expected a real number or an array of real numbers, got {type(value).__name__}"
        raise TypeError(msg)
    np = numpy()
    try:
        return np.asarray(value, dtype=float)
    except (TypeError, ValueError) as err:
        msg = f"Expected a real number or an array of real numbers, got {type(value).__name__}"
        raise TypeError(msg) from err


def exp(value: FloatT) -> FloatT:
    """
    Exponential that works on Python floats and numpy arrays.
    """
    if type(value) is float:
        return cast("FloatT", math.exp(value))
    return cast("FloatT", numpy().exp(value))


def full_like(template: FloatT, fill_value: float) -> FloatT:
    """
    Return ``fill_value`` as a float, or broadcast to the shape of ``template`` if it is an array.
    """
    if isinstance(template, float):
        return cast("FloatT", float(fill_value))
    return cast("FloatT", numpy().full_like(template, fill_value, dtype=float))


def clip_array(values: FloatArray, lower: float, upper: float) -> tuple[FloatArray, int]:
    """
    Clip an array to ``[lower, upper]``.  NaN values are passed through unchanged.

    @return: The clipped array and the number of values that were out of range
    """
    np = numpy()
    n_out = int(np.count_nonzero((values < lower) | (values > upper)))
    return np.clip(values, lower, upper), n_out
