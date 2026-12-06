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
from collections.abc import Callable, Sequence
from numbers import Real
from types import ModuleType
from typing import TYPE_CHECKING, Any, TypeAlias, TypeGuard

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    FloatArray: TypeAlias = npt.NDArray[np.float64]
    FloatOrArray: TypeAlias = float | FloatArray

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


def exp(value: FloatOrArray) -> FloatOrArray:
    """
    Exponential that works on Python floats and numpy arrays.
    """
    if isinstance(value, float):
        return math.exp(value)
    return numpy().exp(value)


def piecewise(
    value: FloatOrArray,
    conditions: Sequence[Any],
    functions: Sequence[Callable[[Any], Any]],
) -> FloatOrArray:
    """
    Evaluate a piecewise function on a float or an array.

    Each function is only evaluated where it applies, so branches never see
    values outside their own domain.

    @param value: Input value(s)
    @param conditions: Boolean condition(s) for each branch, computed from ``value``
    @param functions: One function per condition, plus a final default function
    @return: Piecewise result with the same shape as ``value``
    """
    if isinstance(value, float):
        for condition, function in zip(conditions, functions, strict=False):
            if condition:
                return function(value)
        return functions[-1](value)
    return numpy().piecewise(value, list(conditions), list(functions))


def full_like(template: FloatOrArray, fill_value: float) -> FloatOrArray:
    """
    Return ``fill_value`` as a float, or broadcast to the shape of ``template`` if it is an array.
    """
    if isinstance(template, float):
        return float(fill_value)
    return numpy().full_like(template, fill_value, dtype=float)


def clip_array(values: FloatArray, lower: float, upper: float) -> tuple[FloatArray, int]:
    """
    Clip an array to ``[lower, upper]``.  NaN values are passed through unchanged.

    @return: The clipped array and the number of values that were out of range
    """
    np = numpy()
    n_out = int(np.count_nonzero((values < lower) | (values > upper)))
    return np.clip(values, lower, upper), n_out
