"""
Numeric helpers shared by the fluid classes.

Scalar inputs are evaluated with the standard library ``math`` module and return plain
Python floats.

Array inputs are evaluated with the array's own library, found through the Python array
API standard (https://data-apis.org/array-api/): ``x.__array_namespace__()``.  This works
for numpy >= 2, JAX, CuPy and any other library that implements the standard, and the
result is an array from the same library, with the same shape.  scp does not depend on
or import any array library itself.  Arrays from libraries that do not implement the
standard directly (PyTorch, Dask, numpy < 2) are supported when the optional
``array-api-compat`` package is installed.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, TypeGuard, TypeVar, cast

if TYPE_CHECKING:
    from types import ModuleType


class SupportsArrayNamespace(Protocol):
    """An array that implements the Python array API standard."""

    def __array_namespace__(self, *args: Any, **kwargs: Any) -> Any: ...


# Public property methods are typed with FloatT so that type checkers see a float result
# for float input, and an array of the same type for array input.
FloatT = TypeVar("FloatT", bound="float | SupportsArrayNamespace")
FloatOrArray: TypeAlias = "float | SupportsArrayNamespace"

_NOT_AN_ARRAY_MSG = (
    "Expected a real number or an array implementing the Python array API standard "
    "(for example numpy >= 2, JAX or CuPy), got {type_name}. Lists and tuples are not "
    "supported; convert them first, for example with numpy.asarray(...). PyTorch, Dask "
    "and numpy < 2 arrays are supported when array-api-compat is installed: "
    "pip install 'SecondaryCoolantProps[array-api]'"
)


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


def namespace(value: Any) -> ModuleType:
    """
    Return the array API namespace (the array library) for an array.

    @param value: An array
    @return: The array's namespace, for example ``numpy`` or ``jax.numpy``
    """
    if hasattr(value, "__array_namespace__"):
        return value.__array_namespace__()
    if value is not None and not isinstance(value, (str, bytes, list, tuple, dict)):
        try:
            from array_api_compat import array_namespace  # noqa: PLC0415 - optional dependency
        except ImportError:
            pass
        else:
            try:
                return array_namespace(value)
            except TypeError:
                pass
    raise TypeError(_NOT_AN_ARRAY_MSG.format(type_name=type(value).__name__))


def as_input(value: object) -> FloatOrArray:
    """
    Normalize a property-function input.

    @param value: A real scalar, or an array implementing the array API standard
    @return: A Python float for scalars.  Arrays are returned in their own library, with a
        real floating dtype: floating arrays are unchanged, and integer arrays are converted
        to the library's default floating dtype.
    """
    if type(value) is float:  # fast path for the common case
        return value
    if is_float(value):
        return float(value)
    xp = namespace(value)
    array = cast("Any", value)
    if xp.isdtype(array.dtype, "real floating"):
        return array
    if xp.isdtype(array.dtype, "integral"):
        return xp.astype(array, _default_float_dtype(xp))
    msg = f"Expected an array of real numbers, got dtype {array.dtype}"
    raise TypeError(msg)


def _default_float_dtype(xp: ModuleType) -> Any:
    if hasattr(xp, "__array_namespace_info__"):
        return xp.__array_namespace_info__().default_dtypes()["real floating"]
    return xp.float64


def exp(value: FloatT) -> FloatT:
    """
    Exponential of a float or an array.
    """
    if type(value) is float:
        return cast("FloatT", math.exp(value))
    return cast("FloatT", namespace(value).exp(value))


def full_like(template: FloatT, fill_value: float) -> FloatT:
    """
    Return ``fill_value`` as a float, or as an array with the shape and dtype of ``template``.
    """
    if isinstance(template, float):
        return cast("FloatT", float(fill_value))
    return cast("FloatT", namespace(template).full_like(template, fill_value))


def clip_array(values: Any, lower: float, upper: float) -> tuple[Any, int | None]:
    """
    Clip an array to ``[lower, upper]``.  NaN values are passed through unchanged.

    @return: The clipped array, and the number of values that were out of range.  The count
        is None when the values cannot be inspected, for example inside ``jax.jit`` or
        ``jax.vmap``, where they are abstract placeholders rather than numbers.  When no
        value is out of range the input array itself is returned, not a copy.
    """
    xp = namespace(values)
    out_of_range = (values < lower) | (values > upper)
    try:
        # Values are usually in range: then skip the count and the clip, which together cost
        # more than the property evaluation itself for small arrays.
        if not bool(xp.any(out_of_range)):
            return values, 0
        n_out: int | None = int(xp.sum(xp.astype(out_of_range, values.dtype)))
    except TypeError:
        n_out = None
    return xp.clip(values, lower, upper), n_out
