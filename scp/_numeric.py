"""
Numeric helpers shared by the fluid classes.

Scalar inputs are evaluated with the standard library ``math`` module and return plain
Python floats.

Array inputs are evaluated with the array's own library, found through the Python array
API standard (https://data-apis.org/array-api/). The namespace must provide the 2023.12
``clip`` operation. NumPy >= 2, JAX, and array-api-strict are tested backends.
The result has the input's shape and device. scp imports no array library itself.
"""

from __future__ import annotations

import builtins
import sys
from collections.abc import Callable, Iterable
from numbers import Real
from typing import TYPE_CHECKING, Any, Protocol, SupportsIndex, TypeAlias, TypeGuard, TypeVar, cast


class SupportsArrayNamespace(Protocol):
    """An array that implements the Python array API standard."""

    def __array_namespace__(self, *args: Any, **kwargs: Any) -> Any: ...


if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    _NumPyIntegerDType: TypeAlias = np.dtype[np.integer[Any]]
    NumPyFloat64Array: TypeAlias = NDArray[np.float64]
else:
    # Keep annotations inspectable in a scalar-only installation.
    class _NumPyIntegerDType(Protocol):
        @property
        def type(self) -> builtins.type[SupportsIndex]: ...

    NumPyFloat64Array = SupportsArrayNamespace


class NumPyIntegerArray(SupportsArrayNamespace, Protocol):
    """The ndarray finalization hook keeps other backends distinct when NumPy's types are unavailable."""

    @property
    def dtype(self) -> _NumPyIntegerDType: ...

    def __array_finalize__(self, obj: None, /) -> None: ...


class _RealArrayScalar(Protocol):
    """A real NumPy scalar, including on versions without a scalar array namespace."""

    @property
    def base(self) -> None: ...

    def __float__(self) -> float: ...

    def is_integer(self) -> bool: ...


RealScalar: TypeAlias = float | _RealArrayScalar
FloatOrArray: TypeAlias = RealScalar | SupportsArrayNamespace
ArrayT = TypeVar("ArrayT", bound=SupportsArrayNamespace)
_MethodT = TypeVar("_MethodT", bound=Callable[..., Any])


def same_signature(_reference: _MethodT) -> Callable[[Callable[[Any, FloatOrArray], FloatOrArray]], _MethodT]:
    """Reuse a property's overloads on another method with the same arguments and return types."""

    def decorate(method: Callable[[Any, FloatOrArray], FloatOrArray]) -> _MethodT:
        return cast("_MethodT", method)

    return decorate


_MAX_COUNT_PER_SUM = 2**31 - 1

_NOT_AN_ARRAY_MSG = (
    "Expected a real number or an array implementing the Python array API standard "
    "(for example NumPy >= 2 or JAX), got {type_name}. Lists and tuples are not "
    "supported; convert them first, for example with numpy.asarray(...)."
)


def is_float(value: object) -> TypeGuard[Real]:
    """
    Return True for real-valued scalars: ints, floats, and NumPy scalars such as
    ``numpy.float32`` or ``numpy.int64``.  Booleans are rejected.
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    np = sys.modules.get("numpy")
    return np is not None and isinstance(value, np.generic) and value.dtype.kind in ("i", "u", "f")


def check_numpy_value(value: Any) -> None:
    """Reject values whose masks, matrix operators, or time units change property semantics."""
    np = sys.modules.get("numpy")
    if np is None:
        return
    if isinstance(value, np.ndarray) and type(value) is not np.ndarray:
        if np.ma.isMaskedArray(value):
            msg = "Masked NumPy arrays are unsupported. Fill missing values with NaN in a floating array first."
            raise TypeError(msg)
        if isinstance(value, np.matrix):
            msg = "NumPy matrices use matrix arithmetic. Convert the matrix with numpy.asarray(...) first."
            raise TypeError(msg)
    if isinstance(value, (np.generic, np.ndarray)) and value.dtype.kind in ("m", "M"):
        msg = f"Expected a real number or array, got NumPy dtype {value.dtype}."
        raise TypeError(msg)


def namespace(value: Any) -> Any:
    """
    Return the array API namespace (the array library) for an array.

    @param value: An array
    @return: The array's namespace, for example ``numpy`` or ``jax.numpy``
    """
    if hasattr(value, "__array_namespace__"):
        return value.__array_namespace__()
    raise TypeError(_NOT_AN_ARRAY_MSG.format(type_name=type(value).__name__))


def as_input(value: object) -> FloatOrArray:
    """
    Normalize a property-function input.

    @param value: A real scalar, or an array implementing the array API standard
    @return: A Python float for scalars.  Arrays are returned in their own library, with a
        real floating dtype of at least 32 bits. Integer arrays use the library's default
        floating dtype.
    """
    if type(value) is float:  # fast path for the common case
        return value
    np = sys.modules.get("numpy")
    # Plain NumPy arrays expose the precision directly. Subclasses need the checks below.
    if np is not None and type(value) is np.ndarray and hasattr(value, "__array_namespace__"):
        dtype = value.dtype
        if dtype.kind == "f" and dtype.itemsize >= 4:
            return value
    if is_float(value):
        return float(value)
    xp = namespace(value)
    check_numpy_value(value)
    array = cast("Any", value)
    if xp.isdtype(array.dtype, "real floating"):
        if xp.finfo(array.dtype).bits < 32:
            msg = f"Floating-point arrays must use at least 32 bits, got {array.dtype}. Convert the array to float32."
            raise TypeError(msg)
        return array
    if xp.isdtype(array.dtype, "integral"):
        return xp.astype(array, _default_float_dtype(xp, getattr(array, "device", None)))
    msg = f"Expected an array of real numbers, got dtype {array.dtype}"
    raise TypeError(msg)


def _default_float_dtype(xp: Any, device: Any) -> Any:
    if hasattr(xp, "__array_namespace_info__"):
        return xp.__array_namespace_info__().default_dtypes(device=device)["real floating"]
    return xp.asarray(0.0, device=device).dtype


def property_result(template: Any, result: Any) -> Any:
    """Restore the input's floating dtype and array type, including for 0-D arrays."""
    if isinstance(template, float):
        return result
    return namespace(template).asarray(result, dtype=template.dtype)


def keep_traced_placement(xp: Any, template: Any, result: Any) -> Any:
    # JIT can drop an unused input and place constant outputs on the default device.
    # Keep a data dependency without changing the result, including for NaN inputs.
    if xp is sys.modules.get("jax.numpy") and getattr(template, "device", None) is None:
        return xp.where(xp.isnan(template), result, result)
    return result


def full_like(template: FloatOrArray, fill_value: float) -> FloatOrArray:
    """Return a constant property in the shape and dtype of the checked input."""
    if isinstance(template, float):
        return float(fill_value)
    xp = namespace(template)
    return keep_traced_placement(xp, template, xp.full_like(template, fill_value))


def _count_true(xp: Any, mask: Any) -> int | None:
    if mask.size is None:
        return None
    chunks: Iterable[Any] = (mask,)
    limit = _MAX_COUNT_PER_SUM
    if mask.size > limit:
        # Each int32 reduction fits. The Python total can exceed 32 bits.
        flat = xp.reshape(mask, (-1,))
        chunks = (flat[i : min(i + limit, flat.size)] for i in range(0, flat.size, limit))
    count = 0
    for chunk in chunks:
        total = xp.sum(xp.astype(chunk, xp.int32), dtype=xp.int32)
        try:
            count += int(total)
        except (TypeError, ValueError):
            return None
    return count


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
    any_out = xp.any(out_of_range)
    try:
        if not bool(any_out):
            return values, 0
    except (TypeError, ValueError):
        n_out: int | None = None
    else:
        n_out = 1 if values.ndim == 0 else _count_true(xp, out_of_range)
    # At either limit keep the input's derivative, including when a JAX transform traces this path.
    clipped = xp.clip(values, float(lower), float(upper))
    return property_result(values, xp.where(out_of_range, clipped, values)), n_out
