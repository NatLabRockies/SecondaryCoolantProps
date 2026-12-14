from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeAlias, overload

from scp._numeric import (
    ArrayT,
    FloatOrArray,
    NumPyFloat64Array,
    NumPyIntegerArray,
    RealScalar,
    as_input,
    check_numpy_value,
    full_like,
    is_float,
    keep_traced_placement,
    namespace,
    same_signature,
)
from scp.base_fluid import BaseFluid

TemperatureProperty: TypeAlias = RealScalar | Callable[[Any], Any]
FreezingPointProperty: TypeAlias = RealScalar | Callable[[Any], Any]


@dataclass(frozen=True)
class UserDefinedProperties:
    """
    Core user-defined fluid properties.
    """

    viscosity: TemperatureProperty
    specific_heat: TemperatureProperty
    density: TemperatureProperty
    conductivity: TemperatureProperty
    freeze_point: FreezingPointProperty = 0.0

    def __post_init__(self) -> None:
        for prop_name in ("viscosity", "specific_heat", "density", "conductivity"):
            _validate_property_value(prop_name, getattr(self, prop_name))
        _validate_property_value("freeze_point", self.freeze_point)


def _validate_property_value(prop_name: str, prop_value: object) -> None:
    """
    Validate that a user-defined property can be evaluated later.

    @param prop_name: Property name for error messages
    @param prop_value: User-defined property value
    """
    if callable(prop_value):
        return
    if is_float(prop_value):
        return

    msg = f'User-defined property "{prop_name}" must be an int, float, or callable'
    raise TypeError(msg)


def _check_callback_result(value: Any) -> None:
    if value is None:
        msg = "Expected a numeric property value, got None."
        raise TypeError(msg)
    check_numpy_value(value)
    np = sys.modules.get("numpy")
    if np is not None and isinstance(value, np.ndarray) and value.dtype.kind == "O":
        items = value.flat
    elif isinstance(value, (list, tuple)):
        items = value
    else:
        return
    for item in items:
        _check_callback_result(item)


def _call_on_scalar(func: Callable[[Any], Any], value: float | None) -> float:
    result = func(value)
    _check_callback_result(result)
    return float(result)


def _evaluate_array(prop: TemperatureProperty, values: Any) -> Any:
    """Evaluate a constant or callable and broadcast it to the input shape, dtype and device."""
    xp = namespace(values)
    result: Any = prop
    if callable(prop):
        try:
            result = prop(values)
        except (TypeError, ValueError) as err:
            msg = (
                "User-defined property functions must accept arrays when the fluid is evaluated "
                f"with an array, but {getattr(prop, '__name__', prop)!r} raised: {err}"
            )
            raise TypeError(msg) from err
        _check_callback_result(result)
    if type(result) is float or type(result) is int:
        return full_like(values, result)
    # NumPy accepts its own scalars as fill values, including longdouble.
    # Other namespaces can convert foreign scalars directly to the requested dtype below.
    if xp is sys.modules.get("numpy") and is_float(result):
        return xp.full_like(values, result)

    device = getattr(values, "device", None)
    if not hasattr(result, "__array_namespace__") or namespace(result) is not xp:
        # A JAX partition spec describes the final rank; a list can have fewer axes.
        creation_device = None if hasattr(device, "spec") else device
        result = xp.asarray(result, dtype=values.dtype, device=creation_device)

    symbolic_shape = None in values.shape
    if not symbolic_shape and result.shape != values.shape:
        result = xp.broadcast_to(result, values.shape)

    result = xp.asarray(result, dtype=values.dtype, device=device)

    if symbolic_shape:
        # broadcast_to needs concrete extents. Let the backend broadcast symbolic axes.
        broadcast, _ = xp.broadcast_arrays(result, values)
        if result.ndim == 0:
            return broadcast
        # Both operands of broadcast_arrays can expand. Stacking checks that only the
        # callback result expanded, even when the dimensions are known only at execution.
        return xp.stack((broadcast, values))[0, ...]
    return keep_traced_placement(xp, values, result)


class UserDefinedFluid(BaseFluid):
    """
    A fluid whose core properties are provided by the user.

    Each temperature-dependent property may be supplied as either a constant
    value or a callable that accepts temperature in Celsius and returns the
    property value in the same units used by :class:`scp.base_fluid.BaseFluid`.

    When a property method is called with an array, callables receive the whole array,
    so they must be written with array operations.  Callables that return a single
    number for any input are broadcast to the input's shape.
    """

    def __init__(
        self,
        properties: UserDefinedProperties,
        *,
        name: str = "UserDefinedFluid",
        t_min: float = -273.15,
        t_max: float = 1000.0,
    ) -> None:
        """
        Construct a user-defined fluid.

        @param properties: User-defined fluid property values
        @param name: Descriptive fluid name
        @param t_min: Minimum valid temperature in Celsius
        @param t_max: Maximum valid temperature in Celsius
        """

        self._fluid_name = name
        self._properties = properties
        super().__init__(t_min, t_max)

    @property
    def fluid_name(self) -> str:
        """
        Returns the descriptive fluid name.

        @return: Fluid name
        """
        return self._fluid_name

    def _evaluate_temperature_property(self, prop: TemperatureProperty, temp: FloatOrArray) -> FloatOrArray:
        """
        Evaluate a constant or callable temperature-dependent property.

        @param prop: Property value or function
        @param temp: Fluid temperature(s) in Celsius; a scalar or array
        @return: Evaluated property value(s)
        """
        temp = self._check_temperature(temp)
        if isinstance(temp, float):
            return _call_on_scalar(prop, temp) if callable(prop) else float(prop)
        return _evaluate_array(prop, temp)

    @overload
    def viscosity(self, temp: RealScalar) -> float: ...

    @overload
    def viscosity(self, temp: NumPyIntegerArray) -> NumPyFloat64Array: ...

    @overload
    def viscosity(self, temp: ArrayT) -> ArrayT: ...

    def viscosity(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Returns the user-defined dynamic viscosity.

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Dynamic viscosity in [Pa-s]
        """
        return self._evaluate_temperature_property(self._properties.viscosity, temp)

    @same_signature(viscosity)
    def specific_heat(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Returns the user-defined specific heat.

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Specific heat in [J/kg-K]
        """
        return self._evaluate_temperature_property(self._properties.specific_heat, temp)

    @same_signature(viscosity)
    def density(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Returns the user-defined density.

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Density in [kg/m3]
        """
        return self._evaluate_temperature_property(self._properties.density, temp)

    @same_signature(viscosity)
    def conductivity(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Returns the user-defined thermal conductivity.

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Thermal conductivity in [W/m-K]
        """
        return self._evaluate_temperature_property(self._properties.conductivity, temp)

    @overload
    def freeze_point(self, x: RealScalar | None = None) -> float: ...

    @overload
    def freeze_point(self, x: NumPyIntegerArray) -> NumPyFloat64Array: ...

    @overload
    def freeze_point(self, x: ArrayT) -> ArrayT: ...

    def freeze_point(self, x: FloatOrArray | None = None) -> FloatOrArray:
        """
        Returns the user-defined freezing point.

        @param x: Optional concentration fraction(s); a scalar or array
        @return: Freezing point temperature(s) in Celsius
        """
        prop = self._properties.freeze_point
        value = None if x is None else as_input(x)
        if value is None or isinstance(value, float):
            return _call_on_scalar(prop, value) if callable(prop) else float(prop)
        return _evaluate_array(prop, value)
