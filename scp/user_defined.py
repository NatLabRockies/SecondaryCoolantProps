from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias, cast, overload

from scp._numeric import FloatT, as_input, full_like, is_float, namespace
from scp.base_fluid import BaseFluid

if TYPE_CHECKING:
    from scp._numeric import FloatOrArray

TemperatureProperty: TypeAlias = float | Callable[[Any], Any]
FreezingPointProperty: TypeAlias = float | Callable[[Any], Any]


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


def _call_on_array(func: Callable[[Any], Any], values: Any) -> Any:
    """
    Evaluate a user-supplied property function on an array.

    The function receives the whole array, so it must be written with array operations
    (for example ``xp.exp`` rather than ``math.exp``, and no ``if`` on the temperature).
    A function that returns a single number for any input is broadcast to the input's shape.

    @param func: User-defined property function
    @param values: Input array
    @return: Array with the shape and dtype of ``values``
    """
    xp = namespace(values)
    try:
        result = func(values)
    except (TypeError, ValueError) as err:
        msg = (
            "User-defined property functions must accept arrays when the fluid is evaluated "
            f"with an array, but {getattr(func, '__name__', func)!r} raised: {err}"
        )
        raise TypeError(msg) from err
    if is_float(result):
        return xp.full_like(values, float(result))
    result = xp.asarray(result, dtype=values.dtype)
    if result.shape != values.shape:
        result = xp.broadcast_to(result, values.shape)
    return result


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

    def _evaluate_temperature_property(self, prop: TemperatureProperty, temp: FloatT) -> FloatT:
        """
        Evaluate a constant or callable temperature-dependent property.

        @param prop: Property value or function
        @param temp: Fluid temperature(s) in Celsius; a scalar or array
        @return: Evaluated property value(s)
        """
        temp = self._check_temperature(temp)
        if not callable(prop):
            return full_like(temp, float(prop))
        if isinstance(temp, float):
            return cast("FloatT", float(prop(temp)))
        return cast("FloatT", _call_on_array(prop, temp))

    def viscosity(self, temp: FloatT) -> FloatT:
        """
        Returns the user-defined dynamic viscosity.

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Dynamic viscosity in [Pa-s]
        """
        return self._evaluate_temperature_property(self._properties.viscosity, temp)

    def specific_heat(self, temp: FloatT) -> FloatT:
        """
        Returns the user-defined specific heat.

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Specific heat in [J/kg-K]
        """
        return self._evaluate_temperature_property(self._properties.specific_heat, temp)

    def density(self, temp: FloatT) -> FloatT:
        """
        Returns the user-defined density.

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Density in [kg/m3]
        """
        return self._evaluate_temperature_property(self._properties.density, temp)

    def conductivity(self, temp: FloatT) -> FloatT:
        """
        Returns the user-defined thermal conductivity.

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Thermal conductivity in [W/m-K]
        """
        return self._evaluate_temperature_property(self._properties.conductivity, temp)

    @overload
    def freeze_point(self, x: None = None) -> float: ...

    @overload
    def freeze_point(self, x: FloatT) -> FloatT: ...

    def freeze_point(self, x: FloatOrArray | None = None) -> FloatOrArray:
        """
        Returns the user-defined freezing point.

        @param x: Optional concentration fraction(s); a scalar or array
        @return: Freezing point temperature(s) in Celsius
        """
        prop = self._properties.freeze_point
        if x is None:
            return float(prop(None)) if callable(prop) else float(prop)
        value = as_input(x)
        if isinstance(value, float):
            return float(prop(value)) if callable(prop) else float(prop)
        return _call_on_array(prop, value) if callable(prop) else full_like(value, float(prop))
