from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from math import isfinite
from typing import Any, overload

from scp._numeric import (
    ArrayT,
    FloatOrArray,
    NumPyFloat64Array,
    NumPyIntegerArray,
    RealScalar,
    as_input,
    clip_array,
    is_float,
    property_result,
    same_signature,
)


class BaseFluid(ABC):
    """
    A fluid base class that provides convenience methods that can be accessed
    in derived classes.
    """

    def __init__(
        self,
        t_min: float,
        t_max: float,
        x: float | None = None,
        x_min: float | None = None,
        x_max: float | None = None,
    ):
        """
        A constructor for a base fluid, that takes a concentration as an argument.
        Derived classes can decide how to handle the concentration argument and
        their own constructor interface as needed to construct and manage that
        specific derived class.

        @param t_min: Minimum temperature, in degrees Celsius
        @param t_max: Maximum temperature, in degrees Celsius
        @param x: Concentration fraction, from 0 to 1
        @param x_min: Minimum concentration fraction, from 0 to 1
        @param x_max: Maximum concentration fraction, from 0 to 1
        """

        self._set_temperature_limits(t_min, t_max)

        if x is None and x_min is None and x_max is None:
            return
        if is_float(x) and is_float(x_min) and is_float(x_max):
            self._set_concentration_limits(float(x), float(x_min), float(x_max))
            return

        msg = f'Fluid "{self.fluid_name}", concentration arguments must be ints or floats'
        raise TypeError(msg)

    @property
    @abstractmethod
    def fluid_name(self) -> str:
        """
        An abstract property that needs to return the fluid name in derived fluid classes

        Derived function must be decorated with @property

        @return: string name of the fluid
        """

    def _set_concentration_limits(self, x: float, x_min: float, x_max: float):
        """
        An internal worker function that checks the given concentration against limits,
        and sets internal variables.

        @param x: The concentration fraction to check, ranging from 0 to 1
        @param x_min: The minimum concentration fraction to allow, ranging from 0 to 1
        @param x_max: The maximum concentration fraction to allow, ranging from 0 to 1
        @return: Nothing
        """

        if not all(isfinite(value) for value in (x, x_min, x_max)):
            msg = f'Fluid "{self.fluid_name}", concentration arguments must be finite'
            raise ValueError(msg)

        if x_min >= x_max:
            msg = f'Developer error: Fluid "{self.fluid_name}", x_min is greater than x_max'
            raise ValueError(msg)

        self.x_min = x_min
        self.x_max = x_max
        self.x = self._check_concentration(x)
        self.x_pct = self.x * 100

    def _check_concentration(self, x: FloatOrArray) -> Any:
        """
        An internal worker function that checks the given concentration against limits

        @param x: The concentration fraction(s) to check, ranging from 0 to 1
        @return: Validated concentration value(s), clamped to [x_min, x_max]
        """

        value: Any = as_input(x)
        if not isinstance(value, float):
            clipped, n_out = clip_array(value, self.x_min, self.x_max)
            if n_out:
                msg = f'Fluid "{self.fluid_name}", {n_out} of {value.size} concentration values outside '
                msg += f"[{self.x_min:0.2f}, {self.x_max:0.2f}].\n"
                msg += "Resetting those values to the nearest limit."
                warnings.warn(msg)
            return clipped

        if value < self.x_min:
            msg = f'Fluid "{self.fluid_name}", concentration must be greater than {self.x_min:0.2f}.\n'
            msg += f"Resetting concentration to {self.x_min:0.2f}."
            warnings.warn(msg)
            return self.x_min
        elif value > self.x_max:
            msg = f'Fluid "{self.fluid_name}", concentration must be less than {self.x_max:0.2f}.\n'
            msg += f"Resetting concentration to {self.x_max:0.2f}."
            warnings.warn(msg)
            return self.x_max
        else:
            return value

    def _set_temperature_limits(self, t_min: float, t_max: float) -> None:
        """
        A worker function to override the default temperature min/max values

        @param t_min: The minimum temperature value to allow, in degrees Celsius
        @param t_max: The maximum temperature value to allow, in degrees Celsius
        @return: Nothing
        """

        if not isfinite(t_min) or not isfinite(t_max):
            msg = f'Fluid "{self.fluid_name}", temperature limits must be finite'
            raise ValueError(msg)

        if t_min >= t_max:
            msg = f'Fluid "{self.fluid_name}", t_min is greater than t_max'
            raise ValueError(msg)

        self.t_min = t_min
        self.t_max = t_max

    def _check_temperature(self, temp: FloatOrArray) -> Any:
        """
        An internal worker function that checks the given temperature against limits

        @param temp: The temperature(s) to check, in degrees Celsius
        @return: Validated temperature value(s), clamped to [t_min, t_max], in degrees Celsius
        """

        value: Any = as_input(temp)
        if not isinstance(value, float):
            clipped, n_out = clip_array(value, self.t_min, self.t_max)
            if n_out:
                msg = f'Fluid "{self.fluid_name}", {n_out} of {value.size} temperature values outside '
                msg += f"[{self.t_min:0.1f}, {self.t_max:0.1f}].\n"
                msg += "Resetting those values to the nearest limit."
                warnings.warn(msg)
            return clipped

        if value < self.t_min:
            msg = f'Fluid "{self.fluid_name}", temperature must be greater than {self.t_min:0.1f}.\n'
            msg += f"Resetting temperature to {self.t_min:0.1f}."
            warnings.warn(msg)
            return float(self.t_min)
        elif value > self.t_max:
            msg = f'Fluid "{self.fluid_name}", temperature must be less than {self.t_max:0.1f}.\n'
            msg += f"Resetting temperature to {self.t_max:0.1f}."
            warnings.warn(msg)
            return float(self.t_max)
        else:
            return value

    @overload
    def freeze_point(self, x: RealScalar) -> float: ...

    @overload
    def freeze_point(self, x: NumPyIntegerArray) -> NumPyFloat64Array: ...

    @overload
    def freeze_point(self, x: ArrayT) -> ArrayT: ...

    @abstractmethod
    def freeze_point(self, x: FloatOrArray) -> FloatOrArray:
        """
        Abstract method; derived classes should override the freezing
        point of that fluid

        @param x: Fluid concentration fraction, ranging from 0 to 1
        @return Returns the freezing point of the fluid, in Celsius
        """

    @staticmethod
    def freeze_point_units() -> str:
        return "C"

    @overload
    def viscosity(self, temp: RealScalar) -> float: ...

    @overload
    def viscosity(self, temp: NumPyIntegerArray) -> NumPyFloat64Array: ...

    @overload
    def viscosity(self, temp: ArrayT) -> ArrayT: ...

    @abstractmethod
    def viscosity(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Abstract method; derived classes should override to return the dynamic
        viscosity of that fluid.

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Returns the dynamic viscosity in [Pa-s]
        """

    @staticmethod
    def viscosity_units() -> str:
        return "Pa-s"

    @same_signature(viscosity)
    def mu(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Convenience function for returning the dynamic viscosity by the common letter 'mu'

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Returns the dynamic viscosity -- which one is mu in [Pa-s]
        """
        return self.viscosity(temp)

    @same_signature(viscosity)
    @abstractmethod
    def specific_heat(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Abstract method; derived classes should override to return the specific heat
        of that fluid.

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Returns the specific heat in [J/kg-K]
        """

    @staticmethod
    def specific_heat_units() -> str:
        return "J/kg-K"

    @same_signature(viscosity)
    def cp(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Convenience function for returning the specific heat by the common shorthand 'cp'

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Returns the specific heat in [J/kg-K]
        """
        return self.specific_heat(temp)

    @same_signature(viscosity)
    @abstractmethod
    def density(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Abstract method; derived classes should override to return the density
        of that fluid.

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Returns the density in [kg/m3]
        """

    @staticmethod
    def density_units() -> str:
        return "kg/m3"

    @same_signature(viscosity)
    def rho(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Convenience function for returning the density by the common shorthand 'rho'

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Returns the density, in [kg/m3]
        """
        return self.density(temp)

    @same_signature(viscosity)
    @abstractmethod
    def conductivity(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Abstract method; derived classes should override to return the thermal
        conductivity of that fluid.

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Returns the thermal conductivity in [W/m-K]
        """

    @staticmethod
    def conductivity_units() -> str:
        return "W/m-K"

    @same_signature(viscosity)
    def k(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Convenience function for returning the thermal conductivity by the common shorthand 'k'

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Returns the thermal conductivity, in [W/m-K]
        """
        return self.conductivity(temp)

    @same_signature(viscosity)
    def prandtl(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Returns the Prandtl number for this fluid

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Returns the dimensionless Prandtl number
        """
        t = self._check_temperature(temp)
        return property_result(t, self.cp(t) * self.mu(t) / self.k(t))

    @staticmethod
    def prandtl_units() -> str:
        return "-"

    @overload
    def pr(self, temp: RealScalar = 0.0) -> float: ...

    @overload
    def pr(self, temp: NumPyIntegerArray) -> NumPyFloat64Array: ...

    @overload
    def pr(self, temp: ArrayT) -> ArrayT: ...

    def pr(self, temp: FloatOrArray = 0.0) -> FloatOrArray:
        """
        Convenience function for returning the Prandtl number by the common shorthand 'pr'

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Returns the dimensionless Prandtl number
        """
        return self.prandtl(temp)

    @same_signature(viscosity)
    def thermal_diffusivity(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Returns the thermal diffusivity for this fluid

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Returns the thermal diffusivity in [m2/s]
        """
        t = self._check_temperature(temp)
        return property_result(t, self.k(t) / (self.rho(t) * self.cp(t)))

    @staticmethod
    def thermal_diffusivity_units() -> str:
        return "m2/s"

    @same_signature(viscosity)
    def alpha(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Convenience function for returning the thermal diffusivity by the common shorthand 'alpha'

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Returns the thermal diffusivity in [m2/s]
        """
        return self.thermal_diffusivity(temp)
