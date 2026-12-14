from __future__ import annotations

from abc import abstractmethod
from functools import cached_property
from math import exp
from typing import Any, overload

from scp._numeric import (
    ArrayT,
    FloatOrArray,
    NumPyFloat64Array,
    NumPyIntegerArray,
    RealScalar,
    namespace,
    property_result,
    same_signature,
)
from scp.base_fluid import BaseFluid

# Ideally the type hints would cause the coefficient returns to return this, but it is
#  bulky and I haven't been able to get a new typing NewType to work properly, so for now
#  they just return a plain Tuple.
# Tuple[
#     Tuple[float, float, float, float],
#     Tuple[float, float, float, float],
#     Tuple[float, float, float, float],
#     Tuple[float, float, float],
#     Tuple[float, float],
#     float
# ]


class BaseMelinder(BaseFluid):
    """
    A base class for Melinder fluids that provides convenience methods
    that can be accessed in derived classes.

    Melinder, Å. 2010. Properties of Secondary Working Fluids
    for Indirect Systems. 2nd ed. International Institute of Refrigeration.
    """

    @abstractmethod
    def coefficient_freezing(self) -> tuple:
        """
        Abstract method; derived classes should override to return the
        coefficient matrix for freezing point.
        """

    @abstractmethod
    def coefficient_viscosity(self) -> tuple:
        """
        Abstract method; derived classes should override to return the
        coefficient matrix for viscosity.
        """

    @abstractmethod
    def coefficient_specific_heat(self) -> tuple:
        """
        Abstract method; derived classes should override to return the
        coefficient matrix for specific heat.
        """

    @abstractmethod
    def coefficient_conductivity(self) -> tuple:
        """
        Abstract method; derived classes should override to return the
        coefficient matrix for conductivity.
        """

    @abstractmethod
    def coefficient_density(self) -> tuple:
        """
        Abstract method; derived classes should override to return the
        coefficient matrix for density.
        """

    def __init__(
        self,
        t_min: float,
        t_max: float,
        x: float,
        x_min: float,
        x_max: float,
    ):
        """
        A constructor for the Melinder fluid base class

        @param t_min: Minimum temperature, in degrees Celsius
        @param t_max: Maximum temperature, in degrees Celsius
        @param x: Concentration fraction, from 0 to 1
        @param x_min: Minimum concentration fraction, from 0 to 1
        @param x_max: Maximum concentration fraction, from 0 to 1
        """

        super().__init__(t_min, t_max, x, x_min, x_max)
        self.x_base: float | None = None
        self.t_base: float | None = None

    @cached_property
    def _cubics_by_property(self) -> dict[str | None, tuple[tuple, float, tuple[float, float, float, float]]]:
        # Discard any legacy cache keyed by matrix ID.
        self.__dict__.pop("_cubic_cache", None)
        return {}

    def _f_prop_t_freeze(self, c_arr: tuple, x: FloatOrArray) -> Any:
        """
        General worker function to evaluate fluid properties as
        a function of concentration.

        @param c_arr:
        @param x:

        @return:
        """

        if self.x_base is None:
            raise ValueError("x_base is not set")
        if self.t_base is None:
            raise ValueError("t_base is not set")

        xc = self._check_concentration(x)

        dx = (xc * 100) - self.x_base
        t = self.t_base
        row0, row1, row2, row3, row4, row5 = c_arr[:6]

        # Evaluate each row at the base temperature, then the quintic in concentration.
        a0 = ((row0[3] * t + row0[2]) * t + row0[1]) * t + row0[0]
        a1 = ((row1[3] * t + row1[2]) * t + row1[1]) * t + row1[0]
        a2 = ((row2[3] * t + row2[2]) * t + row2[1]) * t + row2[0]
        a3 = (row3[2] * t + row3[1]) * t + row3[0]
        a4 = row4[1] * t + row4[0]
        freeze = ((((row5[0] * dx + a4) * dx + a3) * dx + a2) * dx + a1) * dx + a0
        return property_result(xc, freeze)

    def _f_prop(
        self,
        c_arr: tuple,
        temp: FloatOrArray,
        *,
        viscosity: bool = False,
        property_name: str | None = None,
    ) -> Any:
        """
        General worker function to evaluate fluid properties as
        a function of concentration and temperature.

        @param c_arr:
        @param temp:

        @return:
        """

        if self.t_base is None:
            raise ValueError("t_base is not set")

        t = self._check_temperature(temp)
        a0, a1, a2, a3 = self._temperature_coefficients(c_arr, "viscosity" if viscosity else property_name)
        yym = t - self.t_base
        f_ret = ((a3 * yym + a2) * yym + a1) * yym + a0

        if viscosity:
            exponential = exp if isinstance(t, float) else namespace(t).exp
            f_ret = exponential(f_ret) / 1000.0
        return property_result(t, f_ret)

    def _temperature_coefficients(
        self,
        c_arr: tuple,
        property_name: str | None = None,
    ) -> tuple[float, float, float, float]:
        """
        Coefficients of the fit's cubic in temperature at this fluid's concentration.

        The fit is a sum of c[i][j] (x - x_base)^i (t - t_base)^j. At a fixed x, the
        coefficient of (t - t_base)^j is the sum over i of c[i][j] (x - x_base)^i.
        Each property keeps its latest matrix, concentration offset and cubic.

        @param c_arr: The coefficient matrix of a property
        @param property_name: The property being evaluated, or None for a direct matrix evaluation
        @return: The coefficients of (t - t_base)^0 to (t - t_base)^3
        """
        if self.x_base is None:
            raise ValueError("x_base is not set")
        dx = self.x_pct - self.x_base
        cache = self._cubics_by_property
        cached = cache.get(property_name)
        if cached is not None and cached[0] is c_arr and cached[1] == dx:
            return cached[2]

        # Each column is a polynomial in dx, with degrees 5, 4, 3 and 2 respectively.
        row0, row1, row2, row3, row4, row5 = c_arr[:6]
        result = (
            ((((row5[0] * dx + row4[0]) * dx + row3[0]) * dx + row2[0]) * dx + row1[0]) * dx + row0[0],
            (((row4[1] * dx + row3[1]) * dx + row2[1]) * dx + row1[1]) * dx + row0[1],
            ((row3[2] * dx + row2[2]) * dx + row1[2]) * dx + row0[2],
            (row2[3] * dx + row1[3]) * dx + row0[3],
        )
        cache[property_name] = (c_arr, dx, result)
        return result

    @overload
    def viscosity(self, temp: RealScalar) -> float: ...

    @overload
    def viscosity(self, temp: NumPyIntegerArray) -> NumPyFloat64Array: ...

    @overload
    def viscosity(self, temp: ArrayT) -> ArrayT: ...

    def viscosity(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Calculate the dynamic viscosity of the mixture

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Dynamic viscosity, in N/m2-s, or Pa-s
        """

        return self._f_prop(self.coefficient_viscosity(), temp, viscosity=True)

    @same_signature(viscosity)
    def specific_heat(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Calculates the specific heat of the mixture

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Specific heat, in J/kg-K
        """

        return self._f_prop(self.coefficient_specific_heat(), temp, property_name="specific_heat")

    @same_signature(viscosity)
    def conductivity(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Calculates the thermal conductivity of the mixture

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Thermal conductivity, in W/m-K
        """

        return self._f_prop(self.coefficient_conductivity(), temp, property_name="conductivity")

    @same_signature(viscosity)
    def density(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Calculates the density of the mixture

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Density, in kg/m3
        """

        return self._f_prop(self.coefficient_density(), temp, property_name="density")

    @overload
    def freeze_point(self, x: RealScalar) -> float: ...

    @overload
    def freeze_point(self, x: NumPyIntegerArray) -> NumPyFloat64Array: ...

    @overload
    def freeze_point(self, x: ArrayT) -> ArrayT: ...

    def freeze_point(self, x: FloatOrArray) -> FloatOrArray:
        """
        Calculate the freezing point temperature of the mixture

        @param x: Concentration fraction(s); a scalar or array
        @return Freezing point temperature, in Celsius
        """

        return self._f_prop_t_freeze(self.coefficient_freezing(), x)
