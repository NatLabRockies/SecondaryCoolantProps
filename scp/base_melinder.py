from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

from scp._numeric import FloatT, exp
from scp.base_fluid import BaseFluid

if TYPE_CHECKING:
    from scp._numeric import FloatOrArray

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

    _ij_pairs = (
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 0),
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 0),
        (2, 1),
        (2, 2),
        (2, 3),
        (3, 0),
        (3, 1),
        (3, 2),
        (4, 0),
        (4, 1),
        (5, 0),
    )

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

        # Set before the base constructor, which may evaluate properties.
        self._cubic_cache: dict[int, tuple[tuple, float, tuple[float, float, float, float]]] = {}
        super().__init__(t_min, t_max, x, x_min, x_max)
        self.x_base: float | None = None
        self.t_base: float | None = None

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

        xc: Any = self._check_concentration(x)

        xxm = (xc * 100) - self.x_base
        yym = self.t_base
        x_xm = [xxm**p for p in range(6)]
        y_ym = [yym**p for p in range(4)]

        f_ret: Any = 0.0

        for i, j in BaseMelinder._ij_pairs:
            f_ret += c_arr[i][j] * x_xm[i] * y_ym[j]

        return f_ret

    def _f_prop(self, c_arr: tuple, temp: FloatOrArray) -> Any:
        """
        General worker function to evaluate fluid properties as
        a function of concentration and temperature.

        @param c_arr:
        @param temp:

        @return:
        """

        if self.x_base is None:
            raise ValueError("x_base is not set")
        if self.t_base is None:
            raise ValueError("t_base is not set")

        t: Any = self._check_temperature(temp)

        # The concentration is fixed, so its terms are summed once into a cubic in
        # temperature, evaluated by Horner's rule: four array operations on `temp`
        # instead of one per term of the fit.
        a0, a1, a2, a3 = self._temperature_coefficients(c_arr)
        yym = t - self.t_base

        return ((a3 * yym + a2) * yym + a1) * yym + a0

    def _temperature_coefficients(self, c_arr: tuple) -> tuple[float, float, float, float]:
        """
        Coefficients of the fit's cubic in temperature at this fluid's concentration.

        The fit is a sum of c[i][j] (x - x_base)^i (t - t_base)^j; at a fixed x, the
        coefficient of (t - t_base)^j is the sum over i of c[i][j] (x - x_base)^i.
        Computed once per coefficient matrix and concentration, then reused.

        @param c_arr: The coefficient matrix of a property
        @return: The coefficients of (t - t_base)^0 to (t - t_base)^3
        """

        xxm = self.x_pct - self.x_base
        key = id(c_arr)
        cached = self._cubic_cache.get(key)
        if cached is not None and cached[0] is c_arr and cached[1] == xxm:
            return cached[2]

        x_xm = [xxm**p for p in range(6)]
        coefficients = [0.0, 0.0, 0.0, 0.0]
        for i, j in BaseMelinder._ij_pairs:
            coefficients[j] += c_arr[i][j] * x_xm[i]
        result = (coefficients[0], coefficients[1], coefficients[2], coefficients[3])
        self._cubic_cache[key] = (c_arr, xxm, result)
        return result

    def viscosity(self, temp: FloatT) -> FloatT:
        """
        Calculate the dynamic viscosity of the mixture

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Dynamic viscosity, in N/m2-s, or Pa-s
        """

        return exp(self._f_prop(self.coefficient_viscosity(), temp)) / 1000.0

    def specific_heat(self, temp: FloatT) -> FloatT:
        """
        Calculates the specific heat of the mixture

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Specific heat, in J/kg-K
        """

        return self._f_prop(self.coefficient_specific_heat(), temp)

    def conductivity(self, temp: FloatT) -> FloatT:
        """
        Calculates the thermal conductivity of the mixture

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Thermal conductivity, in W/m-K
        """

        return self._f_prop(self.coefficient_conductivity(), temp)

    def density(self, temp: FloatT) -> FloatT:
        """
        Calculates the density of the mixture

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Density, in kg/m3
        """

        return self._f_prop(self.coefficient_density(), temp)

    def freeze_point(self, x: FloatT) -> FloatT:
        """
        Calculate the freezing point temperature of the mixture

        @param x: Concentration fraction(s); a scalar or array
        @return Freezing point temperature, in Celsius
        """

        return self._f_prop_t_freeze(self.coefficient_freezing(), x)
