from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

from scp._numeric import FloatT, exp
from scp.base_fluid import BaseFluid, Properties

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

        super().__init__(t_min, t_max, x, x_min, x_max)
        self.x_base: float | None = None
        self.t_base: float | None = None
        # Polynomial terms with the concentration factors folded in (see _terms), and the
        # (x_pct, x_base) they were formed for.
        self._terms_cache: dict[str, tuple[tuple[float, int], ...]] = {}
        self._terms_key: tuple[float, float | None] | None = None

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

    def _terms(self, name: str) -> tuple[tuple[float, int], ...]:
        """
        The terms of one property's polynomial at this fluid's concentration: for each
        (i, j) pair, ``c_arr[i][j] * (x - x_base)**i`` and the temperature power ``j``.

        These depend only on the concentration, so they are formed once and kept.  A term
        ``c * x * y`` is evaluated as ``(c * x) * y``, so multiplying the kept ``c * x`` by
        ``y`` gives the same result to the bit as forming each term in full.

        @param name: Property name, as in ``coefficient_<name>``
        @return: The terms, as ``(coefficient, j)`` pairs in ``_ij_pairs`` order
        """
        key = (self.x_pct, self.x_base)
        if key != self._terms_key:
            self._terms_cache, self._terms_key = {}, key
        terms = self._terms_cache.get(name)
        if terms is None:
            c_arr = getattr(self, f"coefficient_{name}")()
            xxm = self.x_pct - self.x_base
            x_xm = [xxm**p for p in range(6)]
            terms = tuple((c_arr[i][j] * x_xm[i], j) for i, j in BaseMelinder._ij_pairs)
            self._terms_cache[name] = terms
        return terms

    def _temperature_powers(self, temp: FloatOrArray) -> list[Any]:
        """
        ``(T - t_base)**j`` for j = 0 to 3, the temperature checked against the limits.

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: The four powers
        """
        if self.x_base is None:
            raise ValueError("x_base is not set")
        if self.t_base is None:
            raise ValueError("t_base is not set")

        t: Any = self._check_temperature(temp)
        yym = t - self.t_base
        return [yym**p for p in range(4)]

    def _evaluate(self, name: str, y_ym: list[Any]) -> Any:
        """
        One property's polynomial, given the temperature powers.

        @param name: Property name, as in ``coefficient_<name>``
        @param y_ym: The temperature powers from _temperature_powers
        @return: The polynomial's value(s)
        """
        f_ret: Any = 0.0

        for coefficient, j in self._terms(name):
            f_ret += coefficient * y_ym[j]

        return f_ret

    def properties(self, temp: FloatOrArray) -> Properties:
        """
        Returns the density, specific heat, viscosity and conductivity together

        The temperature is checked and its powers formed once for all four polynomials.
        Each value is exactly what the property's own method returns.

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: A ``Properties`` named tuple: density [kg/m3], specific_heat [J/kg-K],
            viscosity [Pa-s] and conductivity [W/m-K]
        """
        y_ym = self._temperature_powers(temp)
        return Properties(
            self._evaluate("density", y_ym),
            self._evaluate("specific_heat", y_ym),
            exp(self._evaluate("viscosity", y_ym)) / 1000.0,
            self._evaluate("conductivity", y_ym),
        )

    def viscosity(self, temp: FloatT) -> FloatT:
        """
        Calculate the dynamic viscosity of the mixture

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Dynamic viscosity, in N/m2-s, or Pa-s
        """

        return exp(self._evaluate("viscosity", self._temperature_powers(temp))) / 1000.0

    def specific_heat(self, temp: FloatT) -> FloatT:
        """
        Calculates the specific heat of the mixture

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Specific heat, in J/kg-K
        """

        return self._evaluate("specific_heat", self._temperature_powers(temp))

    def conductivity(self, temp: FloatT) -> FloatT:
        """
        Calculates the thermal conductivity of the mixture

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Thermal conductivity, in W/m-K
        """

        return self._evaluate("conductivity", self._temperature_powers(temp))

    def density(self, temp: FloatT) -> FloatT:
        """
        Calculates the density of the mixture

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Density, in kg/m3
        """

        return self._evaluate("density", self._temperature_powers(temp))

    def freeze_point(self, x: FloatT) -> FloatT:
        """
        Calculate the freezing point temperature of the mixture

        @param x: Concentration fraction(s); a scalar or array
        @return Freezing point temperature, in Celsius
        """

        return self._f_prop_t_freeze(self.coefficient_freezing(), x)
