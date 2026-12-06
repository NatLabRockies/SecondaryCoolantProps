from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast, overload

from scp._numeric import FloatT, as_input, full_like, namespace
from scp.base_fluid import BaseFluid

if TYPE_CHECKING:
    from scp._numeric import FloatOrArray


# Viscosity correlation coefficients and branches, shared by the scalar and array paths
_AM0 = -3.30233
_AM1 = 1301
_AM2 = 998.333
_AM3 = 8.1855
_AM4 = 0.00585
_AM5 = 1.002
_AM6 = -1.3272
_AM7 = -0.001053
_AM8 = 105
_AM10 = 0.68714
_AM11 = -0.0059231
_AM12 = 2.1249e-05
_AM13 = -2.69575e-08


def _viscosity_below_20(t):
    exponent = _AM0 + _AM1 / (_AM2 + (t - 20) * (_AM3 + _AM4 * (t - 20)))
    return (10**exponent) * 0.1


def _viscosity_above_100(t):
    return (_AM10 + t * _AM11 + (t**2) * _AM12 + (t**3) * _AM13) * 0.001


def _viscosity_20_to_100(t):
    return (_AM5 * 10 ** ((t - 20) * (_AM6 + (t - 20) * _AM7) / (t + _AM8))) * 0.001


class Water(BaseFluid):
    def __init__(self) -> None:
        """
        This class represents water as a fluid.  The constructor
        does not require any arguments for the pure water fluid.
        """
        super().__init__(0.0, 100.0)

    @property
    def fluid_name(self) -> str:
        """
        Returns the fluid name for this derived fluid.
        @return: "Water"
        """
        return "Water"

    def viscosity(self, temp: FloatT) -> FloatT:
        """
        Returns the viscosity of water.

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: The dynamic viscosity of water in [Pa-s]
        """

        t: Any = self._check_temperature(temp)

        if isinstance(t, float):
            if t < 20:
                return cast("FloatT", _viscosity_below_20(t))
            if t > 100:
                return cast("FloatT", _viscosity_above_100(t))
            return cast("FloatT", _viscosity_20_to_100(t))

        # Arrays: every branch is evaluated everywhere, then the applicable one is selected.
        xp = namespace(t)
        return cast(
            "FloatT",
            xp.where(
                t < 20,
                _viscosity_below_20(t),
                xp.where(t > 100, _viscosity_above_100(t), _viscosity_20_to_100(t)),
            ),
        )

    def specific_heat(self, temp: FloatT) -> FloatT:
        """
        Returns the fluid specific heat.

        Specific heat of water at 1 atmosphere, 0 to 100 C.  Equation from linear least-squares
        regression of data from CRC Handbook (op.cit.) page D-174

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Specific heat, in [J/kg-K]
        """

        t: Any = self._check_temperature(temp)

        acp0 = 4.21534
        acp1 = -0.00287819
        acp2 = 7.4729e-05
        acp3 = -7.79624e-07
        acp4 = 3.220424e-09

        return (acp0 + t * acp1 + (t**2) * acp2 + (t**3) * acp3 + (t**4) * acp4) * 1000

    @overload
    def freeze_point(self, x: None = None) -> float: ...

    @overload
    def freeze_point(self, x: FloatT) -> FloatT: ...

    def freeze_point(self, x: FloatOrArray | None = None) -> FloatOrArray:
        """
        Returns the freezing point temperature of water

        @param x: Unused concentration argument; if an array is given, the result has the same shape
        @return Freezing point temperature, in Celsius
        """
        value = 0.0 if x is None else as_input(x)
        if isinstance(value, float):
            return 0.0
        return full_like(value, 0.0)

    def conductivity(self, temp: FloatT) -> FloatT:
        """
        Returns the fluid thermal conductivity for this derived fluid.

        Thermal conductivity equation from linear least-squares fit to data in CRC Handbook (op.cit.), page E-11

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Thermal conductivity, in [W/m-K]
        """

        t: Any = self._check_temperature(temp)

        ak0 = 0.560101
        ak1 = 0.00211703
        ak2 = -1.05172e-05
        ak3 = 1.497323e-08
        ak4 = -1.48553e-11

        return ak0 + t * ak1 + (t**2) * ak2 + (t**3) * ak3 + (t**4) * ak4

    def density(self, temp: FloatT) -> FloatT:
        """
        Returns the fluid density for this derived fluid.

        Density eq. for water at 1 atm., from CRC Handbook of Chem. & Phys., 61st Edition (1980-1981), p. F-6.

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Density, in [kg/m3]
        """

        t: Any = self._check_temperature(temp)

        ar0 = 999.83952
        ar1 = 16.945176
        ar2 = -0.0079870401
        ar3 = -4.6170461e-05
        ar4 = 1.0556302e-07
        ar5 = -2.8054253e-10
        ar6 = 0.01687985

        return (ar0 + t * ar1 + (t**2) * ar2 + (t**3) * ar3 + (t**4) * ar4 + (t**5) * ar5) / (1 + ar6 * t)
