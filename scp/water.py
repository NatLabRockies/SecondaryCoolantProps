from __future__ import annotations

from typing import TYPE_CHECKING

from scp._numeric import as_input, full_like, piecewise
from scp.base_fluid import BaseFluid

if TYPE_CHECKING:
    from scp._numeric import FloatOrArray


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

    def viscosity(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Returns the viscosity of water.

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: The dynamic viscosity of water in [Pa-s]
        """

        temp = self._check_temperature(temp)

        am0 = -3.30233
        am1 = 1301
        am2 = 998.333
        am3 = 8.1855
        am4 = 0.00585
        am5 = 1.002
        am6 = -1.3272
        am7 = -0.001053
        am8 = 105
        am10 = 0.68714
        am11 = -0.0059231
        am12 = 2.1249e-05
        am13 = -2.69575e-08

        def below_20(t):
            exponent = am0 + am1 / (am2 + (t - 20) * (am3 + am4 * (t - 20)))
            return (10**exponent) * 0.1

        def above_100(t):
            return (am10 + t * am11 + (t**2) * am12 + (t**3) * am13) * 0.001

        def from_20_to_100(t):
            return (am5 * 10 ** ((t - 20) * (am6 + (t - 20) * am7) / (t + am8))) * 0.001

        return piecewise(temp, [temp < 20, temp > 100], [below_20, above_100, from_20_to_100])

    def specific_heat(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Returns the fluid specific heat.

        Specific heat of water at 1 atmosphere, 0 to 100 C.  Equation from linear least-squares
        regression of data from CRC Handbook (op.cit.) page D-174

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Specific heat, in [J/kg-K]
        """

        temp = self._check_temperature(temp)

        acp0 = 4.21534
        acp1 = -0.00287819
        acp2 = 7.4729e-05
        acp3 = -7.79624e-07
        acp4 = 3.220424e-09

        return (acp0 + temp * acp1 + (temp**2) * acp2 + (temp**3) * acp3 + (temp**4) * acp4) * 1000

    def freeze_point(self, x: FloatOrArray | None = None) -> FloatOrArray:
        """
        Returns the freezing point temperature of water

        @param x: Unused concentration argument; if an array is given, the result has the same shape
        @return Freezing point temperature, in Celsius
        """
        if x is None:
            return 0.0
        return full_like(as_input(x), 0.0)

    def conductivity(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Returns the fluid thermal conductivity for this derived fluid.

        Thermal conductivity equation from linear least-squares fit to data in CRC Handbook (op.cit.), page E-11

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Thermal conductivity, in [W/m-K]
        """

        temp = self._check_temperature(temp)

        ak0 = 0.560101
        ak1 = 0.00211703
        ak2 = -1.05172e-05
        ak3 = 1.497323e-08
        ak4 = -1.48553e-11

        return ak0 + temp * ak1 + (temp**2) * ak2 + (temp**3) * ak3 + (temp**4) * ak4

    def density(self, temp: FloatOrArray) -> FloatOrArray:
        """
        Returns the fluid density for this derived fluid.

        Density eq. for water at 1 atm., from CRC Handbook of Chem. & Phys., 61st Edition (1980-1981), p. F-6.

        @param temp: Fluid temperature(s), in degrees Celsius; a scalar or array
        @return: Density, in [kg/m3]
        """

        temp = self._check_temperature(temp)

        ar0 = 999.83952
        ar1 = 16.945176
        ar2 = -0.0079870401
        ar3 = -4.6170461e-05
        ar4 = 1.0556302e-07
        ar5 = -2.8054253e-10
        ar6 = 0.01687985

        return (ar0 + temp * ar1 + (temp**2) * ar2 + (temp**3) * ar3 + (temp**4) * ar4 + (temp**5) * ar5) / (
            1 + ar6 * temp
        )
