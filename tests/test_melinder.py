import math

import pytest

from scp.base_melinder import BaseMelinder
from scp.ethyl_alcohol import EthylAlcohol
from scp.ethylene_glycol import EthyleneGlycol
from scp.methyl_alcohol import MethylAlcohol
from scp.propylene_glycol import PropyleneGlycol

FLUIDS = (EthylAlcohol, EthyleneGlycol, MethylAlcohol, PropyleneGlycol)
COEFFICIENTS = ("coefficient_density", "coefficient_specific_heat", "coefficient_conductivity", "coefficient_viscosity")


def _double_sum(fluid: BaseMelinder, c_arr: tuple, temp: float) -> float:
    """The fit as Melinder (2010) writes it: c[i][j] (x - x_base)^i (t - t_base)^j, summed."""
    assert fluid.x_base is not None
    assert fluid.t_base is not None
    xxm = fluid.x_pct - fluid.x_base
    yym = temp - fluid.t_base
    return math.fsum(c_arr[i][j] * xxm**i * yym**j for i, j in BaseMelinder._ij_pairs)


@pytest.mark.parametrize("cls", FLUIDS)
@pytest.mark.parametrize("coefficient", COEFFICIENTS)
@pytest.mark.parametrize("x", [0.0, 0.2, 0.4])
@pytest.mark.parametrize("as_array", [False, True], ids=["scalar", "numpy"])
def test_cubic_in_temperature_equals_the_fit(cls, coefficient: str, x: float, as_array: bool) -> None:
    fluid = cls(x)
    c_arr = getattr(fluid, coefficient)()
    temps = [fluid.t_min + (fluid.t_max - fluid.t_min) * i / 8 for i in range(9)]
    expected = [_double_sum(fluid, c_arr, t) for t in temps]
    if as_array:
        np = pytest.importorskip("numpy")
        np.testing.assert_allclose(fluid._f_prop(c_arr, np.asarray(temps)), expected, rtol=1e-12, atol=1e-12)
    else:
        assert [fluid._f_prop(c_arr, t) for t in temps] == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_coefficients_are_reused_and_follow_the_concentration() -> None:
    fluid = PropyleneGlycol(0.3)
    c_arr = fluid.coefficient_density()
    first = fluid._temperature_coefficients(c_arr)
    assert fluid._temperature_coefficients(c_arr) is first  # computed once, then reused
    fluid.x_pct = 40.0  # a changed concentration is not served from the cache
    assert fluid._temperature_coefficients(c_arr) == PropyleneGlycol(0.4)._temperature_coefficients(c_arr)
