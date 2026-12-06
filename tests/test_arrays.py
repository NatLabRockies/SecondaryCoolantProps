import math
import subprocess
import sys
import warnings
from typing import Any, cast

import pytest

from scp import available_properties, get_fluid
from scp.base_fluid import BaseFluid
from scp.user_defined import UserDefinedFluid, UserDefinedProperties

TEMPERATURE_PROPERTIES = [prop for prop in available_properties() if prop != "freeze_point"]
MELINDER_FLUIDS = ["ethyl_alcohol", "ethylene_glycol", "methyl_alcohol", "propylene_glycol"]


def _not_array_aware(temp: float) -> float:
    # Uses math and scalar branching, so it fails when passed an array.
    if temp < 20:
        return math.exp(-temp / 100.0) * 1.0e-3
    return 0.8e-3


def _make_fluid(name: str) -> BaseFluid:
    if name == "user_defined_array_aware":
        return UserDefinedFluid(
            UserDefinedProperties(
                viscosity=lambda t: 0.003 - 1.0e-5 * t,
                specific_heat=lambda t: 3000.0 + 2.0 * t,
                density=1000.0,
                conductivity=lambda t: 0.3 + 1.0e-3 * t,
            ),
            t_min=-20.0,
            t_max=80.0,
        )
    if name == "user_defined_scalar_only":
        return UserDefinedFluid(
            UserDefinedProperties(
                viscosity=_not_array_aware,
                specific_heat=lambda _t: 3200.0,  # returns a scalar for any input
                density=lambda t: 1000.0 - 0.5 * t,
                conductivity=0.42,
            ),
            t_min=-20.0,
            t_max=80.0,
        )
    if name == "water":
        return get_fluid("water")
    return get_fluid(name, concentration=0.3)


@pytest.fixture(
    params=["water", *MELINDER_FLUIDS, "user_defined_array_aware", "user_defined_scalar_only"],
)
def fluid(request) -> BaseFluid:
    return _make_fluid(request.param)


@pytest.mark.parametrize("prop", TEMPERATURE_PROPERTIES)
def test_array_matches_scalar(fluid: BaseFluid, prop: str) -> None:
    np = pytest.importorskip("numpy")
    temps = np.linspace(fluid.t_min, min(fluid.t_max, 90.0), 12).reshape(3, 4)
    func = getattr(fluid, prop)

    result = func(temps)

    assert isinstance(result, np.ndarray)
    assert result.shape == temps.shape
    assert result.dtype == np.float64
    expected = np.array([func(float(t)) for t in temps.ravel()]).reshape(temps.shape)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("prop", TEMPERATURE_PROPERTIES)
def test_scalar_inputs_return_python_floats(fluid: BaseFluid, prop: str) -> None:
    np = pytest.importorskip("numpy")
    func = getattr(fluid, prop)

    for temp in (20, 20.0, np.float32(20.0), np.float64(20.0), np.int64(20)):
        result = func(temp)
        assert type(result) is float
        assert result == pytest.approx(func(20.0), rel=1e-6)


@pytest.mark.parametrize("name", MELINDER_FLUIDS)
def test_freeze_point_accepts_concentration_arrays(name: str) -> None:
    np = pytest.importorskip("numpy")
    fluid = _make_fluid(name)
    concentrations = np.array([0.1, 0.2, 0.3, 0.4])

    result = fluid.freeze_point(concentrations)

    assert result.shape == concentrations.shape
    np.testing.assert_allclose(result, [fluid.freeze_point(float(x)) for x in concentrations])


def test_list_and_tuple_inputs_are_accepted() -> None:
    np = pytest.importorskip("numpy")
    pg = get_fluid("propylene_glycol", concentration=0.25)

    # Lists and tuples work at runtime, but are not part of the typed interface.
    temps: Any
    for temps in ([5.0, 20.0, 40.0], (5.0, 20.0, 40.0)):
        result = pg.density(temps)
        assert isinstance(result, np.ndarray)
        np.testing.assert_allclose(result, [pg.density(5.0), pg.density(20.0), pg.density(40.0)])


def test_zero_dimensional_array_input() -> None:
    np = pytest.importorskip("numpy")
    pg = get_fluid("propylene_glycol", concentration=0.25)

    result = pg.viscosity(np.array(20.0))

    assert np.shape(result) == ()
    assert float(result) == pytest.approx(pg.viscosity(20.0))


def test_empty_array_input(fluid: BaseFluid) -> None:
    np = pytest.importorskip("numpy")

    result = fluid.density(np.array([]))

    assert result.shape == (0,)


def test_nan_passes_through() -> None:
    np = pytest.importorskip("numpy")
    pg = get_fluid("propylene_glycol", concentration=0.25)

    result = pg.specific_heat(np.array([np.nan, 20.0]))

    assert np.isnan(result[0])
    assert result[1] == pytest.approx(pg.specific_heat(20.0))


def test_water_viscosity_branches_are_selected_elementwise() -> None:
    np = pytest.importorskip("numpy")
    water = get_fluid("water")
    water.t_max = 120.0
    temps = np.array([5.0, 19.9, 20.0, 60.0, 100.0, 110.0])

    np.testing.assert_allclose(water.viscosity(temps), [water.viscosity(float(t)) for t in temps])


def test_out_of_range_array_warns_once_with_count() -> None:
    np = pytest.importorskip("numpy")
    water = get_fluid("water")
    temps = np.array([-10.0, 20.0, 50.0, 150.0, 200.0])

    with pytest.warns(UserWarning, match=r"3 of 5 temperature values outside \[0\.0, 100\.0\]") as record:
        result = water.density(temps)

    assert len(record) == 1
    np.testing.assert_allclose(result[[0, 3, 4]], [water.density(0.0), water.density(100.0), water.density(100.0)])


def test_in_range_array_does_not_warn() -> None:
    np = pytest.importorskip("numpy")
    water = get_fluid("water")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        water.density(np.linspace(0.0, 100.0, 50))


@pytest.mark.parametrize("prop", ["prandtl", "thermal_diffusivity"])
def test_derived_properties_warn_once(prop: str) -> None:
    water = get_fluid("water")

    with pytest.warns(UserWarning, match="temperature must be greater") as record:
        getattr(water, prop)(-10.0)

    assert len(record) == 1


@pytest.mark.parametrize("value", [None, "20", b"20", ["a", "b"]])
def test_non_numeric_inputs_are_rejected(value: Any) -> None:
    pytest.importorskip("numpy")
    water = get_fluid("water")

    with pytest.raises(TypeError, match="Expected a real number"):
        water.density(value)


def test_array_input_without_numpy_raises_helpful_error(monkeypatch) -> None:
    # Setting a sys.modules entry to None makes "import numpy" raise ImportError.
    monkeypatch.setitem(sys.modules, "numpy", None)
    pg = get_fluid("propylene_glycol", concentration=0.25)

    assert pg.density(20.0) == pytest.approx(1020.0, rel=0.01)
    with pytest.raises(TypeError, match=r"pip install 'SecondaryCoolantProps\[numpy\]'"):
        pg.density(cast(Any, [5.0, 20.0]))


def test_scalar_usage_does_not_import_numpy() -> None:
    code = (
        "import sys\n"
        "from scp import get_fluid\n"
        "for name in ('water', 'propylene_glycol'):\n"
        "    fluid = get_fluid(name)\n"
        "    fluid.density(20.0); fluid.viscosity(20.0); fluid.prandtl(20.0); fluid.freeze_point(0.0)\n"
        "assert 'numpy' not in sys.modules, 'numpy was imported'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603
