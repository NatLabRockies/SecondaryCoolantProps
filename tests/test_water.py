import pytest

from scp.water import Water


@pytest.fixture
def water() -> Water:
    return Water()


@pytest.mark.parametrize(
    ("temp_c", "expected"),
    [
        (1.0, 1.731e-03),
        (5.0, 1.518e-03),
        (10.0, 1.306e-03),
        (25.0, 8.9e-04),
        (50.0, 5.465e-04),
        (75.0, 3.774e-04),
        (90.0, 3.142e-04),
        (95.0, 2.971e-04),
        (99.0, 2.846e-04),
    ],
)
def test_viscosity(wrap, unwrap, water: Water, temp_c: float, expected: float) -> None:
    # Error tolerance: 1.0%
    assert unwrap(water.viscosity(wrap(temp_c))) == pytest.approx(expected, rel=0.01)


def test_viscosity_above_normal_boiling_range(wrap, unwrap, water: Water) -> None:
    water.t_max = 120

    assert unwrap(water.viscosity(wrap(110.0))) == pytest.approx(0.000255, rel=0.01)
    with pytest.warns(UserWarning, match="temperature"):
        assert unwrap(water.viscosity(wrap(130.0))) == pytest.approx(water.viscosity(120.0), rel=1e-6)


def test_property_units_are_defined_on_fluid_instances(water: Water) -> None:
    assert water.viscosity_units() == "Pa-s"
    assert water.specific_heat_units() == "J/kg-K"
    assert water.density_units() == "kg/m3"
    assert water.conductivity_units() == "W/m-K"
    assert water.prandtl_units() == "-"
    assert water.thermal_diffusivity_units() == "m2/s"
    assert water.freeze_point_units() == "C"


@pytest.mark.parametrize(
    ("temp_c", "expected"),
    [
        (1.0, 4.216e03),
        (5.0, 4.205e03),
        (10.0, 4.195e03),
        (25.0, 4.181e03),
        (50.0, 4.181e03),
        (75.0, 4.193e03),
        (90.0, 4.205e03),
        (95.0, 4.21e03),
        (99.0, 4.215e03),
    ],
)
def test_specific_heat(wrap, unwrap, water: Water, temp_c: float, expected: float) -> None:
    # Error tolerance: 1.0%
    assert unwrap(water.specific_heat(wrap(temp_c))) == pytest.approx(expected, rel=0.01)


@pytest.mark.parametrize(
    ("temp_c", "expected"),
    [
        (1.0, 9.999e02),
        (5.0, 1.0e03),
        (10.0, 9.997e02),
        (25.0, 9.97e02),
        (50.0, 9.88e02),
        (75.0, 9.748e02),
        (90.0, 9.653e02),
        (95.0, 9.619e02),
        (99.0, 9.591e02),
    ],
)
def test_density(wrap, unwrap, water: Water, temp_c: float, expected: float) -> None:
    # Error tolerance: 1.0%
    assert unwrap(water.density(wrap(temp_c))) == pytest.approx(expected, rel=0.01)


@pytest.mark.parametrize(
    ("temp_c", "expected"),
    [
        (1.0, 5.582e-01),
        (5.0, 5.678e-01),
        (10.0, 5.788e-01),
        (25.0, 6.065e-01),
        (50.0, 6.406e-01),
        (75.0, 6.636e-01),
        # PropsSI("L", "P", 101325, "T", 273.15 + 90, "WATER")
        (90.0, 6.728e-01),
        (95.0, 6.752e-01),
        (99.0, 6.768e-01),
    ],
)
def test_conductivity(wrap, unwrap, water: Water, temp_c: float, expected: float) -> None:
    # Error tolerance: 1.0%
    assert unwrap(water.conductivity(wrap(temp_c))) == pytest.approx(expected, rel=0.01)


def test_t_freeze(wrap, unwrap, water: Water):
    # Error tolerance: 1.0%
    assert water.freeze_point() == pytest.approx(0.0, rel=0.01)
    assert unwrap(water.freeze_point(wrap(0.3))) == pytest.approx(0.0, rel=0.01)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_out_of_range_temps(wrap, unwrap, water: Water):
    assert unwrap(water.density(wrap(-10))) == pytest.approx(water.density(water.t_min), abs=0.01)
    assert unwrap(water.density(wrap(110))) == pytest.approx(water.density(water.t_max), abs=0.01)
