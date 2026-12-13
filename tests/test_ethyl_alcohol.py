import pytest

from scp.ethyl_alcohol import EthylAlcohol


@pytest.fixture
def ea(request) -> EthylAlcohol:
    return EthylAlcohol(request.param)


@pytest.mark.parametrize(
    ("ea", "temp_c", "viscosity", "density", "specific_heat", "conductivity"),
    [
        # EthylAlcohol = 0.0
        (0.0, 5, 1.5015e-03, 1.0001e03, 4.2052e03, 5.709e-01),
        (0.0, 20, 1.0005e-03, 9.9818e02, 4.1683e03, 5.9802e-01),
        (0.0, 40, 6.5457e-04, 9.9244e02, 4.2005e03, 6.3014e-01),
        # EthylAlcohol = 0.2
        (0.2, 5, 4.0621e-03, 9.7442e02, 4.3595e03, 4.5243e-01),
        (0.2, 20, 2.1648e-03, 9.6892e02, 4.3287e03, 4.6631e-01),
        (0.2, 40, 1.164e-03, 9.5881e02, 4.32e03, 4.844e-01),
        # EthylAlcohol = 0.4
        (0.4, 5, 5.5016e-03, 9.4601e02, 3.9315e03, 3.5458e-01),
        (0.4, 20, 2.8758e-03, 9.3532e02, 4.0293e03, 3.612e-01),
        (0.4, 40, 1.4573e-03, 9.2026e02, 4.1199e03, 3.6934e-01),
    ],
    indirect=("ea",),
)
def test_properties(
    wrap,
    unwrap,
    ea: EthylAlcohol,
    temp_c: float,
    viscosity: float,
    density: float,
    specific_heat: float,
    conductivity: float,
) -> None:
    # Error tolerance: 0.1%
    assert unwrap(ea.viscosity(wrap(temp_c))) == pytest.approx(viscosity, rel=0.001)
    assert unwrap(ea.density(wrap(temp_c))) == pytest.approx(density, rel=0.001)
    assert unwrap(ea.specific_heat(wrap(temp_c))) == pytest.approx(specific_heat, rel=0.001)
    assert unwrap(ea.conductivity(wrap(temp_c))) == pytest.approx(conductivity, rel=0.001)


@pytest.mark.parametrize(
    ("ea", "freeze_point"),
    [
        (0.1, -4.379),
        (0.2, -11.119),
        (0.3, -20.14),
        (0.4, -29.533),
        (0.5, -37.611),
        (0.6, -44.91),
    ],
)
def test_freeze_point(wrap, unwrap, ea: float, freeze_point: float) -> None:
    # Error tolerance: 0.01C
    assert unwrap(EthylAlcohol(ea).freeze_point(wrap(ea))) == pytest.approx(freeze_point, abs=0.01)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_out_of_range_temps(wrap, unwrap) -> None:
    ea = EthylAlcohol(0.4)
    assert unwrap(ea.density(wrap(-50))) == pytest.approx(ea.density(ea.t_min), abs=0.01)
    assert unwrap(ea.density(wrap(150))) == pytest.approx(ea.density(ea.t_max), abs=0.01)


def test_integer_concentration_is_accepted() -> None:
    # An int concentration should behave the same as the equivalent float.
    # The constructor guard used to test isinstance(x, float) only, so an int
    # skipped the concentration setup and crashed on the missing x_min.
    f_int = EthylAlcohol(0)
    f_float = EthylAlcohol(0.0)
    assert f_int.x_pct == f_float.x_pct
    assert f_int.freeze_point(0) == f_float.freeze_point(0.0)


def test_boolean_concentration_is_rejected() -> None:
    with pytest.raises(TypeError, match="concentration arguments must be ints or floats"):
        EthylAlcohol(False)
