import random

import pytest

from scp import Properties, get_fluid
from scp.base_fluid import BaseFluid

MELINDER_FLUIDS = ["ethyl_alcohol", "ethylene_glycol", "methyl_alcohol", "propylene_glycol"]


def _make_fluid(name: str) -> BaseFluid:
    if name == "water":
        return get_fluid("water")
    if name == "user_defined":
        return get_fluid(
            "user_defined",
            viscosity=lambda temp: 0.003 - 1.0e-5 * temp,
            specific_heat=3200.0,
            density=lambda temp: 1000.0 - 0.5 * temp,
            conductivity=0.42,
            t_min=-20.0,
            t_max=80.0,
        )
    return get_fluid(name, concentration=0.3)


@pytest.fixture(params=["water", *MELINDER_FLUIDS, "user_defined"])
def fluid(request) -> BaseFluid:
    return _make_fluid(request.param)


def test_properties_are_the_property_methods_exactly(fluid: BaseFluid) -> None:
    # Many temperatures, so that a change in the order of operations (and so in the last
    # bit of a result) would show up.
    rng = random.Random(0)
    for temp in [fluid.t_min, fluid.t_max, *(rng.uniform(fluid.t_min, min(fluid.t_max, 90.0)) for _ in range(500))]:
        result = fluid.properties(temp)

        assert isinstance(result, Properties)
        assert result == (fluid.density(temp), fluid.specific_heat(temp), fluid.viscosity(temp), fluid.conductivity(temp))
        assert result.density == fluid.density(temp)
        assert result.specific_heat == fluid.specific_heat(temp)
        assert result.viscosity == fluid.viscosity(temp)
        assert result.conductivity == fluid.conductivity(temp)


@pytest.mark.parametrize("name", ["water", *MELINDER_FLUIDS, "user_defined"])
def test_properties_warn_once_out_of_range(name: str) -> None:
    fluid = _make_fluid(name)

    with pytest.warns(UserWarning, match="temperature must be less than") as record:
        result = fluid.properties(fluid.t_max + 10.0)

    assert len(record) == 1
    assert result == fluid.properties(fluid.t_max)


def test_melinder_properties_require_base_values() -> None:
    pg = get_fluid("propylene_glycol", concentration=0.4)

    pg.x_base = None  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="x_base is not set"):
        pg.properties(20.0)

    pg.x_base = 30.0  # type: ignore[attr-defined]
    pg.t_base = None  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="t_base is not set"):
        pg.properties(20.0)
