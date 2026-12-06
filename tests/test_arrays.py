import math
import subprocess
import sys
import types
import warnings
from typing import Any

import pytest

from scp import available_properties, get_fluid
from scp._numeric import namespace
from scp.base_fluid import BaseFluid
from scp.propylene_glycol import PropyleneGlycol
from scp.user_defined import UserDefinedFluid, UserDefinedProperties

from .conftest import ARRAY_BACKENDS

TEMPERATURE_PROPERTIES = [prop for prop in available_properties() if prop != "freeze_point"]
MELINDER_FLUIDS = ["ethyl_alcohol", "ethylene_glycol", "methyl_alcohol", "propylene_glycol"]


@pytest.fixture(params=ARRAY_BACKENDS)
def xp(request) -> Any:
    """The array library under test."""
    return pytest.importorskip(request.param)


@pytest.fixture
def np() -> Any:
    """numpy, used as the reference for comparing results."""
    return pytest.importorskip("numpy")


def _to_numpy(np: Any, array: Any) -> Any:
    # numpy returns numpy scalars rather than 0-d arrays, and those don't support dlpack.
    return np.from_dlpack(array) if hasattr(array, "__dlpack__") else np.asarray(array)


def _make_fluid(name: str) -> BaseFluid:
    if name == "user_defined":
        return UserDefinedFluid(
            UserDefinedProperties(
                viscosity=lambda t: 0.003 - 1.0e-5 * t,
                specific_heat=lambda _t: 3200.0,  # returns a single number for any input
                density=1000.0,
                conductivity=lambda t: 0.3 + 1.0e-3 * t,
            ),
            t_min=-20.0,
            t_max=80.0,
        )
    if name == "water":
        return get_fluid("water")
    return get_fluid(name, concentration=0.3)


@pytest.fixture(params=["water", *MELINDER_FLUIDS, "user_defined"])
def fluid(request) -> BaseFluid:
    return _make_fluid(request.param)


def _temperatures(xp: Any, fluid: BaseFluid, dtype: Any = None) -> Any:
    # Out-of-range values at both ends are included; warnings are checked separately.
    lower, upper = fluid.t_min - 5.0, min(fluid.t_max, 90.0) + 5.0
    values = [lower + (upper - lower) * i / 11 for i in range(12)]
    return xp.reshape(xp.asarray(values, dtype=dtype or xp.float64), (3, 4))


@pytest.mark.parametrize("prop", TEMPERATURE_PROPERTIES)
def test_array_matches_scalar(xp: Any, np: Any, fluid: BaseFluid, prop: str) -> None:
    temps = _temperatures(xp, fluid)
    func = getattr(fluid, prop)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = func(temps)
        expected = [func(float(t)) for t in _to_numpy(np, temps).ravel()]

    assert namespace(result) is namespace(temps)
    assert tuple(result.shape) == tuple(temps.shape)
    assert result.dtype == temps.dtype
    np.testing.assert_allclose(_to_numpy(np, result).ravel(), expected, rtol=1e-6)


def test_float32_dtype_is_preserved(xp: Any, np: Any) -> None:
    pg = get_fluid("propylene_glycol", concentration=0.25)
    temps = xp.asarray([5.0, 20.0, 40.0], dtype=xp.float32)

    result = pg.viscosity(temps)

    assert result.dtype == xp.float32
    np.testing.assert_allclose(_to_numpy(np, result), [pg.viscosity(t) for t in (5.0, 20.0, 40.0)], rtol=1e-5)


def test_integer_arrays_are_converted_to_floating(xp: Any) -> None:
    pg = get_fluid("propylene_glycol", concentration=0.25)

    result = pg.density(xp.asarray([5, 20, 40]))

    assert xp.isdtype(result.dtype, "real floating")


@pytest.mark.parametrize("name", MELINDER_FLUIDS)
def test_freeze_point_accepts_concentration_arrays(xp: Any, np: Any, name: str) -> None:
    fluid = _make_fluid(name)
    concentrations = [0.1, 0.2, 0.3, 0.4]

    result = fluid.freeze_point(xp.asarray(concentrations, dtype=xp.float64))

    np.testing.assert_allclose(_to_numpy(np, result), [fluid.freeze_point(x) for x in concentrations], rtol=1e-6)


def test_zero_dimensional_and_empty_arrays(xp: Any, np: Any) -> None:
    pg = get_fluid("propylene_glycol", concentration=0.25)

    zero_dim = pg.viscosity(xp.asarray(20.0, dtype=xp.float64))
    empty = pg.density(xp.zeros((0,), dtype=xp.float64))

    assert tuple(zero_dim.shape) == ()
    assert float(_to_numpy(np, zero_dim)) == pytest.approx(pg.viscosity(20.0))
    assert tuple(empty.shape) == (0,)


def test_nan_passes_through(xp: Any, np: Any) -> None:
    pg = get_fluid("propylene_glycol", concentration=0.25)

    result = _to_numpy(np, pg.specific_heat(xp.asarray([math.nan, 20.0], dtype=xp.float64)))

    assert math.isnan(result[0])
    assert result[1] == pytest.approx(pg.specific_heat(20.0))


def test_water_viscosity_branches_are_selected_elementwise(xp: Any, np: Any) -> None:
    water = get_fluid("water")
    water.t_max = 120.0
    temps = [5.0, 19.0, 19.5, 19.999, 20.0, 20.001, 60.0, 99.999, 100.0, 100.001, 110.0]

    result = water.viscosity(xp.asarray(temps, dtype=xp.float64))

    np.testing.assert_allclose(_to_numpy(np, result), [water.viscosity(t) for t in temps], rtol=1e-6)


def test_out_of_range_array_warns_once_with_count(xp: Any, np: Any) -> None:
    water = get_fluid("water")
    temps = xp.asarray([-10.0, 20.0, 50.0, 150.0, 200.0], dtype=xp.float64)

    with pytest.warns(UserWarning, match=r"3 of 5 temperature values outside \[0\.0, 100\.0\]") as record:
        result = _to_numpy(np, water.density(temps))

    assert len(record) == 1
    expected = [water.density(0.0), water.density(100.0), water.density(100.0)]
    np.testing.assert_allclose(result[[0, 3, 4]], expected, rtol=1e-6)


def test_in_range_array_does_not_warn(xp: Any) -> None:
    water = get_fluid("water")
    temps = xp.asarray([float(t) for t in range(0, 101, 5)], dtype=xp.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        water.prandtl(temps)


@pytest.mark.parametrize("prop", ["prandtl", "thermal_diffusivity"])
def test_derived_properties_warn_once(prop: str) -> None:
    water = get_fluid("water")

    with pytest.warns(UserWarning, match="temperature must be greater") as record:
        getattr(water, prop)(-10.0)

    assert len(record) == 1


def test_user_defined_callable_that_is_not_array_aware_raises(xp: Any) -> None:
    def scalar_only(temp: float) -> float:
        return math.exp(-temp / 100.0) if temp < 20 else 0.8

    fluid = UserDefinedFluid(
        UserDefinedProperties(viscosity=scalar_only, specific_heat=3200.0, density=1000.0, conductivity=0.42),
    )

    assert fluid.viscosity(10.0) == pytest.approx(math.exp(-0.1))
    with pytest.raises(TypeError, match=r"must accept arrays.*'scalar_only'"):
        fluid.viscosity(xp.asarray([10.0, 30.0], dtype=xp.float64))


@pytest.mark.parametrize("value", [None, "20", b"20", [5.0, 20.0], (5.0, 20.0), object()])
def test_non_arrays_are_rejected_with_guidance(value: Any) -> None:
    water = get_fluid("water")

    with pytest.raises(TypeError, match=r"array API standard.*numpy\.asarray"):
        water.density(value)


def test_bool_arrays_are_rejected(np: Any) -> None:
    with pytest.raises(TypeError, match="array of real numbers"):
        get_fluid("water").density(np.asarray([True, False]))


def test_scalar_usage_does_not_import_any_array_library() -> None:
    code = (
        "import sys\n"
        "from scp import get_fluid\n"
        "for name in ('water', 'propylene_glycol'):\n"
        "    fluid = get_fluid(name)\n"
        "    fluid.density(20.0); fluid.viscosity(20.0); fluid.prandtl(20.0); fluid.freeze_point(0.0)\n"
        "imported = {'numpy', 'array_api_strict', 'jax'} & set(sys.modules)\n"
        "assert not imported, imported\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603


def test_user_defined_callable_result_is_broadcast(xp: Any, np: Any) -> None:
    # A callable may return a lower-dimensional array, e.g. a reduction over its input.
    fluid = UserDefinedFluid(
        UserDefinedProperties(
            viscosity=lambda t: xp.mean(t) * 0.0 + 0.002,
            specific_heat=3200.0,
            density=1000.0,
            conductivity=0.42,
        ),
    )
    temps = xp.reshape(xp.asarray([10.0, 20.0, 30.0, 40.0], dtype=xp.float64), (2, 2))

    result = fluid.viscosity(temps)

    assert tuple(result.shape) == (2, 2)
    np.testing.assert_allclose(_to_numpy(np, result), np.full((2, 2), 0.002))


def test_default_float_dtype_without_namespace_info(np: Any) -> None:
    from scp._numeric import _default_float_dtype  # noqa: PLC0415

    legacy_namespace: Any = types.SimpleNamespace(float64=np.float64)

    assert _default_float_dtype(legacy_namespace) is np.float64
    assert _default_float_dtype(np) == np.float64


def test_jax_transformations(np: Any) -> None:
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    pg = get_fluid("propylene_glycol", concentration=0.25)
    water = get_fluid("water")
    temps = jnp.linspace(0.0, 35.0, 8)
    expected = [pg.viscosity(float(t)) for t in np.asarray(temps)]

    # jit and vmap: values are abstract, so out-of-range values are clamped without a warning.
    np.testing.assert_allclose(jax.jit(pg.viscosity)(temps), expected, rtol=1e-5)
    np.testing.assert_allclose(jax.vmap(pg.viscosity)(temps), expected, rtol=1e-5)
    np.testing.assert_allclose(jax.jit(water.viscosity)(temps), [water.viscosity(float(t)) for t in temps], rtol=1e-5)
    clamped = jax.jit(water.density)(jnp.asarray([-10.0, 150.0]))
    np.testing.assert_allclose(clamped, [water.density(0.0), water.density(100.0)], rtol=1e-6)

    # grad gives the analytical derivative of the correlation.
    slope = jax.grad(pg.density)(jnp.asarray(20.0))
    finite_difference = (pg.density(20.01) - pg.density(19.99)) / 0.02
    assert float(slope) == pytest.approx(finite_difference, rel=1e-4)


def test_uninspectable_values_are_clamped_without_warning(monkeypatch, np: Any) -> None:
    # Simulates jax.jit, where a reduction is an abstract value that cannot become a Python int.
    import scp._numeric  # noqa: PLC0415

    class AbstractValue:
        def __int__(self) -> int:
            msg = "abstract value"
            raise TypeError(msg)

    class AbstractNamespace:
        def __getattr__(self, name: str) -> Any:
            return getattr(np, name)

        @staticmethod
        def sum(_values: Any) -> AbstractValue:
            return AbstractValue()

    monkeypatch.setattr(scp._numeric, "namespace", lambda _value: AbstractNamespace())
    water = get_fluid("water")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = water.density(np.asarray([-10.0, 150.0]))

    np.testing.assert_allclose(result, [water.density(0.0), water.density(100.0)])


def test_properties_are_the_property_methods_exactly(backend: str, wrap, np: Any, fluid: BaseFluid) -> None:
    # properties() shares work between the four polynomials; each value must still be
    # bit for bit what the property's own method returns, for scalars and arrays.
    for temp in (fluid.t_min, 5.0, 12.3456789, 20.0, min(fluid.t_max, 90.0)):
        value = wrap(temp)
        result = fluid.properties(value)
        expected = (fluid.density(value), fluid.specific_heat(value), fluid.viscosity(value), fluid.conductivity(value))
        assert result._fields == ("density", "specific_heat", "viscosity", "conductivity")
        for got, want in zip(result, expected, strict=True):
            if backend == "scalar":
                assert type(got) is float
                assert got == want
            else:
                assert namespace(got) is namespace(value)
                assert np.array_equal(_to_numpy(np, got), _to_numpy(np, want))


@pytest.mark.parametrize("name", ["water", *MELINDER_FLUIDS])
def test_properties_warn_once_out_of_range(name: str) -> None:
    fluid = _make_fluid(name)

    with pytest.warns(UserWarning, match="temperature must be less than") as record:
        result = fluid.properties(fluid.t_max + 10.0)

    assert len(record) == 1
    assert result.density == fluid.density(fluid.t_max)


def test_melinder_terms_follow_the_base_values() -> None:
    # The concentration factors are kept between calls; a changed base must not reuse them.
    pg = PropyleneGlycol(0.3)
    before = pg.density(20.0)

    assert pg.x_base is not None
    pg.x_base += 1.0

    assert pg.density(20.0) != before
    pg.x_base -= 1.0
    assert pg.density(20.0) == before
