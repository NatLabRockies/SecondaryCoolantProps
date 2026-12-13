import math
import subprocess
import sys
import types
import warnings
from typing import Any

import pytest

from scp import available_properties, get_fluid
from scp._numeric import _default_float_dtype, as_input, clip_array, namespace
from scp.base_fluid import BaseFluid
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
    """NumPy, used as the reference for comparing results."""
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


def _temperatures(xp: Any, fluid: BaseFluid) -> Any:
    # Out-of-range values at both ends are included; warnings are checked separately.
    lower, upper = fluid.t_min - 5.0, min(fluid.t_max, 90.0) + 5.0
    values = [lower + (upper - lower) * i / 11 for i in range(12)]
    return xp.reshape(xp.asarray(values), (3, 4))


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

    result = pg.density(xp.asarray([5, 20, 40], dtype=xp.int16))

    assert result.dtype == xp.asarray(1.0).dtype


def test_integer_arrays_use_their_device_default() -> None:
    xp = pytest.importorskip("array_api_strict")
    info = xp.__array_namespace_info__()
    water = get_fluid("water")
    for device in info.devices():
        temps = xp.asarray([-10, 20, 110], dtype=xp.int32, device=device)
        with pytest.warns(UserWarning, match="2 of 3 temperature values outside"):
            result = water.density(temps)
        assert result.device == device
        assert result.dtype == info.default_dtypes(device=device)["real floating"]
        for index, temp in enumerate((0, 20, 100)):
            assert float(result[index]) == pytest.approx(water.density(temp))


@pytest.mark.parametrize(
    ("module", "dtype"),
    [("numpy", "float16"), ("jax.numpy", "float16"), ("jax.numpy", "bfloat16")],
)
def test_low_precision_arrays_are_rejected(module: str, dtype: str, fluid: BaseFluid) -> None:
    xp = pytest.importorskip(module)
    values = xp.asarray([0.25], dtype=getattr(xp, dtype))
    for prop in available_properties():
        with pytest.raises(TypeError, match=rf"at least 32 bits.*{dtype}.*float32"):
            getattr(fluid, prop)(values)


def test_numpy_half_precision_scalar_uses_python_float(np: Any) -> None:
    pg = get_fluid("propylene_glycol", concentration=0.25)
    density = pg.density(np.float16(20.0))
    freeze_point = pg.freeze_point(np.float16(0.25))
    assert type(density) is float
    assert type(freeze_point) is float
    assert density == pg.density(20.0)
    assert freeze_point == pg.freeze_point(0.25)


@pytest.mark.parametrize("name", MELINDER_FLUIDS)
def test_freeze_point_accepts_concentration_arrays(xp: Any, np: Any, name: str) -> None:
    fluid = _make_fluid(name)
    concentrations = [0.1, 0.2, 0.3, 0.4]

    result = fluid.freeze_point(xp.asarray(concentrations))

    np.testing.assert_allclose(_to_numpy(np, result), [fluid.freeze_point(x) for x in concentrations], rtol=1e-6)


def test_zero_dimensional_and_empty_arrays(xp: Any, np: Any) -> None:
    pg = get_fluid("propylene_glycol", concentration=0.25)

    with pytest.warns(UserWarning, match="1 of 1 temperature values outside"):
        zero_dim = pg.viscosity(xp.asarray(-80.0))
    empty = pg.density(xp.zeros((0,)))

    assert tuple(zero_dim.shape) == ()
    assert float(_to_numpy(np, zero_dim)) == pytest.approx(pg.viscosity(pg.t_min))
    assert tuple(empty.shape) == (0,)


def test_zero_dimensional_numpy_properties_keep_array_type_and_dtype(fluid: BaseFluid, np: Any) -> None:
    for prop in available_properties():
        func = getattr(fluid, prop)
        values = [0.25, 1.0] if prop == "freeze_point" else [20.0, 110.0]
        for value in values:
            arg = np.asarray(value, dtype=np.float32)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                result = func(arg)
                expected = func(value)
            assert isinstance(result, np.ndarray)
            assert result.shape == ()
            assert result.dtype == arg.dtype
            assert result.item() == pytest.approx(expected, rel=1e-5)


def test_nan_passes_through(xp: Any, np: Any) -> None:
    pg = get_fluid("propylene_glycol", concentration=0.25)

    result = _to_numpy(np, pg.specific_heat(xp.asarray([math.nan, 20.0])))

    assert math.isnan(result[0])
    assert result[1] == pytest.approx(pg.specific_heat(20.0))


def test_water_viscosity_branches_are_selected_elementwise(xp: Any, np: Any) -> None:
    water = get_fluid("water")
    water.t_max = 120.0
    temps = [5.0, 19.0, 19.5, 19.999, 20.0, 20.001, 60.0, 99.999, 100.0, 100.001, 110.0]

    result = water.viscosity(xp.asarray(temps))

    np.testing.assert_allclose(_to_numpy(np, result), [water.viscosity(t) for t in temps], rtol=1e-6)


def test_out_of_range_array_warns_once_with_count(xp: Any, np: Any) -> None:
    water = get_fluid("water")
    temps = xp.asarray([-10.0, 20.0, 50.0, 150.0, 200.0])

    with pytest.warns(UserWarning, match=r"3 of 5 temperature values outside \[0\.0, 100\.0\]") as record:
        result = _to_numpy(np, water.density(temps))

    assert len(record) == 1
    expected = [water.density(0.0), water.density(100.0), water.density(100.0)]
    np.testing.assert_allclose(result[[0, 3, 4]], expected, rtol=1e-6)


def test_in_range_array_does_not_warn(xp: Any) -> None:
    water = get_fluid("water")
    temps = xp.asarray([float(t) for t in range(0, 101, 5)])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        water.prandtl(temps)


def test_clamp_count_spans_multiple_integer_reductions(xp: Any, monkeypatch) -> None:
    # Check exact integer accumulation and chunking without a multi-gigabyte input.
    limit = 3
    monkeypatch.setattr("scp._numeric._MAX_COUNT_PER_SUM", limit)
    backend_sum = xp.sum

    def bounded_sum(chunk, *, dtype):
        assert chunk.size <= limit
        assert chunk.dtype == dtype == xp.int32
        return backend_sum(chunk, dtype=dtype)

    monkeypatch.setattr(xp, "sum", bounded_sum)
    temps = xp.asarray([[-1.0, 101.0, 20.0, -2.0], [102.0, 100.0, 103.0, -3.0]])
    _, count = clip_array(temps, 0.0, 100.0)
    assert count == 6


def test_derived_property_clamps_once_at_fractional_limit(np: Any) -> None:
    pg = get_fluid("propylene_glycol", concentration=0.25)
    with pytest.warns(UserWarning, match="1 of 1 temperature values outside") as record:
        result = pg.prandtl(np.asarray([-80], dtype=np.float32))
    assert len(record) == 1
    np.testing.assert_allclose(result, [pg.prandtl(pg.t_min)], rtol=1e-5)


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
        fluid.viscosity(xp.asarray([10.0, 30.0]))


@pytest.mark.parametrize("value", [None, "20", b"20", [5.0, 20.0], (5.0, 20.0), object()])
def test_non_arrays_are_rejected_with_guidance(value: Any) -> None:
    water = get_fluid("water")

    with pytest.raises(TypeError, match=r"array API standard.*numpy\.asarray"):
        water.density(value)


def test_bool_arrays_are_rejected(np: Any) -> None:
    with pytest.raises(TypeError, match="array of real numbers"):
        get_fluid("water").density(np.asarray([True, False]))


def test_masked_inputs_are_rejected_before_calculation(np: Any, fluid: BaseFluid) -> None:
    masked = np.ma.array([10, 120], dtype=np.float32, mask=[True, False])
    for prop in available_properties():
        with pytest.raises(TypeError, match="Masked NumPy arrays"):
            getattr(fluid, prop)(masked)


def test_numpy_matrix_requires_explicit_array_conversion(np: Any) -> None:
    water = get_fluid("water")
    for temps in ([[10, 20], [30, 40]], [[10, 20]]):
        matrix = np.asarray(temps, dtype=np.float32).view(np.matrix)
        with pytest.raises(TypeError, match=r"NumPy matrices.*numpy.asarray"):
            water.density(matrix)
        result = water.density(np.asarray(matrix))
        np.testing.assert_allclose(result.ravel(), [water.density(t) for row in temps for t in row], rtol=1e-6)


def test_numpy_floating_byte_order_is_preserved(np: Any) -> None:
    water = get_fluid("water")
    dtype = np.dtype("float32").newbyteorder("S")
    for prop in (water.viscosity, water.density):
        result = prop(np.asarray([20, 30], dtype=dtype))
        assert result.dtype == dtype
        np.testing.assert_allclose(result, [prop(20.0), prop(30.0)], rtol=1e-6)
        with pytest.warns(UserWarning, match="1 of 2 temperature values outside"):
            result = prop(np.asarray([20, 110], dtype=dtype))
        assert result.dtype == dtype
        np.testing.assert_allclose(result, [prop(20.0), prop(100.0)], rtol=1e-6)


def test_numpy_longdouble_property_values_keep_precision(np: Any) -> None:
    value = np.nextafter(np.longdouble(20), np.longdouble(21))
    temps = np.full(2, value)
    fluid = UserDefinedFluid(UserDefinedProperties(np.mean, 1, value, 1, freeze_point=value))
    for prop in (fluid.viscosity, fluid.density, fluid.freeze_point):
        result = prop(temps)
        assert result.dtype == temps.dtype
        np.testing.assert_array_equal(result, temps)


def test_numpy_scalar_callback_on_other_backends(np: Any, xp: Any) -> None:
    values = xp.asarray([20.0, 25.0])
    fluid = UserDefinedFluid(UserDefinedProperties(lambda _: np.int32(3), 1, np.float32(0.5), 1))
    for method, expected in ((fluid.viscosity, 3.0), (fluid.density, 0.5)):
        result = method(values)
        assert result.dtype == values.dtype
        assert bool(xp.all(result == expected))


def test_none_in_numpy_callback_result_is_rejected(np: Any) -> None:
    fluid = UserDefinedFluid(UserDefinedProperties(lambda _: np.asarray([1.0, None], dtype=object), 1, 1, 1))
    with pytest.raises(TypeError, match="numeric property value, got None"):
        fluid.viscosity(np.asarray([20.0, 25.0]))


@pytest.mark.parametrize("unit", ["ns", "D"])
def test_numpy_duration_is_rejected(np: Any, unit: str) -> None:
    water = get_fluid("water")
    duration = np.timedelta64(20, unit)
    for value in (duration, np.asarray([duration])):
        with pytest.raises(TypeError, match="real number"):
            water.density(value)


def test_masked_callback_results_are_rejected(np: Any, xp: Any) -> None:
    for masked in (
        np.ma.masked,
        [np.ma.masked],
        np.ma.array([5.0], mask=True),
        np.ma.array([5.0, 9.0], mask=[True, False]),
    ):

        def callback(_value, result=masked):
            return result

        fluid = UserDefinedFluid(UserDefinedProperties(callback, 1.0, 1.0, 1.0, freeze_point=callback))
        for value in (xp.asarray([0.25, 0.3]), 0.25):
            for method in (fluid.prandtl, fluid.freeze_point):
                with pytest.raises(TypeError, match="Masked NumPy arrays"):
                    method(value)
        with pytest.raises(TypeError, match="Masked NumPy arrays"):
            fluid.freeze_point()


def test_mask_attribute_with_an_unnamed_namespace(np: Any) -> None:
    xp = types.SimpleNamespace(isdtype=np.isdtype, finfo=np.finfo)
    array = types.SimpleNamespace(__array_namespace__=lambda: xp, dtype=np.dtype("float32"), mask=None)
    assert as_input(array) is array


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


def test_user_defined_callable_result_is_broadcast(xp: Any) -> None:
    # A callable may return a lower-dimensional array, e.g. a reduction over its input.
    fluid = UserDefinedFluid(
        UserDefinedProperties(
            viscosity=lambda t: xp.mean(t) * 0.0 + 0.002,
            specific_heat=3200.0,
            density=1000.0,
            conductivity=0.42,
        ),
    )
    temps = xp.reshape(xp.asarray([10.0, 20.0, 30.0, 40.0]), (2, 2))

    result = fluid.viscosity(temps)

    assert tuple(result.shape) == (2, 2)
    assert bool(xp.all(result == 0.002))


@pytest.mark.parametrize("return_type", ["list", "int32", "float32", "float64"])
def test_callable_result_on_input_device(return_type: str) -> None:
    xp = pytest.importorskip("array_api_strict")
    output = [1, 2] if return_type == "list" else xp.asarray([1, 2], dtype=getattr(xp, return_type))
    fluid = get_fluid("user_defined", viscosity=lambda _: output, specific_heat=2, conductivity=1, density=1)
    for device in xp.__array_namespace_info__().devices():
        temps = xp.asarray([20, 25], dtype=xp.float32, device=device)
        result = fluid.prandtl(temps)
        assert result.device == device
        assert result.dtype == temps.dtype
        assert bool(xp.all(result == xp.asarray([2, 4], dtype=temps.dtype, device=device)))


def test_default_float_dtype_without_namespace_info() -> None:
    xp = pytest.importorskip("array_api_strict")
    legacy_namespace = types.SimpleNamespace(asarray=xp.asarray)
    info = xp.__array_namespace_info__()
    for device in info.devices():
        assert _default_float_dtype(legacy_namespace, device) == info.default_dtypes(device=device)["real floating"]


def test_symbolic_clamping_and_callback_broadcast(np: Any) -> None:
    runtime = pytest.importorskip("onnxruntime")
    xp = pytest.importorskip("ndonnx")
    reference = pytest.importorskip("onnx.reference")
    temps = xp.argument(shape=("N",), dtype=xp.float32)
    prop = xp.argument(shape=("P",), dtype=xp.float32)
    water = get_fluid("water")
    fluid = UserDefinedFluid(UserDefinedProperties(lambda _: prop, 1, 1, 1, freeze_point=xp.mean))
    outputs = {"density": water.density(temps), "mean": fluid.freeze_point(temps), "viscosity": fluid.viscosity(temps)}
    model = xp.build({"temps": temps, "prop": prop}, outputs)
    session = runtime.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])

    for values in ([20.0], [-10.0, 20.0, 120.0]):
        batch = np.asarray(values, dtype=np.float32)
        density, means, first = session.run(list(outputs), {"temps": batch, "prop": batch[:1]})
        expected = [water.density(min(max(t, 0.0), 100.0)) for t in values]
        np.testing.assert_allclose(density, expected, rtol=1e-6)
        np.testing.assert_array_equal(means, np.full_like(batch, np.mean(batch)))
        np.testing.assert_array_equal(first, np.full_like(batch, batch[0]))
    pair = np.asarray([1, 2], dtype=np.float32)
    (result,) = session.run(["viscosity"], {"temps": pair, "prop": pair})
    np.testing.assert_array_equal(result, pair)
    with pytest.raises(ValueError, match="dimension"):
        reference.ReferenceEvaluator(model).run(["viscosity"], {"temps": pair[:1], "prop": pair})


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
    integer_result = jax.jit(water.density)(jnp.asarray([20], dtype=jnp.int32))
    assert integer_result.dtype == jnp.asarray(1.0).dtype

    # grad gives the analytical derivative of the correlation.
    slope = jax.grad(pg.density)(jnp.asarray(20.0))
    finite_difference = (pg.density(20.01) - pg.density(19.99)) / 0.02
    assert float(slope) == pytest.approx(finite_difference, rel=1e-4)


def test_jax_sharded_callback_broadcast(np: Any) -> None:
    jax = pytest.importorskip("jax")
    devices = jax.devices("cpu")
    if len(devices) < 2:
        pytest.skip("Requires two CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=2)")
    mesh = jax.sharding.Mesh(np.asarray(devices[:2]), ("row",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("row", None))
    temps = jax.device_put(np.arange(8, dtype=np.float32).reshape(4, 2), sharding)
    for callback, row in (
        (jax.numpy.mean, [3.5, 3.5]),
        (lambda t: jax.numpy.mean(t, axis=0), [3.0, 4.0]),
        (lambda _: [1.0, 2.0], [1.0, 2.0]),
    ):
        fluid = get_fluid("user_defined", viscosity=callback, specific_heat=1, density=1, conductivity=1)
        for method in (fluid.viscosity, jax.jit(fluid.viscosity)):
            result = method(temps)
            assert result.sharding.is_equivalent_to(sharding, temps.ndim)
            np.testing.assert_array_equal(result, np.broadcast_to(row, temps.shape))


def test_jax_jit_constant_properties_stay_on_input_device(np: Any) -> None:
    jax = pytest.importorskip("jax")
    devices = jax.devices("cpu")
    if len(devices) < 2:
        pytest.skip("Requires two CPU devices")
    temps = jax.device_put(np.asarray([np.nan, 20], dtype=np.float32), devices[1])
    fluid = UserDefinedFluid(UserDefinedProperties(2.0, lambda _: 3.0, lambda _: [4.0, 5.0], 1))
    for method, expected in (
        (get_fluid("water").freeze_point, [0, 0]),
        (fluid.viscosity, [2, 2]),
        (fluid.specific_heat, [3, 3]),
        (fluid.density, [4, 5]),
    ):
        result = jax.jit(method)(temps)
        assert result.device == temps.device
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("prop", ["density", "thermal_diffusivity"])
def test_jax_clamp_boundary_gradients(np: Any, prop: str) -> None:
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    evaluate = getattr(get_fluid("water"), prop)
    grad = jax.grad(lambda temps: jnp.sum(evaluate(temps)))
    compiled_grad = jax.jit(grad)
    step = 1e-4
    expected = [(evaluate(step) - evaluate(0.0)) / step, (evaluate(100.0) - evaluate(100.0 - step)) / step]

    for neighbor in (20.0, -1.0):
        temps = jnp.asarray([0.0, 100.0, neighbor])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            eager = grad(temps)
        compiled = compiled_grad(temps)
        np.testing.assert_allclose(eager[:2], expected, rtol=1e-4)
        np.testing.assert_allclose(compiled, eager, rtol=1e-4)
        if neighbor < 0:
            assert float(eager[2]) == 0.0


@pytest.mark.parametrize("reduction", ["any", "sum"])
@pytest.mark.parametrize("error", [TypeError, ValueError])
def test_uninspectable_values_are_clamped_without_warning(monkeypatch, np: Any, reduction: str, error) -> None:
    class AbstractValue:
        def __bool__(self) -> bool:
            msg = "abstract value"
            raise error(msg)

        def __int__(self) -> int:
            msg = "abstract value"
            raise error(msg)

    water = get_fluid("water")
    with warnings.catch_warnings(), monkeypatch.context() as patch:
        patch.setattr(np, reduction, lambda _, **_kwargs: AbstractValue())
        warnings.simplefilter("error")
        result = water.density(np.asarray([-10.0, 150.0]))

    np.testing.assert_allclose(result, [water.density(0.0), water.density(100.0)])
