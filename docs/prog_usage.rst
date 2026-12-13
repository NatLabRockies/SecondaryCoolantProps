Preferred Programmatic Usage
============================

For programmatic usage, the preferred approach is the user-facing API exposed
from ``scp``.  Applications of using the CLI approach with ``scprop`` should be
limited to that use case.

An example usage::

    from scp import get_fluid

    class MyClass:
        def __init__(self):
            self.my_fluid = get_fluid("water")

        def do_something(self):
            # do some calculations
            # ...

            # get fluid properties
            temp = 20  # Celsius
            visc = self.my_fluid.viscosity(temp)
            dens = self.my_fluid.density(temp)

            # continue
            # ...

Other fluids can also be created through the same function.

Other examples::

    from scp import get_fluid

    ethyl_alcohol = get_fluid("ethyl_alcohol", concentration=0.3)
    ethylene_glycol = get_fluid("ethylene_glycol", concentration=0.3)
    methyl_alcohol = get_fluid("methyl_alcohol", concentration=0.3)
    propylene_glycol = get_fluid("propylene_glycol", concentration=0.3)

    water = get_fluid("water")
    density = water.density(25.0)

User-defined fluid properties can be supplied through the same API.  Constant
values are accepted, and temperature-dependent values can be callables that
accept temperature in Celsius::

    from scp import get_fluid

    custom_fluid = get_fluid(
        "user_defined",
        name="CustomFluid",
        viscosity=lambda temp: 0.003 - 1.0e-5 * temp,
        specific_heat=3200.0,
        density=lambda temp: 1000.0 - 0.5 * temp,
        conductivity=0.42,
        freeze_point=-12.0,
        t_min=-20.0,
        t_max=80.0,
    )

    viscosity = custom_fluid.viscosity(20.0)

Array inputs
------------

Every property method also accepts arrays that expose a
`Python Array API <https://data-apis.org/array-api/latest/>`_ namespace through
``__array_namespace__()``. The namespace must implement the ``clip`` operation
introduced in the 2023.12 standard. Tested backends include NumPy 2 and later, JAX,
and array-api-strict. Calculations run in the input's library and return arrays of the
same shape on the same device. Scalars return Python floats::

    import numpy as np
    from scp import get_fluid

    pg = get_fluid("propylene_glycol", concentration=0.25)

    temps = np.linspace(0.0, 35.0, 8)
    cp = pg.specific_heat(temps)            # ndarray, shape (8,)
    mu = pg.viscosity(temps.reshape(2, 4))  # ndarray, shape (2, 4)

    freeze = pg.freeze_point(np.array([0.2, 0.3, 0.4]))  # arrays of concentrations work too

Array inputs are evaluated in a single vectorized call, which is much faster than
looping over scalars or using ``numpy.vectorize``.

Notes:

* **Other libraries.**  NumPy 1.x and plain CuPy 14.2 arrays lack the namespace
  hook required for dispatch.
* **Lists and tuples** are not accepted, since they do not say which array library to
  use.  Convert them first, for example with ``numpy.asarray(...)``.
* **Masked NumPy arrays** raise ``TypeError`` as inputs or callback results. To
  represent missing temperatures as NaN, pass ``temps.astype(float).filled(numpy.nan)``.
* **NumPy matrices** require conversion to elementwise arrays with ``numpy.asarray(matrix)``.
* **dtype.**  Floating-point arrays must use at least 32 bits and keep their dtype.
  Convert ``float16`` or ``bfloat16`` arrays to ``float32`` before calling a property
  method. Integer arrays use the default floating dtype for their device. NumPy integer
  and real floating scalars, including ``numpy.float16``, are evaluated as Python floats.
  NumPy durations and timestamps raise ``TypeError``.
* **Out-of-range values** are clamped to the nearest limit, as with scalar inputs.
  For arrays a single ``UserWarning`` is issued per call, reporting how many values
  were clamped when the backend can supply the count. Lazy arrays and traced
  calculations such as ``jax.jit`` still clamp values when the count is unavailable.
* **JAX transformations.**  The property methods work under ``jax.jit``, ``jax.vmap``
  and ``jax.grad``, so properties can be used inside compiled or differentiated models.
  At a temperature or concentration limit, differentiation uses the slope of the
  property correlation. Outside the limits, the clamped input has zero derivative.
* **User-defined fluids.**  Callable properties receive the whole array, so they must be
  written with array operations (for example ``xp.exp`` rather than ``math.exp``, and no
  ``if`` statements on the temperature).  A callable that returns a single number for
  any input is broadcast to the input's shape. Array results must be broadcastable
  to that shape and are returned on the input's device with its floating dtype.
  A callback that returns ``None`` raises ``TypeError``. Return a floating NaN
  to represent a missing numeric result.
