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

Every property method also accepts arrays from any library that implements the
`Python array API standard <https://data-apis.org/array-api/latest/>`_, including
numpy >= 2, JAX and CuPy.  No extra dependency is needed: the calculation runs in the
array's own library, and the result is an array from that library with the same shape
and floating dtype as the input.  Scalars still return Python floats::

    import numpy as np
    from scp import get_fluid

    pg = get_fluid("propylene_glycol", concentration=0.25)

    temps = np.linspace(0.0, 35.0, 8)
    cp = pg.specific_heat(temps)            # ndarray, shape (8,)
    mu = pg.viscosity(temps.reshape(2, 4))  # ndarray, shape (2, 4)

    freeze = pg.freeze_point(np.array([0.2, 0.3, 0.4]))  # arrays of concentrations work too

Array inputs are evaluated in a single vectorized call, which is much faster than
looping over scalars or using ``numpy.vectorize``.

To get the density, specific heat, viscosity and conductivity at the same temperatures,
``properties`` returns all four in one call.  It checks the temperature once (one warning,
not four, when it is out of range), and the Melinder fluids form the temperature powers once
for all four polynomials.  Each value is exactly what the property's own method returns::

    props = pg.properties(temps)
    props.density, props.specific_heat, props.viscosity, props.conductivity

Notes:

* **Other libraries.**  Arrays from libraries that do not implement the standard,
  such as numpy < 2, are not supported.
* **Lists and tuples** are not accepted, since they do not say which array library to
  use.  Convert them first, for example with ``numpy.asarray(...)``.
* **dtype.**  Floating arrays keep their dtype, so ``float32`` inputs give ``float32``
  results.  Integer arrays are converted to the library's default floating dtype.
* **Out-of-range values** are clamped to the nearest limit, as with scalar inputs.
  For arrays a single ``UserWarning`` is issued per call, reporting how many values
  were clamped.  Inside ``jax.jit`` or ``jax.vmap`` the values cannot be inspected, so
  out-of-range values are clamped without a warning.
* **JAX transformations.**  The property methods work under ``jax.jit``, ``jax.vmap``
  and ``jax.grad``, so properties can be used inside compiled or differentiated models.
* **User-defined fluids.**  Callable properties receive the whole array, so they must be
  written with array operations (for example ``xp.exp`` rather than ``math.exp``, and no
  ``if`` statements on the temperature).  A callable that returns a single number for
  any input is broadcast to the input's shape.
