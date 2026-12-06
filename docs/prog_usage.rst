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

With the optional ``numpy`` extra installed (``pip install "SecondaryCoolantProps[numpy]"``),
every property method also accepts arrays.  Scalars still return Python floats; numpy
arrays, lists, and tuples return a float ``numpy.ndarray`` with the same shape as the
input::

    import numpy as np
    from scp import get_fluid

    pg = get_fluid("propylene_glycol", concentration=0.25)

    temps = np.linspace(0.0, 35.0, 8)
    cp = pg.specific_heat(temps)       # ndarray, shape (8,)
    mu = pg.viscosity(temps.reshape(2, 4))  # ndarray, shape (2, 4)

    freeze = pg.freeze_point(np.array([0.2, 0.3, 0.4]))  # arrays of concentrations work too

Array inputs are evaluated in a single vectorized call, which is much faster than
looping over scalars or using ``numpy.vectorize``.

Values outside the fluid's valid range are clamped to the nearest limit, as with
scalar inputs.  For arrays a single ``UserWarning`` is issued per call, reporting
how many values were clamped, rather than one warning per element.

For user-defined fluids, callable properties receive the whole array.  Callables
that do not support arrays (for example, ones that use ``math.exp`` or ``if``
statements on the temperature) are detected automatically and evaluated one element
at a time instead, which gives the same result more slowly.

numpy is imported only when an array is first passed in.  Without numpy installed,
scalar usage works as before and passing an array raises a ``TypeError`` explaining
how to install the extra.
