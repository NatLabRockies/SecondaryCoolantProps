# Secondary Coolant Props

This repo contains some fluid property routines for secondary coolants. It is based on the correlations developed by Åke Melinder, 2010 "Properties of Secondary Working Fluids for Indirect Systems" 2nd ed., International Institute of Refrigeration.

This is intended to be a lightweight library that can be easily imported into any other Python tool, with no bulky dependencies.

## Code Quality

[![Pre-commit](https://github.com/NatLabRockies/SecondaryCoolantProps/actions/workflows/pre-commit.yml/badge.svg)](https://github.com/NatLabRockies/SecondaryCoolantProps/actions/workflows/pre-commit.yml)
[![Tests](https://github.com/NatLabRockies/SecondaryCoolantProps/actions/workflows/tests.yml/badge.svg)](https://github.com/NatLabRockies/SecondaryCoolantProps/actions/workflows/tests.yml)

Code is checked for style and tests executed by GitHub Actions.

## Documentation

[![Documentation Status](https://readthedocs.org/projects/secondarycoolantprops/badge/?version=latest)](https://secondarycoolantprops.readthedocs.io/en/latest/?badge=latest)

Docs are built from Sphinx on ReadTheDocs.org and are available at https://secondarycoolantprops.readthedocs.io/en/latest/

## Releases

[![PyPIRelease](https://github.com/NatLabRockies/SecondaryCoolantProps/actions/workflows/release.yml/badge.svg)](https://github.com/NatLabRockies/SecondaryCoolantProps/actions/workflows/release.yml)

When a release is tagged, a GitHub Action workflow will create a Python wheel and upload it to the PyPI server.

To install into an existing Python environment, execute `pip install SecondaryCoolantProps`

Property methods also accept arrays that expose a [Python Array API](https://data-apis.org/array-api/latest/) namespace with the 2023.12 `clip` operation. Tested backends include NumPy 2 and later, JAX, and array-api-strict. Array support adds no runtime dependencies.

Project page: https://pypi.org/project/SecondaryCoolantProps/

## Development

#### Initialize the virtual environment with uv:

`uv sync`

Use a current `uv` release. This project uses dependency groups and
`tool.uv.default-groups`, which older `uv` releases may not recognize.

#### Run pre-commit checks:

`uv run pre-commit run -a`

#### Prepare a release

```shell
uv version <new-version>
uv build
```

Commit `pyproject.toml` and `uv.lock` with the new version. Once the change is
on `main`, push the matching `v<new-version>` tag to publish to PyPI.

#### Build the documentation:

`uv run sphinx-build -b html docs docs/_build/html`

## Software Record

[`SWR-26-025`](https://doi.org/10.11578/dc.20260427.2)
