# Contributing to microJAX

## Source installation

```bash
git clone --branch develop https://github.com/ShotaMiyazaki94/microjax.git
cd microjax
python -m pip install -e '.[dev]'
```

Create a branch from `develop` for each change. Install Matplotlib to run the
figure examples:

```bash
python -m pip install matplotlib
python example/cpu/lightcurve.py
```

## Tests and benchmarks

`src/microjax/lens_geometry.py` defines the mass fractions and coordinate
shifts used by both point and finite sources. In `src/microjax/_magnification/`,
`api.py` selects the backend, `coefficients.py` builds the binary quintic,
and `selection.py` checks where the multipole approximation applies.
Each backend has a `lightcurve.py` entry point for binary and triple lenses.

Run the tests relevant to the change. For the shared binary/triple CPU
integrator:

```bash
pytest -q tests/unittests/magnification/test_cpu.py tests/unittests/magnification/test_cpu_triple.py
```

For changes to CPU numerical behavior or performance, run the small
limb-darkened benchmark on the same machine before and after the change:

```bash
python tools/cpu_benchmark.py --output results/cpu-benchmark.json
```

It compares magnifications with bundled references and times forward
Jacobians. Independent derivative comparisons live in the focused tests.
The optional regional maps are described in
[Benchmarks](docs_src/benchmarks.rst).

Run the regular package suite when changing shared components:

```bash
pytest -q
```

The regular suite excludes `gpu` and `slow` tests. On a CUDA machine, run
`pytest -c pytest-gpu.ini -q`. Run an individual slow test when its numerical
case is relevant. Add a regression test for a concrete failure or public
behavior; routine changes do not need another broad parameter sweep.

## Documentation and examples

Edit the guides in `docs_src/` and build the documentation locally:

```bash
python -m sphinx -b html -W docs_src docs
```

Open `docs/index.html` to review it. Write in plain technical English for
microlensing researchers. State the model assumptions, show the code
and explain the result. Give the units and coordinate conventions where
they are first used. In figure captions, identify the curves and symbols
needed to interpret the result. Avoid rhetorical questions and unnecessary
emphasis. Keep full parameter definitions and solver settings in the API
reference. Documentation builds use saved figures.

The Documentation workflow builds pull requests and publishes `develop`
through GitHub Pages. It builds from `docs_src/` and uploads the generated
site as a Pages artifact. The local preview in `docs/` is ignored by Git.

For a longer experiment, use a standalone script or a manually launched
batch. Save its configuration, numerical outputs, and log under `results/`;
use a notebook to load those outputs and make plots. There is no need to keep
a notebook session open while the calculation runs.

## Checking a release

Build from a clean checkout of the release commit. Run the following
commands in a fresh Python environment at the repository root.

```bash
python -m pip install build twine pytest
python -m build
python -m twine check --strict dist/*
python -m pip install dist/*.whl
python -m pip check
python -m pytest -q -o pythonpath= -m fast tests/unittests/magnification
python -m pytest -q -o pythonpath= tests/unittests/trajectory/test_source.py
```

`python -m build` builds the wheel from the source distribution.
The `pythonpath` override keeps `src/` off the test import path so that
the CPU derivative and Earth ephemeris checks use the installed wheel.
Compare the CPU benchmark with the previous run and record the Python
and JAX versions in the release pull request.

## Commits and pull requests

Commit source, documentation, focused tests, and small required fixtures.
Keep runtime measurements in `results/`, generated HTML in `docs/`, and retired
local experiments in `archive/`. Do not add their contents to new commits.
Version the selected figures used in the guides and example READMEs so
readers can view them without running a calculation.

Describe the resulting behavior and the checks performed in the pull
request. For bug reports, include a small reproducer, the microJAX and JAX
versions, device, and precision setting.
