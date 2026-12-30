# Clathrate Analysis

Python tools for looking at simulated clathrate structures built from triangular bipyramids: plot the
particles, find the cavities between them, study particle truncation, and turn an assembly into a 3D
tomogram (TIFF stack) with projections and FFTs.

Input is a `.pos` particle file: a header with an optional `shape "poly3d ..."` line, then one particle per
line as `x y z qw qx qy qz`. No `.pos` files are included.

## Setup

Needs Python 3.8 or newer. Checked with Python 3.12 on Linux.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

Run everything from the repo root. Plots open in the browser.

```bash
python simple_tomogram_plot.py                  # synthetic particles, writes simple_tomogram.tif
python simple_tomogram_plot.py structure.pos    # your own structure
python main.py gui                              # Streamlit app; upload a .pos file in the sidebar
```

In your own scripts, put `src` on the path:

```python
import sys
sys.path.insert(0, "src")

from clathrate_analysis import parse_particles_and_shape, voxelize_particles
```

## Layout

| Path | What it does |
|---|---|
| `src/clathrate_analysis.py` | `.pos` parsing, geometry, cavity detection, voxel grids, projections, FFTs |
| `src/truncation_analysis.py` | Effect of truncating the bipyramids |
| `src/tomogram_utils.py` | Make, save, load, and plot TIFF tomograms |
| `src/clathrate_gui.py` | Streamlit app |
| `simple_tomogram_plot.py`, `create_tomogram_script.py`, `spherical_*.py` | Tomogram examples that fall back to synthetic particles |
| `quick_spherical_tomogram.py` | Large 800³ sphere tomogram; writes a file of about 2 GB |
| `examples/`, `notebooks/` | Worked analyses that need your own `.pos` file |

More detail: [docs/README.md](docs/README.md) and [TOMOGRAM_SCRIPTS_README.md](TOMOGRAM_SCRIPTS_README.md). Some
commands there are out of date; this file has the ones that were checked.

## Tests

There are no automated tests yet. `python main.py test` runs a diagnostic script that prints and plots
cavity-detection results. It needs a `.pos` file set in `tests/test_suite.py`.

## Known problems

- `detect_simple_cavities` can stop with a NumPy broadcasting error when a cavity is near the edge of the grid.
  This affects `advanced_tomogram_with_cavities.py` and the diagnostic script.
- `import src`, and so `tomogram_quick_example.py`, fails with `ModuleNotFoundError`. Use the `sys.path` approach above.
- The examples, notebooks, and diagnostic script contain file paths from the original Windows computer.
  Change them to your own.
