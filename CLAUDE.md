# Clathrate Analysis

Python tools for simulated clathrate structures: cavity detection, truncation, and tomograms from `.pos`
particle files. See `README.md` for the layout and known problems.

This repo is public. Keep unpublished data, collaborators' files, and private paths out of it.

## Commands
Run from the repo root, in a virtual environment.
- Install: `pip install -r requirements.txt`
- Quick check: `python simple_tomogram_plot.py` uses synthetic particles and writes `simple_tomogram.tif`.
- App: `python main.py gui`

`python main.py test` is a diagnostic script, not a test suite: it has no assertions, needs a `.pos` file, and
`main.py` exits 0 even when it fails. Do not report it as passing tests.

## Conventions
- Modules in `src/` import each other by bare name (`from clathrate_analysis import ...`), so `src` must be on
  `sys.path`. `import src` does not work.
- A particle is `((x, y, z), (qw, qx, qy, qz))`, with the quaternion scalar first. SciPy's `Rotation` expects it
  last by default.
- The `.pos` parser ignores particle lines in the first 9 lines of a file, which it treats as the header.
- `.pos`, `.tif`, and `.tiff` files are ignored by git. Keep it that way.
- `fig.show()` opens a browser and can fail or hang on a machine without one.
- `show_model.py` is an older single-file version of the `src/` code. Make changes in `src/`.
- Do not run `quick_spherical_tomogram.py` as a quick check. It writes a file of about 2 GB.

## Working here
- Work on a branch and open a PR. There are no automated checks, so ask before merging.
- When fixing analysis code, add a small pytest test with synthetic particles.
- Changes to cavity detection or voxel grids can change scientific results. Say so in the PR, with before and
  after numbers.
- Ask before deleting data or notebooks, force-pushing, or rewriting history.
