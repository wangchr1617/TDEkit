# TDEkit

TDEkit is a multi-engine Python library for atomic recoil simulations, radiation damage analysis, and threshold displacement energy (TDE) studies. Pick a primary knock-on atom (PKA) in an ASE structure, run recoil trajectories with LAMMPS or GPUMD, and track defects with OVITO; CP2K also supports single-recoil checks and reference labeling.

[Silicon tutorial](tutorial.md)  [Tutorials](gallery.md)  [MACE to recoil](joint.md)  [Python API](api.md)
{ .paths }

## Estimate damage probability from repeated trials

[![Estimate damage probability from repeated trials](examples/damage_scan.png){ .plot }](damage_scan.md)

These synthetic trials cross 50% damage probability between 25 and 30 eV, with pointwise Wilson confidence intervals shown at each sampled energy. [Reproduce the scan](damage_scan.md)
{ .caption }

## Installation

Install the core package on Python 3.9 or later (it requires only ASE and NumPy; supply your own simulation engines and potential files). The standalone MACE and credibility interfaces documented here require 1.1.0 or later.

```bash
python -m pip install tdekit
python -c "import tdekit; print(tdekit.__version__)"
```

Add optional extras as needed (install `analysis` in the Python environment that provides OVITO):

| Task | Install command |
| --- | --- |
| Fit ZBL amplitudes with SciPy | `pip install "tdekit[fit]"` |
| Analyze lattice occupancy and symmetry with OVITO and spglib | `pip install "tdekit[analysis]"` |
| Select configurations with NEP descriptors and forces | `pip install "tdekit[selection]"` |
| Add UMAP dimensionality reduction | `pip install "tdekit[umap]"` |

From a source checkout, run `python -m pip install .` (or `python -m pip install -e ".[fit,analysis]"` to run the test suite). Helper scripts in [examples/](https://github.com/wangchr1617/TDEkit/tree/main/examples) expect to be run from the repository root.

## Start with a control

The [job setup guide](tde-job.md) covers paired and independent sampling, symmetry reduction, two runnable Si checks, and checkpoint recovery.

1. Use the [single-recoil API](single-recoil.md) to run a zero-energy control and a known impulse, confirming that the engine reproduces your initial state at time zero.
2. Pick a [recoil protocol](recoil-workflow.md), then measure [lattice occupancy](occupancy.md) at a fixed observation time across independent repeats (a single damaged trajectory cannot establish a probability threshold).
3. Review the [validation record](validation.md) before scaling up a short software check to a material study.

## Work with existing data

- [Validate CP2K labels and export NEP datasets](cp2k-nep-dataset.md), or [fit and compare short-range ZBL repulsion](nep-zbl.md).
- [Read upstream debris datasets and trajectories](upstream-interoperability.md), and review the [development scope](development.md).

See [Changes in 1.1.0](preview.md) for standalone MACE jobs, credibility screening, and local force comparisons by source atom ID.
