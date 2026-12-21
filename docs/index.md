# TDEkit

Simulate a primary knock-on atom (PKA), track lattice defects and estimate a directional threshold displacement energy (TDE). TDEkit connects ASE structures to GPUMD, LAMMPS and CP2K. It also prepares datasets for neuroevolution potentials (NEP).

[Single recoil](single-recoil.md)  [Lattice occupancy](occupancy.md)  [Ge–Te repulsion](pair_force.md)
{ .paths }

## Estimate damage probability from repeated trials

[![Estimate damage probability from repeated trials](examples/damage_scan.png){ .plot }](damage_scan.md)

Synthetic trials cross 50% between 25 and 30 eV. Error bars show pointwise Wilson intervals. [Reproduce the scan](damage_scan.md)
{ .caption }

## Installation

Use Python 3.9 or newer. The core package requires ASE and NumPy. Supply your own simulation engine and potential files.

```bash
pip install tdekit
```

Choose extras by task. Install the analysis extra in the environment that runs OVITO.

| Task | PyPI command |
| --- | --- |
| Fit ZBL amplitudes with SciPy | `pip install "tdekit[fit]"` |
| Analyze lattice occupancy with OVITO | `pip install "tdekit[analysis]"` |
| Select configurations with NEP descriptors and forces | `pip install "tdekit[selection]"` |
| Add UMAP for dimensionality reduction | `pip install "tdekit[umap]"` |

From a checkout, run `python -m pip install .` or `python -m pip install -e ".[fit,analysis]"` for the regression suite. The [example scripts](https://github.com/wangchr1617/TDEkit/tree/main/examples) use paths relative to the repository root.

## Start with a control

See the [single-job CLI](tde-job.md) for paired or independent sampling,
symmetry reduction, two runnable Si checks and safe recovery.

1. Use the [single-recoil interface](single-recoil.md) to check a zero-energy control and a known impulse. Confirm that the engine reports the prepared state at time zero.
2. Choose a [recoil protocol](recoil-workflow.md), then measure [site occupancy](occupancy.md) at a fixed time across independent repeats. A single damaged trajectory cannot establish a probability threshold.
3. Review the [validation record](validation.md) before extending a short software check to a material study.

## Work with existing data

- [Check CP2K labels and export NEP data](cp2k-nep-dataset.md) or [fit and compare short-range ZBL contributions](nep-zbl.md).
- [Read upstream datasets and trajectories](upstream-interoperability.md) and review the [development scope](development.md).

See the [development preview](preview.md) for resumable jobs and force comparisons by source atom ID.
