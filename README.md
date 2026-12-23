# TDEkit

[English manual](https://wangchr1617.github.io/TDEkit/) · [简体中文手册](https://wangchr1617.github.io/TDEkit/zh/) · [Tutorials](https://wangchr1617.github.io/TDEkit/gallery/) · [Changes in 1.1.0](https://wangchr1617.github.io/TDEkit/preview/)

TDEkit is a multi-engine Python library for atomic recoil simulations, radiation damage analysis, and directional threshold displacement energy (TDE) studies. Starting from an ASE structure, you pick a primary knock-on atom (PKA), run recoil trajectories with LAMMPS, GPUMD, or CP2K, and analyze vacancies, excess atoms, and antisites at a shared observation time. Job summaries report damage counts, pointwise Wilson probability intervals, and energy brackets for every direction.

## Try the core library

The core package requires Python 3.9 or later and only depends on ASE and NumPy. Try this quick silicon example right after installing:

```bash
python -m pip install tdekit
python - <<'PY'
from ase.build import bulk
from tdekit import cartesian_direction, generate_direction_table

si = bulk("Si", "diamond", a=5.43, cubic=True).repeat((3, 3, 3))
axis = cartesian_direction([1, 1, 0], si.cell)
print(len(si), axis.round(4))
assert len(generate_direction_table(1, mode="full")) == 26
PY
```

This prints 216 atoms and a Cartesian unit vector near `(0.7071, 0.7071, 0)`. The `full` grid retains opposite directions (26 vectors at cutoff 1), whereas the historical default keeps 13. Next, follow the [Si walkthrough](https://wangchr1617.github.io/TDEkit/tutorial/) for thermal states, recoil energy checks, and your first trajectory.

## Choose a workflow

| Goal | Engine and input | Guide |
| --- | --- | --- |
| Run one recoil, scan directions, or resume interrupted cases | LAMMPS (Si SW) or GPUMD (Si NEP) | [Job setup](https://wangchr1617.github.io/TDEkit/tde-job/) |
| Simulate an exported MACE potential | LAMMPS with ML-IAP/Kokkos or LibTorch | [Model handoff](https://wangchr1617.github.io/TDEkit/joint/) |
| Check recoil initialization with DFT molecular dynamics | CP2K with your own input deck | [Single-recoil API](https://wangchr1617.github.io/TDEkit/single-recoil/) |
| Track vacancies, interstitials, and antisites over time | OVITO on fixed-cell trajectories | [Site occupancy](https://wangchr1617.github.io/TDEkit/occupancy/) |
| Stage CP2K reference data or check short-range repulsion | CP2K single points or NEP–ZBL | [Dataset export](https://wangchr1617.github.io/TDEkit/cp2k-nep-dataset/) · [Repulsion](https://wangchr1617.github.io/TDEkit/nep-zbl/) |

Supply your own MD engines and potential files. For OVITO occupancy analysis and crystal symmetry reduction, install `python -m pip install "tdekit[analysis]"`. Before launching a local job, inspect its inputs and hashes without running the engine or loading weights:

```bash
tdekit --standalone --inspect --config job.json
```

No platform account or ML training library is required.

## Interpret the results

Start by [reproducing the damage probability curve](https://wangchr1617.github.io/TDEkit/damage_scan/) with synthetic data (including a missing trial). Remember that a probability crossing between two sampled energies only locates a bracket; establishing a physical TDE still requires independent repeats, convergence tests, persistent defects, and a potential validated at short range. See [engine validation](https://wangchr1617.github.io/TDEkit/validation/) for recorded checks.

## Development

To run the test suite from a source checkout:

```bash
python -m pip install -e ".[fit,analysis]"
python -m unittest discover -s tests -v
```

See the [Python API](https://wangchr1617.github.io/TDEkit/api/), [migration notes](https://wangchr1617.github.io/TDEkit/recoil-workflow/), and [development guide](https://wangchr1617.github.io/TDEkit/development/). TDEkit is distributed under the MIT license.
