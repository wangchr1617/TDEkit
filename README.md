# TDEkit

[English manual](https://wangchr1617.github.io/TDEkit/) · [简体中文手册](https://wangchr1617.github.io/TDEkit/zh/) · [Examples](https://wangchr1617.github.io/TDEkit/gallery/) · [Changes in 1.1.0](https://wangchr1617.github.io/TDEkit/preview/)

TDEkit is a Python library for atomic recoil simulations, radiation damage
analysis and directional threshold displacement energy (TDE) studies.
Start with an ASE structure, designate a primary knock-on atom (PKA), then
track vacancies and excess atoms at a common observation time.
The summary reports damage counts, pointwise probability intervals and
energy brackets for each direction.

## Try the core library

Use Python 3.9 or newer. This silicon example needs only the core installation.

```bash
python -m pip install tdekit==1.1.0
python - <<'PY'
from ase.build import bulk
from tdekit import cartesian_direction, generate_direction_table

si = bulk("Si", "diamond", a=5.43, cubic=True).repeat((3, 3, 3))
axis = cartesian_direction([1, 1, 0], si.cell)
print(len(si), axis.round(4))
assert len(generate_direction_table(1, mode="full")) == 26
PY
```

Expect 216 atoms and a Cartesian unit vector close to (0.7071, 0.7071, 0).
The full grid retains both signs. The default historical grid contains 13
directions at this cutoff. See the [Si walkthrough](https://wangchr1617.github.io/TDEkit/tutorial/)
for thermal states, impulse energy and the first trajectory check.

## Select a calculation

| Task | Engine and input | Guide |
| --- | --- | --- |
| Check one recoil, scan a grid or resume interrupted cases | LAMMPS with Si SW or GPUMD with Si NEP | [Job setup](https://wangchr1617.github.io/TDEkit/tde-job/) |
| Use an exported MACE potential | LAMMPS with ML-IAP/Kokkos or LibTorch | [Model handoff](https://wangchr1617.github.io/TDEkit/joint/) |
| Check initial conditions with electronic structure MD | CP2K with a caller-supplied input deck | [Single-recoil API](https://wangchr1617.github.io/TDEkit/single-recoil/) |
| Analyze a trajectory against a reference lattice | OVITO, fixed-cell snapshots | [Site occupancy](https://wangchr1617.github.io/TDEkit/occupancy/) |
| Prepare candidate data or examine short-range forces | CP2K single points or NEP–ZBL | [Dataset export](https://wangchr1617.github.io/TDEkit/cp2k-nep-dataset/) · [Repulsion](https://wangchr1617.github.io/TDEkit/nep-zbl/) |

Supply trusted engine binaries and potential files separately. For OVITO and
symmetry reduction install `python -m pip install "tdekit[analysis]==1.1.0"`.
With a prepared local job, inspect the input binding before execution.

```bash
tdekit --standalone --inspect --config job.json
```

Inspection hashes the inputs without loading a model or launching an engine.
No platform account or training library is required.

## Interpret the results

[Reproduce the damage probability figure](https://wangchr1617.github.io/TDEkit/damage_scan/)
with synthetic observations, including a missing trial. A crossing between
sampled energies only locates a bracket. A physical TDE requires independent
repeats, convergence studies, persistent defects and a suitable potential.
See [engine validation](https://wangchr1617.github.io/TDEkit/validation/).

## Development

From a checkout in a clean virtual environment, run

```bash
python -m pip install -e ".[fit,analysis]"
python -m unittest discover -s tests -v
```

See the [Python API](https://wangchr1617.github.io/TDEkit/api/),
[migration notes](https://wangchr1617.github.io/TDEkit/recoil-workflow/)
and [development guide](https://wangchr1617.github.io/TDEkit/development/).
Source code is available under the MIT license.
