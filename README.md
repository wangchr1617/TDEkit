# TDEkit

[Documentation (English)](https://wangchr1617.github.io/TDEkit/) · [简体中文文档](https://wangchr1617.github.io/TDEkit/zh/)

Python library for primary knock-on atom (PKA) simulation, directional threshold
displacement energy (TDE) workflows and configuration selection for
neuroevolution potentials (NEP).

[Changes in 1.1.0](docs/preview.md) · [1.1.0 变更说明](docs/preview.zh.md)

## Installation

Use Python 3.9 or newer. From a checkout, install the core library and
check the historical direction counts without an engine or a platform account.

```bash
python -m pip install .
python - <<'PYTHON'
from tdekit import generate_direction_table, generate_uniform_direction_table
assert len(generate_direction_table(1)) == 13
assert len(generate_uniform_direction_table(100)) == 50
assert len(generate_direction_table(1, mode="full")) == 26
PYTHON
```

See [standalone use and migration](docs/recoil-workflow.md) or
[独立使用与迁移](docs/recoil-workflow.zh.md) for raw GPUMD input, trusted
shared potentials, external OVITO, direction modes and scientific changes.

To run the regression suite from a repository checkout, install the source with
the fitting and OVITO analysis dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[fit,analysis]"
python -m unittest discover -s tests -v
```

ASE and NumPy are sufficient for the core API. The analysis extra includes OVITO
and spglib. An external `ovito_command` may use a separate Python environment
with NumPy and OVITO. Install the selection extra for NEP descriptor and
force analysis, and the umap extra for UMAP. Supply your own MD engines and
potential files.

## Restartable TDE jobs

Use the [job contract and Si checks](docs/tde-job.md) or the
[中文接口说明](docs/tde-job.zh.md) to prepare a GPUMD or LAMMPS job.
Install the analysis extra for OVITO and optional symmetry reduction with
spglib. The command below resumes accepted cases in the same work directory.

```bash
python -m tdekit.cli --config job.json --work-dir runs/scan
```

## Guides

- [Single-recoil API and trajectory acceptance](https://github.com/wangchr1617/TDEkit/blob/main/docs/single-recoil.md)
- [Frame-resolved lattice occupancy](https://github.com/wangchr1617/TDEkit/blob/main/docs/occupancy.md)
- [Recoil protocols and OVITO setup](https://github.com/wangchr1617/TDEkit/blob/main/docs/recoil-workflow.md)
- [CP2K label acceptance and NEP dataset export](https://github.com/wangchr1617/TDEkit/blob/main/docs/cp2k-nep-dataset.md)
- [Flexible NEP–ZBL fitting and comparison](https://github.com/wangchr1617/TDEkit/blob/main/docs/nep-zbl.md)
- [Engine validation results](https://github.com/wangchr1617/TDEkit/blob/main/docs/validation.md)
- [Upstream interoperability](https://github.com/wangchr1617/TDEkit/blob/main/docs/upstream-interoperability.md)
- [Related projects and development scope](https://github.com/wangchr1617/TDEkit/blob/main/docs/development.md)

## Repository layout

- `src/tdekit/` contains the Python library. Public imports start with `tdekit`.
- `examples/` contains engine examples. The GPUMD examples and the ZBL regression test share inputs in `examples/data/`.
- `tests/` contains the unittest suite. `docs/` contains the API guides, protocols and validation results.
- `legacy/` preserves early research scripts and site-specific PBS files. The historical descriptor scripts expect local `xyzs/train.xyz` and `xyzs/test.xyz` files when run from that directory.

Training datasets and generated run outputs are stored outside version control.

The source code is distributed under the [MIT license](https://github.com/wangchr1617/TDEkit/blob/main/LICENSE).

The installed `tdekit` command also supports an inspection-only path. This
checks a trusted command and input files and emits JSON without creating a
work directory, running the engine or loading model objects.

```bash
tdekit --standalone --inspect --config job.json
```

See the [handoff and interpretation guide](docs/tde-job.md#portable-handoff)
for standalone MACE exports, unlabelled candidate feedback, and statistical
limits on interpreting the results.
