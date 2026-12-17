# TDEkit

[Documentation (English)](https://wangchr1617.github.io/TDEkit/) · [简体中文文档](https://wangchr1617.github.io/TDEkit/zh/)

Python library for primary knock-on atom (PKA) simulation, directional threshold
displacement energy (TDE) workflows and configuration selection for
neuroevolution potentials (NEP).

## Installation

Requires Python 3.9 or later. Until the first PyPI release, run `python -m pip install .` from a repository checkout for the core library. After publication, install with

```bash
python -m pip install tdekit
```

To run the regression suite from a repository checkout, install the source with
the fitting and OVITO analysis dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[fit,analysis]"
python -m unittest discover -s tests -v
```

ASE and NumPy are sufficient for the core API. Install `tdekit[analysis]` in the
Python environment that runs OVITO, and `tdekit[selection]` for NEP descriptor and
force analysis. Install `tdekit[umap]` to use UMAP. MD engines and potential files are
provided by the user.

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
