# Upstream interoperability

## Irradiation debris catalogs

`tdekit.debris_catalog.load_debris_catalog` reads the directory layout defined by [irradiapy](https://irradiapy.readthedocs.io/en/latest/debris_datasets.html): `meta.json` alongside subdirectories named by recoil energy in keV. Metadata captures the recoil species, target composition, lattice, potential, electronic interactions, DOI, and contributors, while TDEkit converts the energy keys to eV:

```python
from tdekit.debris_catalog import load_debris_catalog

catalog = load_debris_catalog("/path/to/debris/dataset")
for energy_ev, files in catalog.files_by_energy_ev.items():
    print(energy_ev, len(files))
```

This reader is read-only and leaves XYZ files and coordinate conventions untouched. Sparse debris snapshots cannot be fed directly into Wigner–Seitz occupancy analysis, which expects complete atomic configurations.

## GPUMD-Wizard radiation trajectories

The [primary radiation tutorial](https://github.com/Jonsnow-willow/GPUMD-Wizard/blob/d41bd8f922358b08e7d49f9175eb2f11c25404fa/tutorials/Molecular_Dynamics/run_radiation_damage/run_primary_radiaion.py) writes `dump_exyz` output to `radiation/cascade/dump.xyz`. Pair that trajectory with a single-frame reference crystal carrying the intended site species:

```bash
python examples/analyze_gpumd_trajectory.py \
  radiation/cascade/dump.xyz reference.xyz \
  --cluster-cutoff-angstrom 3.0 --describe-clusters > occupancy.jsonl
```

Each JSONL line records one frame's defect counts, site records, optional cluster geometry, and size histogram, reading physical time from `Time` when available. The script works on any GPUMD extended-XYZ trajectory and uses TDEkit's optional OVITO backend.

## Scope of upstream references

| Project | License | Relevant capability |
| --- | --- | --- |
| [ezcascades](https://github.com/mb4512/ezcascades/blob/cee69feafea9504952de28caff9f708fe01cb95b/geted.py) | CC0-1.0 | Directional TDE statistics for alloys. TDEkit reports probabilities and sampled crossing intervals from independent endpoints. |
| [CSaransh](https://github.com/haptork/csaransh/blob/3480ae8fb2f386950e4717dc6ebc4f1ef9bd2311/csaransh_pp/src/cluster2features.cpp) | GPL-3.0 | Geometric descriptors and histograms for cascade defect clusters. TDEkit computes reference-site gyration and anisotropy with periodic winding detection. |
| [irradiapy](https://github.com/acgc99/irradiapy/blob/8eb5721604e8f1818a0f08fccc4da17e0c9d44ef/irradiapy/debris_dataset.py) | MIT | Energy-indexed debris datasets with provenance. TDEkit provides its own reader for this directory layout. |
| [GPUMD-Wizard](https://github.com/Jonsnow-willow/GPUMD-Wizard/blob/d41bd8f922358b08e7d49f9175eb2f11c25404fa/README.md) | AGPL-3.0 | ASE-based GPUMD irradiation workflows. TDEkit analyzes GPUMD extended-XYZ outputs directly. |

These upstream repositories serve as design and format references; TDEkit implements its own integration modules.
