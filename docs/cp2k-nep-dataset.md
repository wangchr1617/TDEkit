# CP2K labels and NEP datasets

`read_cp2k_label` parses a completed Quickstep `ENERGY_FORCE` log that contains an indexed `FORCES|` table (Hartree/bohr), a GPa stress tensor, and printed cell and Cartesian coordinates. Pass the process exit code and the corresponding ASE structure. The reader verifies normal exit, SCF convergence, cell and atom ordering, and coordinates modulo periodic images, then converts total energy to eV, forces to eV/Å, and CP2K's pressure-positive stress to virial (eV) via `virial = stress_GPa * volume_A3 / 160.2176634`:

```python
from pathlib import Path

from ase.io import read
from tdekit.cp2k_labels import read_cp2k_label
from tdekit.nep_dataset import DatasetFrame, write_nep_dataset

case = Path("existing-single-point")
atoms = read(case / "frozen_structure.xyz")
label = read_cp2k_label(
    (case / "output.log").read_text(),
    atoms,
    exit_code=int((case / "exit_code").read_text()),
)
frame = DatasetFrame(
    "case-001", "candidate", "thermal-trajectory-005", atoms, label,
    provenance={"source_frame": 42, "source_path": "trajectory-005.xyz"},
)
write_nep_dataset("new-nep-dataset", [frame])
```

Assign the same source-group ID to related frames across files (a trajectory, seed, or parent structure works much better than a bare filename). Provide externally assigned `train`, `development`, and `test` roles when building splits: the exporter rejects shared groups or geometries between `test` and either `train` or `development`, as well as duplicates inside a partition. (`audit_partitions` also accepts precomputed `PartitionEntry` records for existing manifests, checking group IDs and wrapped same-cell geometries up to rounding precision.)

Use `candidate` to stage unreviewed data before assigning it to training. The exporter writes `candidate.xyz` (with energy, forces, and virial) plus a JSON manifest containing frame order, source groups, geometry fingerprints, and dataset SHA-256. `bridge` entries are omitted from XYZ exports.

## Compare local forces across nested structures

`tdekit.local_forces.compare_local_forces` compares two force arrays (in eV/Å) across structures of different sizes and row orders, matching rows by source atom ID. Confirm matching atom identities, geometries, and coordinate axes beforehand:

```python
from tdekit.local_forces import compare_local_forces

check = compare_local_forces(
    inner.forces_ev_angstrom, outer.forces_ev_angstrom,
    reference_ids=inner_source_ids, comparison_ids=outer_source_ids,
    site_ids=target_ids, component_rmse_limit=0.15, vector_difference_limit=0.15,
)
print(check.component_rmse, check.accepted_site_ids)
```

The result stores comparison-minus-reference vectors, their Euclidean norms, and row indices in both arrays. The aggregate RMSE pools all three Cartesian components across every selected atom, and a site passes only when both its vector difference and the aggregate RMSE meet your protocol limits.

## Stage one candidate from disk

From the source checkout, place the single-frame EXTXYZ structure (with periodic cell) in `frozen_structure.xyz` alongside `output.log` and `exit_code`. The script reads the completed calculation without launching CP2K and writes a fresh output directory; check both input hashes in `manifest.json` and inspect `candidate.xyz` before assigning training roles:

```bash
python examples/cp2k_dataset_export.py existing-single-point new-nep-dataset --source-group thermal-trajectory-005
```
