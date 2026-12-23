# From one silicon recoil to a directional scan

Start every recoil workflow by checking the initial impulse. A 1 fs trajectory is too short to say whether defects survive, but it immediately catches unit or velocity errors. The example below uses crystalline Si; when switching materials, update the structure, site, engine deck, and validation plan together.

## Choose a site and direction

```python
import numpy as np
from ase.build import bulk
from tdekit import cartesian_direction, generate_direction_table

si = bulk("Si", "diamond", a=5.43, cubic=True).repeat((3, 3, 3))
pka_id = 1
assert len(si) == 216 and si[pka_id - 1].symbol == "Si"
unit = cartesian_direction([1, 1, 0], si.cell)
np.testing.assert_allclose(unit, np.array([1, 1, 0]) / np.sqrt(2))
grid = generate_direction_table(1, cell=si.cell, mode="full")
assert len(grid) == 26
```

PKA IDs are 1-based. Here the chosen site sits in a pristine periodic crystal; for defects or interfaces, record the local site environment and check initial occupancy before launching the recoil. A lattice vector `[u v w]` multiplies the three rows of the **input cell**, so convert conventional indices first if your supercell scales axes unequally. Keep opposite directions separate unless a crystal symmetry operation maps both the site and the vector.

## Prepare two controls

Using a source checkout (with the `analysis` extra installed), point `LMP` to your LAMMPS executable and `SI_SW` to a Si Stillinger–Weber potential in `metal` units. Run from the repository root with a fresh input directory:

```bash
python examples/si_recoil_job.py runs/si --engine lammps --potential "$SI_SW" --command "$LMP"
tdekit --standalone --inspect --config runs/si/job.json
```

Inspect the output for `n_planned=4` (two energies × one search state and one verification state) and `sample_times_fs=[0, 0.5, 1]`, and compare the reported potential SHA-256 against your own reference. The generator creates two 300 K Maxwell velocity fields with zero net momentum; those synthetic states are meant only for interface checks. For scientific scans, supply equilibrated snapshots with documented correlation times and keep search and verification pools strictly disjoint.

With `impulse` mode, a 0 eV event leaves initial velocities unchanged, while a 1 eV event adds a velocity increment satisfying `m |Δv|² / 2 = 1 eV`. Any pre-existing thermal velocity introduces a cross term `m v · Δv` into the total kinetic-energy jump, so compare your target energy against the **velocity increment** in `recoil.json` and check the velocity at time zero.

## Select the engine

| Route | What to verify before launching |
| --- | --- |
| LAMMPS + SW | Uses NVE with `0.125 fs` steps (`0.000125 ps` in `metal` units). Check element ordering, atom IDs, and output clock. |
| LAMMPS + MACE | Follow the [export tutorial](joint.md). For ML-IAP, verify the exported artifact, Kokkos build, and actual GPU usage (an SW test does not cover ML-IAP). |
| GPUMD + NEP | Use the [GPUMD generator](tde-job.md) with a single-element Si NEP4 file. For NEP–ZBL, inspect the complete potential and its [switching region](pair_force.md) (TDEkit adds no automatic repulsion). |
| CP2K | Use the [single-recoil API](single-recoil.md) with your own DFT input deck. (The restartable scan CLI supports LAMMPS and GPUMD.) |

The command below launches all four SW trials; repeat it with unchanged inputs to resume after an interruption:

```bash
tdekit --standalone --config runs/si/job.json --work-dir runs/si-output
```

## Inspect the defects

For each trial, compare `occupancy.xyz` against the pristine reference lattice using OVITO Wigner–Seitz analysis. Check frame zero first, then read vacancy and excess-atom counts from `occupancy.json` at the same physical time across all trials. The scan flags damage when both counts are positive in the final frame (antisites are tallied separately). Because displaced atoms can recombine quickly, inspect [occupancy over time](occupancy.md) before reading too much into a single endpoint:

```python
import json
from pathlib import Path
from tdekit import assess_credibility

summary = json.loads(Path("runs/si-output/tde_summary.json").read_text())
print(summary["n_completed"], summary["n_planned"])
for direction in summary["directions"]:
    for point in direction["points"]:
        print(point["energy_eV"], point["n_damaged"], point["n_valid"], point["wilson_95"])
print(assess_credibility(summary)["reasons"])
```

## Refine the scan

1. Fix the observation time, defect definition, and target probability before launching a full scan. Keep physical duration constant when shrinking the time step, and test cell-size and duration convergence separately.
2. Create a fresh [job](tde-job.md) with `mode="direction_scan"`, explicit directions, and a coarse energy grid. Review `n_planned` before running; under `paired` sampling, reusing thermal states across energies does not add independent repeats per point.
3. Refine adjacent energies where the observed probability crosses the target upward. Log missing trials, probability drops, and multiple crossings, and verify the bracket using a separate pool (no crossing means the threshold remains unresolved).
4. Report valid trial counts, [pointwise Wilson intervals](damage_scan.md), and the bracket width separately. Even a well-bracketed scan still needs physical convergence checks and short-range potential validation, so TDEkit 1.1.0 keeps `threshold_established=false`.
