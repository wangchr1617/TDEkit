# From one silicon recoil to a directional scan

Start by checking the initial impulse. A one-femtosecond trajectory can reveal a unit error even when its final structure says little about persistent damage. The control below uses crystalline Si. For a different material, replace the structure, site, engine inputs and validation protocol together.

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

PKA IDs start at one. The site here belongs to an ideal periodic lattice. For a defect or an interface record the actual site environment and inspect its occupancy before the impulse. A vector [u v w] multiplies the three **input cell** rows. Transform conventional indices first if the supercell stretches the axes unequally. Keep opposite directions until a symmetry operation maps both the site and vector.

## Prepare two controls

Use the generator from the 1.1.0 checkout and the analysis extra. Set `LMP` to an absolute LAMMPS executable and `SI_SW` to a trusted Si Stillinger–Weber file in metal units. Start in the repository root with a new input directory.

```bash
python examples/si_recoil_job.py runs/si --engine lammps --potential "$SI_SW" --command "$LMP"
tdekit --standalone --inspect --config runs/si/job.json
```

Check `n_planned=4` (two energies × one search state and one verification state) and `sample_times_fs=[0, 0.5, 1]`. Compare the potential digest against a trusted source. The generator draws two 300 K Maxwell velocity fields and removes center-of-mass motion. These synthetic states exercise the interface. For research, supply equilibrated snapshots with documented correlation times and disjoint search and verification pools.

The 0 eV impulse leaves the initial velocity unchanged. At 1 eV, the increment obeys `m |Δv|² / 2 = 1 eV` in consistent units. A thermal velocity contributes a cross term `m v · Δv` to the kinetic energy change. Compare the requested energy against the **increment** in `recoil.json`, then check the observed velocity at time zero.

## Select the engine

| Route | Inputs to check before execution |
| --- | --- |
| LAMMPS + SW | The generator uses NVE and 0.125 fs (0.000125 ps in metal units). Check element order, atom IDs and the output clock. |
| LAMMPS + MACE | Follow the [export tutorial](joint.md). For ML-IAP verify the artifact, Kokkos build and actual GPU use. An SW control does not test ML-IAP. |
| GPUMD + NEP | Use the [GPUMD generator](tde-job.md) with a single-element Si NEP4 file. For NEP–ZBL check the complete compatible potential and its [switching region](pair_force.md). TDEkit adds no automatic repulsion. |
| CP2K | For an electronic structure control use the [single-recoil interface](single-recoil.md) with an appropriate input deck. The restartable scan CLI covers LAMMPS and GPUMD. |

The following command launches the four SW trials. Run only after checking the proposed work. Repeat it with unchanged inputs for recovery.

```bash
tdekit --standalone --config runs/si/job.json --work-dir runs/si-output
```

## Inspect the defects

For each trial compare `occupancy.xyz` with the reference lattice. OVITO assigns atoms to Wigner–Seitz cells. Inspect the initial frame, then the vacancy and excess-atom counts in `occupancy.json` at the same physical time across trials. The scan records damage when both counts are positive in the last frame. Count antisites separately. A displaced atom may recombine later. Check [occupancy over time](occupancy.md) before interpreting the endpoint.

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

1. Choose the observation time, defect criterion and probability target before scanning. Compare the same physical duration as you reduce the time step. Increase cell size and duration separately.
2. In a fresh [job](tde-job.md), specify `direction_scan`, explicit directions and a coarse energy grid. Check the planned trial count. For paired states, reuse across energies does not increase the number of independent repeats at each point.
3. Refine adjacent measured points where the probability crosses the target. Record missing trials, decreases and multiple crossings. Use a separate pool to verify the interval. A grid with no crossing leaves the threshold unresolved.
4. Report valid counts, [pointwise Wilson intervals](damage_scan.md) and the sampled bracket width separately. Even a supported bracket leaves physical convergence and short-range suitability to be demonstrated. TDEkit 1.1.0 keeps `threshold_established=false`.
