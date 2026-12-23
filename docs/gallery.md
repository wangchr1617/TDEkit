# Recoil tutorials

Start with an ideal silicon cell, or go straight to a question about your own analysis. Each notebook contains its inputs and runs offline. In a Python environment with Jupyter, install `python -m pip install tdekit matplotlib scipy spglib` before disconnecting. The same cells run as a Python script. The times below are rough estimates for a laptop CPU with the packages installed.

## Plan the recoil

### [Select a silicon site and sample directions](directions.md)

`CPU · spglib` · 5–15 s

Compare three choices of direction grid at the same primary knock-on atom (PKA) in ideal diamond silicon.

- [Build a periodic cell](directions.md#site)
- [Count the directions](directions.md#grid)
- [Read the angular grid](directions.md#angles)

### [Check the energy of a [110] impulse](launch.md)

`CPU` · 5–15 s

Use an ideal 64-atom Si cell to see how the initial velocity changes the energy delivered by an impulse.

- [Start from rest](launch.md#rest)
- [Project the launch vector](launch.md#projection)
- [Include the initial velocity](launch.md#thermal)

## Check the potential and forces

### [Check Ge–Te repulsion in the switching region](pair_force.md)

`CPU · no weights` · 5–15 s

Differentiate the flexible ZBL energy and compare it with the analytic outward force.

- [Set the pair parameters](pair_force.md#pair)
- [Compare radial forces](pair_force.md#derivative)
- [Locate the cutoff](pair_force.md#cutoff)

### [Find a force outlier by atom ID](local_error.md)

`CPU` · 5–15 s

Reorder six synthetic force labels and look for the error hidden by a low pooled RMSE.

- [Shuffle the labels](local_error.md#labels)
- [Match by source ID](local_error.md#match)
- [Locate the large residual](local_error.md#site)

## Inspect a job and interpret a scan

### [Inspect SW and ML-IAP recoil inputs](inspect_si.md)

`CPU · mock preflight` · 10–30 s

Compare the Python and command-line preflight reports for two synthetic LAMMPS jobs without starting an engine.

- [Prepare a silicon control](inspect_si.md#inputs)
- [Set up a single impulse](inspect_si.md#plan)
- [Compare both preflight reports](inspect_si.md#inspect)
- [Read the sampling clock](inspect_si.md#clock)

### [Bracket a damage probability crossing](damage_scan.md)

`CPU` · 5–15 s

Find where the damage fraction first crosses 50% for synthetic trials in one direction, allowing for one missing observation.

- [Construct trials at 500 fs](damage_scan.md#trials)
- [Count only valid observations](damage_scan.md#valid)
- [Plot pointwise Wilson intervals](damage_scan.md#wilson)

For your own data, check the [NEP–ZBL fitting conventions](nep-zbl.md) and [lattice occupancy criteria](occupancy.md). The [job guide](tde-job.md) explains how to supply real engine inputs. For MACE, follow the [export and transfer tutorial](joint.md) before running a recoil.
