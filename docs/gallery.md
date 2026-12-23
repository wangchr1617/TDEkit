# Recoil tutorials

Start with an ideal silicon cell, or jump straight to a question about directions, recoil energy, short-range repulsion, or job preflight. Every tutorial is self-contained and runs offline on CPU after installation. Each page provides a downloadable notebook (`.ipynb`) and Python script (`.py`) that saves high-resolution PNG figures automatically.

```sh
python -m pip install tdekit matplotlib scipy spglib jupyter
```

Only the direction-sampling tutorial needs `spglib` and `scipy`; if you only run the `.py` scripts, you can omit `jupyter`. All times below are rough laptop CPU runtimes once the packages are installed.

## Plan the recoil

### [Select a silicon site and sample directions](directions.md)

`CPU` `spglib` · 5–15 s

Compare three direction-grid choices for the same primary knock-on atom (PKA) in ideal diamond silicon.

- [Build a periodic cell](directions.md#site)
- [Count the directions](directions.md#grid)
- [Read the angular grid](directions.md#angles)

### [Check the energy of a [110] impulse](launch.md)

`CPU` `No weights` · 5–15 s

Use an ideal 64-atom Si cell to see how an atom's initial velocity changes the kinetic energy delivered by a fixed impulse.

- [Start from rest](launch.md#rest)
- [Project the launch vector](launch.md#projection)
- [Include the initial velocity](launch.md#thermal)

## Check the potential and forces

### [Check Ge–Te repulsion in the switching region](pair_force.md)

`CPU` `No weights` · 5–15 s

Differentiate the flexible ZBL energy numerically and compare it against the analytic outward force.

- [Set the pair parameters](pair_force.md#pair)
- [Compare radial forces](pair_force.md#derivative)
- [Locate the cutoff](pair_force.md#cutoff)

### [Find a force outlier by atom ID](local_error.md)

`CPU` `No weights` · 5–15 s

Shuffle six synthetic force labels and catch a large single-atom error hidden beneath a low pooled RMSE.

- [Shuffle the labels](local_error.md#labels)
- [Match by source ID](local_error.md#match)
- [Locate the large residual](local_error.md#site)

## Inspect a job and interpret a scan

### [Inspect SW and ML-IAP recoil inputs](inspect_si.md)

`CPU` `Mock preflight` · 10–30 s

Compare Python and CLI preflight reports for two mock LAMMPS jobs without starting an engine.

- [Prepare a silicon control](inspect_si.md#inputs)
- [Set up a single impulse](inspect_si.md#plan)
- [Compare both preflight reports](inspect_si.md#inspect)
- [Read the sampling clock](inspect_si.md#clock)

### [Bracket a damage probability crossing](damage_scan.md)

`CPU` `No weights` · 5–15 s

Find where the observed damage fraction first crosses 50% in a single direction while excluding one missing trial.

- [Construct trials at 500 fs](damage_scan.md#trials)
- [Count only valid observations](damage_scan.md#valid)
- [Plot pointwise Wilson intervals](damage_scan.md#wilson)

When you switch to real data, check the [NEP–ZBL fitting conventions](nep-zbl.md) and [lattice occupancy criteria](occupancy.md). The [job guide](tde-job.md) explains how to supply real engine inputs, and for MACE you should follow the [export and transfer tutorial](joint.md) first.
