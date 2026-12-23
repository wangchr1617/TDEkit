# Recoil workflows

For GPUMD 5.9.1 and LAMMPS, start with the [restartable job guide](tde-job.md). The Python examples below use the historical GPUMD 5.3 syntax.

## Standalone use

Install the core package from PyPI with `python -m pip install tdekit` (or `python -m pip install .` from a checkout) for the ASE and NumPy APIs; no platform account, database, or training library is needed. Add `python -m pip install "tdekit[analysis]"` when you need in-process OVITO or crystal symmetry reduction, and supply your own MD engine, potential file, and initial state.

### Direction sampling

```python
from ase import Atoms
from tdekit import generate_direction_table, generate_uniform_direction_table

assert len(generate_direction_table(1)) == 13
assert len(generate_uniform_direction_table(100, mode="legacy")) == 50
assert len(generate_direction_table(1, mode="full")) == 26
assert len(generate_uniform_direction_table(100, mode="full")) == 100

# A one-site cubic cell illustrates the symmetry operation.
cell = Atoms("Si", positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True)
table = generate_direction_table(1, mode="symmetry", atoms=cell, atom_id=1)
assert len(table) == 3
```

| `mode` | How directions are selected |
| --- | --- |
| `legacy` (default) | Uses the sign of the first nonzero index in `l, k, h` order (keeping `z >= 0` on the Fibonacci grid). Useful for reproducing historical inputs, without assuming inversion symmetry. |
| `full` | Keeps the entire sphere. For non-cubic cells, pass `cell=atoms.cell` so angles are computed from the actual lattice vectors. |
| `symmetry` | Starts from the full sphere with periodic ASE `atoms` and a 1-based PKA `atom_id`. Merges directions only when an actual symmetry operation maps both the selected site (respecting species) and the oriented vector, with default `symprec=1e-5` Å. |

Tables return `(h, k, l, theta, phi)` or `(x, y, z, theta, phi)` with angles in degrees (underlying `generate_crystal_directions` and `generate_uniform_directions` accept the same modes). Use `direction_orbits` or the [job interface](tde-job.md) when you need full site-direction orbits and original request tracking. (Note that Fibonacci grids may not contain exact symmetry partners.)

### Engine-only GPUMD

Provide a single-frame `restart.xyz` with velocities, a shared NEP file, and `gpumd` on `PATH`:

```python
from tdekit import TDESearch

search = TDESearch("runs", direction=[1, 0, 0])
count, case = search.run_cascade_simulation(
    1.0, input_file="restart.xyz", index=0, mode="impulse",
    defects_analysis=False, clean=False, nep_path="shared/nep.txt",
    run_in=["potential nep.txt", "ensemble nve", "time_step 0.1", "run 10"],
)
assert count == -1
print(search.work_dir / case)
```

Setting `defects_analysis=False` passes your `run_in` lines directly to GPUMD, supporting adaptive time steps, restart-only runs, or runs without trajectory dumps. On success it returns `(-1, case)` with `status="engine_only"` and `frenkel_pairs=null` (`-1` means defect count unknown; this mode writes neither `recoil.json` nor `occupancy.json`). The default `clean=True` deletes the case folder after success while keeping the JSON record. Analysis, `run_trial`, and `run_recoil` still require a full trajectory starting at `0 fs`.

### Shared potentials and managed inputs

| Entry point | Default link policy |
| --- | --- |
| Native `run_gpumd`, `GPUMDBackend`, and compatibility helpers | Legacy `nep_path` accepts symbolic and hard links; `extra_files` require regular single-link files by default. |
| Native LAMMPS, CP2K, and their backends | `extra_files` default to `input_policy="managed"` (paths written inside native commands are resolved by the engine, so review them yourself). |
| `inspect_job`, `run_job`, CLI, and managed jobs | Managed data inputs only; symbolic and hard links are rejected, and JSON cannot set `input_policy` or `runtime`. |

Legacy local GPUMD calls that omit `nep_path`, `input_policy`, and `expected_sha256` still copy `nep.txt` from the launch directory if present. Managed staging never searches implicitly: pass `nep_path` or list the file under `extra_files`.

For reviewed shared files on a workstation or HPC cluster, opt in explicitly with `input_policy="trusted"` (for example, `run_lammps(atoms, "fresh", commands, extra_files={"Si.sw": "shared/Si.sw"}, input_policy="trusted")`), which resolves the target, checks it does not change mid-copy, and writes an independent copy. Setting `"managed"` also tightens GPUMD's `nep_path`. For service deployments, stage plain single-link copies and verify executables and models separately.

## GPUMD

Place `gpumd` on `PATH` or pass `executable`, and pass `nep_path` when `run_in` references `potential nep.txt`. TDEkit creates a fresh case folder containing `nep.txt`, `model.xyz`, `run.in`, and process output `gpumd.out`. Pick a time step and dump interval suited to your recoil energy, and start restarts from `restart.xyz` produced with the same potential:

```python
from tdekit import TDESearch

search = TDESearch("runs")
count, case = search.run_cascade_simulation(
    energy=5.0,
    input_file="restart.xyz",
    reference="pristine.xyz",
    index=0,
    mode="impulse",
    clean=False,
    nep_path="my_potential.txt",
    run_in=[
        "potential nep.txt",
        "ensemble nve",
        "time_step 0",
        "dump_exyz 1",
        "run 1",
        "time_step 0.1",
        "dump_exyz 10",
        "run 10",
    ],
)
```

This 1 fs run only demonstrates file layout; choose a physically justified observation window for real studies and inspect both initial and final frames. Always supply a separate pristine `reference` file if you want to catch pre-existing defects (omitting it falls back to the pre-impact state).

## Initial velocities

`atoms.info["velocities"]` stores Cartesian velocities in Å/fs. `mode="impulse"` adds a Cartesian velocity increment whose kinetic energy equals the requested recoil energy (in eV), so the total kinetic-energy change also depends on the PKA's initial velocity (at 0 eV with `center_pka=False`, velocities and positions stay untouched). `mode="replace"` keeps the legacy behavior of replacing the PKA velocity and compensating net momentum across the other atoms.

## OVITO

When your platform supports it, install OVITO and TDEkit in the same environment. To analyze trajectories on another machine instead, run with `defects_analysis=False, clean=False`, copy the case directory over, create the results directory, and run:

```bash
python -m tdekit.defects_analyzer --work_dir results --cascade_dir path/to/case --energy 5
```

If you use a separate OVITO interpreter or container, pass its command prefix to `ovito_command` (it needs only NumPy and OVITO). For containers, mount both the case directory and the analyzer script directory (including `_analysis.py` and `occupancy.py`). Legacy `analyze_cascade` reads `model.xyz` when present, falling back to frame 0 of `dump.xyz` (which cannot detect pre-existing defects):

```python
search = TDESearch("runs", ovito_command=["/path/to/ovito-python"])
# Or a user-provided container:
search = TDESearch("runs", ovito_command=["apptainer", "exec", "/path/to/ovito.sif", "python"])
```

Check platform support in the [OVITO installation guide](https://docs.ovito.org/python/introduction/getting_started/installation.html). Keep case files until analysis succeeds; a missing or invalid defect summary raises an error.

## LAMMPS

Pass an ASE structure and the LAMMPS commands following `read_data` to `tdekit.lammps.run_lammps`. The adapter uses `metal` units and `atomic` style, numbering atom IDs from 1 in ASE order and assigning element types alphabetically. ASE converts the cell, coordinates, and velocities into LAMMPS's box basis, so keep direction-dependent commands and vector comparisons in that same basis.

```bash
python examples/lammps_recoil.py /path/to/fresh/smoke-output --executable lmp
```

This example runs two 32-atom Ar Lennard-Jones NVE trajectories (four steps each, 0 and 1 eV), checking atom IDs, finite positions/velocities, and initial recoil energy in the dump. Tested on macOS with LAMMPS 30 Sep 2026 and ASE 3.27.0.

## CP2K

Pass an ASE structure with explicit velocities and a CP2K MD input string to `tdekit.cp2k.run_cp2k`. Replace `CELL`, `COORD`, and `VELOCITY` under `FORCE_EVAL / SUBSYS` with `@INCLUDE "tdekit-state.inc"`. The adapter writes coordinates and cell vectors in Å, converts velocities to bohr per atomic unit of time, and uses chemical symbols as CP2K KIND names (match each KIND mass to ASE's mass). Keep cell/Poisson boundary conditions consistent, supply basis sets and pseudopotentials in the deck, and disable any thermostat or restart option that would overwrite your initial impulse.

```bash
python examples/cp2k_recoil.py /path/to/fresh/smoke-output --executable cp2k.psmp
```

This Quickstep PBE water example runs two 0.1 fs NVE steps at 0 and 1 eV, verifying SCF convergence, position/velocity frames, and initial kinetic energy (make sure CP2K can find `BASIS_MOLOPT` and `GTH_POTENTIALS`).

To run the two-case GPUMD check from a source checkout (append `--ovito-command` if OVITO lives in a separate environment):

```bash
python examples/gpumd_recoil.py /path/to/fresh/smoke-output --executable gpumd
```

Using the bundled GeTe model and potential, it checks frame 0, frame 0.2 fs, restart output, finite thermo logs, initial velocity, and Wigner–Seitz occupancy.

## Bounded TDE search

`TDESearch.find_tde` searches for a crossing of a target Frenkel-pair probability: it tests `max_energy` explicitly if exponential stepping would overshoot it, bisects only after bracketing the target on both sides, and verifies the midpoint (or upper bound if needed) against a separate held-out pool. Unsuccessful searches or verifications raise an exception; success returns `(energy_ev, verification_probability)`.

Pass disjoint `sample_inputs` and `verification_inputs` lists matching `num_samples` and `verification_samples`. TDEkit checks physical-state fingerprints inside and across both pools (ignoring filenames and comments), though statistical independence of the equilibrated states remains your responsibility. Within each pool, the same states are reused across energies (paired comparison).

```python
energy, probability = search.find_tde(
    init_energy=5.0, max_energy=40.0, precision=0.5,
    num_samples=len(search_restarts), verification_samples=len(held_out_restarts),
    sample_inputs=search_restarts, verification_inputs=held_out_restarts,
    index=0, mode="impulse", clean=False, reference="pristine.xyz",
    nep_path="my_potential.txt",
    run_in=recoil_commands,
)
```

Every completed case writes its own JSON receipt (energy, direction, input hashes, and Frenkel-pair count) that survives default cleanup; pass `clean=False` to keep raw engine files and trajectories as well. Keep in mind that bisection assumes a roughly monotone damage probability, and `precision` measures bracket width rather than statistical uncertainty; for nonmonotone responses, run an explicit energy scan and inspect individual samples.

## Migrating from 1.0.0

- `TDESearch.run_cascade_simulation` still returns `(count, case)` with a 0-based `index`, whereas `RecoilEvent.atom_id` and symmetry `atom_id` are 1-based. The six-argument `RecoilResult(...)` constructor stays valid; new `pka_kinetic_energy_change_ev` and `final_pka_energy_ev` default to `None` when constructed manually (`run_recoil` fills both).
- `count_defects(frame, data)` remains available as an OVITO callback. `final_defect_summary.txt` keeps tab-separated `Timestep` and `Frenkel_pairs`, and `defect_evolution_history.txt` prepends `Energy(eV)` with four decimals. `Timestep` is the 0-based frame index; read `time_fs` for physical time (LAMMPS `metal` ps is multiplied by 1000). Pass a full `type_map` when pairing numeric LAMMPS types with a named reference.
- Public `dump_xyz` keeps eight-decimal scientific notation, while GPUMD `model.xyz` now writes sixteen decimals to prevent initial-velocity rounding. `replace` sets the exact final PKA energy in ASE units with momentum compensation; `impulse` assigns energy to the velocity increment, so inspect increment energy and total kinetic-energy change separately.
- Re-running the same thermal state no longer substitutes for independent trials: provide disjoint pools for repeats and verification. If damage already appears at `init_energy`, legacy `exponential_growth_search` still returns the untested guess `init_energy / 2`, which is not a measured crossing. Job summaries report upward crossings only between adjacent measured points, and `observed_decrease` notes observed drops without claiming significance.
- See [Changes in 1.1.0](preview.md) for the standalone MACE interface and analysis helpers. Historical direction defaults and return shapes remain unchanged.
