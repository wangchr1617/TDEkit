# One TDE job and exact recovery

## Reproduce the two engine checks

From a source checkout, install `python -m pip install -e ".[analysis]"` on Linux or macOS (with advisory file locking available), and point `GPUMD`, `LMP`, `SI_NEP`, and `SI_SW` to your executables, single-element Si NEP4 file, and LAMMPS `Si.sw`:

```bash
export QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python examples/si_recoil_job.py runs/gpu-input --engine gpumd \
  --potential "$SI_NEP" --command "$GPUMD"
python -m tdekit.cli --config runs/gpu-input/job.json --work-dir runs/gpu-output
python examples/si_recoil_job.py runs/lmp-input --engine lammps \
  --potential "$SI_SW" --command "$LMP"
python -m tdekit.cli --config runs/lmp-input/job.json --work-dir runs/lmp-output
```

Always put `--command` last (for MPI, pass e.g. `--command mpirun -np 2 "$LMP"`). TDEkit appends `-in in.lammps` automatically. Repeat the CLI command with the same work directory to resume; pass `--single` before `--command` to generate just one 1 eV event.

Each check runs 216 Si atoms in fixed-cell NVE (`0.125 fs` steps, dumping every 4 steps for 8 steps, saving `0`, `0.5`, and `1 fs`). The 0 and 1 eV grid uses two synthetic 300 K Maxwell velocity sets with center-of-mass motion removed. These short fixtures check units and restart recovery only; scientific studies need equilibrated thermal snapshots and a justified observation window.

## Job contract v1

The generator writes a UTF-8 `job.json` with potential SHA-256 hashes filled in. Adapt it to your own material and simulation window. For example, once you have independent equilibrated snapshots ready, this snippet turns the template into a two-direction scan with eight repeats per energy:

```python
import hashlib
import json
from pathlib import Path

inputs = Path("runs/lmp-input")
job = json.loads((inputs / "job.json").read_text())
job["potential"]["sha256"] = hashlib.sha256((inputs / "Si.sw").read_bytes()).hexdigest()
job.update(mode="direction_scan", sampling="independent",
           energies_eV=[5, 10, 15, 20, 25], verify_energies_eV=[15, 20],
           time_step_fs=0.1, steps=10000, dump_interval_steps=100, p_threshold=0.5)
job["directions"].append({
    "direction_id": "si-111", "pka": {"atom_id": 1, "element": "Si"},
    "direction": {"basis": "crystal", "vector": [1, 1, 1]}
})
for phase, grid in [("search", job["energies_eV"]), ("verify", job["verify_energies_eV"])]:
    rows = []
    for d in job["directions"]:
        for energy in grid:
            for repeat in range(8):
                run = f"{phase}-{d['direction_id']}-{energy}-{repeat}"
                rows.append({"repeat_id": run, "direction_id": d["direction_id"],
                             "energy_eV": energy, "path": f"pool/{run}.xyz",
                             "source": f"equilibration {run}, last equilibrated frame"})
    job["thermal_states"][phase] = rows
with (inputs / "scan.json").open("x") as stream:
    json.dump(job, stream, indent=2, allow_nan=False)
```

Populate every referenced file and run `python -m tdekit.cli --config runs/lmp-input/scan.json --work-dir runs/scan-output` (adjusting the physical parameters for your own material).

| Field | Meaning |
| --- | --- |
| `kind`, `schema_version` | `tde_job` and integer `1` |
| `engine`, `command` | `gpumd` or `lammps`, plus a trusted argument list |
| `mode` | `single_recoil` (one direction, one energy, one search state, empty `verify`), `single_direction` (one direction), or `direction_scan` (multiple directions). Scans require at least two distinct nonnegative energies. |
| `structure`, `reference` | Single-frame extended XYZ defining the lattice and the Wigner–Seitz site reference |
| `thermal_states` | `search` and `verify` lists with `repeat_id`, `path`, and optional `source` provenance (empty `verify` disables verification) |
| `sampling` | `paired` reuses states across energies/directions in a phase; `independent` requires `direction_id` and `energy_eV` per row with dedicated states |
| `directions` | Unique `direction_id`, 1-based `pka` (`atom_id`, `element`), and `direction` (`basis`, `vector`) |
| `reduce_symmetry` | Optional periodic `spglib` reduction (default `symprec_A=1e-5`); rotation acts on vector and site, translation acts on site only. Set `expand_equivalents` to list all images. |
| `recoil_mode` | `impulse` assigns energy to the velocity increment (use for 0 eV controls); `replace` sets final PKA kinetic energy with momentum compensation |
| `energies_eV`, `verify_energies_eV`, `p_threshold` | Search grid, optional verification grid (defaults to search), target probability in `(0, 1]` |
| `time_step_fs`, `steps`, `dump_interval_steps` | Positive time step, total steps, and dump interval dividing `steps` evenly |
| `cluster_cutoff_A` | Positive distance (Å) between reference sites of the same defect kind |

Use Å for coordinates and lattice vectors, atomic mass units (`u`) for mass, and `vel:R:3` (Å/fs) or ASE momenta for velocities. Keep site ordering, species, masses, cell, and periodicity identical across input files (explicit IDs must run `1..N`; without IDs, row order carries identity). Fingerprints ignore comments and periodic wrapping, though distinct fingerprints alone do not prove statistical decorrelation: keep search and verification pools disjoint.

A `crystal` vector computes `u a + v b + w c` using the actual rows of the input cell before normalizing. Convert conventional indices if your supercell scales axes differently, or use `basis: "cartesian"`. Opposite directions stay distinct unless a symmetry operation maps both the site and vector.

Keep all data paths relative to `job.json` using plain single-link files inside the input directory, and list extra staged files under `extra_files` without colliding with reserved engine filenames. GPUMD stages `nep` as `nep.txt`; LAMMPS stages `sw` or `tersoff` as `potential.sw` or `potential.tersoff` with `type_map` ordered alphabetically by species (TDEkit never adds ZBL automatically).

GPUMD 5.9.1 sets NVE before each run, uses a zero-step frame for time zero, and writes velocities via [dump_xyz](https://gpumd.org/gpumd/input_parameters/dump_xyz.html). LAMMPS runs `atomic` style in `metal` units with [dump_modify time yes units yes](https://docs.lammps.org/dump_modify.html), converting ps to fs. Accepted trajectories are restored to the ASE basis and written to `occupancy.xyz` alongside `reference.xyz` and raw dumps.

## Backend API

For direct Python control using your own native commands and potentials, `TDESearch.run_trial` returns both the accepted recoil result and all occupancy frames (use the CLI instead when you need managed receipts and checkpoint recovery):

```python
import os
from pathlib import Path
from tdekit import TDESearch, cartesian_direction
from tdekit.recoil import LAMMPSBackend, RecoilEvent
from tdekit.states import read_state

inputs = Path("runs/lmp-input")
state = read_state(inputs / "search.xyz", thermal=True)
reference = read_state(inputs / "reference.xyz")
unit = cartesian_direction([1, 1, 0], reference.cell)
backend = LAMMPSBackend(
    executable=[os.environ["LMP"]], extra_files={"Si.sw": inputs / "Si.sw"},
    commands=[
        "pair_style sw", "pair_coeff * * Si.sw Si", "timestep 0.000125",
        "fix integrate all nve",
        "dump td all custom 4 trajectory.dump id type x y z vx vy vz",
        "dump_modify td sort id format float %.17g time yes units yes",
        "run 8",
    ],
)
result, frames = TDESearch(backend=backend).run_trial(
    state, RecoilEvent(1, 1.0, unit, "impulse"), "runs/api-case",
    reference=reference, sample_times_fs=[0, 0.5, 1.0],
    cluster_cutoff_angstrom=3.0, describe_clusters=True,
)
print(result.velocity_increment_energy_ev, result.kinetic_energy_change_ev)
print([(frame.time_fs, frame.vacancy_count, frame.antisite_count) for frame in frames])
```

## Independent execution

The CLI defaults to managed checks. For your own local commands and inputs, pass `--standalone` explicitly (JSON cannot turn this mode on). Inputs stay hashed and restricted to plain files inside the job directory, results remain marked exploratory, and each mode needs its own output directory:

```sh
python -m tdekit.cli --standalone --config local/job.json --work-dir runs/local
```

In standalone mode, LAMMPS also supports single-element `eam` plus alphabetically ordered `eam/alloy`, `eam/fs`, `adp`, `edip`, `vashishta`, and `tersoff/mod` (for example `"style": "eam/alloy"` with `"type_map": ["Al", "Cu"]`). Confirm metal units and LAMMPS compile options for your potential.

Standalone MACE accepts `float32` or `float64` exports with `potential.style` matching the manifest interface:

- [LibTorch](https://mace-docs.readthedocs.io/en/latest/guide/lammps.html) uses `libtorch` (CPU or Kokkos) on a LAMMPS build with `pair_style mace`, placing `atom_modify map yes` and `newton on` before `read_data`.
- [ML-IAP](https://mace-docs.readthedocs.io/en/latest/guide/lammps_mliap.html) uses `mliap` with Kokkos (`-k on g N -sf kk` plus `-pk kokkos newton on neigh half`).

Always supply the independently verified **export artifact** SHA-256 (including on resume):

```sh
python -m tdekit.cli --standalone --trust-model-sha256 "$VERIFIED_ARTIFACT_SHA256" \
  --config local/mace.json --work-dir runs/local-mace
```

In Python, call `inspect_job(path, standalone=True)` to check metadata without loading weights, or `run_job(path, output, standalone=True, trust_model_sha256=digest)` to execute. Never enable standalone mode inside a shared platform worker.

### Symmetry and cell handling

When symmetry reduction is active, `requested_directions` keeps every input request, `equivalent_count` reports orbit sizes, and `equivalent_directions` stores representatives (set `"expand_equivalents": true` or `expand_equivalents=True` to list all images). Vector differences scale by `(volume / atom_count)^(1/3)` before comparing against `symprec_A`, and symmetry images never add independent trials.

For [highly skewed triclinic cells](https://docs.lammps.org/Howto_triclinic.html), TDEkit reduces lattice vectors with integer row operations for LAMMPS and restores the original basis afterward (`lammps_basis` is saved on transformed inputs; velocities only undergo Cartesian rotation). The removed [`box tilt large` command](https://docs.lammps.org/Commands_removed.html) is never emitted.

## Controlled execution and ML-IAP

`inspect_job`, `run_job`, and the CLI share managed input checks. The separate `_runtime.MANAGED_RUNTIME` profile enforces the ML-IAP manifest, single-GPU Kokkos flags, `float64`, and an external site receipt (JSON cannot override it). Construct `command` on the host with absolute paths and `shell=False`, never forwarding user-supplied executables, scripts, or trust variables into a service worker.

```json
{
  "command": ["/opt/verified/lmp", "-k", "on", "g", "1", "-sf", "kk",
              "-pk", "kokkos", "newton", "on", "neigh", "half"],
  "potential": {
    "style": "mliap", "path": "export/model.pt",
    "manifest": "export/export_manifest.json", "type_map": ["Si"],
    "sha256": "<64 lowercase hexadecimal digits>"
  }
}
```

`inspect_job(config_path)` hashes inputs and checks metadata without loading weights or starting the engine. For `mace_potential` manifests, it checks relative artifact path, digest, head, element coverage, cutoff, and `mliap × kokkos × float64` runtime (`type_map` must match the structure and lie within model elements).

Once the site approves the exact `input_sha256` and `artifact_sha256` returned by preflight, store the review receipt as a protected regular file outside the input tree and expose `TDEKIT_TRUSTED_RECEIPT` and `TDEKIT_TRUSTED_SHA256` to the controlled subprocess (reusing the same receipt on resume):

```json
{
  "schema_version": 1, "kind": "tde_validation",
  "input_sha256": "<approved input digest>",
  "artifact_sha256": "<approved artifact digest>",
  "execution_allowed": true,
  "md_validated": false, "irradiation_validated": false,
  "evidence": {"review_id": "<site review identifier>"}
}
```

Validation flags inside `job.json` are rejected. Without an external receipt, ML-IAP jobs fail before execution, while classical/NEP jobs default to both validation flags `false`. Any unvalidated irradiation protocol forces `exploratory=true`.

## Recovery and interpretation

Keep one writer per work directory. `job_manifest.json` locks down inputs and validation decisions, so any input edit requires a fresh directory. Each attempt writes to `cases/<key digest>/attempt-<random id>/` with raw outputs, `recoil.json`, `occupancy.json`, and an atomically saved `complete-<digest>.json` marker. On restart, verified cases are reused and missing or damaged ones are rerun in a fresh attempt directory. Keep the full tree (not just `tde_summary.json`) to resume.

`tde_summary.json` separates execution status from per-direction statistics (`points` for search, `verification` for disjoint checks). Damage means at least one vacancy **and** one excess atom at the final frame; antisites and cluster histograms are tracked separately (counts alone do not pair specific defects).

- `missing_repeats` records unavailable trials; only valid trials enter pointwise `probability` and `wilson_95` intervals (all-missing points report `null` and are never bridged).
- `upward_brackets_eV` lists adjacent measured pairs with `p_low < p_threshold <= p_high`, and `bracket_widths_eV` records their widths (`precision_eV` is set only for a unique crossing and measures grid spacing, not confidence).
- Status values are `single_point`, `no_crossing`, `crossed`, `multiple_crossings`, and `incomplete`.
- `observed_decrease` flags drops between consecutive available points in ascending energy order (even across gaps) without claiming statistical significance.
- Legacy `TDESearch.exponential_growth_search` may return the untested guess `init_energy / 2` when damage appears immediately; rely on the observed job grid instead.

## Portable handoff

Use `standalone_mace` to populate LAMMPS engine, command, and potential fields inside a standalone v1 job from an exported manifest and an independently verified artifact digest:

```python
from tdekit import standalone_mace

job.update(standalone_mace(
    inputs, "model/export_manifest.json", elements=["Si"],
    artifact_sha256=verified_artifact_digest, executable="lmp", gpus=1,
))
```

Pass `gpus=0` for CPU LibTorch; GPU exports fill in Kokkos flags (plus package options for ML-IAP). If you use a custom launcher, call `mace_potential` instead to populate only `potential`. After saving `job.json`, run `tdekit --standalone --inspect --config job.json` to inspect hashes, `cell_A`, and instantaneous pre-impact `thermal_temperatures_K` (computed over all 3N components including drift, so they do not confirm equilibration) without loading weights or running LAMMPS.

### How much does the scan support?

Call `assess_credibility(summary)` on any verified v1 summary (fresh 1.1.0 summaries store its output under `credibility`). Because statistical checks alone cannot establish a displacement threshold, fresh summaries keep `threshold_established=false` and `exploratory=true` at both levels, while `md_validated` and `irradiation_validated` preserve receipt values. Recovered historical summaries stay byte-identical; call `assess_credibility` to interpret them consistently.

To pass the conservative descriptive screen, a scan must be complete with zero missing repeats, no observed probability decrease, upward crossings in both search and verification, overlapping search/verification brackets for every direction, and pointwise Wilson 95% intervals lying strictly on opposite sides of `p_threshold`. Even then, multiple comparisons, time-step/cell/duration convergence, angular coverage, thermal independence, and defect persistence remain unverified, so the physical threshold stays unestablished.

### Optional unlabelled feedback

To nominate frames from a completed **search** record for active-learning review (verification records are excluded), pass the record's completion-file SHA-256, preparation seed, and 0-based frame indices to `export_feedback`:

```python
from tdekit import export_feedback

export_feedback("runs/scan", "review-001", case_sha256=record["sha256"],
                seed=thermal_seed, selections={1: ("short_range", None)})
```

Pair each frame index with `high_energy`, `short_range`, or `uncertain` plus an optional force uncertainty in eV/Å (required for `uncertain`). The bundle contains geometry-only periodic `candidates.extxyz` (2-4096 atoms/frame, up to 64 MiB) and `feedback.json` (up to 4 MiB) recording recoil energy, time, Cartesian direction, shortest periodic interatomic distance, seed, frame index, source hashes, and candidate split. Deduplicate, confirm provenance, and isolate protected partitions before approving any new DFT labels.
