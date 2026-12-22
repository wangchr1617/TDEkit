# One TDE job and exact recovery

## Reproduce the two engine checks

From a checkout install `python -m pip install -e ".[analysis]"`. Use Linux or
macOS, a filesystem supporting advisory locks, and site-managed executables
and potentials. Set `GPUMD`, `LMP`, `SI_NEP` and `SI_SW` to their absolute
paths. Use a single-element Si NEP4 file and LAMMPS `Si.sw`.

```bash
export QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python examples/si_recoil_job.py runs/gpu-input --engine gpumd \
  --potential "$SI_NEP" --command "$GPUMD"
python -m tdekit.cli --config runs/gpu-input/job.json --work-dir runs/gpu-output
python examples/si_recoil_job.py runs/lmp-input --engine lammps \
  --potential "$SI_SW" --command "$LMP"
python -m tdekit.cli --config runs/lmp-input/job.json --work-dir runs/lmp-output
```

Put `--command` last. For MPI use e.g. `--command mpirun -np 2 "$LMP"`.
TDEkit appends `-in in.lammps`. Repeat the CLI invocation to resume. Pass
`--single` before `--command` to generate one 1 eV event.

Each check uses 216 Si atoms, fixed-cell NVE, 0.125 fs steps, a four-step
dump interval and eight steps. The saved times are 0, 0.5 and 1 fs. The
default 0 and 1 eV grid runs once for each of two independently seeded
synthetic 300 K Maxwell velocity sets with center-of-mass motion removed.
These fixtures exercise units and recovery. Equilibrated thermal snapshots
and a justified observation window are required for scientific use.

## Job contract v1

The generator writes a complete UTF-8 `job.json` and hashes the actual
potential. Adapt this file to the material, thermal preparation and time
window under study. For example, given independent equilibrated snapshots
and real potential and structure files, the following creates a two-direction
scan with eight repeats at every point in each phase.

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

Supply every referenced file, run `python -m tdekit.cli --config runs/lmp-input/scan.json --work-dir runs/scan-output`,
and choose the physical parameters for the intended study. Example settings
carry no acceptance claim.

| Input | Interpretation |
| --- | --- |
| `kind`, `schema_version` | `tde_job` and integer 1 |
| `engine`, `command` | `gpumd` or `lammps` with a trusted site-supplied argument array |
| `mode` | `single_recoil` has one direction, energy and search state with empty verify. `single_direction` has one direction. `direction_scan` accepts multiple directions. Both scans require at least two distinct nonnegative energies. |
| `structure`, `reference` | Single-frame extended XYZ defining the direct lattice and the separate Wigner–Seitz site reference |
| `thermal_states` | Explicit `search` and `verify` arrays of `repeat_id` and `path`. Record seed or trajectory/frame provenance in `source`. Empty `verify` disables verification. |
| `sampling` | `paired` reuses the same state at different points within a phase. `independent` requires `direction_id` and `energy_eV` on every row and dedicated states for each representative, energy, repeat and phase. |
| `directions` | Unique `direction_id`, `pka` with 1-based `atom_id` and `element`, and `direction` with `basis` and `vector` |
| `reduce_symmetry` | Optional full-periodic spglib reduction with `symprec_A` default 1e-5. The space-group rotation acts on the oriented vector and site. Translation acts only on the site. All requests are retained. Use `expand_equivalents` to list all images. |
| `recoil_mode` | `impulse` assigns the kinetic energy of the PKA velocity increment. `replace` sets the final PKA kinetic energy and compensates its momentum change across other atoms. Use `impulse` for a zero control. |
| `energies_eV`, `verify_energies_eV`, `p_threshold` | Search grid, optional separate verification grid (defaults to search grid), empirical probability threshold in (0, 1] |
| `time_step_fs`, `steps`, `dump_interval_steps` | Positive fixed timestep, total steps, and a positive stride dividing the total number of steps |
| `cluster_cutoff_A` | Positive distance in Å between reference sites of the same defect kind |

Use coordinates and lattice vectors in Å, masses in u, and explicit `vel:R:3`
in Å/fs or ASE momenta. Match site order, chemical elements, masses, cell and
periodicity in every input. Explicit IDs must be in 1…N order. Without IDs
the input order carries identity and a same-species permutation is
undetectable. The physical-state fingerprint ignores file comments and
periodic images. Distinct fingerprints alone do not establish decorrelation.
Use disjoint repeat IDs and physical states for search and verification.
Paired comparisons across points do not increase the number of independent trials.

A `crystal` vector is a direct-lattice direction `u a + v b + w c` using the
actual structure cell rows, normalized in Cartesian space. Convert conventional
cell indices before using a differently shaped supercell, or specify a
`cartesian` vector. Positive and negative directions remain distinct unless
a crystal operation maps both the vector and the requested site.

Data paths are relative to the job file. Use regular single-link files within
the input root. `extra_files` maps unique case filenames to relative source
paths. Avoid reserved engine inputs and outputs. GPUMD stages `nep` as
`nep.txt`. LAMMPS stages `sw` or `tersoff` as `potential.sw` or
`potential.tersoff`. Its `type_map` follows alphabetical structure species.
TDEkit never adds a ZBL overlay.

GPUMD 5.9.1 uses NVE before each run, an initial zero-time step and
[dump_xyz](https://gpumd.org/gpumd/input_parameters/dump_xyz.html) with
velocities. LAMMPS uses atomic style in metal units and
[dump_modify time yes units yes](https://docs.lammps.org/dump_modify.html).
Its physical clock in ps is multiplied by 1000 to obtain fs. The accepted
trajectory is mapped back to the ASE basis and written to `occupancy.xyz`
with its ID-to-element map for OVITO. Keep `reference.xyz` and the raw dump.

## Backend API

Use this direct API only with native commands and potentials under your control.
The example reads the generated LAMMPS inputs above. `TDESearch.run_trial`
returns the accepted recoil and all occupancy frames for a fixed-cell trajectory.
Use the CLI for managed jobs, receipt verification and recovery.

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

The default CLI and Python API use the managed profile. For your own trusted
local commands and inputs, select `--standalone` outside any receipt environment.
JSON cannot enable this mode. Keep file digests and regular input files under
the job directory. The runtime is bound to the job digest and every standalone
result remains exploratory. Use a different output directory for each profile.

```sh
python -m tdekit.cli --standalone --config local/job.json --work-dir runs/local
```

Standalone LAMMPS adds `eam` for one element, and `eam/alloy`, `eam/fs`, `adp`,
`edip`, `vashishta` and `tersoff/mod` with alphabetically ordered element names.
For example, use `"style": "eam/alloy"` with `"type_map": ["Al", "Cu"]` for Al/Cu.
Check the engine build, metal units and parameter file for the actual system.
The CLI generates pair commands and never accepts arbitrary command text as a style.

Standalone MACE accepts the export manifest below with `float32` or `float64`.
Set `potential.style` equal to the manifest interface.
[LibTorch](https://mace-docs.readthedocs.io/en/latest/guide/lammps.html)
uses `libtorch` with CPU or Kokkos and a LAMMPS build providing `pair_style mace`.
The generated `atom_modify map yes` and `newton on` precede `read_data`.
[ML-IAP](https://mace-docs.readthedocs.io/en/latest/guide/lammps_mliap.html)
uses `mliap` and Kokkos. Supply `-k on g N -sf kk` for Kokkos and append
`-pk kokkos newton on neigh half` for ML-IAP. Confirm the build and GPU count
independently. The caller must verify the model source before providing the
**export artifact** SHA-256 from a trusted channel, including on resume.
Copying a digest from an untrusted job does not establish trust.

```sh
python -m tdekit.cli --standalone --trust-model-sha256 "$VERIFIED_ARTIFACT_SHA256" \
  --config local/mace.json --work-dir runs/local-mace
```

Use `inspect_job(path, standalone=True)` to inspect metadata without loading
the model and `run_job(path, output, standalone=True, trust_model_sha256=digest)`
for an independently verified MACE artifact. Never enable this mode in a platform worker.

### Symmetry and cell handling

With symmetry reduction, `requested_directions` retains all requests,
`equivalent_count` counts distinct site/vector pairs and `equivalent_directions`
stores just the representative. Set `"expand_equivalents": true` in the job or
pass `expand_equivalents=True` to `direction_orbits` for the full list.
Cartesian unit-vector differences are measured at the length (volume/atom count)^(1/3)
against `symprec_A`. Symmetry images add no independent trials. Reinspect
existing reduced jobs and start a fresh output directory after this change.

For [large periodic tilts](https://docs.lammps.org/Howto_triclinic.html), TDEkit
shortens lattice vectors with integer row operations and restores the original
basis before recoil analysis. The matrix is recorded on each affected thermal
input as `lammps_basis`. Velocities undergo only a Cartesian rotation. A skew
efficiency warning may persist. The obsolete
[`box tilt large` command](https://docs.lammps.org/Commands_removed.html)
is omitted. Use the restored `occupancy.xyz` with the ASE reference.

## Controlled execution and ML-IAP

`inspect_job`, `run_job` and the CLI share managed input checks.
The separate `_runtime.MANAGED_RUNTIME` profile binds the ML-IAP manifest,
single-GPU Kokkos suffix, float64 and site receipt. JSON cannot select or
override it. Keep the following Kokkos arguments in order after the approved
launcher prefix, without overrides. The native `LAMMPSBackend`, `GPUMDBackend`
and `CP2KBackend` accept caller-reviewed protocols for
[standalone use](recoil-workflow.md).

Build `command` on the site. Never pass user-supplied executables, launcher
arguments, native models, scripts or trust variables to a service worker.
`shell=False` preserves argument boundaries. It cannot establish provenance.
Use absolute paths for the actual engine inside a launcher prefix.

For ML-IAP supply the following fields, using the actual verified artifact digest.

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

`from tdekit import inspect_job` exposes the same preflight as the CLI.
`inspect_job(config_path)` hashes bytes and reads metadata without loading
model weights or launching any engine. The `mace_potential` manifest binds
the artifact path relative to the manifest, digest, head, elements, cutoff
and `mliap × kokkos × float64` runtime. The actual type map must match
the structure and be a subset of model elements. Site review independently
checks the native model digest, runtime, exact composition and protocol.

The site must independently approve the exact `input_sha256` and
`artifact_sha256` returned by preflight. The input digest covers the
configuration, both energy grids, composition, thermal pools, directions,
data files, executable files and generated commands. Store the following
receipt outside the input tree as a protected, absolute, regular file without
links. Set `TDEKIT_TRUSTED_RECEIPT` to its canonical path and
`TDEKIT_TRUSTED_SHA256` to its independently pinned byte digest only in the
controlled child environment. Reuse the reviewed receipt unchanged on resume.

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

Job-supplied validation flags are rejected. ML-IAP requires an external
receipt even on resume. Classical and NEP jobs default to both validation
flags false. An unvalidated irradiation protocol always sets
`exploratory=true`. An authorized software check does not validate MD or
irradiation applicability.

## Recovery and interpretation

Use one writer per directory. The manifest binds the inputs and validation
decision. A changed job requires a new directory. Each attempt lives in
`cases/<key digest>/attempt-<random id>/` with raw outputs,
`recoil.json`, `occupancy.json` and a content-addressed
`complete-<digest>.json` marker written atomically. Each marker binds
direction, energy, repeat, phase, physical-state fingerprint and evidence
digests. Absent or damaged evidence triggers a new attempt for that case.
Keep the complete tree to resume. The summary alone cannot restore the job.

`tde_summary.json` separates execution status from per-direction results.
`points` includes search endpoints only. `verification` uses disjoint
samples. The damage rule requires both a vacancy and an excess atom at the
same endpoint. Antisites and cluster histograms are reported separately.
Counts alone do not identify a specific physical Frenkel pair.

`missing_repeats` lists unavailable outcomes. Only valid trials contribute
to a pointwise probability and its 95% Wilson interval. A fully missing
point has null probability and cannot be bridged. `upward_brackets_eV`
contains adjacent sampled pairs satisfying `p_low < p_threshold ≤ p_high`.
`bracket_widths_eV` records all widths. `precision_eV` is the width only
for a unique bracket, a sampling resolution without a confidence
interpretation. `single_point`, `no_crossing`, `crossed`,
`multiple_crossings` and `incomplete` distinguish the outcomes.
`observed_decrease` compares successive available estimates in ascending
energy order, including those separated by missing points. For example,
`[1, null, 0]` shows a decrease. `[0, null, 1]` yields no upward bracket.
The flag describes observed values only. It carries no statistical significance claim.

The legacy `TDESearch.exponential_growth_search` returns a search range.
If damage first appears at `init_energy`, its lower bound is the untested
guess `init_energy / 2`. Do not use that range as evidence of a measured
probability crossing. The job summary uses only the observed grid.

## Portable handoff

Use a trusted job directory and an independent artifact digest. The core
package can prepare the LAMMPS fields for a standalone v1 job. This Si
example uses a Kokkos export on one GPU.

```python
from tdekit import standalone_mace

job.update(standalone_mace(
    inputs, "model/export_manifest.json", elements=["Si"],
    artifact_sha256=verified_artifact_digest, executable="lmp", gpus=1,
))
```

Use `gpus=0` for CPU LibTorch. The helper fills in the Kokkos options
for GPU exports and the additional package flags for ML-IAP. For a custom
launcher, keep your reviewed command and use `mace_potential` to supply only
the potential. Write the updated job before running
`tdekit --standalone --config job.json --inspect`. This command and
`inspect_job(..., standalone=True)` inspect metadata and hash files. Neither
executes the engine, loads the weights, accepts model-declared validation nor
authorizes a run. Execution still requires separate trust as described above.
The preflight adds the structure cell matrix `cell_A` and
`thermal_temperatures_K` keyed by search and verify, in thermal input order.
Temperatures use all 3N velocity components including drift before the impact.
These instantaneous values do not establish equilibration.

### How much does the scan support?

`assess_credibility(summary)` accepts a verified v1 summary. Fresh jobs also
save its output as `credibility`. In 1.1.0.dev1, fresh summaries report
`exploratory=true` at both levels because `threshold_established=false`.
`md_validated` and `irradiation_validated` retain their independent receipt
values. Fully recovered historical summaries retain their original bytes.
Their top-level flag can reflect the potential receipt alone. Use
`assess_credibility` to interpret these earlier results.

The statistical screen requires a complete scan, no missing repeats, no
observed decrease, a crossing in both search and separate verification, and
positive overlap of their energy brackets for each direction. The two
pointwise Wilson 95% intervals at each crossing must fall strictly on opposite
sides of the threshold. This is a conservative descriptive screen. It does
not correct for multiple comparisons. The bracket width `precision_eV` is a
grid spacing. A single scan cannot establish time-step, cell or duration
convergence, direction coverage, thermal independence or defect persistence.
The physical threshold remains unestablished even when the screen passes.

### Optional unlabelled feedback

Select a **search** record by its completion file digest from verified native
output. Keep the full job tree. Use the actual preparation seed and zero-based
occupancy frame indices. For example, to nominate frame 1 for manual review:

```python
from tdekit import export_feedback

export_feedback("runs/scan", "review-001", case_sha256=record["sha256"],
                seed=thermal_seed, selections={1: ("short_range", None)})
```

Each value pairs `high_energy`, `short_range`, or `uncertain` with a supplied
force uncertainty in eV/Å (required for `uncertain`). The sidecar `feedback.json`
records the requested recoil energy in eV, time in fs, unit Cartesian
direction, shortest periodic distance between distinct atoms in Å, seed,
frame, source hashes and candidate-only split. `candidates.extxyz` contains
only fully periodic geometries. The review format accepts 2–4096 atoms per
frame, up to 64 MiB of EXTXYZ and 4 MiB of metadata per bundle. Verification records are excluded. Confirm
source integrity and annotations, deduplicate and keep trajectory groups out
of protected partitions before requesting separate approval for labelling.
