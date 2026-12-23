# Python API and CLI

All public symbols below are exported directly from `tdekit`. Import what you need explicitly so optional selection dependencies only load when requested.

## Directions and states

| Symbol | Purpose |
| --- | --- |
| `generate_direction_table(hmax, **options)` | Generate primitive integer triples with polar and azimuth angles (degrees); pass `cell` for non-cubic bases. |
| `generate_uniform_direction_table(n, **options)` | Generate Fibonacci directions with Cartesian components; set `mode="full"` to keep the full sphere. |
| `save_direction_table_to_csv(table, filename)` | Write a direction table with headers (use a fresh filename to avoid overwriting). |
| `read_direction_table_from_csv(filename)` | Read a saved CSV direction table back as tuples. |
| `cartesian_direction(vector, cell, *, basis="crystal")` | Normalize a direct crystal direction or Cartesian vector into a unit vector. |
| `direction_orbits(atoms, requests, **options)` | Group site-direction requests; set `reduce_symmetry=True` for joint symmetry reduction via `spglib`. |
| `thermal_fingerprint(atoms)` | Hash species, masses, cell, periodicity, fractional positions, and explicit velocities (image-invariant). |

## Execution and review

| Symbol | Purpose |
| --- | --- |
| `TDESearch` | Run a single recoil trial and occupancy check with `run_trial`, or a bounded search with `find_tde` (see [recoil workflows](recoil-workflow.md)). |
| `inspect_job(config_path, *, standalone=False)` | Preflight a job JSON (input hashes, planned trials, sample times) without launching any engine. |
| `mace_potential(root, manifest, *, elements, artifact_sha256)` | Build the `potential` block from a relative manifest and an independently verified export digest. |
| `standalone_mace(root, manifest, **options)` | Build LAMMPS potential and command fields for the [joint tutorial](joint.md) (elements, export digest, executable, GPU count). |
| `assess_credibility(summary)` | Evaluate pointwise statistical support and list unresolved physical checks on a verified v1 summary. |
| `export_feedback(work_dir, output, *, case_sha256, seed, selections)` | Export unlabelled geometries from a completed search trajectory for separate active-learning review. |

## Optional selection tools

| Symbol | Purpose |
| --- | --- |
| `ForceAnalyzer` | Compare NEP force predictions across frames via `compute_max_deltas`. |
| `FarthestPointSample` | Select diverse samples from a feature matrix via `select`. |
| `DescriptorAnalyzer` | Load structures with `add_xyz_file` and project descriptors via `perform_decomposition`. |

These three classes require `pip install "tdekit[selection]"` (add `tdekit[umap]` if you use UMAP).

## Inspect and resume

```bash
tdekit --standalone --inspect --config job.json
tdekit --standalone --config job.json --work-dir runs/scan
```

The second command runs a trusted local job and resumes from the same directory if repeated with unchanged inputs. For MACE potentials, pass `--trust-model-sha256` with the verified export digest. See the [job contract](tde-job.md) before launching; in Python, call `tdekit.cli.run_job`.
