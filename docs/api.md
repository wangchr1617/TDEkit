# Python API and CLI

The names below are exported by `tdekit`. Use explicit imports so that optional selection tools load only when requested.

## Directions and states

| Name | Use |
| --- | --- |
| `generate_direction_table(hmax, **options)` | Primitive integer triples with polar and azimuth angles in degrees. Pass `cell` for a non-cubic basis. |
| `generate_uniform_direction_table(n, **options)` | Fibonacci directions with Cartesian components. Use `mode="full"` to retain the full grid. |
| `save_direction_table_to_csv(table, filename)` | Write a table with column names. Choose a new filename to avoid overwriting. |
| `read_direction_table_from_csv(filename)` | Read the table back as tuples. |
| `cartesian_direction(vector, cell, *, basis="crystal")` | Normalize a direct crystal direction or a Cartesian vector. |
| `direction_orbits(atoms, requests, **options)` | Group site–direction requests. Set `reduce_symmetry=True` for joint symmetry reduction with spglib. |
| `thermal_fingerprint(atoms)` | Digest species, masses, cell, periodicity, fractional positions and explicit velocities. Equivalent periodic images share an identity. |

## Execution and review

| Name | Use |
| --- | --- |
| `TDESearch` | Use `run_trial` to obtain one trajectory and its occupancy frames. See [bounded search](recoil-workflow.md) for `find_tde`. |
| `inspect_job(config_path, *, standalone=False)` | Return preflight data, including input hashes, planned trials and sample times. No engine launch. |
| `mace_potential(root, manifest, *, elements, artifact_sha256)` | Construct the potential block from a relative manifest and independently verified export digest. |
| `standalone_mace(root, manifest, **options)` | Construct LAMMPS fields for the [joint tutorial](joint.md). Specify elements, export digest, executable and GPU count. |
| `assess_credibility(summary)` | Report pointwise statistical support and unresolved physical checks in a verified v1 summary. |
| `export_feedback(work_dir, output, *, case_sha256, seed, selections)` | Select unlabelled geometries from one completed search trajectory for separate review. |

## Optional selection tools

| Name | Use |
| --- | --- |
| `ForceAnalyzer` | Compare NEP force predictions across frames using `compute_max_deltas`. |
| `FarthestPointSample` | Use `select` to sample diverse points from a feature matrix. |
| `DescriptorAnalyzer` | Add structures with `add_xyz_file`, then project descriptors with `perform_decomposition`. |

Install `tdekit[selection]` for these three classes. Add `tdekit[umap]` if choosing UMAP.

## Inspect and resume

```bash
tdekit --standalone --inspect --config job.json
tdekit --standalone --config job.json --work-dir runs/scan
```

The second command executes a trusted local job and resumes from the same directory. For MACE, also supply `--trust-model-sha256` with the verified export digest. Inspect the [job contract](tde-job.md) before execution. The Python execution entry point is `tdekit.cli.run_job`.
