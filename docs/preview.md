# Changes in 1.1.0

Install TDEkit from PyPI with `python -m pip install tdekit` and verify the version via `python -c "import tdekit; print(tdekit.__version__)"`. (The helper script shown below is included in the source checkout.)

- `standalone_mace` generates LAMMPS fields for a compatible MACE export. Run `tdekit --standalone --inspect --config job.json` to verify inputs without loading weights or starting the engine; execution still requires a separately verified artifact digest.
- New job summaries include a `credibility` block reflecting that statistical checks alone cannot establish a displacement threshold. Call `assess_credibility` to evaluate older summaries without modifying them.
- `export_feedback` packages unlabelled search frames for later review, and `compare_local_forces` compares force arrays by source atom ID.

See the [job contract](tde-job.md) and [migration guide](recoil-workflow.md) for compatibility and validation details.

## Resume an engine job

Combined with `examples/si_recoil_job.py`, `tdekit.cli` supports single-recoil, single-direction, and multi-direction scans. From a repository checkout with the `analysis` extra installed, set `GPUMD` and `SI_NEP` to your GPUMD binary and single-element Si NEP4 file:

```bash
python examples/si_recoil_job.py runs/si --engine gpumd \
  --potential "$SI_NEP" --command "$GPUMD"
python -m tdekit.cli --config runs/si/job.json --work-dir runs/results
```

To resume an interrupted scan, repeat only the second command with unchanged inputs and the same work directory. For LAMMPS, use a fresh directory with `--engine lammps`, `Si.sw`, and your LAMMPS executable (keep `--command` last). Managed jobs enforce runtime checks on ML-IAP artifacts and launch flags; standalone backends rely on protocols reviewed by the caller.

The 1 fs Si example checks timing and restart mechanics. To estimate real damage probabilities, prepare equilibrated initial states, keep search and verification pools disjoint, and justify the observation time. (Paired states across energies do not create extra independent repeats.) Crystal directions refer to the input cell vectors, and zero-energy controls should use `impulse` mode.

## Compare local forces by atom ID

The `tdekit.local_forces` module compares two force arrays (in eV/Å) even when atom counts and row ordering differ. Before comparing real [CP2K labels](cp2k-nep-dataset.md), confirm matching source atoms, coordinates, and axes. The thresholds below are illustrative:

```python
from tdekit.local_forces import compare_local_forces

result = compare_local_forces(
    [[0, 0, 0], [1, 0, 0]],
    [[1.2, 0, 0], [0, 0, 0], [0.03, 0, 0]],
    reference_ids=[10, 20], comparison_ids=[20, 30, 10],
    site_ids=[10, 20], component_rmse_limit=0.10, vector_difference_limit=0.15,
)
print(round(result.component_rmse, 4), result.accepted_site_ids)
```

Pooling all six selected components gives an RMSE of **0.0826 eV/Å**. Only atom 10 passes the site limit; atom 20 has a difference vector of `(0.20, 0, 0)` eV/Å. Dropping the aggregate limit to `0.08` leaves no accepted sites.
