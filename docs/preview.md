# Changes in 1.1.0

Install from the 1.1.0 checkout with `python -m pip install .` and check the installed version with `python -c "import tdekit; print(tdekit.__version__)"`. The first example below uses a script from the source tree.

- `standalone_mace` prepares a LAMMPS command for a compatible MACE export. Run `tdekit --standalone --inspect --config job.json` to check inputs without loading weights or starting the engine. Execution requires a separately verified artifact digest.
- New job summaries include `credibility`. The statistical checks alone cannot establish a displacement threshold. Use `assess_credibility` to interpret existing summaries without rewriting them.
- `export_feedback` selects unlabelled configurations for later review. `compare_local_forces` compares forces by atom ID.

See the [job contract](tde-job.md) and [migration guide](recoil-workflow.md) for compatibility and validation details.

## Resume an engine job

The recoil workflow with `examples/si_recoil_job.py` and `tdekit.cli` supports a single recoil, a single direction or a direction scan. Install the analysis extra and provide an approved GPUMD executable and a single-element Si NEP4 file. From the checkout root, set `GPUMD` and `SI_NEP` to their absolute paths.

```bash
python examples/si_recoil_job.py runs/si --engine gpumd \
  --potential "$SI_NEP" --command "$GPUMD"
python -m tdekit.cli --config runs/si/job.json --work-dir runs/results
```

To resume, repeat only the second command with unchanged inputs and the same work directory. For LAMMPS use a new directory, `--engine lammps`, Si.sw and the LAMMPS executable. Keep `--command` last. Managed jobs apply runtime checks to ML-IAP artifacts and launch options. A standalone backend expects a protocol already reviewed by its caller.

The 1 fs Si example checks timing and restart behavior. To estimate damage, use equilibrated initial states, separate search and verification pools and a justified observation time. Paired states across energies do not add independent repeats. Crystal directions refer to the supplied cell vectors. Use impulse mode for a zero-energy control.

## Compare local forces by atom ID

The separate `tdekit.local_forces` module compares two force arrays in eV/Å even when their row order and size differ. Before comparing [CP2K labels](cp2k-nep-dataset.md), verify common source atoms, coordinates and axes. The limits here are illustrative.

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

The component RMSE pools all six selected components and equals **0.0826 eV/Å**. Only atom 10 passes the site limit. Atom 20 has a comparison-minus-reference vector of (0.20, 0, 0) eV/Å. If the aggregate limit drops to 0.08, no sites are accepted.
